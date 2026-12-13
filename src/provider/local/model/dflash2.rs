//! What the CPU and GPU DFlash 2 drafters share: the metadata of a DFlash 2
//! file, the token ids a draft ranks, and the candidate selector.
//!
//! DFlash 2 (RadixArk's `Qwen4-35B-A3B-Dflash2`) is a DFlash block drafter
//! (see [`cpu::dflash`](super::cpu::dflash)) with two additions. The
//! arithmetic follows Basalt's port of it (`src/models/qwen4exp/decode/
//! dflash2.cpp` and `src/kernels/cuda/dense_ops.cu` of
//! <https://github.com/jesdga95/basalt>, MIT License, Copyright (c) 2026
//! Jesús Gulfo; the notice ships as `draft_vocab/LICENSE-basalt`).
//!
//! - **Convolutions.** Each layer wraps its attention and its SwiGLU MLP in
//!   a two-tap grouped dynamic convolution along the block's rows: the
//!   sublayer's normed input `x` gives `dyn = kernel_projection(x)` (`4 *
//!   groups` values a row, a group being `conv_group` channels); the
//!   sublayer reads `conv(x, dyn[.., 0..2g], base[0])` and the residual
//!   takes `conv(y, dyn[.., 2g..4g], base[1])` of its output `y`, where
//!   `conv(x, d, b)[t][c] = (b[0][c] + d[t][c / group]) * x[t][c] +
//!   (b[1][c] + d[t][g + c / group]) * x[t - 1][c]` with `x[-1] = 0` (the
//!   block's first row has no row before it).
//! - **Selector.** The target's head scores the draft rows; each row keeps
//!   its `top_k` best ranked tokens. Row `p`'s candidate `c` after the pick
//!   `prev` of the row before (the pending token for row 0) scores
//!   `logit(c) + sum_r pred[prev][r] * h[p][r] * succ[c][r]`, where `h =
//!   proj(normed row)` (rank `rank`) and `pred`, `succ` are per-token
//!   codebooks: one path through the candidates, picked row by row
//!   ([`Selector::walk`]). Basalt scores with the candidates' log
//!   probabilities; a row's logits differ from them by one constant, which
//!   changes neither the best candidate nor the softmax over them.
//!
//! The target features are the drafter's usual ones (`dflash.target_layers`,
//! [`Hidden::Layers`](super::cpu::Hidden)); on a gated-residual target
//! (`qwen4exp`) a layer's feature row is the next layer's block input, its
//! attention site's mixed row, which is what DFlash 2 was trained on.
//!
//! # Draft vocabulary
//!
//! A draft ranks the token ids [`DraftVocab`] selects, as an in-trunk head
//! does ([`draft_vocab`](super::draft_vocab)): the candidates of a row are
//! its best ranked ids. A draft is only a proposal, so the choice changes
//! speed, never output.

use super::mtp::{DraftPick, Proposal};
use std::sync::Arc;

use super::draft_vocab::{DraftList, DraftRows, PREFIX_ROWS};
use super::err;
use super::layout::tensor_info;
use super::params::Keys;
use super::quant::TokenEmbedding;
use crate::error::CucaError;
use crate::provider::local::DraftVocab;
use crate::provider::local::gguf;

/// `selector.proj.weight`: the draft rows to the selector's rank.
pub(crate) const SELECTOR_PROJ: &str = "selector.proj.weight";
/// `selector.pred.weight`: one row per token, as the predecessor.
const SELECTOR_PRED: &str = "selector.pred.weight";
/// `selector.succ.weight`: one row per token, as the candidate.
const SELECTOR_SUCC: &str = "selector.succ.weight";

/// The convolution projection of layer `il`'s attention (`ffn` false) or
/// MLP: `[4 * groups, n_embd]`.
pub(crate) fn conv_name(il: usize, ffn: bool) -> String {
    format!("blk.{il}.{}_conv.weight", if ffn { "ffn" } else { "attn" })
}

/// The base kernels of layer `il`'s attention (`ffn` false) or MLP
/// convolution: `4 * n_embd` floats, the prepare half's two taps then the
/// finish half's.
pub(crate) fn conv_base_name(il: usize, ffn: bool) -> String {
    format!(
        "blk.{il}.{}_conv_base.weight",
        if ffn { "ffn" } else { "attn" }
    )
}

/// What the `dflash.conv_*` and `dflash.selector_*` keys say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Dflash2Spec {
    /// Channels per convolution group.
    pub(crate) conv_group: usize,
    pub(crate) rank: usize,
    /// Candidates per draft row.
    pub(crate) top_k: usize,
}

/// [`Dflash2Spec`] of a `dflash` file of width `n_embd`, `None` for a plain
/// DFlash drafter (no `conv_kernel_size` key).
///
/// # Errors
///
/// [`CucaError::Provider`] for a partial or inconsistent set of keys.
pub(crate) fn read_spec(k: &Keys<'_>, n_embd: usize) -> Result<Option<Dflash2Spec>, CucaError> {
    let Some(kernel) = k.usize_opt("conv_kernel_size")? else {
        for key in ["conv_group_size", "selector_rank", "selector_top_k"] {
            if k.usize_opt(key)?.is_some() {
                return Err(err(format!(
                    "`dflash.{key}` without `dflash.conv_kernel_size`: a partial DFlash 2 drafter"
                )));
            }
        }
        return Ok(None);
    };
    let spec = Dflash2Spec {
        conv_group: k.usize("conv_group_size")?,
        rank: k.usize("selector_rank")?,
        top_k: k.usize("selector_top_k")?,
    };
    if kernel != 2
        || spec.conv_group == 0
        || !n_embd.is_multiple_of(spec.conv_group)
        || spec.rank == 0
        || !(1..=64).contains(&spec.top_k)
    {
        return Err(err(format!(
            "a DFlash 2 drafter this engine does not run: convolutions of {kernel} taps over groups of {} channels (width {n_embd}), a selector of rank {} over {} candidates",
            spec.conv_group, spec.rank, spec.top_k
        )));
    }
    Ok(Some(spec))
}

/// Which token ids a DFlash 2 draft ranks, and the per-sequence state of a
/// list ([`DraftRows`]).
pub(crate) enum Ranked {
    /// The ids below `n` (the prefix, or the whole vocabulary).
    First(usize),
    /// A list's tiers and its context rows.
    List(DraftRows),
}

impl Ranked {
    /// What `vocab` selects for a target of `n_vocab` ids.
    ///
    /// # Errors
    ///
    /// As [`DraftList::resolve`].
    pub(crate) fn new(vocab: &DraftVocab, n_vocab: usize) -> Result<Self, CucaError> {
        Ok(match DraftList::resolve(vocab, n_vocab)? {
            Some(list) => Self::List(DraftRows::new(&list, n_vocab)),
            None if *vocab == DraftVocab::Full => Self::First(n_vocab),
            None => Self::First(n_vocab.min(PREFIX_ROWS)),
        })
    }

    /// The trunk committed `tokens` (a list's context rows take the ones it
    /// lacks).
    pub(crate) fn note(&mut self, tokens: &[u32]) {
        if let Self::List(rows) = self {
            rows.note(tokens);
        }
    }

    /// Forget the conversation (a list's context rows).
    pub(crate) fn reset(&mut self) {
        if let Self::List(rows) = self {
            rows.reset();
        }
    }

    /// Whether this round ranks a list's added tier; counts the round.
    pub(crate) fn take_round(&mut self) -> bool {
        match self {
            Self::List(rows) => rows.take_round(),
            Self::First(_) => false,
        }
    }

    /// Whether a round (`added`: one that ranks the added tier) ranks `id`.
    pub(crate) fn ranks(&self, id: usize, added: bool) -> bool {
        match self {
            Self::First(n) => id < *n,
            Self::List(rows) => rows.ranks(id, added),
        }
    }
}

/// The `k` best entries of `row` among the ids `ranks` admits, best first,
/// the lower id first on equal scores; `-inf` and NaN entries never.
pub(crate) fn top_candidates(
    row: &[f32],
    k: usize,
    ranks: impl Fn(usize) -> bool,
) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (id, &v) in row.iter().enumerate() {
        if v == f32::NEG_INFINITY || v.is_nan() || !ranks(id) {
            continue;
        }
        if best.len() == k && best.last().is_none_or(|&(_, w)| v <= w) {
            continue;
        }
        // Ids ascend, so an equal score stays behind the earlier one.
        let at = best.partition_point(|&(_, w)| w >= v);
        // Ids are below the vocabulary size, which fits a u32.
        best.insert(at, (id as u32, v));
        best.truncate(k);
    }
    best
}

/// What a draft block hands the selector: each draft row's candidates
/// (token id and logit, best first, as [`top_candidates`] ranks them) and
/// the rows' selector projections, `rank` floats each.
pub(crate) type SelectorInputs = (Vec<Vec<(u32, f32)>>, Vec<f32>);

/// The selector's codebooks, on the host: a walk reads a handful of rows.
pub(crate) struct Selector {
    pred: Arc<TokenEmbedding>,
    succ: Arc<TokenEmbedding>,
    rank: usize,
}

impl Selector {
    /// The codebooks of the file `content` for a target of `n_vocab` ids.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for codebooks that are missing or do not span
    /// the target's vocabulary at `spec.rank`.
    pub(crate) fn open(
        content: &gguf::Content,
        spec: &Dflash2Spec,
        n_vocab: usize,
    ) -> Result<Self, CucaError> {
        let mut reader = content.reader();
        let mut table = |name: &str| -> Result<Arc<TokenEmbedding>, CucaError> {
            let info = tensor_info(content, name)?;
            let dims = info.shape.dims();
            if dims != [n_vocab, spec.rank] {
                return Err(err(format!(
                    "tensor `{name}` has shape {dims:?}, expected [{n_vocab}, {}]: the selector spans the target's vocabulary",
                    spec.rank
                )));
            }
            let bytes = reader
                .bytes(name)
                .map_err(|e| err(format!("tensor `{name}`: {e}")))?;
            Ok(Arc::new(TokenEmbedding::new(
                info.dtype,
                Arc::from(bytes),
                n_vocab,
                spec.rank,
            )?))
        };
        Ok(Self {
            pred: table(SELECTOR_PRED)?,
            succ: table(SELECTOR_SUCC)?,
            rank: spec.rank,
        })
    }

    /// One path through the candidates `rows` (row `p`'s `(token, logit)`
    /// pairs, [`top_candidates`]) after the pending token `anchor`, `h` the
    /// selector rows `[rows, rank]`: each row's candidates get their scores
    /// (see the [module docs](self)) in `buf`, a `-inf` row of one entry per
    /// token id restored after each step, and `pick` reads it up to the
    /// row's largest candidate (an index is a token id) and chooses the token
    /// or ends the path with `None`. Returns the tokens `pick` chose.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a token outside the codebooks.
    pub(crate) fn walk(
        &self,
        anchor: u32,
        rows: &[Vec<(u32, f32)>],
        h: &[f32],
        buf: &mut [f32],
        pick: &mut dyn DraftPick,
    ) -> Result<Vec<u32>, CucaError> {
        let r = self.rank;
        let mut prev = anchor;
        let mut drafts = Vec::with_capacity(rows.len());
        for (p, cands) in rows.iter().enumerate() {
            if cands.is_empty() {
                break;
            }
            let pred = self.pred.rows(&[prev], 1.0)?;
            let ph: Vec<f32> = pred
                .iter()
                .zip(&h[p * r..(p + 1) * r])
                .map(|(a, b)| a * b)
                .collect();
            let ids: Vec<u32> = cands.iter().map(|&(id, _)| id).collect();
            let succ = self.succ.rows(&ids, 1.0)?;
            for (&(id, logit), row) in cands.iter().zip(succ.chunks_exact(r)) {
                let dot: f32 = ph.iter().zip(row).map(|(a, b)| a * b).sum();
                buf[id as usize] = logit + dot;
            }
            let end = ids.iter().max().map_or(0, |&id| id as usize + 1);
            let chosen = pick.pick(Proposal::Logits(&mut buf[..end]));
            for &id in &ids {
                buf[id as usize] = f32::NEG_INFINITY;
            }
            let Some(token) = chosen else { break };
            drafts.push(token);
            prev = token;
        }
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_candidates_are_the_best_ranked_ids_lower_ids_first_on_ties() {
        let row = [0.5, f32::NEG_INFINITY, 2.0, 0.5, f32::NAN, 2.0, -1.0];
        assert_eq!(
            top_candidates(&row, 3, |_| true),
            [(2, 2.0), (5, 2.0), (0, 0.5)]
        );
        assert_eq!(
            top_candidates(&row, 3, |id| id != 2),
            [(5, 2.0), (0, 0.5), (3, 0.5)]
        );
        assert_eq!(
            top_candidates(&row, 10, |_| true).len(),
            5,
            "no -inf or NaN entry"
        );
    }
}
