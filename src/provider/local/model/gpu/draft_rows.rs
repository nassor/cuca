//! The token ids a draft ranks on the GPU ([`DraftVocab`]): the rows of the
//! LM head a draft step scores, for the in-trunk head ([`head`](super::head))
//! and the DFlash 2 drafter ([`dflash`](super::dflash)) alike.
//!
//! - [`DraftVocab::Prefix`]: a copy of the first [`PREFIX_ROWS`] rows of the
//!   LM head (the head itself when the vocabulary is no larger).
//! - [`DraftVocab::Full`]: the LM head itself.
//! - A list ([`draft_vocab`](super::super::draft_vocab)): copies of its base
//!   and added rows, and per sequence [`CONTEXT_ROWS`] f32 rows for the
//!   conversation's tokens the list lacks, read from the file as the drafter
//!   observes them ([`DraftScorer::note`]).
//!
//! The rows stay in the dense kernels' layout, in the file's type; a
//! draft's logits are the trunk's logit scale and soft-cap of their
//! products ([`DraftScorer::logits`]).

use std::sync::Mutex;

use burn::tensor::{Device, Tensor, TensorData};

use super::super::csa_kernel;
use super::super::draft_vocab::{CONTEXT_ROWS, DraftList, DraftRows, PREFIX_ROWS};
use super::super::layout::name;
use super::super::quant::RowTable;
use super::{GpuTransformer, Part, Weight, WeightReader, err, linear, linear_part};
use crate::error::CucaError;
use crate::provider::local::DraftVocab;
use crate::provider::local::gguf;

/// What a draft step ranks.
enum DraftHead {
    /// The first rows of the LM head (as many as the weight holds).
    Prefix(Weight),
    /// The whole LM head, the trunk's own.
    Full,
    /// A list's base and added rows, and the vocabulary they index.
    List {
        list: DraftList,
        base: Weight,
        added: Option<Weight>,
        vocab: usize,
    },
}

/// The draft rows of a drafter, shared by every fork of it.
pub(super) struct DraftScorer {
    head: DraftHead,
    /// The LM head's rows on the host, for a list's context rows.
    lm_rows: Option<Mutex<RowTable>>,
    n_embd: usize,
    device: Device,
}

/// What one sequence's draft steps rank over a list: its context rows
/// `[CONTEXT_ROWS, n_embd]` on the device and their bookkeeping (`None`
/// without a list).
pub(super) struct DraftState {
    context: Option<(Tensor<2>, DraftRows)>,
}

impl GpuTransformer {
    /// The draft rows `vocab` selects, read through `reader` from the
    /// trunk's LM head (`output.weight`, else the tied embedding) in the
    /// file `content`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for a list that does not fit the model,
    /// [`CucaError::Io`] for a list file that cannot be read,
    /// [`CucaError::Provider`] for a head that cannot be read.
    pub(super) fn draft_scorer(
        &self,
        reader: &mut WeightReader<'_>,
        content: &gguf::Content,
        vocab: &DraftVocab,
    ) -> Result<DraftScorer, CucaError> {
        let lm = if content.tensor_infos.contains_key(name::OUTPUT) {
            name::OUTPUT
        } else {
            name::TOKEN_EMBD
        };
        let n_vocab = self.vocab;
        let n_embd = self.weights[0].hp.n_embd;
        let (head, lm_rows) = match DraftList::resolve(vocab, n_vocab)? {
            Some(list) => {
                let base = reader.row_weight(lm, (n_vocab, n_embd), &list.base)?;
                let added = if list.added.is_empty() {
                    None
                } else {
                    Some(reader.row_weight(lm, (n_vocab, n_embd), &list.added)?)
                };
                let rows = RowTable::open(content, lm, "LM head", n_embd)?;
                (
                    DraftHead::List {
                        list,
                        base,
                        added,
                        vocab: n_vocab,
                    },
                    Some(Mutex::new(rows)),
                )
            }
            None if *vocab == DraftVocab::Full || n_vocab <= PREFIX_ROWS => (DraftHead::Full, None),
            None => {
                let ids: Vec<u32> = (0..PREFIX_ROWS as u32).collect();
                (
                    DraftHead::Prefix(reader.row_weight(lm, (n_vocab, n_embd), &ids)?),
                    None,
                )
            }
        };
        Ok(DraftScorer {
            head,
            lm_rows,
            n_embd,
            device: self.weights[0].device.clone(),
        })
    }
}

impl DraftScorer {
    /// A sequence's state: no context rows yet.
    pub(super) fn state(&self) -> DraftState {
        DraftState {
            context: match &self.head {
                DraftHead::List { list, vocab, .. } => Some((
                    Tensor::zeros([CONTEXT_ROWS, self.n_embd], &self.device),
                    DraftRows::new(list, *vocab),
                )),
                _ => None,
            },
        }
    }

    /// The vocabulary-wide buffer a list's step hands to `pick` (`-inf`
    /// outside the ranked rows); empty for the others, whose logits cover
    /// the ids `0..n` they rank.
    pub(super) fn pick_buffer(&self) -> Vec<f32> {
        match &self.head {
            DraftHead::List { vocab, .. } => vec![f32::NEG_INFINITY; *vocab],
            _ => Vec::new(),
        }
    }

    /// The trunk committed `tokens`: every one a list lacks takes a context
    /// row, read from the file.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] or [`CucaError::Io`] for a failed row read.
    pub(super) fn note(&self, state: &mut DraftState, tokens: &[u32]) -> Result<(), CucaError> {
        let (Some((ctx, rows)), Some(table)) = (&mut state.context, &self.lm_rows) else {
            return Ok(());
        };
        let writes = rows.note(tokens);
        if writes.is_empty() {
            return Ok(());
        }
        let ids: Vec<u32> = writes.iter().map(|&(_, id)| id).collect();
        let values = table
            .lock()
            .map_err(|_| err("the LM head row table lock is poisoned"))?
            .rows(&ids, 1.0)?;
        let dest: Vec<i32> = writes.iter().map(|&(row, _)| row as i32).collect();
        let n = dest.len();
        let device = &self.device;
        *ctx = csa_kernel::scatter_rows(
            ctx.clone(),
            Tensor::from_data(TensorData::new(values, [n, self.n_embd]), device),
            Tensor::from_data(TensorData::new(dest, [n]), device),
        );
        Ok(())
    }

    /// Forget a list's context rows (a new conversation).
    pub(super) fn reset(state: &mut DraftState) {
        if let Some((_, rows)) = &mut state.context {
            rows.reset();
        }
    }

    /// Whether this round ranks a list's added tier; counts the round.
    pub(super) fn take_round(state: &mut DraftState) -> bool {
        match &mut state.context {
            Some((_, rows)) => rows.take_round(),
            None => false,
        }
    }

    /// The logits `[m, ranked]` of the ranked rows for the normed rows
    /// `normed [m, n_embd]` (`added` ranks a list's added tier too), and the
    /// token id of each column: `None` when column `i` is token `i` (a
    /// prefix or the whole vocabulary).
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a list without its context rows or a
    /// trunk without an LM head.
    pub(super) fn logits(
        &self,
        gpu: &GpuTransformer,
        state: &DraftState,
        normed: Tensor<2>,
        added: bool,
    ) -> Result<(Tensor<2>, Option<Vec<u32>>), CucaError> {
        let trunk = &gpu.weights[0];
        Ok(match &self.head {
            DraftHead::Prefix(rows) => (trunk.cap_logits(linear(normed, rows)), None),
            DraftHead::Full => (trunk.head(normed)?, None),
            DraftHead::List {
                list,
                base,
                added: tier,
                ..
            } => {
                let Some((ctx, rows)) = &state.context else {
                    return Err(err("a draft vocabulary list without its context rows"));
                };
                let tier = tier.as_ref().filter(|_| added);
                let mut parts = vec![linear(normed.clone(), base)];
                if let Some(tier) = tier {
                    parts.push(linear(normed.clone(), tier));
                }
                parts.push(linear_part(normed, &Part::Float(ctx.clone())));
                let ids: Vec<u32> = list
                    .base
                    .iter()
                    .chain(tier.map_or(&[][..], |_| list.added.as_slice()))
                    .chain(rows.context())
                    .copied()
                    .collect();
                // The context rows not taken yet (zeros) are left out.
                let n = ids.len();
                (
                    trunk.cap_logits(Tensor::cat(parts, 1)).narrow(1, 0, n),
                    Some(ids),
                )
            }
        })
    }
}
