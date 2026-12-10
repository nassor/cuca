//! The token ids a draft ranks on the GPU ([`DraftVocab`]): the rows of an
//! LM head a draft step scores, for the in-trunk head ([`head`](super::head)),
//! the DFlash drafters ([`dflash`](super::dflash)) and the Gemma 4 assistant
//! ([`GpuDrafter`](super::GpuDrafter), over its own tied head) alike.
//!
//! - [`DraftVocab::Prefix`]: a copy of the first [`PREFIX_ROWS`] rows of the
//!   LM head (the head itself when the vocabulary is no larger).
//! - [`DraftVocab::Full`]: the LM head itself.
//! - A list ([`draft_vocab`](super::super::draft_vocab)): copies of its base
//!   and added rows, and per sequence [`CONTEXT_ROWS`] f32 rows for the
//!   conversation's tokens the list lacks, read from the file as the drafter
//!   observes them ([`DraftScorer::note`]; a drafter that observes nothing
//!   ranks the list's rows only).
//!
//! The rows stay in the dense kernels' layout, in the file's type; a
//! draft's logits are the head model's logit scale and soft-cap of their
//! products ([`DraftScorer::logits`]), and [`DraftScorer::pick`] hands a
//! step's logits to `pick` with one entry per token id.

use super::super::mtp::{DraftPick, Proposal};
use std::sync::Mutex;

use burn::tensor::{Device, Int, Tensor, TensorData};

use super::super::csa_kernel;
use super::super::draft_vocab::{CONTEXT_ROWS, DraftList, DraftRows, PREFIX_ROWS};
use super::super::greedy_kernel;
use super::super::layout::name;
use super::super::quant::RowTable;
use super::{Part, Weight, WeightReader, Weights, err, linear, linear_part, read_f32};
use crate::error::CucaError;
use crate::provider::local::DraftVocab;
use crate::provider::local::gguf;

/// What a draft step ranks.
enum DraftHead {
    /// The first rows of the LM head (as many as the weight holds).
    Prefix(Weight),
    /// The whole LM head, the head model's own.
    Full,
    /// A list's base and added rows, and the vocabulary they index; `cols`
    /// holds the token ids of the base rows, and of the base and added rows,
    /// on the device (the columns of a device pick).
    List {
        list: DraftList,
        base: Weight,
        added: Option<Weight>,
        vocab: usize,
        cols: Box<[Tensor<1, Int>; 2]>,
    },
}

/// The draft rows of a drafter, shared by every fork of it.
pub(super) struct DraftScorer {
    head: DraftHead,
    /// The LM head's rows on the host, for a list's context rows.
    lm_rows: Option<Mutex<RowTable>>,
    n_embd: usize,
    /// The ids the LM head scores (a device pick's mask covers them).
    n_vocab: usize,
    device: Device,
    /// The suppressed ids a device pick excludes, as the kernel's mask
    /// words, for the id list they were built from.
    mask: Mutex<Option<(Vec<u32>, Tensor<1, Int>)>>,
    /// Any int tensor: what a device pick without a mask or columns reads.
    none: Tensor<1, Int>,
}

/// What one sequence's draft steps rank: over a list, its context rows
/// `[CONTEXT_ROWS, n_embd]` on the device and their bookkeeping (`None`
/// without a list), and the vocabulary-wide row a list step hands to `pick`
/// (`-inf` outside the ranked rows, restored after every step; empty for the
/// others, whose logits cover the ids `0..n` they rank).
pub(super) struct DraftState {
    context: Option<(Tensor<2>, DraftRows)>,
    buf: Vec<f32>,
}

impl Weights {
    /// The draft rows `vocab` selects, read through `reader` from this
    /// model's LM head (`output.weight`, else the tied embedding) in the
    /// file `content`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for a list that does not fit the model,
    /// [`CucaError::Io`] for a list file that cannot be read,
    /// [`CucaError::Provider`] for a model without its LM head or a head
    /// that cannot be read.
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
        let n_vocab = self.head_parts()?.lm_head.rows();
        let n_embd = self.hp.n_embd;
        let (head, lm_rows) = match DraftList::resolve(vocab, n_vocab)? {
            Some(list) => {
                let base = reader.row_weight(lm, (n_vocab, n_embd), &list.base)?;
                let added = if list.added.is_empty() {
                    None
                } else {
                    Some(reader.row_weight(lm, (n_vocab, n_embd), &list.added)?)
                };
                let rows = RowTable::open(content, lm, "LM head", n_embd)?;
                let ids = |ids: Vec<i32>| {
                    let n = ids.len();
                    Tensor::<1, Int>::from_data(TensorData::new(ids, [n]), &self.device)
                };
                let base_ids: Vec<i32> = list.base.iter().map(|&id| id as i32).collect();
                let all_ids: Vec<i32> = list
                    .base
                    .iter()
                    .chain(&list.added)
                    .map(|&id| id as i32)
                    .collect();
                let cols = Box::new([ids(base_ids), ids(all_ids)]);
                (
                    DraftHead::List {
                        list,
                        base,
                        added,
                        vocab: n_vocab,
                        cols,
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
            n_vocab,
            device: self.device.clone(),
            mask: Mutex::new(None),
            none: Tensor::<1, Int>::zeros([1], &self.device),
        })
    }
}

impl DraftScorer {
    /// A sequence's state: no context rows yet.
    pub(super) fn state(&self) -> DraftState {
        match &self.head {
            DraftHead::List { list, vocab, .. } => DraftState {
                context: Some((
                    Tensor::zeros([CONTEXT_ROWS, self.n_embd], &self.device),
                    DraftRows::new(list, *vocab),
                )),
                buf: vec![f32::NEG_INFINITY; *vocab],
            },
            _ => DraftState {
                context: None,
                buf: Vec::new(),
            },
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

    /// The logits `[m, ranked]` of the ranked rows for the rows `normed [m,
    /// n_embd]` that `model`'s LM head reads (`added` ranks a list's added
    /// tier too): a list's base rows, its added rows when they count, then
    /// the context rows taken so far.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a list without its context rows or a
    /// model without an LM head.
    fn product(
        &self,
        model: &Weights,
        state: &DraftState,
        normed: Tensor<2>,
        added: bool,
    ) -> Result<Tensor<2>, CucaError> {
        Ok(match &self.head {
            DraftHead::Prefix(rows) => model.cap_logits(linear(normed, rows)),
            DraftHead::Full => model.head(normed)?,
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
                // The context rows not taken yet (zeros) are left out.
                let n =
                    list.base.len() + tier.map_or(0, |_| list.added.len()) + rows.context().len();
                model.cap_logits(Tensor::cat(parts, 1)).narrow(1, 0, n)
            }
        })
    }

    /// [`DraftScorer::product`] and the token id of each column: `None` when
    /// column `i` is token `i` (a prefix or the whole vocabulary).
    ///
    /// # Errors
    ///
    /// As [`DraftScorer::product`].
    pub(super) fn logits(
        &self,
        model: &Weights,
        state: &DraftState,
        normed: Tensor<2>,
        added: bool,
    ) -> Result<(Tensor<2>, Option<Vec<u32>>), CucaError> {
        let logits = self.product(model, state, normed, added)?;
        let ids = match (&self.head, &state.context) {
            (
                DraftHead::List {
                    list, added: tier, ..
                },
                Some((_, rows)),
            ) => Some(
                list.base
                    .iter()
                    .chain(match tier {
                        Some(_) if added => list.added.as_slice(),
                        _ => &[],
                    })
                    .chain(rows.context())
                    .copied()
                    .collect(),
            ),
            _ => None,
        };
        Ok((logits, ids))
    }

    /// The greedy choice and its probability of every row `normed [m,
    /// n_embd]` over the ranked rows, chosen on the device
    /// ([`greedy_kernel`]: the lowest token id among the largest logits,
    /// `suppressed` excluded): only these two values per row come back.
    ///
    /// # Errors
    ///
    /// As [`DraftScorer::product`], and a failed read.
    pub(super) fn picks(
        &self,
        model: &Weights,
        state: &DraftState,
        normed: Tensor<2>,
        added: bool,
        suppressed: &[u32],
    ) -> Result<Vec<(u32, f32)>, CucaError> {
        let logits = self.product(model, state, normed, added)?;
        let cols = match (&self.head, &state.context) {
            (
                DraftHead::List {
                    added: tier, cols, ..
                },
                Some((_, rows)),
            ) => {
                let lead = &cols[usize::from(added && tier.is_some())];
                let context = rows.context();
                Some(if context.is_empty() {
                    lead.clone()
                } else {
                    let ids: Vec<i32> = context.iter().map(|&id| id as i32).collect();
                    let n = ids.len();
                    Tensor::cat(
                        vec![
                            lead.clone(),
                            Tensor::from_data(TensorData::new(ids, [n]), &self.device),
                        ],
                        0,
                    )
                })
            }
            _ => None,
        };
        let mask = self.mask(suppressed)?;
        let out = greedy_kernel::greedy(logits, mask.as_ref(), cols.as_ref(), &self.none, true);
        Ok(greedy_kernel::picks(&read_f32(out, "draft picks")?).collect())
    }

    /// The device mask of `suppressed`, built once per id list; `None`
    /// when no id is suppressed.
    fn mask(&self, suppressed: &[u32]) -> Result<Option<Tensor<1, Int>>, CucaError> {
        if suppressed.is_empty() {
            return Ok(None);
        }
        let mut cached = self
            .mask
            .lock()
            .map_err(|_| err("the draft mask lock is poisoned"))?;
        if cached.as_ref().is_none_or(|(ids, _)| ids != suppressed) {
            let words = greedy_kernel::mask_words(suppressed, self.n_vocab);
            let n = words.len();
            let tensor = Tensor::<1, Int>::from_data(TensorData::new(words, [n]), &self.device);
            *cached = Some((suppressed.to_vec(), tensor));
        }
        Ok(cached.as_ref().map(|(_, t)| t.clone()))
    }

    /// One draft step's choice for the row `normed [1, n_embd]` through
    /// `model`'s LM head (`added` ranks a list's added tier too): its greedy
    /// choice and probability chosen on the device when `pick` takes them
    /// ([`DraftPick::greedy`]), else the logits read back and handed to
    /// `pick` with one entry per token id (`-inf` outside a list's ranked
    /// rows).
    ///
    /// # Errors
    ///
    /// As [`DraftScorer::logits`], and a failed read.
    pub(super) fn pick(
        &self,
        model: &Weights,
        state: &mut DraftState,
        normed: Tensor<2>,
        added: bool,
        pick: &mut dyn DraftPick,
    ) -> Result<Option<u32>, CucaError> {
        if pick.greedy() {
            let picks = self.picks(model, state, normed, added, pick.suppressed())?;
            let Some(&(id, prob)) = picks.first() else {
                return Err(err("a draft step without a pick"));
            };
            return Ok(pick.pick(Proposal::Greedy { id, prob }));
        }
        let (logits, ids) = self.logits(model, state, normed, added)?;
        let mut values = read_f32(logits, "draft logits")?;
        let Some(ids) = ids else {
            return Ok(pick.pick(Proposal::Logits(&mut values)));
        };
        let buf = &mut state.buf;
        for (&id, &v) in ids.iter().zip(&values) {
            buf[id as usize] = v;
        }
        let picked = pick.pick(Proposal::Logits(buf));
        for &id in &ids {
            buf[id as usize] = f32::NEG_INFINITY;
        }
        Ok(picked)
    }
}
