//! Block-sparse attention on the CPU (see [`qsa`](super::super::qsa) for
//! the selection rule): the indexer's raw and pooled keys in a side pool
//! beside the layer's K/V, the per-row selection, and attention over the
//! selected position runs.
//!
//! The index rows are `[raw key | pooled key]`, `2 * dim` floats per
//! position, at the addresses `rowops::pool_row` gives in the layer's index
//! pool (the compressed group of the [`KvLayout`](super::super::paged::KvLayout)),
//! or in an [`IndexSlab`] for the prediction head's own cache. A selection is
//! a function of the row, its position and the index rows before it, all
//! computed per row in a fixed order, so batching and chunking change no bit.

use std::sync::{Mutex, PoisonError};

use candle_core::{Device, Tensor};

use super::super::pool::for_each;
use super::super::qsa::{self, QsaSpec};
use super::super::rope::CosSin;
#[cfg(feature = "provider-local-drafters")]
use super::attend;
use super::paged_attn::{PoolShape, attend_paged_runs};
use super::rowops::{mm, pool_row};
use super::{AttnCall, KvAccess, KvLayer, QMatMul, Transformer};

/// The indexer of one sparse-attention layer.
pub(super) struct Indexer {
    /// `[heads * dim, n_embd]`.
    pub(super) q_proj: QMatMul,
    /// `[dim, n_embd]`.
    pub(super) k_proj: QMatMul,
    pub(super) q_norm: Vec<f32>,
    pub(super) k_norm: Vec<f32>,
    pub(super) spec: QsaSpec,
}

/// The index rows of a contiguous cache (the prediction head's): one row per
/// slot, with the RoPE position each slot was written at.
#[cfg(feature = "provider-local-drafters")]
pub(crate) struct IndexSlab {
    rows: Vec<f32>,
    pos: Vec<u32>,
    width: usize,
}

#[cfg(feature = "provider-local-drafters")]
impl IndexSlab {
    /// Zeroed rows for `capacity` slots of `spec`'s layer.
    pub(super) fn new(capacity: usize, spec: &QsaSpec) -> Self {
        Self {
            rows: vec![0.0; capacity * spec.row_width()],
            pos: vec![0; capacity],
            width: spec.row_width(),
        }
    }
}

/// Where one call's index rows live.
#[derive(Clone, Copy)]
pub(super) enum IndexAccess<'a> {
    Paged {
        layer: &'a KvLayer,
        table: &'a [u32],
    },
    #[cfg(feature = "provider-local-drafters")]
    Slab(&'a Mutex<IndexSlab>),
}

/// The index rows of one call, locked: row of a rank and RoPE position of a
/// rank.
enum Store<'a> {
    Paged {
        rows: std::sync::MutexGuard<'a, super::KvData>,
        table: &'a [u32],
        width: usize,
    },
    #[cfg(feature = "provider-local-drafters")]
    Slab(std::sync::MutexGuard<'a, IndexSlab>),
}

impl Store<'_> {
    fn open<'a>(access: IndexAccess<'a>, spec: &QsaSpec) -> Store<'a> {
        match access {
            IndexAccess::Paged { layer, table } => Store::Paged {
                rows: layer.lock(),
                table,
                width: spec.row_width(),
            },
            #[cfg(feature = "provider-local-drafters")]
            IndexAccess::Slab(slab) => {
                Store::Slab(slab.lock().unwrap_or_else(PoisonError::into_inner))
            }
        }
    }

    fn at(&self, rank: usize) -> candle_core::Result<usize> {
        let (at, len, width) = match self {
            Store::Paged { rows, table, width } => {
                (pool_row(table, rank, *width), rows.k.len(), *width)
            }
            #[cfg(feature = "provider-local-drafters")]
            Store::Slab(s) => (
                (rank < s.pos.len()).then_some(rank * s.width),
                s.rows.len(),
                s.width,
            ),
        };
        at.filter(|&a| a + width <= len)
            .ok_or_else(|| candle_core::Error::msg(format!("position {rank} has no index row")))
    }

    fn rows(&self) -> &[f32] {
        match self {
            Store::Paged { rows, .. } => &rows.k,
            #[cfg(feature = "provider-local-drafters")]
            Store::Slab(s) => &s.rows,
        }
    }

    fn rows_mut(&mut self) -> &mut [f32] {
        match self {
            Store::Paged { rows, .. } => &mut rows.k,
            #[cfg(feature = "provider-local-drafters")]
            Store::Slab(s) => &mut s.rows,
        }
    }

    /// The RoPE position of `rank`: a paged rank is its position.
    fn pos(&self, rank: usize) -> usize {
        match self {
            Store::Paged { .. } => rank,
            #[cfg(feature = "provider-local-drafters")]
            Store::Slab(s) => s.pos[rank] as usize,
        }
    }
}

/// The rotation of `pos` of `rope`.
fn angles(rope: &CosSin, pos: usize) -> (&[f32], &[f32]) {
    let h = rope.half;
    (
        &rope.cos[pos * h..(pos + 1) * h],
        &rope.sin[pos * h..(pos + 1) * h],
    )
}

/// Per row of a call, the position runs it attends to.
pub(super) type Runs = Vec<Vec<(usize, usize)>>;

impl Transformer {
    /// [`Transformer::index_write`] then [`Transformer::index_select`] over
    /// `h`, the layer's input over every call's rows.
    pub(super) fn index_rows(
        &self,
        calls: &[AttnCall<'_>],
        ix: &Indexer,
        h: &Tensor,
    ) -> candle_core::Result<Vec<Option<Runs>>> {
        let n_embd = h.dim(2)?;
        let rows = h.flatten_all()?.to_vec1::<f32>()?;
        self.index_write(calls, ix, &rows, n_embd)?;
        self.index_select(calls, ix, &rows, n_embd)
    }

    /// The rotary table of the sparse-attention layer `call` belongs to.
    fn index_rope(&self, call: &AttnCall<'_>) -> candle_core::Result<&CosSin> {
        call.spec
            .rope
            .and_then(|r| self.host_ropes.get(r))
            .ok_or_else(|| {
                candle_core::Error::msg("a sparse-attention layer needs its rotary table")
            })
    }

    /// Write the raw keys of the rows of `calls` (all one sparse-attention
    /// layer's) and the pooled keys of the groups they complete; `rows` is
    /// the layer's input over every call's rows, `n_embd` floats each.
    pub(super) fn index_write(
        &self,
        calls: &[AttnCall<'_>],
        ix: &Indexer,
        rows: &[f32],
        n_embd: usize,
    ) -> candle_core::Result<()> {
        let Some(first) = calls.first() else {
            return Ok(());
        };
        let spec = ix.spec;
        let (dim, ratio) = (spec.dim, spec.ratio);
        let rope = self.index_rope(first)?;
        let raw = mm(&ix.k_proj, rows, n_embd)?;
        let eps = self.hp.eps as f32;
        for call in calls {
            let access = call.index.ok_or_else(|| {
                candle_core::Error::msg("a sparse-attention layer needs its index rows")
            })?;
            let mut store = Store::open(access, &spec);
            #[cfg(feature = "provider-local-drafters")]
            if let Store::Slab(s) = &mut store {
                for i in 0..call.t {
                    if let Some(p) = s.pos.get_mut(call.start + i) {
                        *p = (call.rope_start + i) as u32;
                    }
                }
            }
            for i in 0..call.t {
                let at = store.at(call.start + i)?;
                let src = &raw[(call.offset + i) * dim..(call.offset + i + 1) * dim];
                store.rows_mut()[at..at + dim].copy_from_slice(src);
            }
            let mut members = vec![0f32; ratio * dim];
            let mut pooled = vec![0f32; dim];
            for i in 0..call.t {
                let rank = call.start + i;
                if !(rank + 1).is_multiple_of(ratio) {
                    continue;
                }
                let lo = rank + 1 - ratio;
                for (j, m) in members.chunks_exact_mut(dim).enumerate() {
                    let at = store.at(lo + j)?;
                    m.copy_from_slice(&store.rows()[at..at + dim]);
                }
                qsa::pool(&spec, &members, &ix.k_norm, eps, &mut pooled);
                let (cos, sin) = angles(rope, store.pos(lo));
                qsa::rotate(&mut pooled, cos, sin);
                let at = store.at(rank)?;
                store.rows_mut()[at + dim..at + 2 * dim].copy_from_slice(&pooled);
            }
        }
        Ok(())
    }

    /// Per call of `calls` (whose index rows [`Transformer::index_write`]
    /// wrote), `None` when every row attends densely, else one run list per
    /// row; `rows` is the layer's input over every call's rows, `n_embd`
    /// floats each.
    pub(super) fn index_select(
        &self,
        calls: &[AttnCall<'_>],
        ix: &Indexer,
        rows: &[f32],
        n_embd: usize,
    ) -> candle_core::Result<Vec<Option<Runs>>> {
        let Some(first) = calls.first() else {
            return Ok(Vec::new());
        };
        let spec = ix.spec;
        let (dim, ratio) = (spec.dim, spec.ratio);
        let rope = self.index_rope(first)?;
        let eps = self.hp.eps as f32;
        let mut out = Vec::with_capacity(calls.len());
        for call in calls {
            if (0..call.t).all(|i| spec.dense(call.start + i)) {
                out.push(None);
                continue;
            }
            let qw = spec.heads * dim;
            let mut iq = mm(
                &ix.q_proj,
                &rows[call.offset * n_embd..(call.offset + call.t) * n_embd],
                n_embd,
            )?;
            for (i, row) in iq.chunks_exact_mut(qw).enumerate() {
                let (cos, sin) = angles(rope, call.rope_start + i);
                for head in row.chunks_exact_mut(dim) {
                    qsa::norm_row(head, &ix.q_norm, eps);
                    qsa::rotate(head, cos, sin);
                }
            }
            let access = call.index.ok_or_else(|| {
                candle_core::Error::msg("a sparse-attention layer needs its index rows")
            })?;
            let store = &Store::open(access, &spec);
            let picks: Vec<Mutex<Vec<(usize, usize)>>> =
                (0..call.t).map(|_| Mutex::new(Vec::new())).collect();
            let failed = Mutex::new(None);
            for_each(call.t, call.t > 1, Vec::new, |scores: &mut Vec<f32>, i| {
                let rank = call.start + i;
                let visible = spec.visible(rank);
                scores.clear();
                if !spec.dense(rank) {
                    for g in 0..visible {
                        match store.at(ratio * g + ratio - 1) {
                            Ok(at) => scores.push(qsa::score(
                                &spec,
                                &iq[i * qw..(i + 1) * qw],
                                &store.rows()[at + dim..at + 2 * dim],
                            )),
                            Err(e) => {
                                *failed.lock().unwrap_or_else(PoisonError::into_inner) = Some(e);
                                return;
                            }
                        }
                    }
                }
                let mut slot = picks[i].lock().unwrap_or_else(PoisonError::into_inner);
                if spec.dense(rank) {
                    slot.push((0, rank + 1));
                } else {
                    qsa::runs(&spec, rank, scores, &mut slot);
                }
            });
            if let Some(e) = failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
                return Err(e);
            }
            out.push(Some(
                picks
                    .into_iter()
                    .map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner))
                    .collect(),
            ));
        }
        Ok(out)
    }

    /// The attention output `(1, t, n_head * d)` of one call's queries `q`
    /// `(1, n_head, t, d)` over the position runs of each row.
    pub(super) fn attend_runs(
        &self,
        call: &AttnCall<'_>,
        q: &Tensor,
        runs: &[Vec<(usize, usize)>],
    ) -> candle_core::Result<Tensor> {
        let spec = call.spec;
        let (nh, d, t) = (spec.n_head, spec.head_dim, call.t);
        match call.kv {
            KvAccess::Paged { layer, table, .. } => {
                let shape = PoolShape {
                    n_head: nh,
                    ..layer.shape
                };
                let data = layer.lock();
                let rows = q
                    .transpose(1, 2)?
                    .contiguous()?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let out =
                    attend_paged_runs(&rows, t, runs, table, &data.k, &data.v, shape, spec.scale)?;
                Tensor::from_vec(out, (1, t, nh * d), &Device::Cpu)
            }
            #[cfg(feature = "provider-local-drafters")]
            KvAccess::Slab((cache_k, cache_v)) => {
                let [row] = runs else {
                    return Err(candle_core::Error::msg(
                        "a contiguous cache attends one row at a time",
                    ));
                };
                let part = |c: &Tensor| -> candle_core::Result<Tensor> {
                    let pieces = row
                        .iter()
                        .map(|&(lo, hi)| c.narrow(2, lo, hi - lo))
                        .collect::<candle_core::Result<Vec<_>>>()?;
                    Tensor::cat(&pieces, 2)
                };
                attend(q, &part(cache_k)?, &part(cache_v)?, None, spec.scale)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((1, t, nh * d))
            }
        }
    }
}
