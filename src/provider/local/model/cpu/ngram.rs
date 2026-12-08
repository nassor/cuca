//! The hashed n-gram embedding on the CPU (see
//! [`ngram`](super::super::ngram) for the definition): the table rows of each
//! position, the per-stream gate, and the dilated causal convolution over a
//! per-slot history.
//!
//! Everything but the convolution is per row; the convolution reads the
//! sequence's earlier rows from its cell, so a row's result is the same in
//! any batch or chunking.

use std::sync::{Mutex, PoisonError};

use candle_core::Tensor;

use super::super::hc::dot;
use super::super::layout::name;
use super::super::ngram::{self, NgramCell, NgramSpec};
use super::super::params::Hparams;
use super::super::pool::par_chunks;
use super::hyper::{mm, rms_row};
use super::{Loader, QMatMul, Seg, Transformer};
use crate::error::CucaError;

/// The weights and per-slot convolution histories of the n-gram layer.
pub(super) struct NgramLayer {
    /// `[S * D, width]`: one key per stream.
    key: QMatMul,
    /// `[D, width]`.
    value: QMatMul,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `[S * D][kernel]`.
    conv: Vec<f32>,
    spec: NgramSpec,
    /// Floats of one residual row, `S * D`.
    width: usize,
    cells: Vec<Mutex<NgramCell>>,
}

/// The n-gram weights of layer `il`.
pub(super) fn load(
    loader: &mut Loader<'_>,
    hp: &Hparams,
    il: usize,
) -> Result<NgramLayer, CucaError> {
    let spec = hp
        .ngram
        .clone()
        .ok_or_else(|| super::err("an n-gram layer without its spec"))?;
    let width = hp.stream_width();
    let blk = |part: &str| name::blk(il, part);
    Ok(NgramLayer {
        key: loader.matmul(&blk(name::PLE_KEY), &[width, spec.width()])?,
        value: loader.matmul(&blk(name::PLE_VALUE), &[hp.n_embd, spec.width()])?,
        norm_key: loader.floats(&blk(name::PLE_NORM_KEY), &[width])?,
        norm_query: loader.floats(&blk(name::PLE_NORM_QUERY), &[width])?,
        norm_conv: loader.floats(&blk(name::PLE_NORM_CONV), &[width])?,
        conv: loader.floats(&blk(name::PLE_CONV1D), &[width, spec.kernel])?,
        cells: vec![Mutex::new(NgramCell::new(&spec, width))],
        spec,
        width,
    })
}

impl NgramLayer {
    /// Run `f` on the convolution history of `slot`.
    pub(super) fn with_cell<R>(&self, slot: usize, f: impl FnOnce(&mut NgramCell) -> R) -> R {
        f(&mut self.cells[slot]
            .lock()
            .unwrap_or_else(PoisonError::into_inner))
    }

    /// Grow to `n` state slots.
    pub(super) fn set_slots(&mut self, n: usize) {
        let (spec, width) = (&self.spec, self.width);
        self.cells
            .resize_with(n.max(1), || Mutex::new(NgramCell::new(spec, width)));
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Transformer {
    /// The residual stream `x` `(1, t, S * D)` of the rows `segs` describe
    /// with the n-gram term added: `x + gv + silu(conv(gn))`.
    pub(super) fn ngram(
        &self,
        layer: &NgramLayer,
        x: &Tensor,
        segs: &[Seg<'_>],
    ) -> candle_core::Result<Tensor> {
        let spec = &layer.spec;
        let (sd, d) = (layer.width, self.hp.n_embd);
        let s = sd / d;
        let t = x.dim(1)?;
        let cols = spec.cols();
        let mut ids = vec![0u64; t * cols];
        for seg in segs {
            if seg.start > 0 && seg.history.len() != seg.start {
                return Err(candle_core::Error::msg(format!(
                    "the n-gram embedding needs the {} tokens before position {} (got {})",
                    seg.start,
                    seg.start,
                    seg.history.len()
                )));
            }
            let at = seg.offset * cols;
            ngram::sequence_row_ids(
                spec,
                seg.tokens,
                seg.history,
                &mut ids[at..at + seg.t * cols],
            );
        }
        let table = self
            .table
            .as_deref()
            .ok_or_else(|| candle_core::Error::msg("the n-gram layer needs its table"))?;
        let mut rows = vec![0f32; t * spec.width()];
        table
            .rows(&ids, &mut rows)
            .map_err(candle_core::Error::msg)?;
        let key = mm(&layer.key, &rows, spec.width())?;
        let value = mm(&layer.value, &rows, spec.width())?;
        let xs = x.flatten_all()?.to_vec1::<f32>()?;
        let eps = self.hp.eps as f32;
        let scale = (d as f32).sqrt().recip();
        // Per row: the gated value `gv` then its normed copy `gn`.
        let mut gated = vec![0f32; t * 2 * sd];
        par_chunks(&mut gated, 2 * sd, |r, out| {
            let (gv, gn) = out.split_at_mut(sd);
            let mut kn = vec![0f32; d];
            let mut qn = vec![0f32; d];
            for st in 0..s {
                let at = r * sd + st * d;
                let w = st * d..(st + 1) * d;
                rms_row(&key[at..at + d], &layer.norm_key[w.clone()], eps, &mut kn);
                rms_row(&xs[at..at + d], &layer.norm_query[w.clone()], eps, &mut qn);
                let a = dot(&kn, &qn) * scale;
                let sign = if a > 0.0 {
                    1.0
                } else if a < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let g = sigmoid(sign * a.abs().max(1e-6).sqrt());
                let v = &value[r * d..(r + 1) * d];
                for (o, &vi) in gv[w.clone()].iter_mut().zip(v) {
                    *o = g * vi;
                }
                rms_row(&gv[w.clone()], &layer.norm_conv[w.clone()], eps, &mut gn[w]);
            }
        });
        let mut gn_rows = vec![0f32; t * sd];
        for (r, row) in gated.chunks_exact(2 * sd).enumerate() {
            gn_rows[r * sd..(r + 1) * sd].copy_from_slice(&row[sd..]);
        }
        let mut conv = vec![0f32; t * sd];
        for seg in segs {
            let (lo, hi) = (seg.offset * sd, (seg.offset + seg.t) * sd);
            layer.with_cell(seg.slot, |cell| {
                if seg.record {
                    cell.begin_record();
                }
                ngram::conv(
                    spec,
                    &layer.conv,
                    cell,
                    &gn_rows[lo..hi],
                    seg.record,
                    &mut conv[lo..hi],
                );
            });
        }
        let mut out = xs;
        for (r, o) in out.chunks_exact_mut(sd).enumerate() {
            let gv = &gated[r * 2 * sd..r * 2 * sd + sd];
            let c = &conv[r * sd..(r + 1) * sd];
            for ((oi, &g), &ci) in o.iter_mut().zip(gv).zip(c) {
                *oi += g + ci;
            }
        }
        Tensor::from_vec(out, (1, t, sd), x.device())
    }
}
