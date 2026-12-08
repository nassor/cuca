//! The gated residual sites of a Qwen4 MoE model on the CPU (see
//! [`gated`](super::super::gated) for the arithmetic) and the merged or split
//! projection pairs its layers read.
//!
//! Every operation here is row-independent: the matmuls run on the
//! row-batched kernel (or per row under [`RowExact`](super::RowExact)), the
//! norms, gates and stream sums are element-wise or reduce within one row.

use candle_core::{D, DType, Device, Tensor};
use candle_nn::ops::sigmoid;

use super::super::gated::GatedSpec;
use super::super::layout::{LayerLayout, name};
use super::super::params::Hparams;
use super::{Loader, QMatMul, rms};
use crate::error::CucaError;

/// Two projections of one input: one merged `[a | b]` matrix (the first
/// part's output rows) or the two matrices.
pub(super) enum Pair {
    Merged(QMatMul, usize),
    Split(QMatMul, QMatMul),
}

impl Pair {
    /// Both outputs over `x`, split along the last dimension.
    pub(super) fn forward(&self, x: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        match self {
            Pair::Merged(w, first) => {
                let y = w.forward(x)?;
                let n = y.dim(D::Minus1)?;
                Ok((
                    y.narrow(D::Minus1, 0, *first)?.contiguous()?,
                    y.narrow(D::Minus1, *first, n - first)?.contiguous()?,
                ))
            }
            Pair::Split(a, b) => Ok((a.forward(x)?, b.forward(x)?)),
        }
    }
}

/// The pair `names` (full tensor names: the merged one, then the halves)
/// with `rows` output rows per part over `cols` inputs.
pub(super) fn load_pair(
    loader: &mut Loader<'_>,
    merged: bool,
    names: [&str; 3],
    rows: [usize; 2],
    cols: usize,
) -> Result<Pair, CucaError> {
    if merged {
        Ok(Pair::Merged(
            loader.matmul(names[0], &[rows[0] + rows[1], cols])?,
            rows[0],
        ))
    } else {
        Ok(Pair::Split(
            loader.matmul(names[1], &[rows[0], cols])?,
            loader.matmul(names[2], &[rows[1], cols])?,
        ))
    }
}

/// The down projection of a site: a block site's also predicts the
/// write-back weights.
enum Down {
    Block(Pair),
    Head(QMatMul),
}

/// One gated site: the grouped norm, the low-rank gate and, at a block site,
/// the write-back weights.
pub(super) struct Site {
    /// `(S, D)`.
    norm: Tensor,
    /// Unit weights of the norm's reduction over one stream.
    ones: Tensor,
    down: Down,
    /// `[S * D, R]`.
    up: QMatMul,
}

/// The two sites of a layer.
pub(super) struct Layer {
    pub(super) attn: Site,
    pub(super) ffn: Site,
}

impl Site {
    /// `x` `(1, t, S * D)` to the block input `(1, t, D)` and, at a block
    /// site, the write-back weights `(1, t, S)`.
    pub(super) fn mix(
        &self,
        x: &Tensor,
        spec: GatedSpec,
        eps: f32,
    ) -> candle_core::Result<(Tensor, Option<Tensor>)> {
        let (_, t, width) = x.dims3()?;
        let s = spec.streams;
        let d = width / s;
        let inv = 1.0 / s as f64;
        let xn = rms(&x.reshape((1, t, s, d))?, &self.ones, eps)?
            .broadcast_mul(&self.norm)?
            .reshape((1, t, width))?;
        let (lo, inject) = match &self.down {
            Down::Block(pair) => {
                let (lo, inject) = pair.forward(&xn)?;
                (lo.affine(inv, 0.0)?, Some(inject.affine(inv, 0.0)?))
            }
            Down::Head(w) => (w.forward(&xn)?.affine(inv, 0.0)?, None),
        };
        let gate = self.up.forward(&candle_nn::ops::silu(&lo)?)?;
        let mixed = (sigmoid(&gate)? * &xn)?
            .reshape((1, t, s, d))?
            .sum(2)?
            .affine(inv, 0.0)?;
        let w = inject
            .map(|i| sigmoid(&i).and_then(|g| g.affine(2.0, 0.0)))
            .transpose()?;
        Ok((mixed, w))
    }
}

/// `x_s + w_s * y` for every stream: `x` `(1, t, S * D)`, `y` `(1, t, D)`,
/// `w` `(1, t, S)`.
pub(super) fn combine(
    x: &Tensor,
    y: &Tensor,
    w: &Tensor,
    spec: GatedSpec,
) -> candle_core::Result<Tensor> {
    let (_, t, width) = x.dims3()?;
    let s = spec.streams;
    let d = width / s;
    let add = y
        .reshape((1, t, 1, d))?
        .broadcast_mul(&w.reshape((1, t, s, 1))?)?;
    (x.reshape((1, t, s, d))? + add)?.reshape((1, t, width))
}

fn site(
    loader: &mut Loader<'_>,
    hp: &Hparams,
    spec: GatedSpec,
    norm: &str,
    down: Down,
    up: &str,
) -> Result<Site, CucaError> {
    let (s, d) = (spec.streams, hp.n_embd);
    let dev = &Device::Cpu;
    let values = loader.floats(norm, &[s * d])?;
    Ok(Site {
        norm: Tensor::from_vec(values, (s, d), dev).map_err(super::candle_err)?,
        ones: Tensor::ones(d, DType::F32, dev).map_err(super::candle_err)?,
        down,
        up: loader.matmul(up, &[s * d, spec.rank])?,
    })
}

/// The attention and FFN sites of layer `il`.
pub(super) fn load_layer_sites(
    loader: &mut Loader<'_>,
    hp: &Hparams,
    il: usize,
    layout: &LayerLayout,
) -> Result<Layer, CucaError> {
    let spec = hp
        .gated
        .ok_or_else(|| super::err("gated sites without a gated residual spec"))?;
    let width = spec.streams * hp.n_embd;
    let blk = |part: &str| name::blk(il, part);
    let mut one = |merged: bool, parts: [&str; 5]| -> Result<Site, CucaError> {
        let [norm, down_inject, down, inject, up] = parts.map(blk);
        let pair = load_pair(
            loader,
            merged,
            [&down_inject, &down, &inject],
            [spec.rank, spec.streams],
            width,
        )?;
        site(loader, hp, spec, &norm, Down::Block(pair), &up)
    };
    Ok(Layer {
        attn: one(
            layout.hc_attn_merged,
            [
                name::HC_ATTN_NORM,
                name::HC_ATTN_DOWN_INJECT,
                name::HC_ATTN_DOWN,
                name::HC_ATTN_INJECT,
                name::HC_ATTN_UP,
            ],
        )?,
        ffn: one(
            layout.hc_ffn_merged,
            [
                name::HC_FFN_NORM,
                name::HC_FFN_DOWN_INJECT,
                name::HC_FFN_DOWN,
                name::HC_FFN_INJECT,
                name::HC_FFN_UP,
            ],
        )?,
    })
}

/// A head site (no write-back weights) from its `norm`, `down` and `up`
/// tensor names.
pub(super) fn load_head_site(
    loader: &mut Loader<'_>,
    hp: &Hparams,
    names: [&str; 3],
) -> Result<Site, CucaError> {
    let spec = hp
        .gated
        .ok_or_else(|| super::err("a head site without a gated residual spec"))?;
    let down = loader.matmul(names[1], &[spec.rank, spec.streams * hp.n_embd])?;
    site(loader, hp, spec, names[0], Down::Head(down), names[2])
}
