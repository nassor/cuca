//! Kernels of the gated residual sites of the GPU engine (CubeCL), the
//! device twins of the elementwise steps of
//! [`GSite::mix`](super::gpu) and of the write-back (see [`super::gated`] for
//! the math). A decode step's site is [`combine_norm`] and two launches of
//! [`fused::grouped_gemv`](super::moe_kernel::fused) that run the site's two
//! matrix-vector products with the steps of [`site_lo`] and [`site_mix`] as
//! their epilogues; a prefill (or a weight held in several parts) runs the
//! two matmuls on the engine's path and these kernels around them:
//!
//! - [`combine_norm`]: the write-back of the previous block (`x_s += w_s *
//!   y`, optional: a block leaves its write-back to the next block's first
//!   site) and the grouped RMS norm of the stream times the site's gamma:
//!   the new stream and `xn`. One cube per token, the `S` sums of squares
//!   added by a shared-memory tree of fixed shape;
//! - [`site_lo`]: `silu(lo / S)` and the write-back weights `2 sigmoid(inject
//!   / S)` from the down projection's two outputs;
//! - [`site_mix`]: the block input `mean_s sigmoid(gate_s) * xn_s`;
//! - [`combine`]: the write-back alone (the end of the last block, or before
//!   the n-gram term).
//!
//! Results agree with the tensor operations to float rounding (tree instead
//! of sequential sums), not bit for bit; a token's result never depends on
//! the batch.
//!
//! The kernels are written in safe Rust (`#[cube(launch)]` with the checked
//! `launch`) and reach the backend through burn's `backend_extension`, like
//! [`hc_kernel`](super::hc_kernel).
//!
//! # Limits
//!
//! At most [`MAX_STREAMS`] streams and 65535 tokens per call.

#![allow(
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]

use burn::backend::fusion::custom::TensorSpec;
use burn::backend::{backend_extension, tensor::FloatTensor};
use burn::cubecl::prelude::*;
use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
use burn::tensor::Shape;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};

use super::gpu::f32_tensor;

/// Units of the per-token norm cube (a power of two, fixed so the reduction
/// tree is the same for every token; `MAX_STREAMS * UNITS` floats of shared
/// memory stay within 16 KiB, every backend's minimum).
const UNITS: usize = 512;

/// Most streams the kernels take.
pub(crate) const MAX_STREAMS: usize = 8;

/// The shape of a call: tokens, streams, stream width, low rank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SiteCall {
    pub(crate) tokens: usize,
    pub(crate) streams: usize,
    pub(crate) dim: usize,
    pub(crate) rank: usize,
    pub(crate) eps: f32,
}

// ---------------------------------------------------------------- kernels

#[cube]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

/// Cube `t` = token `t`. With `with_y`: `x_s + w_s * y` first (`y` `[t, d]`,
/// `w` `[t, s]`), written to `x_out`; then `xn = x / sqrt(mean_s(x^2) + eps)
/// * norm` per stream.
#[cube(launch)]
fn combine_norm_kernel(
    x: &Tensor<f32>,
    y: &Tensor<f32>,
    w: &Tensor<f32>,
    norm: &Tensor<f32>,
    x_out: &mut Tensor<f32>,
    xn: &mut Tensor<f32>,
    d: u32,
    eps: f32,
    #[comptime] s: usize,
    #[comptime] with_y: bool,
    #[comptime] units: usize,
    #[comptime] steps: usize,
) {
    let tok = CUBE_POS_X as usize;
    let u = UNIT_POS_X as usize;
    let dd = usize::cast_from(d);
    let at = tok * s * dd;
    let zero = eps - eps;
    let mut red = Shared::<[f32]>::new_slice(s * units);
    let mut acc = Array::<f32>::new(s);
    #[unroll]
    for c in 0..s {
        acc[c] = zero;
    }
    let iters = (dd + units - 1usize) / units;
    for k in 0..iters {
        let i = u + k * units;
        if i < dd {
            #[unroll]
            for c in 0..s {
                let mut v = x[at + c * dd + i];
                if with_y {
                    v = v + w[tok * s + c] * y[tok * dd + i];
                    x_out[at + c * dd + i] = v;
                }
                acc[c] = acc[c] + v * v;
            }
        }
    }
    #[unroll]
    for c in 0..s {
        red[c * units + u] = acc[c];
    }
    sync_cube();
    let mut st = (u - u) + units / 2usize;
    for _ in 0..steps {
        if u < st {
            #[unroll]
            for c in 0..s {
                red[c * units + u] = red[c * units + u] + red[c * units + u + st];
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    let mut inv = Array::<f32>::new(s);
    #[unroll]
    for c in 0..s {
        inv[c] = 1.0f32 / (red[c * units] / f32::cast_from(dd) + eps).sqrt();
    }
    for k in 0..iters {
        let i = u + k * units;
        if i < dd {
            #[unroll]
            for c in 0..s {
                let mut v = x[at + c * dd + i];
                if with_y {
                    v = v + w[tok * s + c] * y[tok * dd + i];
                }
                xn[at + c * dd + i] = v * inv[c] * norm[c * dd + i];
            }
        }
    }
}

/// One unit per `[t, rank + s]` output element: `silu(lo / s)` into `lo_out`
/// `[t, rank]`, `2 sigmoid(inject / s)` into `w_out` `[t, s]`. `lo` and
/// `inject` are read with their row strides (column ranges of one matmul).
#[cube(launch)]
fn site_lo_kernel(
    lo: &Tensor<f32>,
    inject: &Tensor<f32>,
    lo_out: &mut Tensor<f32>,
    w_out: &mut Tensor<f32>,
    total: u32,
    rank: u32,
    lo_stride: u32,
    inject_stride: u32,
    inv: f32,
    #[comptime] s: usize,
) {
    let job = ABSOLUTE_POS;
    if job < usize::cast_from(total) {
        let width = usize::cast_from(rank) + s;
        let tok = job / width;
        let col = job % width;
        let r = usize::cast_from(rank);
        if col < r {
            let v = lo[tok * usize::cast_from(lo_stride) + col] * inv;
            lo_out[tok * r + col] = v * sigmoid(v);
        } else {
            let c = col - r;
            let v = inject[tok * usize::cast_from(inject_stride) + c] * inv;
            w_out[tok * s + c] = 2.0f32 * sigmoid(v);
        }
    }
}

/// One unit per `[t, d]` output element: `mean_s sigmoid(gate_s) * xn_s`.
#[cube(launch)]
fn site_mix_kernel(
    gate: &Tensor<f32>,
    xn: &Tensor<f32>,
    out: &mut Tensor<f32>,
    total: u32,
    d: u32,
    inv: f32,
    #[comptime] s: usize,
) {
    let job = ABSOLUTE_POS;
    if job < usize::cast_from(total) {
        let dd = usize::cast_from(d);
        let tok = job / dd;
        let i = job % dd;
        let at = tok * s * dd + i;
        let mut acc = inv - inv;
        #[unroll]
        for c in 0..s {
            acc += sigmoid(gate[at + c * dd]) * xn[at + c * dd];
        }
        out[job] = acc * inv;
    }
}

/// One unit per `[t, d]` element of `y`: `x_s + w_s * y` for every stream.
#[cube(launch)]
fn combine_kernel(
    x: &Tensor<f32>,
    y: &Tensor<f32>,
    w: &Tensor<f32>,
    out: &mut Tensor<f32>,
    total: u32,
    d: u32,
    #[comptime] s: usize,
) {
    let job = ABSOLUTE_POS;
    if job < usize::cast_from(total) {
        let dd = usize::cast_from(d);
        let tok = job / dd;
        let i = job % dd;
        let yv = y[job];
        #[unroll]
        for c in 0..s {
            let at = (tok * s + c) * dd + i;
            out[at] = x[at] + w[tok * s + c] * yv;
        }
    }
}

// --------------------------------------------------------------- extension

/// Backend operations of the gated sites (see the module docs).
#[backend_extension(Cube, Fusion: cfg(feature = "provider-local-gpu"))]
pub trait GatedKernels: burn::backend::Backend {
    /// `xn` `[t, S D]` of the stream `x` `[t, S D]` and the gamma `norm` `[S D]`.
    #[fusion(dtype = x, shape = x)]
    fn site_norm(
        x: FloatTensor<Self>,
        norm: FloatTensor<Self>,
        call: SiteCall,
    ) -> FloatTensor<Self>;

    /// The stream after the write-back of `y` `[t, D]` with the weights `w`
    /// `[t, S]`, and its `xn`.
    #[fusion(meta = |x, _y, _w, _norm, _call| (x.clone(), x.clone()))]
    fn combine_norm(
        x: FloatTensor<Self>,
        y: FloatTensor<Self>,
        w: FloatTensor<Self>,
        norm: FloatTensor<Self>,
        call: SiteCall,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// `silu(lo / S)` `[t, R]` and `2 sigmoid(inject / S)` `[t, S]`.
    #[fusion(meta = |lo, _inject, call| (
        TensorSpec::new(Shape::new([call.tokens, call.rank]), lo.dtype),
        TensorSpec::new(Shape::new([call.tokens, call.streams]), lo.dtype),
    ))]
    fn site_lo(
        lo: FloatTensor<Self>,
        inject: FloatTensor<Self>,
        call: SiteCall,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// The block input `[t, D]` of the gate `[t, S D]` and `xn` `[t, S D]`.
    #[fusion(dtype = gate, shape = Shape::new([call.tokens, call.dim]))]
    fn site_mix(
        gate: FloatTensor<Self>,
        xn: FloatTensor<Self>,
        call: SiteCall,
    ) -> FloatTensor<Self>;

    /// `x_s + w_s * y`: `x` `[t, S D]`, `y` `[t, D]`, `w` `[t, S]`.
    #[fusion(dtype = x, shape = x)]
    fn combine(
        x: FloatTensor<Self>,
        y: FloatTensor<Self>,
        w: FloatTensor<Self>,
        call: SiteCall,
    ) -> FloatTensor<Self>;
}

/// `x` as is when its rows are unit-stride (a column range of a wider
/// tensor), else a contiguous copy; and its row stride.
fn rows_of(x: CubeTensor) -> (CubeTensor, usize) {
    let strides = x.meta.strides();
    if strides.len() == 2 && strides[1] == 1 {
        let s = strides[0];
        (x, s)
    } else {
        let x = into_contiguous(x);
        let s = x.meta.shape()[1];
        (x, s)
    }
}

fn norm_launch(
    x: CubeTensor,
    y: Option<(CubeTensor, CubeTensor)>,
    norm: CubeTensor,
    call: SiteCall,
) -> (CubeTensor, CubeTensor) {
    let x = into_contiguous(x);
    let norm = into_contiguous(norm);
    let width = call.streams * call.dim;
    let xn = f32_tensor(&x, Shape::new([call.tokens, width]));
    let with_y = y.is_some();
    let (y, w, x_out) = match y {
        Some((y, w)) => (
            into_contiguous(y),
            into_contiguous(w),
            f32_tensor(&x, Shape::new([call.tokens, width])),
        ),
        None => (x.clone(), x.clone(), f32_tensor(&x, Shape::new([1]))),
    };
    let client = x.client.clone();
    combine_norm_kernel::launch(
        &client,
        CubeCount::Static(call.tokens as u32, 1, 1),
        CubeDim::new_1d(UNITS as u32),
        x.into_tensor_arg(),
        y.into_tensor_arg(),
        w.into_tensor_arg(),
        norm.into_tensor_arg(),
        x_out.clone().into_tensor_arg(),
        xn.clone().into_tensor_arg(),
        call.dim as u32,
        call.eps,
        call.streams,
        with_y,
        UNITS,
        UNITS.trailing_zeros() as usize,
    );
    (x_out, xn)
}

impl GatedKernels for CubeBackend {
    fn site_norm(x: CubeTensor, norm: CubeTensor, call: SiteCall) -> CubeTensor {
        norm_launch(x, None, norm, call).1
    }

    fn combine_norm(
        x: CubeTensor,
        y: CubeTensor,
        w: CubeTensor,
        norm: CubeTensor,
        call: SiteCall,
    ) -> (CubeTensor, CubeTensor) {
        norm_launch(x, Some((y, w)), norm, call)
    }

    fn site_lo(lo: CubeTensor, inject: CubeTensor, call: SiteCall) -> (CubeTensor, CubeTensor) {
        let (lo, lo_stride) = rows_of(lo);
        let (inject, inject_stride) = rows_of(inject);
        let lo_out = f32_tensor(&lo, Shape::new([call.tokens, call.rank]));
        let w_out = f32_tensor(&lo, Shape::new([call.tokens, call.streams]));
        let total = call.tokens * (call.rank + call.streams);
        let client = lo.client.clone();
        let dim = CubeDim::new(&client, total);
        let count = calculate_cube_count_elemwise(&client, total, dim);
        site_lo_kernel::launch(
            &client,
            count,
            dim,
            lo.into_tensor_arg(),
            inject.into_tensor_arg(),
            lo_out.clone().into_tensor_arg(),
            w_out.clone().into_tensor_arg(),
            total as u32,
            call.rank as u32,
            lo_stride as u32,
            inject_stride as u32,
            1.0 / call.streams as f32,
            call.streams,
        );
        (lo_out, w_out)
    }

    fn site_mix(gate: CubeTensor, xn: CubeTensor, call: SiteCall) -> CubeTensor {
        let gate = into_contiguous(gate);
        let xn = into_contiguous(xn);
        let total = call.tokens * call.dim;
        let out = f32_tensor(&xn, Shape::new([call.tokens, call.dim]));
        let client = xn.client.clone();
        let dim = CubeDim::new(&client, total);
        let count = calculate_cube_count_elemwise(&client, total, dim);
        site_mix_kernel::launch(
            &client,
            count,
            dim,
            gate.into_tensor_arg(),
            xn.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            total as u32,
            call.dim as u32,
            1.0 / call.streams as f32,
            call.streams,
        );
        out
    }

    fn combine(x: CubeTensor, y: CubeTensor, w: CubeTensor, call: SiteCall) -> CubeTensor {
        let x = into_contiguous(x);
        let y = into_contiguous(y);
        let w = into_contiguous(w);
        let total = call.tokens * call.dim;
        let out = f32_tensor(&x, Shape::new([call.tokens, call.streams * call.dim]));
        let client = x.client.clone();
        let dim = CubeDim::new(&client, total);
        let count = calculate_cube_count_elemwise(&client, total, dim);
        combine_kernel::launch(
            &client,
            count,
            dim,
            x.into_tensor_arg(),
            y.into_tensor_arg(),
            w.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            total as u32,
            call.dim as u32,
            call.streams,
        );
        out
    }
}

// --------------------------------------------------------- tensor wrappers

use burn::backend::Dispatch;
use burn::tensor::Tensor as BTensor;

fn check(call: &SiteCall) {
    assert!(
        (1..=MAX_STREAMS).contains(&call.streams) && call.tokens <= 65535,
        "{} streams, {} tokens",
        call.streams,
        call.tokens
    );
}

/// [`GatedKernels::site_norm`] on tensors.
pub(crate) fn site_norm(x: BTensor<2>, norm: BTensor<1>, call: SiteCall) -> BTensor<2> {
    check(&call);
    BTensor::from_dispatch(<Dispatch as GatedKernels>::site_norm(
        x.into_dispatch(),
        norm.into_dispatch(),
        call,
    ))
}

/// [`GatedKernels::combine_norm`] on tensors: the new stream and its `xn`.
pub(crate) fn combine_norm(
    x: BTensor<2>,
    y: BTensor<2>,
    w: BTensor<2>,
    norm: BTensor<1>,
    call: SiteCall,
) -> (BTensor<2>, BTensor<2>) {
    check(&call);
    let (x, xn) = <Dispatch as GatedKernels>::combine_norm(
        x.into_dispatch(),
        y.into_dispatch(),
        w.into_dispatch(),
        norm.into_dispatch(),
        call,
    );
    (BTensor::from_dispatch(x), BTensor::from_dispatch(xn))
}

/// [`GatedKernels::site_lo`] on tensors: `silu(lo / S)` and the weights.
pub(crate) fn site_lo(
    lo: BTensor<2>,
    inject: BTensor<2>,
    call: SiteCall,
) -> (BTensor<2>, BTensor<2>) {
    check(&call);
    let (lo, w) =
        <Dispatch as GatedKernels>::site_lo(lo.into_dispatch(), inject.into_dispatch(), call);
    (BTensor::from_dispatch(lo), BTensor::from_dispatch(w))
}

/// [`GatedKernels::site_mix`] on tensors.
pub(crate) fn site_mix(gate: BTensor<2>, xn: BTensor<2>, call: SiteCall) -> BTensor<2> {
    check(&call);
    BTensor::from_dispatch(<Dispatch as GatedKernels>::site_mix(
        gate.into_dispatch(),
        xn.into_dispatch(),
        call,
    ))
}

/// [`GatedKernels::combine`] on tensors.
pub(crate) fn combine(x: BTensor<2>, y: BTensor<2>, w: BTensor<2>, call: SiteCall) -> BTensor<2> {
    check(&call);
    BTensor::from_dispatch(<Dispatch as GatedKernels>::combine(
        x.into_dispatch(),
        y.into_dispatch(),
        w.into_dispatch(),
        call,
    ))
}
