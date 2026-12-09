//! Kernels of the DFlash 2 drafter on the GPU (CubeCL): the elementwise and
//! row steps of a draft block (see [`dflash2`](super::dflash2) for the math),
//! one launch each where the tensor operations were a dozen:
//!
//! - [`rms`]: the RMS norm of every row times a weight, one cube per row, the
//!   sum of squares added by a shared-memory tree of fixed shape;
//! - [`conv`]: one half of a two-tap grouped dynamic convolution along the
//!   block's rows, optionally added to the residual stream;
//! - [`glu`]: `silu(gate) * up` of the MLP's stacked gate and up rows.
//!
//! Results agree with the tensor operations to float rounding (a tree
//! instead of a sequential sum), not bit for bit; a row's result never
//! depends on the rows beside it but through the convolution's row before.
//!
//! The kernels are written in safe Rust (`#[cube(launch)]` with the checked
//! `launch`) and reach the backend through burn's `backend_extension`, like
//! [`gated_kernel`](super::gated_kernel).

#![allow(
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]

use burn::backend::{Dispatch, backend_extension, tensor::FloatTensor};
use burn::cubecl::prelude::*;
use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
use burn::tensor::{Shape, Tensor as BTensor};
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};

use super::gpu::f32_tensor;

/// Units of the per-row norm cube (a power of two, fixed so the reduction
/// tree is the same for every row).
const UNITS: usize = 256;
/// `log2(UNITS)`: the reduction tree's levels.
const STEPS: usize = 8;

/// One [`conv`] launch: the block's rows, their width, the channels of a
/// group, the half (0: prepare, 1: finish) and whether the result is added
/// to the residual stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ConvCall {
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) group: usize,
    pub(crate) half: usize,
    pub(crate) add: bool,
}

// ---------------------------------------------------------------- kernels

/// `out[r] = x[r] / rms(x[r]) * w`, one cube of [`UNITS`] units per row.
#[cube(launch)]
fn rms_kernel(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    out: &mut Tensor<f32>,
    width: u32,
    eps: f32,
    #[comptime] units: usize,
    #[comptime] steps: usize,
) {
    let row = CUBE_POS_X as usize;
    let u = UNIT_POS_X as usize;
    let n = usize::cast_from(width);
    let at = row * n;
    let mut red = Shared::<[f32]>::new_slice(units);
    let mut acc = eps - eps;
    let iters = (n + units - 1usize) / units;
    for k in 0..iters {
        let c = k * units + u;
        if c < n {
            let v = x[at + c];
            acc += v * v;
        }
    }
    red[u] = acc;
    sync_cube();
    let mut s = (u - u) + units / 2usize;
    for _ in 0..steps {
        if u < s {
            red[u] = red[u] + red[u + s];
        }
        sync_cube();
        s = s / 2usize;
    }
    let inv = 1.0f32 / (red[0] / f32::cast_from(n) + eps).sqrt();
    for k in 0..iters {
        let c = k * units + u;
        if c < n {
            out[at + c] = x[at + c] * inv * w[c];
        }
    }
}

/// `out[t][c] = res[t][c] + (base[2h][c] + dyn[t][2h g + c / group]) *
/// x[t][c] + (base[2h + 1][c] + dyn[t][(2h + 1) g + c / group]) * x[t -
/// 1][c]` (`res` only with `add`; the row before the first is zero), one
/// unit per element.
#[cube(launch)]
fn conv_kernel(
    x: &Tensor<f32>,
    dynk: &Tensor<f32>,
    base: &Tensor<f32>,
    res: &Tensor<f32>,
    out: &mut Tensor<f32>,
    rows: u32,
    width: u32,
    group: u32,
    half: u32,
    #[comptime] add: bool,
) {
    let at = ABSOLUTE_POS;
    let n = usize::cast_from(width);
    if at < usize::cast_from(rows) * n {
        let t = at / n;
        let c = at % n;
        let groups = n / usize::cast_from(group);
        let dw = 4usize * groups;
        let o0 = 2usize * usize::cast_from(half);
        let g = c / usize::cast_from(group);
        let mut v = (base[o0 * n + c] + dynk[t * dw + o0 * groups + g]) * x[at];
        if t > 0usize {
            v += (base[(o0 + 1usize) * n + c] + dynk[t * dw + (o0 + 1usize) * groups + g])
                * x[at - n];
        }
        if comptime![add] {
            v += res[at];
        }
        out[at] = v;
    }
}

/// `out[t][j] = silu(gu[t][j]) * gu[t][ff + j]`, one unit per output.
#[cube(launch)]
fn glu_kernel(gu: &Tensor<f32>, out: &mut Tensor<f32>, rows: u32, ff: u32) {
    let at = ABSOLUTE_POS;
    let f = usize::cast_from(ff);
    if at < usize::cast_from(rows) * f {
        let t = at / f;
        let j = at % f;
        let g = gu[t * 2usize * f + j];
        out[at] = g / (1.0f32 + (-g).exp()) * gu[t * 2usize * f + f + j];
    }
}

// --------------------------------------------------------------- extension

/// Backend operations of the DFlash 2 drafter (see the module docs).
#[backend_extension(Cube, Fusion: cfg(feature = "provider-local-gpu"))]
pub trait DflashKernels: burn::backend::Backend {
    /// The rows of `x` `[rows, width]` RMS-normed, times `w` `[width]`.
    #[fusion(dtype = x, shape = x)]
    fn dflash_rms(x: FloatTensor<Self>, w: FloatTensor<Self>, eps: f32) -> FloatTensor<Self>;

    /// One half of a convolution over `x` `[rows, width]` with the dynamic
    /// kernel `dynk` `[rows, 4 * groups]` and the base kernels `base` `[4,
    /// width]`, added to `res` (any tensor without `call.add`).
    #[fusion(dtype = x, shape = x)]
    fn dflash_conv(
        x: FloatTensor<Self>,
        dynk: FloatTensor<Self>,
        base: FloatTensor<Self>,
        res: FloatTensor<Self>,
        call: ConvCall,
    ) -> FloatTensor<Self>;

    /// `silu(gate) * up` of `gu` `[rows, 2 ff]`.
    #[fusion(dtype = gu, shape = Shape::new([*rows, *ff]))]
    fn dflash_glu(gu: FloatTensor<Self>, rows: usize, ff: usize) -> FloatTensor<Self>;
}

impl DflashKernels for CubeBackend {
    fn dflash_rms(x: CubeTensor, w: CubeTensor, eps: f32) -> CubeTensor {
        let x = into_contiguous(x);
        let w = into_contiguous(w);
        let [rows, width] = x.meta.shape().dims::<2>();
        let out = f32_tensor(&x, Shape::new([rows, width]));
        let client = x.client.clone();
        rms_kernel::launch(
            &client,
            CubeCount::Static(rows as u32, 1, 1),
            CubeDim::new_1d(UNITS as u32),
            x.into_tensor_arg(),
            w.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            width as u32,
            eps,
            UNITS,
            STEPS,
        );
        out
    }

    fn dflash_conv(
        x: CubeTensor,
        dynk: CubeTensor,
        base: CubeTensor,
        res: CubeTensor,
        call: ConvCall,
    ) -> CubeTensor {
        let x = into_contiguous(x);
        let dynk = into_contiguous(dynk);
        let base = into_contiguous(base);
        let res = into_contiguous(res);
        let total = call.rows * call.width;
        let out = f32_tensor(&x, Shape::new([call.rows, call.width]));
        let client = x.client.clone();
        let dim = CubeDim::new(&client, total);
        let count = calculate_cube_count_elemwise(&client, total, dim);
        conv_kernel::launch(
            &client,
            count,
            dim,
            x.into_tensor_arg(),
            dynk.into_tensor_arg(),
            base.into_tensor_arg(),
            res.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            call.rows as u32,
            call.width as u32,
            call.group as u32,
            call.half as u32,
            call.add,
        );
        out
    }

    fn dflash_glu(gu: CubeTensor, rows: usize, ff: usize) -> CubeTensor {
        let gu = into_contiguous(gu);
        let total = rows * ff;
        let out = f32_tensor(&gu, Shape::new([rows, ff]));
        let client = gu.client.clone();
        let dim = CubeDim::new(&client, total);
        let count = calculate_cube_count_elemwise(&client, total, dim);
        glu_kernel::launch(
            &client,
            count,
            dim,
            gu.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            rows as u32,
            ff as u32,
        );
        out
    }
}

// ---------------------------------------------------------- tensor wrappers

/// [`DflashKernels::dflash_rms`] on tensors: `x` `[rows, width]`, `w`
/// `[width]`.
pub(crate) fn rms(x: BTensor<2>, w: &BTensor<1>, eps: f32) -> BTensor<2> {
    BTensor::from_dispatch(<Dispatch as DflashKernels>::dflash_rms(
        x.into_dispatch(),
        w.clone().into_dispatch(),
        eps,
    ))
}

/// Half `half` (0: prepare, 1: finish) of the convolution over `x` `[rows,
/// width]` with the dynamic kernel `dynk` `[rows, 4 * width / group]` and the
/// base kernels `base` `[4, width]`, added to `res` when there is one.
pub(crate) fn conv(
    x: BTensor<2>,
    dynk: &BTensor<2>,
    base: &BTensor<2>,
    res: Option<BTensor<2>>,
    group: usize,
    half: usize,
) -> BTensor<2> {
    let [rows, width] = x.dims();
    let call = ConvCall {
        rows,
        width,
        group,
        half,
        add: res.is_some(),
    };
    let res = res.unwrap_or_else(|| x.clone());
    BTensor::from_dispatch(<Dispatch as DflashKernels>::dflash_conv(
        x.into_dispatch(),
        dynk.clone().into_dispatch(),
        base.clone().into_dispatch(),
        res.into_dispatch(),
        call,
    ))
}

/// `silu(gate) * up` of the stacked rows `gu` `[rows, 2 ff]`.
pub(crate) fn glu(gu: BTensor<2>) -> BTensor<2> {
    let [rows, width] = gu.dims();
    BTensor::from_dispatch(<Dispatch as DflashKernels>::dflash_glu(
        gu.into_dispatch(),
        rows,
        width / 2,
    ))
}
