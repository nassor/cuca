//! The residual adds and RMS norms of a plain layer (one without gated
//! residual sites or hyper-connection streams) on the GPU, one launch where
//! the tensor operations of a norm and an add were about ten: [`add_norm`]
//! adds a sub-block's output to the residual stream and norms the result
//! for the next sub-block, the next layer's attention included, so a layer
//! costs two of these launches (see `gpu`'s `Weights::layer`).
//!
//! For every token (one cube per token) and every column `i` of the stream
//! `x` `[t, width]`:
//!
//! - `y_i = y_i + bias_i`, then, with a post-norm, `y_i * inv_post *
//!   post_i` (`inv_post` the inverse root mean square of the token's `y`
//!   plus `post_eps`);
//! - `x_i = (x_i + scale * y_i) * out`, the new stream (without `y`, the
//!   stream as it is);
//! - with a norm, `xn_i = x_i * inv * norm_i` (`inv` the inverse root mean
//!   square of the new stream plus `eps`).
//!
//! These are the expressions of the tensor operations they replace
//! (`rms`, the residual add, the residual and output scales), in the same
//! order; the sums of squares meet in a shared-memory tree of fixed shape,
//! so a token's result does not depend on the batch it travels in and agrees
//! with the tensor operations to float rounding.
//!
//! The kernel is written in safe Rust (`#[cube(launch)]` with the checked
//! `launch`) and reaches the backend through burn's `backend_extension`,
//! like [`gated_kernel`](super::gated_kernel).

#![allow(
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]

use burn::backend::fusion::custom::TensorSpec;
use burn::backend::{backend_extension, tensor::FloatTensor};
use burn::cubecl::CubeDim;
use burn::cubecl::prelude::*;
use burn::tensor::Shape;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};

use super::gpu::f32_tensor;

/// Units of a token's cube (a power of two, fixed so the reduction tree is
/// the same for every token and width): with a thousand units, a row of a
/// few thousand values takes a few loads per unit, which keeps a prefill's
/// cubes short.
const UNITS: usize = 1024;

/// Most cubes along the first dimension of a launch: more tokens take
/// further rows of cubes.
const GRID_X: usize = 65535;

/// The shape and the scalars of one [`add_norm`] launch; which optional
/// tensors it reads is in the flags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AddNormCall {
    pub(crate) tokens: usize,
    pub(crate) width: usize,
    /// A sub-block output is added (else the stream is `x` as it is).
    pub(crate) with_y: bool,
    pub(crate) bias: bool,
    pub(crate) post: bool,
    /// The new stream is normed (the second output).
    pub(crate) norm: bool,
    pub(crate) scale: f32,
    pub(crate) out: f32,
    pub(crate) eps: f32,
    pub(crate) post_eps: f32,
}

// ---------------------------------------------------------------- kernels

/// Cube `(x, y)` is token `y * grid_x + x` (cubes past the last token
/// compute the last one again and write nothing), unit `u` the columns `u`,
/// `u + units`, ... (`iters` of them, held in registers between the passes)
/// of it. See the module docs for the arithmetic.
#[cube(launch)]
fn add_norm_kernel(
    x: &Tensor<f32>,
    y: &Tensor<f32>,
    bias: &Tensor<f32>,
    post: &Tensor<f32>,
    norm: &Tensor<f32>,
    x_out: &mut Tensor<f32>,
    xn: &mut Tensor<f32>,
    tokens: u32,
    grid_x: u32,
    width: u32,
    scale: f32,
    out: f32,
    eps: f32,
    post_eps: f32,
    #[comptime] with_y: bool,
    #[comptime] has_bias: bool,
    #[comptime] has_post: bool,
    #[comptime] has_norm: bool,
    #[comptime] iters: usize,
    #[comptime] units: usize,
    #[comptime] steps: usize,
) {
    let cube = CUBE_POS_Y as usize * usize::cast_from(grid_x) + CUBE_POS_X as usize;
    let last = usize::cast_from(tokens) - 1usize;
    let live = cube <= last;
    let mut tok = last;
    if live {
        tok = cube;
    }
    let u = UNIT_POS_X as usize;
    let d = usize::cast_from(width);
    let at = tok * d;
    let zero = eps - eps;
    let mut red = Shared::<[f32]>::new_slice(units);
    let mut vals = Array::<f32>::new(iters);

    // The sub-block output plus its bias, and its post-norm.
    let mut post_inv = zero + 1.0f32;
    if comptime![with_y] {
        let mut acc = zero;
        #[unroll]
        for k in 0..iters {
            let i = u + k * units;
            let mut b = zero;
            if i < d {
                b = y[at + i];
                if comptime![has_bias] {
                    b = b + bias[i];
                }
            }
            vals[k] = b;
            acc += b * b;
        }
        if comptime![has_post] {
            red[u] = acc;
            sync_cube();
            let mut st = (u - u) + units / 2usize;
            for _ in 0..steps {
                if u < st {
                    red[u] = red[u] + red[u + st];
                }
                sync_cube();
                st = st / 2usize;
            }
            post_inv = 1.0f32 / (red[0] / f32::cast_from(d) + post_eps).sqrt();
            sync_cube();
        }
    }

    // The new stream, written out, and its sum of squares.
    let mut acc = zero;
    #[unroll]
    for k in 0..iters {
        let i = u + k * units;
        let mut v = zero;
        if i < d {
            v = x[at + i];
            if comptime![with_y] {
                let mut b = vals[k];
                if comptime![has_post] {
                    b = b * post_inv * post[i];
                }
                v = (v + b * scale) * out;
                if live {
                    x_out[at + i] = v;
                }
            }
        }
        vals[k] = v;
        acc += v * v;
    }
    if comptime![has_norm] {
        red[u] = acc;
        sync_cube();
        let mut st = (u - u) + units / 2usize;
        for _ in 0..steps {
            if u < st {
                red[u] = red[u] + red[u + st];
            }
            sync_cube();
            st = st / 2usize;
        }
        let inv = 1.0f32 / (red[0] / f32::cast_from(d) + eps).sqrt();
        #[unroll]
        for k in 0..iters {
            let i = u + k * units;
            if i < d && live {
                xn[at + i] = vals[k] * inv * norm[i];
            }
        }
    }
}

// --------------------------------------------------------------- extension

/// Backend operations of the residual adds and norms (see the module docs).
#[backend_extension(Cube, Fusion: cfg(feature = "provider-local-gpu"))]
pub trait NormKernels: burn::backend::Backend {
    /// The new stream `[t, width]` (a `[1, 1]` placeholder without `y`) and
    /// its norm `[t, width]` (a `[1, 1]` placeholder without a norm).
    #[fusion(meta = |x, _y, _bias, _post, _norm, call| (
        TensorSpec::new(
            if call.with_y { Shape::new([call.tokens, call.width]) } else { Shape::new([1, 1]) },
            x.dtype,
        ),
        TensorSpec::new(
            if call.norm { Shape::new([call.tokens, call.width]) } else { Shape::new([1, 1]) },
            x.dtype,
        ),
    ))]
    fn add_norm(
        x: FloatTensor<Self>,
        y: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        post: FloatTensor<Self>,
        norm: FloatTensor<Self>,
        call: AddNormCall,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}

impl NormKernels for CubeBackend {
    fn add_norm(
        x: CubeTensor,
        y: CubeTensor,
        bias: CubeTensor,
        post: CubeTensor,
        norm: CubeTensor,
        call: AddNormCall,
    ) -> (CubeTensor, CubeTensor) {
        let x = into_contiguous(x);
        let y = into_contiguous(y);
        let bias = into_contiguous(bias);
        let post = into_contiguous(post);
        let norm = into_contiguous(norm);
        let (t, width) = (call.tokens, call.width);
        let shape = |on: bool| Shape::new(if on { [t, width] } else { [1, 1] });
        let x_out = f32_tensor(&x, shape(call.with_y));
        let xn = f32_tensor(&x, shape(call.norm));
        let grid_x = t.min(GRID_X);
        let client = x.client.clone();
        add_norm_kernel::launch(
            &client,
            CubeCount::Static(grid_x as u32, t.div_ceil(grid_x) as u32, 1),
            CubeDim::new_1d(UNITS as u32),
            x.into_tensor_arg(),
            y.into_tensor_arg(),
            bias.into_tensor_arg(),
            post.into_tensor_arg(),
            norm.into_tensor_arg(),
            x_out.clone().into_tensor_arg(),
            xn.clone().into_tensor_arg(),
            t as u32,
            grid_x as u32,
            width as u32,
            call.scale,
            call.out,
            call.eps,
            call.post_eps,
            call.with_y,
            call.bias,
            call.post,
            call.norm,
            width.div_ceil(UNITS),
            UNITS,
            UNITS.trailing_zeros() as usize,
        );
        (x_out, xn)
    }
}

// ---------------------------------------------------------- tensor wrappers

use burn::backend::Dispatch;
use burn::tensor::Tensor as BTensor;

/// A sub-block's output on its way into the residual stream: `y` `[t,
/// width]`, its bias, its post-norm weight and epsilon, the residual scale
/// and the factor of the whole sum (a layer's output scale).
pub(crate) struct Branch {
    pub(crate) y: BTensor<2>,
    pub(crate) bias: Option<BTensor<1>>,
    pub(crate) post: Option<(BTensor<1>, f32)>,
    pub(crate) scale: f32,
    pub(crate) out: f32,
}

/// The stream `x` `[t, width]` with `branch` added (`x` itself without
/// one) and, with `norm` (weight `[width]` and epsilon), that stream
/// RMS-normed: one launch (none when there is neither a branch nor a norm).
pub(crate) fn add_norm(
    x: BTensor<2>,
    branch: Option<Branch>,
    norm: Option<(BTensor<1>, f32)>,
) -> (BTensor<2>, Option<BTensor<2>>) {
    if branch.is_none() && norm.is_none() {
        return (x, None);
    }
    let [tokens, width] = x.dims();
    // An input the call does not read is the stream itself: the launch
    // takes any tensor there, and a view made for it would cost the host an
    // operation of its own.
    let any = || x.clone().into_dispatch();
    let (y, bias, post, scale, out) = match branch {
        Some(b) => (Some(b.y), b.bias, b.post, b.scale, b.out),
        None => (None, None, None, 1.0, 1.0),
    };
    let call = AddNormCall {
        tokens,
        width,
        with_y: y.is_some(),
        bias: bias.is_some(),
        post: post.is_some(),
        norm: norm.is_some(),
        scale,
        out,
        eps: norm.as_ref().map_or(0.0, |n| n.1),
        post_eps: post.as_ref().map_or(0.0, |p| p.1),
    };
    let (x_out, xn) = <Dispatch as NormKernels>::add_norm(
        x.clone().into_dispatch(),
        y.map_or_else(any, BTensor::into_dispatch),
        bias.map_or_else(any, BTensor::into_dispatch),
        post.map_or_else(any, |p| p.0.into_dispatch()),
        norm.map_or_else(any, |n| n.0.into_dispatch()),
        call,
    );
    let stream = if call.with_y {
        BTensor::from_dispatch(x_out)
    } else {
        x
    };
    (stream, call.norm.then(|| BTensor::from_dispatch(xn)))
}

/// `x` `[t, width]` RMS-normed with `weight` (epsilon `eps`): [`add_norm`]
/// without a branch, so a stream normed here and one normed where it was
/// added agree bit for bit.
pub(crate) fn rms_norm(x: BTensor<2>, weight: BTensor<1>, eps: f32) -> BTensor<2> {
    let (x, xn) = add_norm(x, None, Some((weight, eps)));
    xn.unwrap_or(x)
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Tensor, TensorData};

    use super::{Branch, add_norm};
    use crate::provider::local::model::gpu::{kernel_test_device, read_f32};

    fn rms(v: &[f32], eps: f32) -> f32 {
        let ss: f32 = v.iter().map(|x| x * x).sum();
        1.0 / (ss / v.len() as f32 + eps).sqrt()
    }

    /// Every flag against the host expressions, and a token's rows the same
    /// bits alone and among others (one cube per token).
    #[test]
    fn add_norm_matches_the_host_and_does_not_depend_on_the_batch() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let (t, w) = (5, 300);
        let val = |i: usize, k: f32| (i as f32 * 0.37 + k).sin() * 2.0;
        let x: Vec<f32> = (0..t * w).map(|i| val(i, 0.1)).collect();
        let y: Vec<f32> = (0..t * w).map(|i| val(i, 1.7)).collect();
        let bias: Vec<f32> = (0..w).map(|i| val(i, 2.3) * 0.1).collect();
        let post: Vec<f32> = (0..w).map(|i| 1.0 + val(i, 3.1) * 0.2).collect();
        let norm: Vec<f32> = (0..w).map(|i| 1.0 + val(i, 0.9) * 0.3).collect();
        let (scale, out, eps, post_eps) = (0.25f32, 1.5f32, 1e-6f32, 1e-5f32);
        let tensor2 = |v: &[f32], rows: usize| {
            Tensor::<2>::from_data(TensorData::new(v.to_vec(), [rows, w]), &device)
        };
        let tensor1 = |v: &[f32]| Tensor::<1>::from_data(TensorData::new(v.to_vec(), [w]), &device);
        let run = |rows: std::ops::Range<usize>| {
            let n = rows.len();
            let (xs, xn) = add_norm(
                tensor2(&x[rows.start * w..rows.end * w], n),
                Some(Branch {
                    y: tensor2(&y[rows.start * w..rows.end * w], n),
                    bias: Some(tensor1(&bias)),
                    post: Some((tensor1(&post), post_eps)),
                    scale,
                    out,
                }),
                Some((tensor1(&norm), eps)),
            );
            (
                read_f32(xs, "stream").unwrap(),
                read_f32(xn.unwrap(), "normed").unwrap(),
            )
        };
        let (all_x, all_n) = run(0..t);
        for r in 0..t {
            let yb: Vec<f32> = (0..w).map(|i| y[r * w + i] + bias[i]).collect();
            let pi = rms(&yb, post_eps);
            let s: Vec<f32> = (0..w)
                .map(|i| (x[r * w + i] + yb[i] * pi * post[i] * scale) * out)
                .collect();
            let ni = rms(&s, eps);
            for i in 0..w {
                let (gx, gn) = (all_x[r * w + i], all_n[r * w + i]);
                assert!(
                    (gx - s[i]).abs() <= 1e-5 * (1.0 + s[i].abs()),
                    "stream {r} {i}"
                );
                let want = s[i] * ni * norm[i];
                assert!(
                    (gn - want).abs() <= 1e-5 * (1.0 + want.abs()),
                    "norm {r} {i}"
                );
            }
        }
        let (one_x, one_n) = run(2..3);
        assert_eq!(one_x, all_x[2 * w..3 * w].to_vec());
        assert_eq!(one_n, all_n[2 * w..3 * w].to_vec());
    }
}
