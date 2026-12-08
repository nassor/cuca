//! The gated delta-net step of the GPU engine as one CubeCL kernel: the
//! causal convolution and SiLU of the projected `[q | k | v]` rows, the L2
//! normalisation of the queries and keys, `beta` and the decay from the
//! `[beta | alpha]` projection, the delta rule over every token of the call,
//! and the gated RMS norm of the output (`silu(z)`, or `sigmoid(z)` with
//! [`DeltaSpec::sigmoid_gate`](super::params::DeltaSpec)). The arithmetic is
//! [`super::delta`]'s; see there for the algorithm.
//!
//! One cube per value head `h` runs every token of one sequence in order,
//! with one unit per state column (`head_v_dim` units, rounded up to a power
//! of two): unit `u` owns column `u` of the head's `[head_k_dim, head_v_dim]`
//! state, the convolution of query and key channel `u` of key head `h %
//! n_k_heads` and of value channel `u` of the head. Reductions (the two L2
//! norms, the output RMS) go through a shared-memory tree of fixed shape, so
//! a sequence's result does not depend on the batch it travels in. The
//! results agree with the host engine to float rounding, not bit for bit
//! (other summation order).
//!
//! Before it, a decode step of the layer queued about twenty tensor
//! operations, each a launch the host pays for; now it is one, whatever the
//! number of tokens (a prefill chunk no longer queues operations per token).
//! The state comes in as one tensor and leaves as a new one (device tensors
//! are immutable values: a snapshot is a handle to an earlier state), and the
//! new convolution history is written by the same launch.
//!
//! The kernel is written in safe Rust (`#[cube(launch)]` with the checked
//! `launch`) and reaches the backend through burn's `backend_extension`, like
//! [`hc_kernel`](super::hc_kernel).
//!
//! # Limits
//!
//! `head_k_dim` and `head_v_dim` at most [`MAX_HEAD_DIM`]; at most 65535
//! value heads.

#![allow(
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::collapsible_else_if,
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

/// Widest key or value head the kernel takes: one unit per state column,
/// and 256 units per cube fit every backend this crate targets.
pub(crate) const MAX_HEAD_DIM: usize = 256;

/// The constants of one call: the tokens of the sequence and the layer's
/// shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DeltaCall {
    /// Tokens of the sequence in this call.
    pub(crate) tokens: usize,
    pub(crate) n_k_heads: usize,
    pub(crate) n_v_heads: usize,
    pub(crate) head_k_dim: usize,
    pub(crate) head_v_dim: usize,
    pub(crate) conv_kernel: usize,
    /// The RMS-norm epsilon of the output norm.
    pub(crate) eps: f32,
    /// `sigmoid(z)` instead of `silu(z)` as the output gate.
    pub(crate) sigmoid_gate: bool,
}

impl DeltaCall {
    fn key_dim(&self) -> usize {
        self.n_k_heads * self.head_k_dim
    }
    fn value_dim(&self) -> usize {
        self.n_v_heads * self.head_v_dim
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    fn units(&self) -> usize {
        self.head_k_dim.max(self.head_v_dim).next_power_of_two()
    }
}

// ---------------------------------------------------------------- kernel

#[cube]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

/// One sequence, cube `h` = value head `h` (see the module docs). `mixed`
/// `[t, conv_dim]` and `z` `[t, value_dim]` are read with their row strides
/// (`mixed_stride`, `z_stride`: they may be column ranges of one merged
/// projection), `ba` is `[t, 2 * n_v]` (`beta` columns, then `alpha`),
/// `conv_state` `[taps - 1, conv_dim]`, `conv_w` `[taps, conv_dim]`, `s_in`
/// `[n_v, dk, dv]`, `a`, `dt_bias` `[n_v]`, `norm` `[dv]`. Writes `y` `[t,
/// value_dim]`, `s_out` `[n_v, dk, dv]` and `conv_out` `[taps - 1,
/// conv_dim]`.
#[cube(launch)]
fn delta_step_kernel(
    mixed: &Tensor<f32>,
    z: &Tensor<f32>,
    ba: &Tensor<f32>,
    conv_state: &Tensor<f32>,
    conv_w: &Tensor<f32>,
    s_in: &Tensor<f32>,
    a: &Tensor<f32>,
    dt_bias: &Tensor<f32>,
    norm: &Tensor<f32>,
    y: &mut Tensor<f32>,
    s_out: &mut Tensor<f32>,
    conv_out: &mut Tensor<f32>,
    tokens: u32,
    channels: u32,
    mixed_stride: u32,
    z_stride: u32,
    nk: u32,
    nv: u32,
    eps: f32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] taps: usize,
    #[comptime] units: usize,
    #[comptime] steps: usize,
    #[comptime] sigmoid_gate: bool,
) {
    let h = CUBE_POS_X as usize;
    let u = UNIT_POS_X as usize;
    let nkk = usize::cast_from(nk);
    let nvv = usize::cast_from(nv);
    let tt = usize::cast_from(tokens);
    let cc = usize::cast_from(channels);
    let ms = usize::cast_from(mixed_stride);
    let zs = usize::cast_from(z_stride);
    let j = h % nkk;
    let kd = nkk * dk;
    let hist = taps - 1usize;
    let zero = eps - eps;
    let c_q = j * dk + u;
    let c_k = kd + j * dk + u;
    let c_v = 2usize * kd + h * dv + u;
    let s_base = h * dk * dv;
    let mut red = Shared::<[f32]>::new_slice(2usize * units);
    let mut qk = Shared::<[f32]>::new_slice(2usize * dk);

    if u < dv {
        for i in 0..dk {
            s_out[s_base + i * dv + u] = s_in[s_base + i * dv + u];
        }
    }

    for ti in 0..tt {
        // The convolution over the history and the call's rows, then SiLU.
        let mut cq = zero;
        let mut ck = zero;
        let mut cv = zero;
        #[unroll]
        for kk in 0..taps {
            let r = ti + kk;
            if u < dk {
                let xq = if r < hist {
                    conv_state[r * cc + c_q]
                } else {
                    mixed[(r - hist) * ms + c_q]
                };
                let xk = if r < hist {
                    conv_state[r * cc + c_k]
                } else {
                    mixed[(r - hist) * ms + c_k]
                };
                cq += conv_w[kk * cc + c_q] * xq;
                ck += conv_w[kk * cc + c_k] * xk;
            }
            if u < dv {
                let xv = if r < hist {
                    conv_state[r * cc + c_v]
                } else {
                    mixed[(r - hist) * ms + c_v]
                };
                cv += conv_w[kk * cc + c_v] * xv;
            }
        }
        let q = cq * sigmoid(cq);
        let k = ck * sigmoid(ck);
        let v = cv * sigmoid(cv);

        // L2 norms of the query and the key head.
        if u < dk {
            red[u] = q * q;
            red[units + u] = k * k;
        } else {
            red[u] = zero;
            red[units + u] = zero;
        }
        sync_cube();
        let mut st = (u - u) + units / 2usize;
        for _ in 0..steps {
            if u < st {
                red[u] = red[u] + red[u + st];
                red[units + u] = red[units + u] + red[units + u + st];
            }
            sync_cube();
            st = st / 2usize;
        }
        let q_inv = 1.0f32 / (red[0] + 1.0e-6f32).sqrt();
        let k_inv = 1.0f32 / (red[units] + 1.0e-6f32).sqrt();
        sync_cube();
        if u < dk {
            qk[u] = q * q_inv * (1.0f32 / f32::cast_from(dk).sqrt());
            qk[dk + u] = k * k_inv;
        }
        sync_cube();

        // beta and the decay of this head.
        let row = ti * 2usize * nvv;
        let beta = sigmoid(ba[row + h]);
        let pre = ba[row + nvv + h] + dt_bias[h];
        let mut soft = pre;
        if pre <= 20.0f32 {
            soft = (1.0f32 + pre.exp()).ln();
        }
        let g = (soft * a[h]).exp();

        // The delta rule on column `u` of the state.
        let mut o = zero;
        if u < dv {
            let mut kv = zero;
            for i in 0..dk {
                let s = s_out[s_base + i * dv + u] * g;
                s_out[s_base + i * dv + u] = s;
                kv += s * qk[dk + i];
            }
            let delta = (v - kv) * beta;
            for i in 0..dk {
                let s = s_out[s_base + i * dv + u] + qk[dk + i] * delta;
                s_out[s_base + i * dv + u] = s;
                o += s * qk[i];
            }
        }

        // The gated RMS norm of the head's output.
        if u < dv {
            red[u] = o * o;
        } else {
            red[u] = zero;
        }
        sync_cube();
        let mut st2 = (u - u) + units / 2usize;
        for _ in 0..steps {
            if u < st2 {
                red[u] = red[u] + red[u + st2];
            }
            sync_cube();
            st2 = st2 / 2usize;
        }
        let inv = 1.0f32 / (red[0] / f32::cast_from(dv) + eps).sqrt();
        if u < dv {
            let zz = z[ti * zs + h * dv + u];
            let mut gate = zz * sigmoid(zz);
            if sigmoid_gate {
                gate = sigmoid(zz);
            }
            y[ti * nvv * dv + h * dv + u] = o * inv * norm[u] * gate;
        }
        sync_cube();
    }

    // The new history: the last `taps - 1` rows of `conv_state ++ mixed`.
    for r in 0..hist {
        let p = tt + r;
        if h < nkk && u < dk {
            let xq = if p < hist {
                conv_state[p * cc + c_q]
            } else {
                mixed[(p - hist) * ms + c_q]
            };
            let xk = if p < hist {
                conv_state[p * cc + c_k]
            } else {
                mixed[(p - hist) * ms + c_k]
            };
            conv_out[r * cc + c_q] = xq;
            conv_out[r * cc + c_k] = xk;
        }
        if u < dv {
            let xv = if p < hist {
                conv_state[p * cc + c_v]
            } else {
                mixed[(p - hist) * ms + c_v]
            };
            conv_out[r * cc + c_v] = xv;
        }
    }
}

// --------------------------------------------------------------- extension

/// The fused delta-net step (see the module docs).
#[backend_extension(Cube, Fusion: cfg(feature = "provider-local-gpu"))]
pub trait DeltaKernels: burn::backend::Backend {
    /// The outputs `[t, value_dim]` (gated and normed, ready for `ssm_out`),
    /// the new state `[n_v, dk, dv]` and the new convolution history
    /// `[taps - 1, conv_dim]` of one sequence's `t` rows.
    #[fusion(meta = |mixed, _z, _ba, _conv_state, _conv_w, _s_in, _a, _dt_bias, _norm, call| (
        TensorSpec::new(Shape::new([call.tokens, call.value_dim()]), mixed.dtype),
        TensorSpec::new(Shape::new([call.n_v_heads, call.head_k_dim, call.head_v_dim]), mixed.dtype),
        TensorSpec::new(Shape::new([call.conv_kernel - 1, call.conv_dim()]), mixed.dtype),
    ))]
    fn delta_step(
        mixed: FloatTensor<Self>,
        z: FloatTensor<Self>,
        ba: FloatTensor<Self>,
        conv_state: FloatTensor<Self>,
        conv_w: FloatTensor<Self>,
        s_in: FloatTensor<Self>,
        a: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        norm: FloatTensor<Self>,
        call: DeltaCall,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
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

impl DeltaKernels for CubeBackend {
    fn delta_step(
        mixed: CubeTensor,
        z: CubeTensor,
        ba: CubeTensor,
        conv_state: CubeTensor,
        conv_w: CubeTensor,
        s_in: CubeTensor,
        a: CubeTensor,
        dt_bias: CubeTensor,
        norm: CubeTensor,
        call: DeltaCall,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let (mixed, mixed_stride) = rows_of(mixed);
        let (z, z_stride) = rows_of(z);
        let ba = into_contiguous(ba);
        let conv_state = into_contiguous(conv_state);
        let conv_w = into_contiguous(conv_w);
        let s_in = into_contiguous(s_in);
        let a = into_contiguous(a);
        let dt_bias = into_contiguous(dt_bias);
        let norm = into_contiguous(norm);
        let (dk, dv) = (call.head_k_dim, call.head_v_dim);
        let units = call.units();
        let y = f32_tensor(&mixed, Shape::new([call.tokens, call.value_dim()]));
        let s_out = f32_tensor(&mixed, Shape::new([call.n_v_heads, dk, dv]));
        let conv_out = f32_tensor(&mixed, Shape::new([call.conv_kernel - 1, call.conv_dim()]));
        let client = mixed.client.clone();
        delta_step_kernel::launch(
            &client,
            CubeCount::Static(call.n_v_heads as u32, 1, 1),
            CubeDim::new_1d(units as u32),
            mixed.into_tensor_arg(),
            z.into_tensor_arg(),
            ba.into_tensor_arg(),
            conv_state.into_tensor_arg(),
            conv_w.into_tensor_arg(),
            s_in.into_tensor_arg(),
            a.into_tensor_arg(),
            dt_bias.into_tensor_arg(),
            norm.into_tensor_arg(),
            y.clone().into_tensor_arg(),
            s_out.clone().into_tensor_arg(),
            conv_out.clone().into_tensor_arg(),
            call.tokens as u32,
            call.conv_dim() as u32,
            mixed_stride as u32,
            z_stride as u32,
            call.n_k_heads as u32,
            call.n_v_heads as u32,
            call.eps,
            dk,
            dv,
            call.conv_kernel,
            units,
            units.trailing_zeros() as usize,
            call.sigmoid_gate,
        );
        (y, s_out, conv_out)
    }
}

// ---------------------------------------------------------- tensor wrapper

use burn::backend::Dispatch;
use burn::tensor::Tensor as BTensor;

/// [`DeltaKernels::delta_step`] on tensors: `mixed` `[t, conv_dim]`, `z` `[t,
/// value_dim]`, `ba` `[t, 2 n_v]`, `conv_state` `[taps - 1, conv_dim]`,
/// `conv_w` `[taps, conv_dim]`, `s_in` `[n_v, dk, dv]`, `a` and `dt_bias`
/// `[n_v]`, `norm` `[dv]`. Returns the outputs `[t, value_dim]`, the new
/// state and the new history.
#[expect(
    clippy::too_many_arguments,
    reason = "the step's inputs and weights are independent tensors"
)]
pub(crate) fn delta_step(
    mixed: BTensor<2>,
    z: BTensor<2>,
    ba: BTensor<2>,
    conv_state: BTensor<2>,
    conv_w: BTensor<2>,
    s_in: BTensor<3>,
    a: BTensor<1>,
    dt_bias: BTensor<1>,
    norm: BTensor<1>,
    call: DeltaCall,
) -> (BTensor<2>, BTensor<3>, BTensor<2>) {
    assert!(
        call.head_k_dim <= MAX_HEAD_DIM && call.head_v_dim <= MAX_HEAD_DIM,
        "head dims {} and {} (at most {MAX_HEAD_DIM})",
        call.head_k_dim,
        call.head_v_dim
    );
    assert!(call.n_v_heads <= 65535 && call.conv_kernel >= 1);
    assert_eq!(mixed.dims(), [call.tokens, call.conv_dim()], "mixed");
    assert_eq!(z.dims(), [call.tokens, call.value_dim()], "z");
    assert_eq!(ba.dims(), [call.tokens, 2 * call.n_v_heads], "ba");
    let (y, s, conv) = <Dispatch as DeltaKernels>::delta_step(
        mixed.into_dispatch(),
        z.into_dispatch(),
        ba.into_dispatch(),
        conv_state.into_dispatch(),
        conv_w.into_dispatch(),
        s_in.into_dispatch(),
        a.into_dispatch(),
        dt_bias.into_dispatch(),
        norm.into_dispatch(),
        call,
    );
    (
        BTensor::from_dispatch(y),
        BTensor::from_dispatch(s),
        BTensor::from_dispatch(conv),
    )
}
