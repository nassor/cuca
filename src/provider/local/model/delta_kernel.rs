//! The gated delta-net step of the GPU engine as one CubeCL kernel: the
//! causal convolution and SiLU of the projected `[q | k | v]` rows, the L2
//! normalisation of the queries and keys, `beta` and the decay from the
//! `[beta | alpha]` projection, the delta rule over every token of the call,
//! and the gated RMS norm of the output (`silu(z)`, or `sigmoid(z)` with
//! [`DeltaSpec::sigmoid_gate`](super::params::DeltaSpec)). The arithmetic is
//! [`super::delta`]'s; see there for the algorithm.
//!
//! One cube per value head `h` runs every token of one sequence in order,
//! with `units` units per state column group (`head_v_dim` rounded up to a
//! power of two) times up to four row parts: unit `(part, u)` holds rows
//! `part * head_k_dim / parts..` of column `u` of the head's `[head_k_dim,
//! head_v_dim]` state in registers for the whole call (the state is read
//! once and written once, not once per token and pass), and the units of
//! part 0 run the convolution of query and key channel `u` of key head `h
//! % n_k_heads` and of value channel `u` of the head. The products of a
//! column with the key and the query are summed per part, then over the
//! parts in order; the other reductions (the two L2 norms, the output RMS)
//! go through a shared-memory tree of fixed shape, so a sequence's result
//! does not depend on the batch it travels in. The results agree with the
//! host engine to float rounding, not bit for bit (other summation order).
//!
//! Before it, a decode step of the layer queued about twenty tensor
//! operations, each a launch the host pays for; now it is one. A pass of
//! several sequences of at most [`SCAN_ROWS`] rows each (a batched decode
//! step, batched verification calls) is one launch for all of them too
//! ([`delta_step_seqs`]): cube `(h, seq)`, a table of each sequence's first
//! row and row count, the states and histories stacked in row order. Each
//! sequence's result is the same bits as a launch of its own.
//!
//! A call of more than [`SCAN_ROWS`] rows (a prefill chunk) takes three
//! launches instead, so that only the recurrence itself runs token after
//! token: [`delta_prep_kernel`] convolves, norms and gates every token at
//! once, [`delta_scan_kernel`] runs the delta rule with each state column
//! split over [`SCAN_PARTS`] lanes of one plane (a slice of its rows per
//! lane in registers, no barrier per token), and [`delta_out_kernel`] applies
//! the gated RMS norm to every token at once. The expressions and the
//! reduction trees are the one-launch kernel's; only a column's sums over its
//! rows meet in another order, so the two agree to float rounding.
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
use burn::backend::{backend_extension, tensor::FloatTensor, tensor::IntTensor};
use burn::cubecl::CubeDim;
use burn::cubecl::prelude::*;
use burn::tensor::Shape;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};

use super::gpu::f32_tensor;

/// Widest key or value head the kernel takes: one unit per state column,
/// and 256 units per cube fit every backend this crate targets.
pub(crate) const MAX_HEAD_DIM: usize = 256;

/// The constants of one call: the tokens of its sequences and the layer's
/// shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DeltaCall {
    /// Rows of the call, all its sequences'.
    pub(crate) tokens: usize,
    /// Sequences of the call (see [`delta_step_seqs`]); 1 for
    /// [`delta_step`].
    pub(crate) seqs: usize,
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
    /// The parts the rows of a state column are split into: one unit per
    /// part and column, a cube of at most [`MAX_UNITS`] units.
    fn parts(&self) -> usize {
        let mut parts = 1;
        while parts < MAX_PARTS
            && self.units() * parts * 2 <= MAX_UNITS
            && self.head_k_dim.is_multiple_of(parts * 2)
        {
            parts *= 2;
        }
        parts
    }
}

/// Most parts a state column's rows are split into.
const MAX_PARTS: usize = 4;

/// Most units of one cube on every backend this crate targets.
const MAX_UNITS: usize = 1024;

// ---------------------------------------------------------------- kernel

#[cube]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

/// Cube `(h, seq)` = value head `h` of sequence `seq` (see the module
/// docs): with `multi`, sequence `seq` is the `seqs[2 seq + 1]` rows from
/// row `seqs[2 seq]` of `mixed`, `z`, `ba` and `y`, and its history and
/// state are the `seq`th of `conv_state`/`conv_out` and `s_in`/`s_out`
/// (stacked along the first axis); else the one sequence is every row.
/// A sequence's arithmetic is the same whatever sequences share the launch.
/// `mixed` `[t, conv_dim]` and `z` `[t, value_dim]` are read with their row strides
/// (`mixed_stride`, `z_stride`, `ba_stride`: they may be column ranges of
/// one merged projection), `ba` is `[t, 2 * n_v]` (`beta` columns, then
/// `alpha`), `conv_state` `[taps - 1, conv_dim]`, `conv_w` `[taps,
/// conv_dim]`, `s_in` `[n_v, dk, dv]`, `a`, `dt_bias` `[n_v]`, `norm`
/// `[dv]`. Writes `y` `[t, value_dim]`, `s_out` `[n_v, dk, dv]` and
/// `conv_out` `[taps - 1, conv_dim]`.
///
/// The cube has `units * parts` units: unit `tid` owns rows `part *
/// (dk / parts)..` of column `tid % units` of the state (`part = tid /
/// units`), held in registers for the whole call (read once, written once).
/// The first `units` units also run the convolution and the reductions.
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
    seqs: &Tensor<u32>,
    y: &mut Tensor<f32>,
    s_out: &mut Tensor<f32>,
    conv_out: &mut Tensor<f32>,
    tokens: u32,
    channels: u32,
    mixed_stride: u32,
    z_stride: u32,
    ba_stride: u32,
    nk: u32,
    nv: u32,
    eps: f32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] taps: usize,
    #[comptime] units: usize,
    #[comptime] steps: usize,
    #[comptime] parts: usize,
    #[comptime] sigmoid_gate: bool,
    #[comptime] multi: bool,
) {
    let rows = comptime![dk / parts];
    let h = CUBE_POS_X as usize;
    let seq = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let u = tid % units;
    let part = tid / units;
    let lead = part == 0usize;
    let nkk = usize::cast_from(nk);
    let nvv = usize::cast_from(nv);
    let mut off = 0usize;
    let mut tt = usize::cast_from(tokens);
    if comptime![multi] {
        off = usize::cast_from(seqs[2usize * seq]);
        tt = usize::cast_from(seqs[2usize * seq + 1usize]);
    }
    let cc = usize::cast_from(channels);
    let ms = usize::cast_from(mixed_stride);
    let zs = usize::cast_from(z_stride);
    let j = h % nkk;
    let kd = nkk * dk;
    let hist = taps - 1usize;
    // The sequence's history and its rows of `mixed`.
    let cs = seq * hist * cc;
    let mo = off * ms;
    let zero = eps - eps;
    let c_q = j * dk + u;
    let c_k = kd + j * dk + u;
    let c_v = 2usize * kd + h * dv + u;
    let s_base = (seq * nvv + h) * dk * dv;
    let r0 = part * rows;
    let mut red = Shared::<[f32]>::new_slice(2usize * units);
    let mut qk = Shared::<[f32]>::new_slice(2usize * dk);
    // Per column: the partial sums of the parts, then the value and the
    // delta of the column.
    let mut partial = Shared::<[f32]>::new_slice(parts * units);
    let mut col = Shared::<[f32]>::new_slice(units);

    let mut st = Array::<f32>::new(rows);
    if u < dv {
        #[unroll]
        for i in 0..rows {
            st[i] = s_in[s_base + (r0 + i) * dv + u];
        }
    }

    for ti in 0..tt {
        // The convolution over the history and the call's rows, then SiLU.
        let mut cq = zero;
        let mut ck = zero;
        let mut cv = zero;
        if lead {
            #[unroll]
            for kk in 0..taps {
                let r = ti + kk;
                if u < dk {
                    let xq = if r < hist {
                        conv_state[cs + r * cc + c_q]
                    } else {
                        mixed[mo + (r - hist) * ms + c_q]
                    };
                    let xk = if r < hist {
                        conv_state[cs + r * cc + c_k]
                    } else {
                        mixed[mo + (r - hist) * ms + c_k]
                    };
                    cq += conv_w[kk * cc + c_q] * xq;
                    ck += conv_w[kk * cc + c_k] * xk;
                }
                if u < dv {
                    let xv = if r < hist {
                        conv_state[cs + r * cc + c_v]
                    } else {
                        mixed[mo + (r - hist) * ms + c_v]
                    };
                    cv += conv_w[kk * cc + c_v] * xv;
                }
            }
        }
        let q = cq * sigmoid(cq);
        let k = ck * sigmoid(ck);
        let v = cv * sigmoid(cv);

        // L2 norms of the query and the key head.
        if lead {
            if u < dk {
                red[u] = q * q;
                red[units + u] = k * k;
            } else {
                red[u] = zero;
                red[units + u] = zero;
            }
        }
        sync_cube();
        let mut st1 = (u - u) + units / 2usize;
        for _ in 0..steps {
            if lead && u < st1 {
                red[u] = red[u] + red[u + st1];
                red[units + u] = red[units + u] + red[units + u + st1];
            }
            sync_cube();
            st1 = st1 / 2usize;
        }
        let q_inv = 1.0f32 / (red[0] + 1.0e-6f32).sqrt();
        let k_inv = 1.0f32 / (red[units] + 1.0e-6f32).sqrt();
        sync_cube();
        if lead {
            if u < dk {
                qk[u] = q * q_inv * (1.0f32 / f32::cast_from(dk).sqrt());
                qk[dk + u] = k * k_inv;
            }
            col[u] = v;
        }
        sync_cube();

        // beta and the decay of this head.
        let row = (off + ti) * usize::cast_from(ba_stride);
        let beta = sigmoid(ba[row + h]);
        let pre = ba[row + nvv + h] + dt_bias[h];
        let mut soft = pre;
        if pre <= 20.0f32 {
            soft = (1.0f32 + pre.exp()).ln();
        }
        let g = (soft * a[h]).exp();

        // The delta rule on this unit's rows of column `u`: the decayed
        // state's product with the key, summed over the parts in order.
        let mut kv = zero;
        if u < dv {
            #[unroll]
            for i in 0..rows {
                let s = st[i] * g;
                st[i] = s;
                kv += s * qk[dk + r0 + i];
            }
        }
        partial[part * units + u] = kv;
        sync_cube();
        if lead && u < dv {
            let mut total = partial[u];
            #[unroll]
            for p in 1..parts {
                total += partial[p * units + u];
            }
            col[u] = (col[u] - total) * beta;
        }
        sync_cube();
        let mut o = zero;
        if u < dv {
            let delta = col[u];
            #[unroll]
            for i in 0..rows {
                let s = st[i] + qk[dk + r0 + i] * delta;
                st[i] = s;
                o += s * qk[r0 + i];
            }
        }
        partial[part * units + u] = o;
        sync_cube();
        if lead {
            let mut total = partial[u];
            #[unroll]
            for p in 1..parts {
                total += partial[p * units + u];
            }
            o = total;
        }

        // The gated RMS norm of the head's output.
        if lead {
            if u < dv {
                red[u] = o * o;
            } else {
                red[u] = zero;
            }
        }
        sync_cube();
        let mut st2 = (u - u) + units / 2usize;
        for _ in 0..steps {
            if lead && u < st2 {
                red[u] = red[u] + red[u + st2];
            }
            sync_cube();
            st2 = st2 / 2usize;
        }
        let inv = 1.0f32 / (red[0] / f32::cast_from(dv) + eps).sqrt();
        if lead && u < dv {
            let zz = z[(off + ti) * zs + h * dv + u];
            let mut gate = zz * sigmoid(zz);
            if sigmoid_gate {
                gate = sigmoid(zz);
            }
            y[(off + ti) * nvv * dv + h * dv + u] = o * inv * norm[u] * gate;
        }
        sync_cube();
    }

    if u < dv {
        #[unroll]
        for i in 0..rows {
            s_out[s_base + (r0 + i) * dv + u] = st[i];
        }
    }

    // The new history: the last `taps - 1` rows of `conv_state ++ mixed`.
    if lead {
        for r in 0..hist {
            let p = tt + r;
            if h < nkk && u < dk {
                let xq = if p < hist {
                    conv_state[cs + p * cc + c_q]
                } else {
                    mixed[mo + (p - hist) * ms + c_q]
                };
                let xk = if p < hist {
                    conv_state[cs + p * cc + c_k]
                } else {
                    mixed[mo + (p - hist) * ms + c_k]
                };
                conv_out[cs + r * cc + c_q] = xq;
                conv_out[cs + r * cc + c_k] = xk;
            }
            if u < dv {
                let xv = if p < hist {
                    conv_state[cs + p * cc + c_v]
                } else {
                    mixed[mo + (p - hist) * ms + c_v]
                };
                conv_out[cs + r * cc + c_v] = xv;
            }
        }
    }
}

/// Calls of more rows than this take the three launches of a prefill
/// ([`delta_prep_kernel`], [`delta_scan_kernel`], [`delta_out_kernel`]).
pub(crate) const SCAN_ROWS: usize = 64;

/// State columns of a cube of [`delta_scan_kernel`].
const SCAN_COLS: usize = 16;

/// Interleaved partial sums of a thread's rows in [`delta_scan_kernel`].
const SCAN_CHAINS: usize = 4;

/// Threads of a state column in [`delta_scan_kernel`] (consecutive lanes of
/// one plane; their partial sums meet through two lane shuffles).
const SCAN_PARTS: usize = 2;

/// Tokens whose inputs a cube of [`delta_scan_kernel`] stages in shared
/// memory at a time.
const SCAN_TOKENS: usize = 8;

/// The convolution of channel `c` at token `ti` over the history and the
/// call's rows (the history is `taps - 1` rows).
#[cube]
fn conv_at(
    mixed: &Tensor<f32>,
    conv_state: &Tensor<f32>,
    conv_w: &Tensor<f32>,
    ti: usize,
    c: usize,
    cc: usize,
    ms: usize,
    #[comptime] taps: usize,
) -> f32 {
    let hist = taps - 1usize;
    let mut acc = f32::cast_from(c - c);
    #[unroll]
    for kk in 0..taps {
        let r = ti + kk;
        let x = if r < hist {
            conv_state[r * cc + c]
        } else {
            mixed[(r - hist) * ms + c]
        };
        acc += conv_w[kk * cc + c] * x;
    }
    acc
}

/// The sum of `red[..units]` (and of `red[units..2 * units]` when `two`)
/// through the tree of [`delta_step_kernel`], left in `red[0]` (and
/// `red[units]`).
#[cube]
fn tree_sum(
    red: &mut Shared<[f32]>,
    #[comptime] units: usize,
    #[comptime] steps: usize,
    #[comptime] two: bool,
) {
    let u = UNIT_POS_X as usize;
    let mut st = (u - u) + units / 2usize;
    for _ in 0..steps {
        if u < st {
            red[u] = red[u] + red[u + st];
            if comptime![two] {
                red[units + u] = red[units + u] + red[units + u + st];
            }
        }
        sync_cube();
        st = st / 2usize;
    }
}

/// The per-token inputs of the delta rule for a prefill, every token at
/// once: cube `(ti, g)` is token `ti` and key head `g` (`g < nk`: the
/// convolved queries and keys, L2-normed, the queries scaled by `1 /
/// sqrt(dk)`, into `qk [t, 2 * nk * dk]`) or value head `g - nk` (the
/// convolved values into `vv [t, nv * dv]`, `beta` and the decay into `bg
/// [t, 2 * nv]`). The cubes of the last `taps - 1` tokens also write their
/// channels' raw rows, the new history, into `conv_out`. The arithmetic and
/// the reduction trees are [`delta_step_kernel`]'s.
#[cube(launch)]
fn delta_prep_kernel(
    mixed: &Tensor<f32>,
    ba: &Tensor<f32>,
    conv_state: &Tensor<f32>,
    conv_w: &Tensor<f32>,
    a: &Tensor<f32>,
    dt_bias: &Tensor<f32>,
    qk: &mut Tensor<f32>,
    vv: &mut Tensor<f32>,
    bg: &mut Tensor<f32>,
    conv_out: &mut Tensor<f32>,
    tokens: u32,
    channels: u32,
    mixed_stride: u32,
    ba_stride: u32,
    nk: u32,
    nv: u32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
    #[comptime] taps: usize,
    #[comptime] units: usize,
    #[comptime] steps: usize,
) {
    let ti = CUBE_POS_X as usize;
    let g = CUBE_POS_Y as usize;
    let u = UNIT_POS_X as usize;
    let nkk = usize::cast_from(nk);
    let nvv = usize::cast_from(nv);
    let tt = usize::cast_from(tokens);
    let cc = usize::cast_from(channels);
    let ms = usize::cast_from(mixed_stride);
    let kd = nkk * dk;
    let hist = taps - 1usize;
    let mut red = Shared::<[f32]>::new_slice(2usize * units);
    if g < nkk {
        let c_q = g * dk + u;
        let c_k = kd + g * dk + u;
        let mut q = f32::cast_from(u - u);
        let mut k = q;
        if u < dk {
            let cq = conv_at(mixed, conv_state, conv_w, ti, c_q, cc, ms, taps);
            let ck = conv_at(mixed, conv_state, conv_w, ti, c_k, cc, ms, taps);
            q = cq * sigmoid(cq);
            k = ck * sigmoid(ck);
            if ti + hist >= tt {
                let r = ti + hist - tt;
                conv_out[r * cc + c_q] = mixed[ti * ms + c_q];
                conv_out[r * cc + c_k] = mixed[ti * ms + c_k];
            }
        }
        red[u] = q * q;
        red[units + u] = k * k;
        sync_cube();
        tree_sum(&mut red, units, steps, true);
        let q_inv = 1.0f32 / (red[0] + 1.0e-6f32).sqrt();
        let k_inv = 1.0f32 / (red[units] + 1.0e-6f32).sqrt();
        if u < dk {
            qk[ti * 2usize * kd + g * dk + u] = q * q_inv * (1.0f32 / f32::cast_from(dk).sqrt());
            qk[ti * 2usize * kd + kd + g * dk + u] = k * k_inv;
        }
    } else {
        let h = g - nkk;
        if u < dv {
            let c_v = 2usize * kd + h * dv + u;
            let cv = conv_at(mixed, conv_state, conv_w, ti, c_v, cc, ms, taps);
            vv[ti * nvv * dv + h * dv + u] = cv * sigmoid(cv);
            if ti + hist >= tt {
                conv_out[(ti + hist - tt) * cc + c_v] = mixed[ti * ms + c_v];
            }
        }
        if u == 0usize {
            let row = ti * usize::cast_from(ba_stride);
            let pre = ba[row + nvv + h] + dt_bias[h];
            let mut soft = pre;
            if pre <= 20.0f32 {
                soft = (1.0f32 + pre.exp()).ln();
            }
            bg[ti * 2usize * nvv + h] = sigmoid(ba[row + h]);
            bg[ti * 2usize * nvv + nvv + h] = (soft * a[h]).exp();
        }
    }
}

/// The delta rule over every token of a prefill: cube `(h, cg)` holds
/// columns `cg * SCAN_COLS..` of value head `h`'s state, one column per
/// [`SCAN_PARTS`] consecutive threads, each holding a slice of the
/// column's rows in registers. It runs the tokens in order with no barrier:
/// a column's products with the key and the query are summed over each
/// thread's rows in order, then over the threads of the column by lane
/// shuffles in a fixed order. The keys, queries, values, `beta` and decays
/// of [`SCAN_TOKENS`] tokens at a time come through shared memory, read
/// with all their loads in flight before the tokens run. Writes the raw
/// outputs `o [t, nv * dv]` and the new state.
#[cube(launch)]
fn delta_scan_kernel(
    qk: &Tensor<f32>,
    vv: &Tensor<f32>,
    bg: &Tensor<f32>,
    s_in: &Tensor<f32>,
    o: &mut Tensor<f32>,
    s_out: &mut Tensor<f32>,
    tokens: u32,
    nk: u32,
    nv: u32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
) {
    let rows = comptime![dk / SCAN_PARTS];
    let threads = comptime![SCAN_COLS * SCAN_PARTS];
    let h = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let part = tid % SCAN_PARTS;
    let u = CUBE_POS_Y as usize * SCAN_COLS + tid / SCAN_PARTS;
    let r0 = part * rows;
    let nkk = usize::cast_from(nk);
    let nvv = usize::cast_from(nv);
    let tt = usize::cast_from(tokens);
    let kd = nkk * dk;
    let j = h % nkk;
    let s_base = h * dk * dv;
    let live = u < dv;
    let mut stage = Shared::<[f32]>::new_slice(SCAN_TOKENS * 2usize * dk);
    let mut vals = Shared::<[f32]>::new_slice(SCAN_TOKENS * SCAN_COLS);
    let mut gates = Shared::<[f32]>::new_slice(SCAN_TOKENS * 2usize);
    let mut st = Array::<f32>::new(rows);
    #[unroll]
    for i in 0..rows {
        st[i] = f32::cast_from(u - u);
        if live {
            st[i] = s_in[s_base + (r0 + i) * dv + u];
        }
    }
    for t0 in range_stepped(0usize, tt, SCAN_TOKENS) {
        // The block's keys then queries, values and gates, with unguarded
        // loads (a row past the call repeats its last row and is never
        // read) so that every load of the block is in flight at once.
        #[unroll]
        for jj in 0..SCAN_TOKENS * 2usize * dk / threads {
            let e = tid + jj * threads;
            let ti = min(t0 + e / (2usize * dk), tt - 1usize);
            let w = e % (2usize * dk);
            let col = select(w < dk, kd + j * dk + w, j * dk + w - dk);
            stage[e] = qk[ti * 2usize * kd + col];
        }
        #[unroll]
        for jj in 0..comptime![(SCAN_TOKENS * SCAN_COLS).div_ceil(threads)] {
            let e = min(tid + jj * threads, SCAN_TOKENS * SCAN_COLS - 1usize);
            let ti = min(t0 + e / SCAN_COLS, tt - 1usize);
            let c = min(CUBE_POS_Y as usize * SCAN_COLS + e % SCAN_COLS, dv - 1usize);
            vals[e] = vv[ti * nvv * dv + h * dv + c];
        }
        if tid < SCAN_TOKENS * 2usize {
            let ti = min(t0 + tid / 2usize, tt - 1usize);
            gates[tid] = bg[ti * 2usize * nvv + (tid % 2usize) * nvv + h];
        }
        sync_cube();
        for tok in 0..SCAN_TOKENS {
            let ti = t0 + tok;
            if ti < tt {
                let beta = gates[2usize * tok];
                let g = gates[2usize * tok + 1usize];
                let at = tok * 2usize * dk + r0;
                // A thread's sums in SCAN_CHAINS interleaved partials (short
                // dependency chains), added in order.
                let mut acc = Array::<f32>::new(SCAN_CHAINS);
                #[unroll]
                for c in 0..SCAN_CHAINS {
                    acc[c] = f32::cast_from(u - u);
                }
                #[unroll]
                for i in 0..rows {
                    let s = st[i] * g;
                    st[i] = s;
                    acc[i % SCAN_CHAINS] += s * stage[at + i];
                }
                let mut kv = acc[0];
                #[unroll]
                for c in 1..SCAN_CHAINS {
                    kv += acc[c];
                }
                #[unroll]
                for b in 0..comptime![SCAN_PARTS.trailing_zeros()] {
                    kv += plane_shuffle_xor(kv, comptime![1u32 << b]);
                }
                let mut v = kv - kv;
                if live {
                    v = vals[tok * SCAN_COLS + tid / SCAN_PARTS];
                }
                let delta = (v - kv) * beta;
                #[unroll]
                for c in 0..SCAN_CHAINS {
                    acc[c] = kv - kv;
                }
                #[unroll]
                for i in 0..rows {
                    let s = st[i] + stage[at + i] * delta;
                    st[i] = s;
                    acc[i % SCAN_CHAINS] += s * stage[at + dk + i];
                }
                let mut out = acc[0];
                #[unroll]
                for c in 1..SCAN_CHAINS {
                    out += acc[c];
                }
                #[unroll]
                for b in 0..comptime![SCAN_PARTS.trailing_zeros()] {
                    out += plane_shuffle_xor(out, comptime![1u32 << b]);
                }
                if live && part == 0usize {
                    o[ti * nvv * dv + h * dv + u] = out;
                }
            }
        }
        sync_cube();
    }
    if live {
        #[unroll]
        for i in 0..rows {
            s_out[s_base + (r0 + i) * dv + u] = st[i];
        }
    }
}

/// The gated RMS norm of every token's head outputs: cube `(ti, h)`, the
/// tree of [`delta_step_kernel`].
#[cube(launch)]
fn delta_out_kernel(
    o: &Tensor<f32>,
    z: &Tensor<f32>,
    norm: &Tensor<f32>,
    y: &mut Tensor<f32>,
    z_stride: u32,
    nv: u32,
    eps: f32,
    #[comptime] dv: usize,
    #[comptime] units: usize,
    #[comptime] steps: usize,
    #[comptime] sigmoid_gate: bool,
) {
    let ti = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let u = UNIT_POS_X as usize;
    let at = ti * usize::cast_from(nv) * dv + h * dv + u;
    let mut red = Shared::<[f32]>::new_slice(units);
    let mut v = eps - eps;
    if u < dv {
        v = o[at];
    }
    red[u] = v * v;
    sync_cube();
    tree_sum(&mut red, units, steps, false);
    let inv = 1.0f32 / (red[0] / f32::cast_from(dv) + eps).sqrt();
    if u < dv {
        let zz = z[ti * usize::cast_from(z_stride) + h * dv + u];
        let mut gate = zz * sigmoid(zz);
        if sigmoid_gate {
            gate = sigmoid(zz);
        }
        y[at] = v * inv * norm[u] * gate;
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

    /// [`DeltaKernels::delta_step`] of `call.seqs` sequences at once, each
    /// at most [`SCAN_ROWS`] rows: `seqs` holds each one's first row and
    /// row count; the histories `[seqs * (taps - 1), conv_dim]` and states
    /// `[seqs * n_v, dk, dv]` are stacked in the same order, and so are the
    /// new ones.
    #[fusion(meta = |mixed, _z, _ba, _conv_state, _conv_w, _s_in, _a, _dt_bias, _norm, _seqs, call| (
        TensorSpec::new(Shape::new([call.tokens, call.value_dim()]), mixed.dtype),
        TensorSpec::new(Shape::new([call.seqs * call.n_v_heads, call.head_k_dim, call.head_v_dim]), mixed.dtype),
        TensorSpec::new(Shape::new([call.seqs * (call.conv_kernel - 1), call.conv_dim()]), mixed.dtype),
    ))]
    fn delta_step_seqs(
        mixed: FloatTensor<Self>,
        z: FloatTensor<Self>,
        ba: FloatTensor<Self>,
        conv_state: FloatTensor<Self>,
        conv_w: FloatTensor<Self>,
        s_in: FloatTensor<Self>,
        a: FloatTensor<Self>,
        dt_bias: FloatTensor<Self>,
        norm: FloatTensor<Self>,
        seqs: IntTensor<Self>,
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
        let (ba, ba_stride) = rows_of(ba);
        let conv_state = into_contiguous(conv_state);
        let conv_w = into_contiguous(conv_w);
        let s_in = into_contiguous(s_in);
        let a = into_contiguous(a);
        let dt_bias = into_contiguous(dt_bias);
        let norm = into_contiguous(norm);
        let (dk, dv) = (call.head_k_dim, call.head_v_dim);
        let units = call.units();
        let parts = call.parts();
        let y = f32_tensor(&mixed, Shape::new([call.tokens, call.value_dim()]));
        let s_out = f32_tensor(&mixed, Shape::new([call.n_v_heads, dk, dv]));
        let conv_out = f32_tensor(&mixed, Shape::new([call.conv_kernel - 1, call.conv_dim()]));
        let client = mixed.client.clone();
        if call.tokens > SCAN_ROWS {
            let t = call.tokens;
            let qk = f32_tensor(&mixed, Shape::new([t, 2 * call.key_dim()]));
            let vv = f32_tensor(&mixed, Shape::new([t, call.value_dim()]));
            let bg = f32_tensor(&mixed, Shape::new([t, 2 * call.n_v_heads]));
            let o = f32_tensor(&mixed, Shape::new([t, call.value_dim()]));
            delta_prep_kernel::launch(
                &client,
                CubeCount::Static(t as u32, (call.n_k_heads + call.n_v_heads) as u32, 1),
                CubeDim::new_1d(units as u32),
                mixed.into_tensor_arg(),
                ba.into_tensor_arg(),
                conv_state.into_tensor_arg(),
                conv_w.into_tensor_arg(),
                a.into_tensor_arg(),
                dt_bias.into_tensor_arg(),
                qk.clone().into_tensor_arg(),
                vv.clone().into_tensor_arg(),
                bg.clone().into_tensor_arg(),
                conv_out.clone().into_tensor_arg(),
                t as u32,
                call.conv_dim() as u32,
                mixed_stride as u32,
                ba_stride as u32,
                call.n_k_heads as u32,
                call.n_v_heads as u32,
                dk,
                dv,
                call.conv_kernel,
                units,
                units.trailing_zeros() as usize,
            );
            delta_scan_kernel::launch(
                &client,
                CubeCount::Static(call.n_v_heads as u32, dv.div_ceil(SCAN_COLS) as u32, 1),
                CubeDim::new_1d((SCAN_COLS * SCAN_PARTS) as u32),
                qk.into_tensor_arg(),
                vv.into_tensor_arg(),
                bg.into_tensor_arg(),
                s_in.into_tensor_arg(),
                o.clone().into_tensor_arg(),
                s_out.clone().into_tensor_arg(),
                t as u32,
                call.n_k_heads as u32,
                call.n_v_heads as u32,
                dk,
                dv,
            );
            delta_out_kernel::launch(
                &client,
                CubeCount::Static(t as u32, call.n_v_heads as u32, 1),
                CubeDim::new_1d(units as u32),
                o.into_tensor_arg(),
                z.into_tensor_arg(),
                norm.into_tensor_arg(),
                y.clone().into_tensor_arg(),
                z_stride as u32,
                call.n_v_heads as u32,
                call.eps,
                dv,
                units,
                units.trailing_zeros() as usize,
                call.sigmoid_gate,
            );
            return (y, s_out, conv_out);
        }
        // The one sequence reads no row table: `norm` stands in for it.
        let seqs = norm.clone();
        delta_step_kernel::launch(
            &client,
            CubeCount::Static(call.n_v_heads as u32, 1, 1),
            CubeDim::new_1d((units * parts) as u32),
            mixed.into_tensor_arg(),
            z.into_tensor_arg(),
            ba.into_tensor_arg(),
            conv_state.into_tensor_arg(),
            conv_w.into_tensor_arg(),
            s_in.into_tensor_arg(),
            a.into_tensor_arg(),
            dt_bias.into_tensor_arg(),
            norm.into_tensor_arg(),
            seqs.into_tensor_arg(),
            y.clone().into_tensor_arg(),
            s_out.clone().into_tensor_arg(),
            conv_out.clone().into_tensor_arg(),
            call.tokens as u32,
            call.conv_dim() as u32,
            mixed_stride as u32,
            z_stride as u32,
            ba_stride as u32,
            call.n_k_heads as u32,
            call.n_v_heads as u32,
            call.eps,
            dk,
            dv,
            call.conv_kernel,
            units,
            units.trailing_zeros() as usize,
            parts,
            call.sigmoid_gate,
            false,
        );
        (y, s_out, conv_out)
    }

    fn delta_step_seqs(
        mixed: CubeTensor,
        z: CubeTensor,
        ba: CubeTensor,
        conv_state: CubeTensor,
        conv_w: CubeTensor,
        s_in: CubeTensor,
        a: CubeTensor,
        dt_bias: CubeTensor,
        norm: CubeTensor,
        seqs: CubeTensor,
        call: DeltaCall,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let (mixed, mixed_stride) = rows_of(mixed);
        let (z, z_stride) = rows_of(z);
        let (ba, ba_stride) = rows_of(ba);
        let conv_state = into_contiguous(conv_state);
        let conv_w = into_contiguous(conv_w);
        let s_in = into_contiguous(s_in);
        let a = into_contiguous(a);
        let dt_bias = into_contiguous(dt_bias);
        let norm = into_contiguous(norm);
        let seqs = into_contiguous(seqs);
        let (dk, dv) = (call.head_k_dim, call.head_v_dim);
        let units = call.units();
        let parts = call.parts();
        let n = call.seqs;
        let y = f32_tensor(&mixed, Shape::new([call.tokens, call.value_dim()]));
        let s_out = f32_tensor(&mixed, Shape::new([n * call.n_v_heads, dk, dv]));
        let conv_out = f32_tensor(
            &mixed,
            Shape::new([n * (call.conv_kernel - 1), call.conv_dim()]),
        );
        let client = mixed.client.clone();
        delta_step_kernel::launch(
            &client,
            CubeCount::Static(call.n_v_heads as u32, n as u32, 1),
            CubeDim::new_1d((units * parts) as u32),
            mixed.into_tensor_arg(),
            z.into_tensor_arg(),
            ba.into_tensor_arg(),
            conv_state.into_tensor_arg(),
            conv_w.into_tensor_arg(),
            s_in.into_tensor_arg(),
            a.into_tensor_arg(),
            dt_bias.into_tensor_arg(),
            norm.into_tensor_arg(),
            seqs.into_tensor_arg(),
            y.clone().into_tensor_arg(),
            s_out.clone().into_tensor_arg(),
            conv_out.clone().into_tensor_arg(),
            call.tokens as u32,
            call.conv_dim() as u32,
            mixed_stride as u32,
            z_stride as u32,
            ba_stride as u32,
            call.n_k_heads as u32,
            call.n_v_heads as u32,
            call.eps,
            dk,
            dv,
            call.conv_kernel,
            units,
            units.trailing_zeros() as usize,
            parts,
            call.sigmoid_gate,
            true,
        );
        (y, s_out, conv_out)
    }
}

// ---------------------------------------------------------- tensor wrapper

use burn::backend::Dispatch;
use burn::tensor::{Int, Tensor as BTensor};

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

/// [`DeltaKernels::delta_step_seqs`] on tensors: `seqs` `[2 * call.seqs]`
/// holds each sequence's first row among the rows of `mixed`, `z`, `ba`
/// and its row count (at most [`SCAN_ROWS`]); `conv_state` `[call.seqs *
/// (taps - 1), conv_dim]` and `s_in` `[call.seqs * n_v, dk, dv]` stack the
/// sequences' histories and states in that order. Returns the outputs of
/// every row, the new states and the new histories, stacked the same way;
/// each sequence's are [`delta_step`]'s of its rows alone, bit for bit.
#[expect(
    clippy::too_many_arguments,
    reason = "the step's inputs and weights are independent tensors"
)]
pub(crate) fn delta_step_seqs(
    mixed: BTensor<2>,
    z: BTensor<2>,
    ba: BTensor<2>,
    conv_state: BTensor<2>,
    conv_w: BTensor<2>,
    s_in: BTensor<3>,
    a: BTensor<1>,
    dt_bias: BTensor<1>,
    norm: BTensor<1>,
    seqs: BTensor<1, Int>,
    call: DeltaCall,
) -> (BTensor<2>, BTensor<3>, BTensor<2>) {
    assert!(
        call.head_k_dim <= MAX_HEAD_DIM && call.head_v_dim <= MAX_HEAD_DIM,
        "head dims {} and {} (at most {MAX_HEAD_DIM})",
        call.head_k_dim,
        call.head_v_dim
    );
    assert!(call.n_v_heads <= 65535 && call.conv_kernel >= 1 && call.seqs <= 65535);
    assert_eq!(seqs.dims(), [2 * call.seqs], "seqs");
    assert_eq!(mixed.dims(), [call.tokens, call.conv_dim()], "mixed");
    let (y, s, conv) = <Dispatch as DeltaKernels>::delta_step_seqs(
        mixed.into_dispatch(),
        z.into_dispatch(),
        ba.into_dispatch(),
        conv_state.into_dispatch(),
        conv_w.into_dispatch(),
        s_in.into_dispatch(),
        a.into_dispatch(),
        dt_bias.into_dispatch(),
        norm.into_dispatch(),
        seqs.into_dispatch(),
        call,
    );
    (
        BTensor::from_dispatch(y),
        BTensor::from_dispatch(s),
        BTensor::from_dispatch(conv),
    )
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Tensor, TensorData};

    use super::*;
    use crate::provider::local::model::gpu::{kernel_test_device, read_f32};

    /// `n` values in `[-amp, amp)` from a fixed generator.
    fn values(n: usize, seed: u64, amp: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0 * amp
            })
            .collect()
    }

    /// A prefill call of many rows (the three launches) against the same
    /// rows in calls of at most [`SCAN_ROWS`] rows (the one-launch kernel,
    /// state and history carried over): outputs, state and history agree
    /// to float rounding.
    #[test]
    fn a_long_call_matches_short_calls() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let call = |tokens| DeltaCall {
            tokens,
            seqs: 1,
            n_k_heads: 2,
            n_v_heads: 4,
            head_k_dim: 128,
            head_v_dim: 128,
            conv_kernel: 4,
            eps: 1e-6,
            sigmoid_gate: false,
        };
        let t = 2 * SCAN_ROWS + 37;
        let c = call(t);
        let tensor2 = |v: Vec<f32>, shape: [usize; 2]| {
            Tensor::<2>::from_data(TensorData::new(v, shape), &device)
        };
        let tensor1 = |v: Vec<f32>| {
            let n = v.len();
            Tensor::<1>::from_data(TensorData::new(v, [n]), &device)
        };
        let (cd, vd, nv, dk, dv) = (c.conv_dim(), c.value_dim(), 4, 128, 128);
        let mixed = values(t * cd, 1, 1.0);
        let z = values(t * vd, 2, 1.0);
        let ba = values(t * 2 * nv, 3, 2.0);
        let conv_state = tensor2(values(3 * cd, 4, 1.0), [3, cd]);
        let conv_w = tensor2(values(4 * cd, 5, 0.5), [4, cd]);
        let s_in = Tensor::<3>::from_data(
            TensorData::new(values(nv * dk * dv, 6, 0.1), [nv, dk, dv]),
            &device,
        );
        let a = tensor1(values(nv, 7, 0.5).iter().map(|v| -v.abs() - 0.1).collect());
        let dt_bias = tensor1(values(nv, 8, 0.5));
        let norm = tensor1(values(dv, 9, 1.0));
        let run = |rows: std::ops::Range<usize>, conv: Tensor<2>, s: Tensor<3>| {
            let n = rows.len();
            delta_step(
                tensor2(mixed[rows.start * cd..rows.end * cd].to_vec(), [n, cd]),
                tensor2(z[rows.start * vd..rows.end * vd].to_vec(), [n, vd]),
                tensor2(
                    ba[rows.start * 2 * nv..rows.end * 2 * nv].to_vec(),
                    [n, 2 * nv],
                ),
                conv,
                conv_w.clone(),
                s,
                a.clone(),
                dt_bias.clone(),
                norm.clone(),
                call(n),
            )
        };
        let (y_long, s_long, conv_long) = run(0..t, conv_state.clone(), s_in.clone());
        let (mut conv, mut s) = (conv_state, s_in);
        let mut ys = Vec::new();
        for start in (0..t).step_by(SCAN_ROWS) {
            let (y, s2, c2) = run(start..(start + SCAN_ROWS).min(t), conv, s);
            ys.push(y);
            (conv, s) = (c2, s2);
        }
        let close = |a: Vec<f32>, b: Vec<f32>, what: &str| {
            let largest = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                assert!(
                    (x - y).abs() <= 1e-4 * (largest + y.abs()),
                    "{what} {i}: long {x} vs short {y} (largest {largest})"
                );
            }
        };
        close(
            read_f32(y_long, "y").unwrap(),
            read_f32(Tensor::cat(ys, 0), "y").unwrap(),
            "output",
        );
        close(
            read_f32(s_long.reshape([nv * dk * dv]), "s").unwrap(),
            read_f32(s.reshape([nv * dk * dv]), "s").unwrap(),
            "state",
        );
        assert_eq!(
            read_f32(conv_long.reshape([3 * cd]), "conv").unwrap(),
            read_f32(conv.reshape([3 * cd]), "conv").unwrap(),
            "history"
        );
    }

    /// Several sequences in one launch get, each, what a launch of its rows
    /// alone gets, bit for bit: outputs, state and history.
    #[test]
    fn sequences_in_one_launch_match_each_alone() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let lens = [1usize, 3, 5, 2];
        let total: usize = lens.iter().sum();
        let (nk, nv, dk, dv, taps) = (2usize, 4usize, 64usize, 64usize, 4usize);
        let call = |tokens, seqs| DeltaCall {
            tokens,
            seqs,
            n_k_heads: nk,
            n_v_heads: nv,
            head_k_dim: dk,
            head_v_dim: dv,
            conv_kernel: taps,
            eps: 1e-6,
            sigmoid_gate: false,
        };
        let c = call(total, lens.len());
        let (cd, vd, hist) = (c.conv_dim(), c.value_dim(), taps - 1);
        let tensor2 = |v: Vec<f32>, shape: [usize; 2]| {
            Tensor::<2>::from_data(TensorData::new(v, shape), &device)
        };
        let tensor1 = |v: Vec<f32>| {
            let n = v.len();
            Tensor::<1>::from_data(TensorData::new(v, [n]), &device)
        };
        let mixed = values(total * cd, 1, 1.0);
        let z = values(total * vd, 2, 1.0);
        let ba = values(total * 2 * nv, 3, 2.0);
        let convs = values(lens.len() * hist * cd, 4, 1.0);
        let states = values(lens.len() * nv * dk * dv, 6, 0.1);
        let conv_w = tensor2(values(taps * cd, 5, 0.5), [taps, cd]);
        let a = tensor1(values(nv, 7, 0.5).iter().map(|v| -v.abs() - 0.1).collect());
        let dt_bias = tensor1(values(nv, 8, 0.5));
        let norm = tensor1(values(dv, 9, 1.0));
        let mut table = Vec::new();
        let mut off = 0;
        for &n in &lens {
            table.extend([off as i32, n as i32]);
            off += n;
        }
        let n_seqs = lens.len();
        let (y, s, conv) = delta_step_seqs(
            tensor2(mixed.clone(), [total, cd]),
            tensor2(z.clone(), [total, vd]),
            tensor2(ba.clone(), [total, 2 * nv]),
            tensor2(convs.clone(), [n_seqs * hist, cd]),
            conv_w.clone(),
            Tensor::<3>::from_data(
                TensorData::new(states.clone(), [n_seqs * nv, dk, dv]),
                &device,
            ),
            a.clone(),
            dt_bias.clone(),
            norm.clone(),
            Tensor::<1, Int>::from_data(TensorData::new(table, [2 * n_seqs]), &device),
            c,
        );
        let y = read_f32(y, "y").unwrap();
        let s = read_f32(s.reshape([n_seqs * nv * dk * dv]), "s").unwrap();
        let conv = read_f32(conv.reshape([n_seqs * hist * cd]), "conv").unwrap();
        let mut off = 0;
        for (i, &n) in lens.iter().enumerate() {
            let rows = off..off + n;
            let (y1, s1, conv1) = delta_step(
                tensor2(mixed[rows.start * cd..rows.end * cd].to_vec(), [n, cd]),
                tensor2(z[rows.start * vd..rows.end * vd].to_vec(), [n, vd]),
                tensor2(
                    ba[rows.start * 2 * nv..rows.end * 2 * nv].to_vec(),
                    [n, 2 * nv],
                ),
                tensor2(
                    convs[i * hist * cd..(i + 1) * hist * cd].to_vec(),
                    [hist, cd],
                ),
                conv_w.clone(),
                Tensor::<3>::from_data(
                    TensorData::new(
                        states[i * nv * dk * dv..(i + 1) * nv * dk * dv].to_vec(),
                        [nv, dk, dv],
                    ),
                    &device,
                ),
                a.clone(),
                dt_bias.clone(),
                norm.clone(),
                call(n, 1),
            );
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&read_f32(y1, "y").unwrap()),
                bits(&y[rows.start * vd..rows.end * vd]),
                "outputs of sequence {i}"
            );
            assert_eq!(
                bits(&read_f32(s1.reshape([nv * dk * dv]), "s").unwrap()),
                bits(&s[i * nv * dk * dv..(i + 1) * nv * dk * dv]),
                "state of sequence {i}"
            );
            assert_eq!(
                bits(&read_f32(conv1.reshape([hist * cd]), "conv").unwrap()),
                bits(&conv[i * hist * cd..(i + 1) * hist * cd]),
                "history of sequence {i}"
            );
            off += n;
        }
    }
}
