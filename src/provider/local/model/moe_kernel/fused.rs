//! Fused decode kernels over the dense block layout ([`DenseLayout`]) and the
//! expert pools: each replaces a matrix-vector product and the elementwise
//! launches around it, which a decode step paid for at every layer.
//!
//! - [`FusedKernels::grouped_gemv`]: the matrix-vector product of a weight
//!   whose rows come in groups of `g` (`row = i + j * groups` for group `i`),
//!   finished in the same launch by one of four epilogues
//!   ([`GroupedMode`]): the low-rank gate and write-back weights of a gated
//!   residual site (`g = 1`, [`GroupedMode::SiteLo`]), the stream mix of a
//!   site's up projection (`g = S`, [`GroupedMode::Mix`]), the gated
//!   activation `act(gate) * up` of a gate/up pair (`g = 2`,
//!   [`GroupedMode::Glu`]) or `act(y) * aux` with a slice of an auxiliary
//!   row per input row (`g = 1`, [`GroupedMode::Mul`]: Gemma 4's per-layer
//!   input gate times the layer's per-layer embedding).
//! - [`FusedKernels::glu_gemv`]: the gated activation of a dense FFN's
//!   gate/up pair whose rows alternate (`[gate_0, up_0, gate_1, ...]`, the
//!   layout `gpu` repacks them into at load): a thread per row as in the
//!   dense kernel, so that the threads of a wavefront read one run of
//!   consecutive rows, and the gate row's thread writes `act(gate) * up`.
//! - [`FusedKernels::moe_down_sum`]: the down projections of a token's
//!   routed experts, scaled by their routing weights and summed in pair
//!   order, plus the shared expert's down projection scaled by its sigmoid
//!   gate, in one launch where four went before (the per-pair scratch, the
//!   sum, the shared product and its gating).
//!
//! The dot products are the dense and expert kernels' own ([`dense_dot`],
//! [`dot_row`]); a row's lanes meet in a tree of fixed shape whose lane count
//! depends on the weight's layout alone, so a row's result never depends on
//! the batch. A call of several input rows runs `grouped_gemv` and
//! `glu_gemv` token-blocked ([`grouped_gemv_tokens_kernel`],
//! [`glu_gemv_tokens_kernel`]): a thread reads each block once for up to
//! `GEMV_TOKENS` rows ([`block_tokens`], the same per-row expression and
//! order), so a verification call reads the weight once per four rows and
//! each row's result is still its one-row bits. The epilogues compute what
//! the launches they replace computed, in the same order, so results agree
//! with them to float rounding (the dot products are summed in another
//! order).
//!
//! The kernels are written in safe Rust (`#[cube(launch)]` with the checked
//! `launch`) and reach the backend through burn's `backend_extension`, like
//! the other kernels of [`super`].

#![allow(
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::too_many_arguments
)]

use burn::backend::fusion::custom::TensorSpec;
use burn::backend::{backend_extension, tensor::FloatTensor, tensor::IntTensor};
use burn::cubecl::CubeDim;
use burn::cubecl::prelude::*;
use burn::tensor::Shape;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};

use super::super::gpu::f32_tensor;
use super::{
    DenseLayout, GEMV_GROUP, SlotLayout, block_elems_of, block_tokens, cube_tokens, dense_dot,
    dot_row, gemv_lanes,
};

/// What [`FusedKernels::grouped_gemv`] does with a group's `g` dot products.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum GroupedMode {
    /// A gated site's down projection (`g = 1`): row `i < split` is the
    /// low-rank gate `silu(v * scale)` into the first output `[t, split]`,
    /// the rows after it the write-back weights `2 sigmoid(v * scale)` into
    /// the second `[t, groups - split]`.
    #[cfg_attr(
        not(any(test, feature = "provider-local-qwen4")),
        expect(dead_code, reason = "used only with `provider-local-qwen4`")
    )]
    SiteLo { split: usize, scale: f32 },
    /// A gated site's up projection (`g = S` streams): `scale * sum_s
    /// sigmoid(v_s) * aux[s * groups + i]` (`aux` is the site's normed stream
    /// `[t, S * groups]`), in stream order.
    #[cfg_attr(
        not(any(test, feature = "provider-local-qwen4")),
        expect(dead_code, reason = "used only with `provider-local-qwen4`")
    )]
    Mix { scale: f32 },
    /// A gate/up pair (`g = 2`): `act(min(v_0, clamp)) * clamp(v_1, -clamp,
    /// clamp)` (no clamp when `clamp` is 0); `act` 0 is SiLU, 1 the tanh GELU.
    Glu { act: u32, clamp: f32 },
    /// One row per group (`g = 1`): `act(v) * aux[token * stride + at + i]`,
    /// a gate on a slice of each token's `aux` row (Gemma 4's per-layer
    /// input: `gelu(inp_gate . x) * ple[token, layer]`).
    Mul { act: u32, at: usize, stride: usize },
}

impl GroupedMode {
    fn code(self) -> u32 {
        match self {
            Self::SiteLo { .. } => 0,
            Self::Mix { .. } => 1,
            Self::Glu { .. } => 2,
            Self::Mul { .. } => 3,
        }
    }
}

/// One [`FusedKernels::grouped_gemv`] call.
#[derive(Clone, Debug)]
pub(crate) struct GroupedCall {
    /// The weight: `g * groups` rows.
    pub(crate) layout: DenseLayout,
    pub(crate) tokens: usize,
    /// Rows per group.
    pub(crate) g: usize,
    pub(crate) mode: GroupedMode,
}

impl GroupedCall {
    fn groups(&self) -> usize {
        self.layout.rows / self.g
    }

    /// Columns of the first output.
    fn first_width(&self) -> usize {
        match self.mode {
            GroupedMode::SiteLo { split, .. } => split,
            _ => self.groups(),
        }
    }

    /// Columns of the second output (1 when it is unused: a head site has
    /// no write-back weights).
    fn second_width(&self) -> usize {
        match self.mode {
            GroupedMode::SiteLo { split, .. } => (self.groups() - split).max(1),
            _ => 1,
        }
    }
}

/// One [`FusedKernels::glu_gemv`] call.
#[derive(Clone, Debug)]
pub(crate) struct GluCall {
    /// The weight: `2 * ff` rows, gate and up rows alternating.
    pub(crate) layout: DenseLayout,
    pub(crate) tokens: usize,
    /// 0 SiLU, 1 the tanh GELU.
    pub(crate) act: u32,
    /// Gate to at most `clamp`, up to `[-clamp, clamp]` (0: no clamp).
    pub(crate) clamp: f32,
}

/// One [`FusedKernels::moe_down_sum`] call: the routed experts of `tokens`
/// tokens (`n_used` each) in the slots of `slot`, and the shared expert's
/// down weight when the layer has one.
#[derive(Clone, Debug)]
pub(crate) struct DownCall {
    pub(crate) tokens: usize,
    pub(crate) n_used: usize,
    pub(crate) slot: SlotLayout,
    pub(crate) shared: Option<DenseLayout>,
    /// The shared expert's output is scaled by `sigmoid` of column
    /// `gate_col` of the `gate` rows (row stride `gate_stride`); `None`: it is
    /// added as it is.
    pub(crate) gate: Option<(usize, usize)>,
}

// ---------------------------------------------------------------- kernels

#[cube]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

/// GELU, tanh approximation, with the tanh from one `exp` (as the expert
/// kernels compute it).
#[cube]
fn gelu(x: f32) -> f32 {
    let z = 0.797_884_6f32 * (x + 0.044_715f32 * x * x * x);
    let e = (-2.0f32 * f32::abs(z)).exp();
    let t = (1.0f32 - e) / (1.0f32 + e);
    let th = if z < 0.0f32 { -t } else { t };
    0.5f32 * x * (1.0f32 + th)
}

/// Group `i` of a weight of `g * groups` rows (`row = i + j * groups`) for
/// one input row: cube `(c, token)` serves `group / lanes` groups, `lanes`
/// threads per group as in
/// [`MoeKernels::dense_gemv`](crate::provider::local::model::moe_kernel::MoeKernels::dense_gemv)
/// (thread `tid` is lane `tid / (group / lanes)` of group `tid % (group /
/// lanes)`), each lane the blocks `l`, `l + lanes`, ... of all `g` rows; the
/// lanes meet in a tree of fixed shape and lane 0 applies the epilogue
/// `mode`.
#[cube(launch)]
fn grouped_gemv_kernel(
    x: &Tensor<f32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    aux: &Tensor<f32>,
    out: &mut Tensor<f32>,
    out2: &mut Tensor<f32>,
    groups: u32,
    blocks_per_row: u32,
    scales: u32,
    mins: u32,
    lanes: u32,
    lane_steps: u32,
    split: u32,
    aux_stride: u32,
    scale: f32,
    clamp: f32,
    #[comptime] g: usize,
    #[comptime] mode: u32,
    #[comptime] act: u32,
    #[comptime] format: u32,
    #[comptime] group: usize,
) {
    let elems = comptime![block_elems_of(format)];
    let tid = UNIT_POS_X as usize;
    let lanes = usize::cast_from(lanes);
    let per_group = group / lanes;
    let local = tid % per_group;
    let lane = tid / per_group;
    let groups = usize::cast_from(groups);
    let rows = groups * g;
    let gi = CUBE_POS_X as usize * per_group + local;
    let token = CUBE_POS_Y as usize;
    let bpr = usize::cast_from(blocks_per_row);
    let mut partial = Shared::<[f32]>::new_slice(g * group);
    #[unroll]
    for j in 0..g {
        let mut acc = scale - scale;
        if gi < groups {
            let count = (bpr - lane + lanes - 1usize) / lanes;
            acc = dense_dot(
                pool,
                tables,
                gi + j * groups,
                rows,
                bpr,
                lane,
                lanes,
                count,
                format,
                usize::cast_from(scales),
                usize::cast_from(mins),
                x,
                token * bpr * elems,
                out,
            );
        }
        partial[j * group + tid] = acc;
    }
    sync_cube();
    let mut s = lanes / 2usize;
    for _ in 0..usize::cast_from(lane_steps) {
        if lane < s {
            #[unroll]
            for j in 0..g {
                partial[j * group + tid] += partial[j * group + tid + s * per_group];
            }
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && gi < groups {
        grouped_epilogue(
            &partial, local, group, aux, out, out2, token, gi, groups, split, aux_stride, scale,
            clamp, g, mode, act,
        );
    }
}

/// [`FusedKernels::glu_gemv`]: `act(min(gate, clamp)) * clamp(up, -clamp,
/// clamp)` of the gate/up pairs of a weight whose rows alternate (gate row
/// `i` is row `2 i`, up row `i` row `2 i + 1`), with a thread's work that of
/// [`MoeKernels::dense_gemv`](crate::provider::local::model::moe_kernel::MoeKernels::dense_gemv)
/// over the same weight: thread `tid` of cube `(c, token)` is lane `tid /
/// (group / lanes)` of row `c * (group / lanes) + local` (`local = tid %
/// (group / lanes)`, an even count of rows per cube). The lanes meet in a
/// tree of fixed shape and lane 0 of a gate row applies the activation.
#[cube(launch)]
fn glu_gemv_kernel(
    x: &Tensor<f32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    out: &mut Tensor<f32>,
    groups: u32,
    blocks_per_row: u32,
    scales: u32,
    mins: u32,
    lanes: u32,
    lane_steps: u32,
    clamp: f32,
    #[comptime] act: u32,
    #[comptime] format: u32,
    #[comptime] group: usize,
) {
    let elems = comptime![block_elems_of(format)];
    let tid = UNIT_POS_X as usize;
    let lanes = usize::cast_from(lanes);
    let per_group = group / lanes;
    let local = tid % per_group;
    let lane = tid / per_group;
    let groups = usize::cast_from(groups);
    let rows = groups * 2usize;
    let row = CUBE_POS_X as usize * per_group + local;
    let token = CUBE_POS_Y as usize;
    let bpr = usize::cast_from(blocks_per_row);
    let mut partial = Shared::<[f32]>::new_slice(group);
    let mut acc = clamp - clamp;
    if row < rows {
        let count = (bpr - lane + lanes - 1usize) / lanes;
        acc = dense_dot(
            pool,
            tables,
            row,
            rows,
            bpr,
            lane,
            lanes,
            count,
            format,
            usize::cast_from(scales),
            usize::cast_from(mins),
            x,
            token * bpr * elems,
            out,
        );
    }
    partial[tid] = acc;
    sync_cube();
    let mut s = lanes / 2usize;
    for _ in 0..usize::cast_from(lane_steps) {
        if lane < s {
            partial[tid] += partial[tid + s * per_group];
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && (local & 1usize) == 0usize && row < rows {
        let mut gate = partial[local];
        let mut up = partial[local + 1usize];
        if clamp > 0.0f32 {
            if gate > clamp {
                gate = clamp;
            }
            if up > clamp {
                up = clamp;
            }
            if up < -clamp {
                up = -clamp;
            }
        }
        let mut a = gate / (1.0f32 + (-gate).exp());
        if comptime![act == 1] {
            a = gelu(gate);
        }
        out[token * groups + row / 2usize] = a * up;
    }
}

/// The epilogue of [`grouped_gemv_kernel`] for group `gi` of input row
/// `token`, whose `g` finished dot products are `partial[j * stride + at]`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn grouped_epilogue(
    partial: &Shared<[f32]>,
    at: usize,
    stride: usize,
    aux: &Tensor<f32>,
    out: &mut Tensor<f32>,
    out2: &mut Tensor<f32>,
    token: usize,
    gi: usize,
    groups: usize,
    split: u32,
    aux_stride: u32,
    scale: f32,
    clamp: f32,
    #[comptime] g: usize,
    #[comptime] mode: u32,
    #[comptime] act: u32,
) {
    if comptime![mode == 0] {
        let sp = usize::cast_from(split);
        let v = partial[at] * scale;
        if gi < sp {
            out[token * sp + gi] = v * sigmoid(v);
        } else {
            out2[token * (groups - sp) + gi - sp] = 2.0f32 * sigmoid(v);
        }
    } else if comptime![mode == 1] {
        let base = token * g * groups + gi;
        let mut acc = scale - scale;
        #[unroll]
        for j in 0..g {
            acc += sigmoid(partial[j * stride + at]) * aux[base + j * groups];
        }
        out[token * groups + gi] = acc * scale;
    } else if comptime![mode == 3] {
        let v = partial[at];
        let mut a = v / (1.0f32 + (-v).exp());
        if comptime![act == 1] {
            a = gelu(v);
        }
        out[token * groups + gi] =
            a * aux[token * usize::cast_from(aux_stride) + usize::cast_from(split) + gi];
    } else {
        let mut gate = partial[at];
        let mut up = partial[stride + at];
        if clamp > 0.0f32 {
            if gate > clamp {
                gate = clamp;
            }
            if up > clamp {
                up = clamp;
            }
            if up < -clamp {
                up = -clamp;
            }
        }
        let mut a = gate / (1.0f32 + (-gate).exp());
        if comptime![act == 1] {
            a = gelu(gate);
        }
        out[token * groups + gi] = a * up;
    }
}

/// [`grouped_gemv_kernel`] for several input rows at once: cube `y` serves
/// the rows from `y * toks` (at most `toks`, below `tokens`), each thread
/// decoding a block once for all of them in the one-row kernel's order
/// ([`block_tokens`]), so a row's result is the same bits whatever rows
/// share the launch and the weight comes from memory once per cube.
#[cube(launch)]
fn grouped_gemv_tokens_kernel(
    x: &Tensor<f32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    aux: &Tensor<f32>,
    out: &mut Tensor<f32>,
    out2: &mut Tensor<f32>,
    groups: u32,
    blocks_per_row: u32,
    scales: u32,
    mins: u32,
    lanes: u32,
    lane_steps: u32,
    split: u32,
    aux_stride: u32,
    scale: f32,
    clamp: f32,
    tokens: u32,
    #[comptime] g: usize,
    #[comptime] mode: u32,
    #[comptime] act: u32,
    #[comptime] format: u32,
    #[comptime] group: usize,
    #[comptime] toks: usize,
) {
    let elems = comptime![block_elems_of(format)];
    let tid = UNIT_POS_X as usize;
    let lanes = usize::cast_from(lanes);
    let per_group = group / lanes;
    let local = tid % per_group;
    let lane = tid / per_group;
    let groups = usize::cast_from(groups);
    let rows = groups * g;
    let gi = CUBE_POS_X as usize * per_group + local;
    let token0 = CUBE_POS_Y as usize * toks;
    let mut n_tok = usize::cast_from(tokens) - token0;
    if n_tok > toks {
        n_tok = toks;
    }
    let bpr = usize::cast_from(blocks_per_row);
    let mut xo = Array::<usize>::new(toks);
    #[unroll]
    for t in 0..toks {
        xo[t] = (token0 + t) * bpr * elems;
    }
    let stride = toks * group;
    let mut partial = Shared::<[f32]>::new_slice(g * stride);
    #[unroll]
    for j in 0..g {
        let mut acc = Array::<f32>::new(toks);
        #[unroll]
        for t in 0..toks {
            acc[t] = scale - scale;
        }
        if gi < groups {
            let count = (bpr - lane + lanes - 1usize) / lanes;
            for i in 0..count {
                let b = lane + i * lanes;
                block_tokens(
                    pool,
                    tables,
                    0usize,
                    usize::cast_from(scales),
                    usize::cast_from(mins),
                    format,
                    b * rows + gi + j * groups,
                    rows * bpr,
                    x,
                    &xo,
                    b * elems,
                    &mut acc,
                    n_tok,
                    toks,
                    out,
                );
            }
        }
        #[unroll]
        for t in 0..toks {
            partial[j * stride + t * group + tid] = acc[t];
        }
    }
    sync_cube();
    let mut s = lanes / 2usize;
    for _ in 0..usize::cast_from(lane_steps) {
        if lane < s {
            #[unroll]
            for j in 0..g {
                #[unroll]
                for t in 0..toks {
                    let at = j * stride + t * group + tid;
                    partial[at] += partial[at + s * per_group];
                }
            }
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && gi < groups {
        for t in 0..n_tok {
            grouped_epilogue(
                &partial,
                t * group + local,
                stride,
                aux,
                out,
                out2,
                token0 + t,
                gi,
                groups,
                split,
                aux_stride,
                scale,
                clamp,
                g,
                mode,
                act,
            );
        }
    }
}

/// [`glu_gemv_kernel`] for several input rows at once, as
/// [`grouped_gemv_tokens_kernel`] is for [`grouped_gemv_kernel`].
#[cube(launch)]
fn glu_gemv_tokens_kernel(
    x: &Tensor<f32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    out: &mut Tensor<f32>,
    groups: u32,
    blocks_per_row: u32,
    scales: u32,
    mins: u32,
    lanes: u32,
    lane_steps: u32,
    clamp: f32,
    tokens: u32,
    #[comptime] act: u32,
    #[comptime] format: u32,
    #[comptime] group: usize,
    #[comptime] toks: usize,
) {
    let elems = comptime![block_elems_of(format)];
    let tid = UNIT_POS_X as usize;
    let lanes = usize::cast_from(lanes);
    let per_group = group / lanes;
    let local = tid % per_group;
    let lane = tid / per_group;
    let groups = usize::cast_from(groups);
    let rows = groups * 2usize;
    let row = CUBE_POS_X as usize * per_group + local;
    let token0 = CUBE_POS_Y as usize * toks;
    let mut n_tok = usize::cast_from(tokens) - token0;
    if n_tok > toks {
        n_tok = toks;
    }
    let bpr = usize::cast_from(blocks_per_row);
    let mut partial = Shared::<[f32]>::new_slice(toks * group);
    let mut acc = Array::<f32>::new(toks);
    let mut xo = Array::<usize>::new(toks);
    #[unroll]
    for t in 0..toks {
        acc[t] = clamp - clamp;
        xo[t] = (token0 + t) * bpr * elems;
    }
    if row < rows {
        let count = (bpr - lane + lanes - 1usize) / lanes;
        for i in 0..count {
            let b = lane + i * lanes;
            block_tokens(
                pool,
                tables,
                0usize,
                usize::cast_from(scales),
                usize::cast_from(mins),
                format,
                b * rows + row,
                rows * bpr,
                x,
                &xo,
                b * elems,
                &mut acc,
                n_tok,
                toks,
                out,
            );
        }
    }
    #[unroll]
    for t in 0..toks {
        partial[t * group + tid] = acc[t];
    }
    sync_cube();
    let mut s = lanes / 2usize;
    for _ in 0..usize::cast_from(lane_steps) {
        if lane < s {
            #[unroll]
            for t in 0..toks {
                partial[t * group + tid] += partial[t * group + tid + s * per_group];
            }
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && (local & 1usize) == 0usize && row < rows {
        for t in 0..n_tok {
            let mut gate = partial[t * group + local];
            let mut up = partial[t * group + local + 1usize];
            if clamp > 0.0f32 {
                if gate > clamp {
                    gate = clamp;
                }
                if up > clamp {
                    up = clamp;
                }
                if up < -clamp {
                    up = -clamp;
                }
            }
            let mut a = gate / (1.0f32 + (-gate).exp());
            if comptime![act == 1] {
                a = gelu(gate);
            }
            out[(token0 + t) * groups + row / 2usize] = a * up;
        }
    }
}

/// `out[token, row] = sum over the token's pairs p, in order, of weight_p *
/// (down_p[row] . hidden_p)`, plus `sigmoid(gate[token, gate_col]) *
/// (shared[row] . shared_hidden[token])` when the layer has a shared expert.
/// A cube is `CubeDim (rows_per_cube, terms)`: unit `(r, j)` computes term
/// `j` (a pair, or the shared expert last) of row `cube * rows_per_cube + r`
/// alone, over all its blocks, so the units of a wavefront read the
/// consecutive blocks of consecutive rows of one matrix; unit `(r, 0)` adds
/// the terms in order.
#[cube(launch)]
fn moe_down_sum_kernel(
    hidden: &Tensor<f32>,
    route: &Tensor<f32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    shared_hidden: &Tensor<f32>,
    shared_pool: &Tensor<u32>,
    gate: &Tensor<f32>,
    out: &mut Tensor<f32>,
    tokens: u32,
    n_embd: u32,
    ff: u32,
    slot_words: u32,
    at: u32,
    scales: u32,
    mins: u32,
    bpr: u32,
    shared_bpr: u32,
    shared_scales: u32,
    shared_mins: u32,
    gate_stride: u32,
    gate_col: u32,
    #[comptime] n_used: usize,
    #[comptime] has_shared: bool,
    #[comptime] gated: bool,
    #[comptime] fmt: u32,
    #[comptime] shared_fmt: u32,
    #[comptime] rows_per_cube: usize,
) {
    let terms = comptime![n_used + if has_shared { 1 } else { 0 }];
    let r = UNIT_POS_X as usize;
    let j = UNIT_POS_Y as usize;
    let row = CUBE_POS_X as usize * rows_per_cube + r;
    let token = CUBE_POS_Y as usize;
    let n = usize::cast_from(n_embd);
    let mut part = Shared::<[f32]>::new_slice(rows_per_cube * terms);
    let mut acc = f32::cast_from(r - r);
    if row < n {
        if j < n_used {
            let pair = token * n_used + j;
            let slot = usize::cast_from(route[pair]);
            let base = slot * usize::cast_from(slot_words);
            let blocks = usize::cast_from(bpr);
            acc = dot_row(
                pool,
                tables,
                base + usize::cast_from(at),
                base + usize::cast_from(scales),
                base + usize::cast_from(mins),
                fmt,
                row,
                blocks,
                n * blocks,
                0usize,
                1usize,
                blocks,
                hidden,
                pair * usize::cast_from(ff),
                out,
            );
            let weight = route[usize::cast_from(tokens) * n_used + pair];
            acc = weight * acc;
        } else {
            if comptime![has_shared] {
                let blocks = usize::cast_from(shared_bpr);
                let elems = comptime![block_elems_of(shared_fmt)];
                acc = dense_dot(
                    shared_pool,
                    tables,
                    row,
                    n,
                    blocks,
                    0usize,
                    1usize,
                    blocks,
                    shared_fmt,
                    usize::cast_from(shared_scales),
                    usize::cast_from(shared_mins),
                    shared_hidden,
                    token * blocks * elems,
                    out,
                );
            }
        }
    }
    part[r * terms + j] = acc;
    sync_cube();
    if j == 0usize && row < n {
        let mut total = f32::cast_from(r - r);
        #[unroll]
        for p in 0..n_used {
            total += part[r * terms + p];
        }
        if comptime![has_shared] {
            let mut y = part[r * terms + n_used];
            if comptime![gated] {
                let gl = gate[token * usize::cast_from(gate_stride) + usize::cast_from(gate_col)];
                y = y * sigmoid(gl);
            }
            total += y;
        }
        out[token * n + row] = total;
    }
}

// --------------------------------------------------------------- extension

/// Backend operations of the fused decode kernels (see the module docs).
#[backend_extension(Cube, Fusion: cfg(feature = "provider-local-gpu"))]
pub trait FusedKernels: burn::backend::Backend {
    /// `x [t, cols]` through the grouped weight in `pool` with the
    /// epilogue of `call.mode`; `aux` is read by [`GroupedMode::Mix`] only.
    /// The second output is `[t, groups - split]` for
    /// [`GroupedMode::SiteLo`], an unused `[t, 1]` otherwise.
    #[fusion(meta = |x, _pool, _tables, _aux, call| (
        TensorSpec::new(Shape::new([call.tokens, call.first_width()]), x.dtype),
        TensorSpec::new(Shape::new([call.tokens, call.second_width()]), x.dtype),
    ))]
    fn grouped_gemv(
        x: FloatTensor<Self>,
        pool: IntTensor<Self>,
        tables: IntTensor<Self>,
        aux: FloatTensor<Self>,
        call: GroupedCall,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    /// `x [t, cols]` through the gate/up weight in `pool` whose rows
    /// alternate (see [`glu_gemv_kernel`]): `act(gate) * up`, `[t, rows /
    /// 2]`.
    #[fusion(dtype = x, shape = Shape::new([call.tokens, call.layout.rows / 2]))]
    fn glu_gemv(
        x: FloatTensor<Self>,
        pool: IntTensor<Self>,
        tables: IntTensor<Self>,
        call: GluCall,
    ) -> FloatTensor<Self>;

    /// The routed experts' down projections of `hidden [t * n_used, ff]`
    /// weighted by `route` and summed, plus the shared expert's of
    /// `shared_hidden [t, shared_ff]` gated by `gate`: `[t, n_embd]`.
    #[fusion(dtype = hidden, shape = Shape::new([call.tokens, call.slot.down.rows]))]
    fn moe_down_sum(
        hidden: FloatTensor<Self>,
        route: FloatTensor<Self>,
        pool: IntTensor<Self>,
        tables: IntTensor<Self>,
        shared_hidden: FloatTensor<Self>,
        shared_pool: IntTensor<Self>,
        gate: FloatTensor<Self>,
        call: DownCall,
    ) -> FloatTensor<Self>;
}

/// Units of [`moe_down_sum_kernel`]'s cubes along the rows.
const DOWN_ROWS: usize = 16;

impl FusedKernels for CubeBackend {
    fn grouped_gemv(
        x: CubeTensor,
        pool: CubeTensor,
        tables: CubeTensor,
        aux: CubeTensor,
        call: GroupedCall,
    ) -> (CubeTensor, CubeTensor) {
        let x = into_contiguous(x);
        let aux = into_contiguous(aux);
        let l = &call.layout;
        let groups = call.groups();
        let out = f32_tensor(&x, Shape::new([call.tokens, call.first_width()]));
        let out2 = f32_tensor(&x, Shape::new([call.tokens, call.second_width()]));
        let lanes = gemv_lanes(groups, l.blocks_per_row());
        let per_group = GEMV_GROUP / lanes;
        let (split, aux_stride, scale, clamp, act) = match call.mode {
            GroupedMode::SiteLo { split, scale } => (split, 0, scale, 0.0, 0),
            GroupedMode::Mix { scale } => (0, 0, scale, 0.0, 0),
            GroupedMode::Glu { act, clamp } => (0, 0, 1.0, clamp, act),
            GroupedMode::Mul { act, at, stride } => (at, stride, 1.0, 0.0, act),
        };
        let client = x.client.clone();
        if call.tokens > 1 {
            let toks = cube_tokens(call.tokens);
            grouped_gemv_tokens_kernel::launch(
                &client,
                CubeCount::Static(
                    groups.div_ceil(per_group) as u32,
                    call.tokens.div_ceil(toks) as u32,
                    1,
                ),
                CubeDim::new_1d(GEMV_GROUP as u32),
                x.into_tensor_arg(),
                pool.into_tensor_arg(),
                tables.into_tensor_arg(),
                aux.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                out2.clone().into_tensor_arg(),
                groups as u32,
                l.blocks_per_row() as u32,
                l.scale_offset() as u32,
                l.min_offset() as u32,
                lanes as u32,
                lanes.trailing_zeros(),
                split as u32,
                aux_stride as u32,
                scale,
                clamp,
                call.tokens as u32,
                call.g,
                call.mode.code(),
                act,
                l.format.code(),
                GEMV_GROUP,
                toks,
            );
            return (out, out2);
        }
        grouped_gemv_kernel::launch(
            &client,
            CubeCount::Static(groups.div_ceil(per_group) as u32, call.tokens as u32, 1),
            CubeDim::new_1d(GEMV_GROUP as u32),
            x.into_tensor_arg(),
            pool.into_tensor_arg(),
            tables.into_tensor_arg(),
            aux.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            out2.clone().into_tensor_arg(),
            groups as u32,
            l.blocks_per_row() as u32,
            l.scale_offset() as u32,
            l.min_offset() as u32,
            lanes as u32,
            lanes.trailing_zeros(),
            split as u32,
            aux_stride as u32,
            scale,
            clamp,
            call.g,
            call.mode.code(),
            act,
            l.format.code(),
            GEMV_GROUP,
        );
        (out, out2)
    }

    fn glu_gemv(x: CubeTensor, pool: CubeTensor, tables: CubeTensor, call: GluCall) -> CubeTensor {
        let x = into_contiguous(x);
        let l = &call.layout;
        let groups = l.rows / 2;
        let out = f32_tensor(&x, Shape::new([call.tokens, groups]));
        // The dense kernel's lanes for the weight, with at least two rows
        // per cube so that a cube holds both rows of its pairs.
        let lanes = gemv_lanes(l.rows, l.blocks_per_row()).min(GEMV_GROUP / 2);
        let per_group = GEMV_GROUP / lanes;
        let client = x.client.clone();
        if call.tokens > 1 {
            let toks = cube_tokens(call.tokens);
            glu_gemv_tokens_kernel::launch(
                &client,
                CubeCount::Static(
                    l.rows.div_ceil(per_group) as u32,
                    call.tokens.div_ceil(toks) as u32,
                    1,
                ),
                CubeDim::new_1d(GEMV_GROUP as u32),
                x.into_tensor_arg(),
                pool.into_tensor_arg(),
                tables.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                groups as u32,
                l.blocks_per_row() as u32,
                l.scale_offset() as u32,
                l.min_offset() as u32,
                lanes as u32,
                lanes.trailing_zeros(),
                call.clamp,
                call.tokens as u32,
                call.act,
                l.format.code(),
                GEMV_GROUP,
                toks,
            );
            return out;
        }
        glu_gemv_kernel::launch(
            &client,
            CubeCount::Static(l.rows.div_ceil(per_group) as u32, call.tokens as u32, 1),
            CubeDim::new_1d(GEMV_GROUP as u32),
            x.into_tensor_arg(),
            pool.into_tensor_arg(),
            tables.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            groups as u32,
            l.blocks_per_row() as u32,
            l.scale_offset() as u32,
            l.min_offset() as u32,
            lanes as u32,
            lanes.trailing_zeros(),
            call.clamp,
            call.act,
            l.format.code(),
            GEMV_GROUP,
        );
        out
    }

    fn moe_down_sum(
        hidden: CubeTensor,
        route: CubeTensor,
        pool: CubeTensor,
        tables: CubeTensor,
        shared_hidden: CubeTensor,
        shared_pool: CubeTensor,
        gate: CubeTensor,
        call: DownCall,
    ) -> CubeTensor {
        let hidden = into_contiguous(hidden);
        let shared_hidden = into_contiguous(shared_hidden);
        let d = &call.slot.down;
        let n_embd = d.rows;
        let out = f32_tensor(&hidden, Shape::new([call.tokens, n_embd]));
        let terms = call.n_used + usize::from(call.shared.is_some());
        let (gate_stride, gate_col) = call.gate.unwrap_or((1, 0));
        // An unused shared weight is read as the routed format's, never.
        let shared = call.shared.unwrap_or(DenseLayout {
            format: d.format,
            rows: n_embd,
            cols: d.format.block_elems(),
        });
        let client = hidden.client.clone();
        moe_down_sum_kernel::launch(
            &client,
            CubeCount::Static(n_embd.div_ceil(DOWN_ROWS) as u32, call.tokens as u32, 1),
            CubeDim::new_2d(DOWN_ROWS as u32, terms as u32),
            hidden.into_tensor_arg(),
            route.into_tensor_arg(),
            pool.into_tensor_arg(),
            tables.into_tensor_arg(),
            shared_hidden.into_tensor_arg(),
            shared_pool.into_tensor_arg(),
            gate.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            call.tokens as u32,
            n_embd as u32,
            d.cols as u32,
            call.slot.words as u32,
            d.offset as u32,
            d.scale_offset() as u32,
            d.min_offset() as u32,
            (d.cols / d.format.block_elems()) as u32,
            shared.blocks_per_row() as u32,
            shared.scale_offset() as u32,
            shared.min_offset() as u32,
            gate_stride as u32,
            gate_col as u32,
            call.n_used,
            call.shared.is_some(),
            call.gate.is_some(),
            d.format.code(),
            shared.format.code(),
            DOWN_ROWS,
        );
        out
    }
}

// ---------------------------------------------------------- tensor wrappers

use burn::backend::Dispatch;
use burn::tensor::{Int, Tensor as BTensor};

/// [`FusedKernels::grouped_gemv`] on tensors.
pub(crate) fn grouped_gemv(
    x: BTensor<2>,
    pool: BTensor<1, Int>,
    tables: BTensor<1, Int>,
    aux: BTensor<2>,
    call: &GroupedCall,
) -> (BTensor<2>, BTensor<2>) {
    assert!(
        call.g >= 1 && call.layout.rows.is_multiple_of(call.g),
        "{} rows in groups of {}",
        call.layout.rows,
        call.g
    );
    let (a, b) = <Dispatch as FusedKernels>::grouped_gemv(
        x.into_dispatch(),
        pool.into_dispatch(),
        tables.into_dispatch(),
        aux.into_dispatch(),
        call.clone(),
    );
    (BTensor::from_dispatch(a), BTensor::from_dispatch(b))
}

/// [`FusedKernels::glu_gemv`] on tensors.
pub(crate) fn glu_gemv(
    x: BTensor<2>,
    pool: BTensor<1, Int>,
    tables: BTensor<1, Int>,
    call: &GluCall,
) -> BTensor<2> {
    assert!(
        call.layout.rows.is_multiple_of(2),
        "{} rows of gate/up pairs",
        call.layout.rows
    );
    BTensor::from_dispatch(<Dispatch as FusedKernels>::glu_gemv(
        x.into_dispatch(),
        pool.into_dispatch(),
        tables.into_dispatch(),
        call.clone(),
    ))
}

/// [`FusedKernels::moe_down_sum`] on tensors; `shared_hidden`, `shared_pool`
/// and `gate` are any tensors when the call has no shared expert or gate.
#[expect(
    clippy::too_many_arguments,
    reason = "the routed and the shared expert's inputs are independent tensors"
)]
pub(crate) fn moe_down_sum(
    hidden: BTensor<2>,
    route: BTensor<1>,
    pool: BTensor<1, Int>,
    tables: BTensor<1, Int>,
    shared_hidden: BTensor<2>,
    shared_pool: BTensor<1, Int>,
    gate: BTensor<2>,
    call: &DownCall,
) -> BTensor<2> {
    BTensor::from_dispatch(<Dispatch as FusedKernels>::moe_down_sum(
        hidden.into_dispatch(),
        route.into_dispatch(),
        pool.into_dispatch(),
        tables.into_dispatch(),
        shared_hidden.into_dispatch(),
        shared_pool.into_dispatch(),
        gate.into_dispatch(),
        call.clone(),
    ))
}
