//! Fused decode kernels over the dense block layout ([`DenseLayout`]) and the
//! expert pools: each replaces a matrix-vector product and the elementwise
//! launches around it, which a decode step paid for at every layer.
//!
//! - [`FusedKernels::grouped_gemv`]: the matrix-vector product of a weight
//!   whose rows come in groups of `g` (`row = i + j * groups` for group `i`),
//!   finished in the same launch by one of three epilogues
//!   ([`GroupedMode`]): the low-rank gate and write-back weights of a gated
//!   residual site (`g = 1`, [`GroupedMode::SiteLo`]), the stream mix of a
//!   site's up projection (`g = S`, [`GroupedMode::Mix`]) or the gated
//!   activation `act(gate) * up` of a gate/up pair (`g = 2`,
//!   [`GroupedMode::Glu`]).
//! - [`FusedKernels::moe_down_sum`]: the down projections of a token's
//!   routed experts, scaled by their routing weights and summed in pair
//!   order, plus the shared expert's down projection scaled by its sigmoid
//!   gate, in one launch where four went before (the per-pair scratch, the
//!   sum, the shared product and its gating).
//!
//! The dot products are the dense and expert kernels' own ([`dense_dot`],
//! [`dot_row`]); a row's lanes meet in a tree of fixed shape whose lane count
//! depends on the weight's layout alone, so a row's result never depends on
//! the batch. The epilogues compute what the launches they replace computed,
//! in the same order, so results agree with them to float rounding (the dot
//! products are summed in another order).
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
use super::{DenseLayout, GEMV_GROUP, SlotLayout, block_elems_of, dense_dot, dot_row, gemv_lanes};

/// What [`FusedKernels::grouped_gemv`] does with a group's `g` dot products.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum GroupedMode {
    /// A gated site's down projection (`g = 1`): row `i < split` is the
    /// low-rank gate `silu(v * scale)` into the first output `[t, split]`,
    /// the rows after it the write-back weights `2 sigmoid(v * scale)` into
    /// the second `[t, groups - split]`.
    SiteLo { split: usize, scale: f32 },
    /// A gated site's up projection (`g = S` streams): `scale * sum_s
    /// sigmoid(v_s) * aux[s * groups + i]` (`aux` is the site's normed stream
    /// `[t, S * groups]`), in stream order.
    Mix { scale: f32 },
    /// A gate/up pair (`g = 2`): `act(min(v_0, clamp)) * clamp(v_1, -clamp,
    /// clamp)` (no clamp when `clamp` is 0); `act` 0 is SiLU, 1 the tanh GELU.
    Glu { act: u32, clamp: f32 },
}

impl GroupedMode {
    fn code(self) -> u32 {
        match self {
            Self::SiteLo { .. } => 0,
            Self::Mix { .. } => 1,
            Self::Glu { .. } => 2,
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
        if comptime![mode == 0] {
            let sp = usize::cast_from(split);
            let v = partial[local] * scale;
            if gi < sp {
                out[token * sp + gi] = v * sigmoid(v);
            } else {
                out2[token * (groups - sp) + gi - sp] = 2.0f32 * sigmoid(v);
            }
        } else if comptime![mode == 1] {
            let at = token * g * groups + gi;
            let mut acc = scale - scale;
            #[unroll]
            for j in 0..g {
                acc += sigmoid(partial[j * group + local]) * aux[at + j * groups];
            }
            out[token * groups + gi] = acc * scale;
        } else {
            let mut gate = partial[local];
            let mut up = partial[group + local];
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
        let (split, scale, clamp, act) = match call.mode {
            GroupedMode::SiteLo { split, scale } => (split, scale, 0.0, 0),
            GroupedMode::Mix { scale } => (0, scale, 0.0, 0),
            GroupedMode::Glu { act, clamp } => (0, 1.0, clamp, act),
        };
        let client = x.client.clone();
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
