//! The decode-attention kernels of the GPU engine's paged K/V cache (CubeCL).
//!
//! A layer's keys and values live in two pools `[n_blocks, n_kv_head,
//! BLOCK_SIZE, head_dim]`; a sequence's block table maps position `p` to the
//! block `table[p / BLOCK_SIZE]`, row `p % BLOCK_SIZE` (see
//! [`paged`](super::paged)). A prefill or verification call gathers the
//! blocks it reads into contiguous tensors and uses burn's matmuls; a single
//! query row cannot afford the gather, so [`PagedKernels::paged_attention_decode`]
//! reads the blocks in place:
//!
//! - the row's keys are split into chunks of one block (at most 128
//!   chunks, a function of the table width only), and one cube per (KV head,
//!   chunk, query row) runs the first pass, one unit per query head of that
//!   KV head (the grouped heads share every key and value read from the
//!   pool): an online softmax over its chunk, a running maximum and sum, a
//!   value-wide accumulator rescaled whenever the maximum grows, f32
//!   throughout, the score being `q . k * scale`;
//! - a second pass merges the chunks' partial results of each (row, head) in
//!   chunk order (the global maximum, every partial rescaled to it), so the
//!   result does not depend on how the work was scheduled.
//!
//! With values in their own pool the first pass is two launches instead: the
//! scores of every key (a few units per key, each a fixed slice of the key,
//! summed in slice order), then the online softmax and the weighted values
//! with one unit per value column.
//!
//! [`PagedKernels::attn_prep`] readies the rows of a decode step or a
//! verification call before that: the RMS norms and the rotation of their
//! query and key heads, and their key and value rows written into the
//! pools, in one launch where the tensor operations of the norms, the
//! rotation and the block writes were a few dozen. A row's result does not
//! depend on the rows beside it, so a verified row's keys are those its
//! decode step would write.
//!
//! # Latent attention
//!
//! A multi-head latent attention layer (Mistral Small 4) caches one row per
//! position, `[latent | rotary key]` (320 floats), that every query head
//! reads, and the value of a position is the first 256 columns of the same
//! row. [`PagedCall::v_width`] selects that form: the caller passes the one
//! pool as both `pool_k` and `pool_v`, the keys are the whole row (the query
//! row is as wide, 320) and the values its leading `v_width` columns, so the
//! output is `[rows, n_head, v_width]`. One KV head serves all the query
//! heads (one unit each), and no per-head key or value row ever exists.
//!
//! The kernel is written in safe Rust (`#[cube(launch)]` with the checked
//! `launch`) and reaches the backend through burn's `backend_extension`, as
//! the [`moe_kernel`](super::moe_kernel) ones do. The caller checks the block
//! table on the host: every entry the range touches must hold a block.

// The `#[cube]` kernels are Rust the CubeCL macro translates: it needs runtime
// values built from runtime values (`scale - scale` is a runtime zero where a
// literal would be evaluated by rustc), plain `x = x * c` and nested `if`s.
#![allow(
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]

use burn::backend::fusion::custom::TensorSpec;
use burn::backend::{TensorMetadata, backend_extension, tensor::FloatTensor, tensor::IntTensor};
use burn::cubecl::prelude::*;
use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
use burn::tensor::Shape;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};

use super::gpu::f32_tensor;
use super::paged::BLOCK_SIZE;

/// Most chunks one row's keys are split into.
const MAX_SPLITS: usize = 128;

/// Units of a cube of the scores pass.
const SCORE_UNITS: usize = 64;

/// Units of the scores pass per key ([`score_lanes`]) at most.
const SCORE_LANES: usize = 4;

/// Units per key of the scores pass for keys `dk` wide: [`SCORE_LANES`]
/// when they divide `dk`, else fewer. A function of the layout alone.
fn score_lanes(dk: usize) -> usize {
    let mut lanes = SCORE_LANES;
    while lanes > 1 && !dk.is_multiple_of(lanes) {
        lanes /= 2;
    }
    lanes
}

/// Widest value row the values pass takes (one unit per column).
const MAX_VALUE_UNITS: usize = 1024;

/// The scalars of one decode-attention call.
#[derive(Clone, Debug)]
pub(crate) struct PagedCall {
    /// Factor of every `q . k` score.
    pub(crate) scale: f32,
    /// `Some(width)` for a latent-attention layer: the value of a position is
    /// the first `width` columns of its key row (the value pool is the key
    /// pool). `None`: values have their own pool and the key's width.
    pub(crate) v_width: Option<usize>,
}

/// One [`PagedKernels::attn_prep`] call: `rows` rows of one sequence of a
/// layer whose query, key and value projections are one stacked row each,
/// the heads' shapes, where they sit in a row and what is applied to the
/// query and key heads.
#[derive(Clone, Debug)]
pub(crate) struct AttnPrep {
    pub(crate) rows: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv: usize,
    pub(crate) d: usize,
    /// Values of `y` from one query head to the next (`d`, or `2 d` for a
    /// gated attention whose heads carry their gate).
    pub(crate) q_stride: usize,
    pub(crate) k_at: usize,
    pub(crate) v_at: usize,
    pub(crate) eps: f32,
    pub(crate) q_norm: bool,
    pub(crate) k_norm: bool,
    /// RoPE: rotate the first `n_dims` elements, NEOX pairs or adjacent ones.
    pub(crate) rotate: bool,
    pub(crate) n_dims: usize,
    pub(crate) neox: bool,
}

/// Widest head [`PagedKernels::attn_prep`] takes (one unit per element).
pub(crate) const MAX_PREP_DIM: usize = 1024;

/// What the backend operation of [`PagedKernels`] takes: the call and the
/// shapes the fusion layer needs to size the output.
#[derive(Clone, Debug)]
pub(crate) struct PagedLaunch {
    scale: f32,
    rows: usize,
    n_head: usize,
    /// Width of a value (and of the output rows).
    v_width: usize,
}

/// First pass of the split decode attention: cube `(kvh * splits + s, row)`
/// runs the online softmax of its query heads (one unit each) over chunk `s`
/// of the row's keys `lo..hi` and writes the partial result `[acc (dv) | max |
/// sum]` to `part[((row * n_head + head) * splits + s) * (dv + 2)]`. A chunk
/// past the end writes an empty partial (max `-1e30`, sum 0). `tables` is
/// `[rows, max_blocks]` block ids and `ranges` `[rows * 2]` (`lo`, `hi`)
/// positions relative to the table's first block. A key row is `dk` wide, a
/// value row `v_row` wide of which the first `dv` columns are the value.
#[cube(launch)]
fn paged_decode_kernel(
    q: &Tensor<f32>,
    pool_k: &Tensor<f32>,
    pool_v: &Tensor<f32>,
    tables: &Tensor<u32>,
    ranges: &Tensor<u32>,
    part: &mut Tensor<f32>,
    scale: f32,
    n_head: u32,
    n_kv: u32,
    max_blocks: u32,
    splits: u32,
    v_row: u32,
    #[comptime] dk: usize,
    #[comptime] dv: usize,
) {
    let kvh = CUBE_POS_X as usize / usize::cast_from(splits);
    let s = CUBE_POS_X as usize % usize::cast_from(splits);
    let row = CUBE_POS_Y as usize;
    let head = kvh * (usize::cast_from(n_head) / usize::cast_from(n_kv)) + UNIT_POS_X as usize;
    let q_at = (row * usize::cast_from(n_head) + head) * dk;
    let lo = usize::cast_from(ranges[row * 2usize]);
    let hi = usize::cast_from(ranges[row * 2usize + 1usize]);
    let table_at = row * usize::cast_from(max_blocks);
    let chunk = (hi - lo + usize::cast_from(splits) - 1usize) / usize::cast_from(splits);
    let from = lo + s * chunk;
    let mut to = from + chunk;
    if to > hi {
        to = hi;
    }

    let mut acc = Array::<f32>::new(dv);
    for i in 0..dv {
        acc[i] = scale - scale;
    }
    let mut top = (scale - scale) - 1.0e30f32;
    let mut total = scale - scale;
    for p in from..to {
        let block = usize::cast_from(tables[table_at + p / 16usize]);
        let row_at = (block * usize::cast_from(n_kv) + kvh) * 16usize + p % 16usize;
        let at = row_at * dk;
        let v_at = row_at * usize::cast_from(v_row);
        let mut score = scale - scale;
        for i in 0..dk {
            score += q[q_at + i] * pool_k[at + i];
        }
        score = score * scale;
        if score > top {
            let c = (top - score).exp();
            total = total * c;
            for i in 0..dv {
                acc[i] = acc[i] * c;
            }
            top = score;
        }
        let w = (score - top).exp();
        total += w;
        for i in 0..dv {
            acc[i] += w * pool_v[v_at + i];
        }
    }
    let out_at =
        ((row * usize::cast_from(n_head) + head) * usize::cast_from(splits) + s) * (dv + 2usize);
    for i in 0..dv {
        part[out_at + i] = acc[i];
    }
    part[out_at + dv] = top;
    part[out_at + dv + 1usize] = total;
}

/// Scores of the two-pass decode attention: cube `(kvh * splits + s, row)`
/// of [`SCORE_UNITS`] units covers chunk `s` of the row's keys,
/// `SCORE_UNITS / SCORE_LANES` keys at a time, [`SCORE_LANES`] units per
/// key: lane `l` takes the key's elements `l * dk / lanes..` against every
/// query head of KV head `kvh`, and lane 0 adds the lanes' sums in lane
/// order. It writes `q . k * scale` to `scores[(row * n_head + head) * width
/// + (p - lo)]` (`width` = the table's positions).
#[cube(launch)]
fn paged_scores_kernel(
    q: &Tensor<f32>,
    pool_k: &Tensor<f32>,
    tables: &Tensor<u32>,
    ranges: &Tensor<u32>,
    scores: &mut Tensor<f32>,
    scale: f32,
    n_head: u32,
    n_kv: u32,
    max_blocks: u32,
    splits: u32,
    #[comptime] dk: usize,
    #[comptime] group: usize,
    #[comptime] lanes: usize,
    #[comptime] units: usize,
) {
    let span = comptime![dk / lanes];
    let keys = comptime![units / lanes];
    let kvh = CUBE_POS_X as usize / usize::cast_from(splits);
    let s = CUBE_POS_X as usize % usize::cast_from(splits);
    let row = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let lane = tid % lanes;
    let slot = tid / lanes;
    let nh = usize::cast_from(n_head);
    let width = usize::cast_from(max_blocks) * 16usize;
    let lo = usize::cast_from(ranges[row * 2usize]);
    let hi = usize::cast_from(ranges[row * 2usize + 1usize]);
    let table_at = row * usize::cast_from(max_blocks);
    let chunk = (hi - lo + usize::cast_from(splits) - 1usize) / usize::cast_from(splits);
    let from = lo + s * chunk;
    let mut to = from + chunk;
    if to > hi {
        to = hi;
    }
    let mut part = Shared::<[f32]>::new_slice(group * units);
    // Every unit runs the same number of passes (the cube's barriers).
    let passes = (chunk + keys - 1usize) / keys;
    for pass in 0..passes {
        let p = from + pass * keys + slot;
        if p < to {
            let block = usize::cast_from(tables[table_at + p / 16usize]);
            let at =
                ((block * usize::cast_from(n_kv) + kvh) * 16usize + p % 16usize) * dk + lane * span;
            #[unroll]
            for g in 0..group {
                let q_at = (row * nh + kvh * group + g) * dk + lane * span;
                let mut score = scale - scale;
                for i in 0..span {
                    score += q[q_at + i] * pool_k[at + i];
                }
                part[g * units + tid] = score;
            }
        }
        sync_cube();
        if lane == 0usize && p < to {
            #[unroll]
            for g in 0..group {
                let mut score = part[g * units + tid];
                #[unroll]
                for l in 1..lanes {
                    score += part[g * units + tid + l];
                }
                scores[(row * nh + kvh * group + g) * width + (p - lo)] = score * scale;
            }
        }
        sync_cube();
    }
}

/// Values of the two-pass decode attention: cube `(head * splits + s,
/// row)`, one unit per value column, the online softmax of chunk `s` over
/// the scores of the first pass (every unit runs the same scalar recurrence)
/// and the weighted sum of its column; writes the partial result `[acc (dv)
/// | max | sum]` as [`paged_decode_kernel`] does.
#[cube(launch)]
fn paged_values_kernel(
    scores: &Tensor<f32>,
    pool_v: &Tensor<f32>,
    tables: &Tensor<u32>,
    ranges: &Tensor<u32>,
    part: &mut Tensor<f32>,
    n_head: u32,
    n_kv: u32,
    max_blocks: u32,
    splits: u32,
    #[comptime] dv: usize,
) {
    let head = CUBE_POS_X as usize / usize::cast_from(splits);
    let s = CUBE_POS_X as usize % usize::cast_from(splits);
    let row = CUBE_POS_Y as usize;
    let u = UNIT_POS_X as usize;
    let nh = usize::cast_from(n_head);
    let kvh = head / (nh / usize::cast_from(n_kv));
    let width = usize::cast_from(max_blocks) * 16usize;
    let lo = usize::cast_from(ranges[row * 2usize]);
    let hi = usize::cast_from(ranges[row * 2usize + 1usize]);
    let table_at = row * usize::cast_from(max_blocks);
    let chunk = (hi - lo + usize::cast_from(splits) - 1usize) / usize::cast_from(splits);
    let from = lo + s * chunk;
    let mut to = from + chunk;
    if to > hi {
        to = hi;
    }
    let s_at = (row * nh + head) * width;
    let zero = f32::cast_from(n_head - n_head);
    let mut acc = zero;
    let mut top = zero - 1.0e30f32;
    let mut total = zero;
    for p in from..to {
        let score = scores[s_at + p - lo];
        if score > top {
            let c = (top - score).exp();
            total = total * c;
            acc = acc * c;
            top = score;
        }
        let w = (score - top).exp();
        total += w;
        let block = usize::cast_from(tables[table_at + p / 16usize]);
        let v_at = ((block * usize::cast_from(n_kv) + kvh) * 16usize + p % 16usize) * dv;
        acc += w * pool_v[v_at + u];
    }
    let out_at = ((row * nh + head) * usize::cast_from(splits) + s) * (dv + 2usize);
    part[out_at + u] = acc;
    if u == 0usize {
        part[out_at + dv] = top;
        part[out_at + dv + 1usize] = total;
    }
}

/// Second pass: one unit per (row, head, element) merges the `splits`
/// partials in split order: the global maximum, then every partial rescaled
/// by `exp(max_s - max)`; the result is `sum acc_s / sum sum_s`.
#[cube(launch)]
fn paged_merge_kernel(
    part: &Tensor<f32>,
    out: &mut Tensor<f32>,
    jobs: u32,
    splits: u32,
    #[comptime] d: usize,
) {
    let job = ABSOLUTE_POS;
    if job < usize::cast_from(jobs) * d {
        let head = job / d;
        let i = job % d;
        let base = head * usize::cast_from(splits) * (d + 2usize);
        let mut top = part[base + d];
        for s in 1..usize::cast_from(splits) {
            let m = part[base + s * (d + 2usize) + d];
            if m > top {
                top = m;
            }
        }
        let mut total = top - top;
        let mut v = top - top;
        for s in 0..usize::cast_from(splits) {
            let at = base + s * (d + 2usize);
            let w = (part[at + d] - top).exp();
            total += part[at + d + 1usize] * w;
            v += part[at + i] * w;
        }
        out[job] = v / total;
    }
}

/// The query and key heads of a few rows of one sequence ready for
/// attention, in one launch: cube `(c, r)` with `c < n_head` is query head
/// `c` of row `r`, cube `(n_head + j, r)` key and value head `j`, one unit
/// per element (`units` a power of two at least `d`). A head's values come
/// from the stacked projection row `r` of `y` (`y_width` values a row; query
/// head `c` at `c * q_stride`, key head `j` at `k_at + j * d`, value head
/// `j` at `v_at + j * d`); a query or key head is RMS-normed with its weight
/// (when the layer has one) through a tree of fixed shape and rotated over
/// its first `n_dims` elements (`neox`: element `i` with `i + n_dims / 2`;
/// else `2i` with `2i + 1`) by row `r` of `cos`, `sin`. Query heads go to
/// `q_out` `[rows, n_head, d]`; key and value heads into pool row `dest[r]`
/// (`block * 16 + row`) of the pools `[n_blocks, n_kv, 16, d]`. A row's
/// arithmetic does not depend on the others.
#[cube(launch)]
fn attn_prep_kernel(
    y: &Tensor<f32>,
    q_norm: &Tensor<f32>,
    k_norm: &Tensor<f32>,
    cos: &Tensor<f32>,
    sin: &Tensor<f32>,
    q_out: &mut Tensor<f32>,
    pool_k: &mut Tensor<f32>,
    pool_v: &mut Tensor<f32>,
    dest: &Tensor<u32>,
    n_head: u32,
    n_kv: u32,
    y_width: u32,
    q_stride: u32,
    k_at: u32,
    v_at: u32,
    eps: f32,
    #[comptime] d: usize,
    #[comptime] n_dims: usize,
    #[comptime] neox: bool,
    #[comptime] rotate: bool,
    #[comptime] has_q_norm: bool,
    #[comptime] has_k_norm: bool,
    #[comptime] units: usize,
    #[comptime] steps: usize,
) {
    let half = comptime![n_dims / 2];
    let c = CUBE_POS_X as usize;
    let r = CUBE_POS_Y as usize;
    let u = UNIT_POS_X as usize;
    let nh = usize::cast_from(n_head);
    let y0 = r * usize::cast_from(y_width);
    let rope0 = r * half;
    let is_q = c < nh;
    let j = if is_q { c - c } else { c - nh };
    let mut red = Shared::<[f32]>::new_slice(units);
    let mut buf = Shared::<[f32]>::new_slice(units);
    let zero = eps - eps;
    let mut x = zero;
    if u < d {
        if is_q {
            x = y[y0 + c * usize::cast_from(q_stride) + u];
        } else {
            x = y[y0 + usize::cast_from(k_at) + j * d + u];
        }
    }
    // The head's RMS norm (a query or key head with a norm weight).
    let mut normed = false;
    if is_q {
        if comptime![has_q_norm] {
            normed = true;
        }
    } else {
        if comptime![has_k_norm] {
            normed = true;
        }
    }
    if comptime![has_q_norm || has_k_norm] {
        red[u] = x * x;
        sync_cube();
        let mut s = (u - u) + units / 2usize;
        for _ in 0..steps {
            if u < s {
                red[u] = red[u] + red[u + s];
            }
            sync_cube();
            s = s / 2usize;
        }
        let inv = 1.0f32 / (red[0] / f32::cast_from(d) + eps).sqrt();
        if normed && u < d {
            if is_q {
                x = x * inv * q_norm[u];
            } else {
                x = x * inv * k_norm[u];
            }
        }
    }
    // The rotation, each element against its partner.
    if comptime![rotate] {
        buf[u] = x;
        sync_cube();
        if u < n_dims {
            if comptime![neox] {
                if u < half {
                    x = buf[u] * cos[rope0 + u] - buf[u + half] * sin[rope0 + u];
                } else {
                    let p = u - half;
                    x = buf[p] * sin[rope0 + p] + buf[u] * cos[rope0 + p];
                }
            } else {
                let p = u / 2usize;
                if (u & 1usize) == 0usize {
                    x = buf[u] * cos[rope0 + p] - buf[u + 1usize] * sin[rope0 + p];
                } else {
                    x = buf[u - 1usize] * sin[rope0 + p] + buf[u] * cos[rope0 + p];
                }
            }
        }
    }
    if u < d {
        if is_q {
            q_out[(r * nh + c) * d + u] = x;
        } else {
            let slot = usize::cast_from(dest[r]);
            let at =
                ((slot / 16usize * usize::cast_from(n_kv) + j) * 16usize + slot % 16usize) * d + u;
            pool_k[at] = x;
            pool_v[at] = y[y0 + usize::cast_from(v_at) + j * d + u];
        }
    }
}

// --------------------------------------------------------------- extension

/// Backend operations of the paged K/V cache (see the module docs).
#[backend_extension(Cube, Fusion: cfg(feature = "provider-local-gpu"))]
pub trait PagedKernels: burn::backend::Backend {
    /// Attention of the query rows `q` `[rows, n_head, key_width]` over the
    /// pools `[n_blocks, n_kv_head, 16, row_width]` through the block `tables`
    /// `[rows, max_blocks]` and the `ranges` `[rows * 2]`: `[rows, n_head,
    /// value_width]`.
    #[fusion(dtype = q, shape = Shape::new([call.rows, call.n_head, call.v_width]))]
    fn paged_attention_decode(
        q: FloatTensor<Self>,
        pool_k: FloatTensor<Self>,
        pool_v: FloatTensor<Self>,
        tables: IntTensor<Self>,
        ranges: IntTensor<Self>,
        call: PagedLaunch,
    ) -> FloatTensor<Self>;

    /// A few rows' query heads, normed and rotated, `[rows, n_head, d]`,
    /// and the pools with their key and value rows written into the pool
    /// rows `dest` (in place when nothing else holds the pools); see
    /// [`AttnPrep`].
    #[fusion(meta = |_y, _q_norm, _k_norm, _cos, _sin, pool_k, pool_v, _dest, call| (
        TensorSpec::new(Shape::new([call.rows, call.n_head, call.d]), pool_k.dtype),
        pool_k.clone(),
        pool_v.clone(),
    ))]
    fn attn_prep(
        y: FloatTensor<Self>,
        q_norm: FloatTensor<Self>,
        k_norm: FloatTensor<Self>,
        cos: FloatTensor<Self>,
        sin: FloatTensor<Self>,
        pool_k: FloatTensor<Self>,
        pool_v: FloatTensor<Self>,
        dest: IntTensor<Self>,
        call: AttnPrep,
    ) -> (FloatTensor<Self>, FloatTensor<Self>, FloatTensor<Self>);
}

impl PagedKernels for CubeBackend {
    fn attn_prep(
        y: CubeTensor,
        q_norm: CubeTensor,
        k_norm: CubeTensor,
        cos: CubeTensor,
        sin: CubeTensor,
        pool_k: CubeTensor,
        pool_v: CubeTensor,
        dest: CubeTensor,
        call: AttnPrep,
    ) -> (CubeTensor, CubeTensor, CubeTensor) {
        let y = into_contiguous(y);
        let dest = into_contiguous(dest);
        let y_width = y.shape().dims::<2>()[1];
        let q_norm = into_contiguous(q_norm);
        let k_norm = into_contiguous(k_norm);
        let cos = into_contiguous(cos);
        let sin = into_contiguous(sin);
        // In place when nothing else holds a pool, else into a copy.
        let pool_k = if pool_k.can_mut() {
            pool_k
        } else {
            pool_k.copy()
        };
        let pool_v = if pool_v.can_mut() {
            pool_v
        } else {
            pool_v.copy()
        };
        let q_out = f32_tensor(&y, Shape::new([call.rows, call.n_head, call.d]));
        let units = call.d.next_power_of_two();
        let client = y.client.clone();
        attn_prep_kernel::launch(
            &client,
            CubeCount::Static((call.n_head + call.n_kv) as u32, call.rows as u32, 1),
            CubeDim::new_1d(units as u32),
            y.into_tensor_arg(),
            q_norm.into_tensor_arg(),
            k_norm.into_tensor_arg(),
            cos.into_tensor_arg(),
            sin.into_tensor_arg(),
            q_out.clone().into_tensor_arg(),
            pool_k.clone().into_tensor_arg(),
            pool_v.clone().into_tensor_arg(),
            dest.into_tensor_arg(),
            call.n_head as u32,
            call.n_kv as u32,
            y_width as u32,
            call.q_stride as u32,
            call.k_at as u32,
            call.v_at as u32,
            call.eps,
            call.d,
            call.n_dims,
            call.neox,
            call.rotate,
            call.q_norm,
            call.k_norm,
            units,
            units.trailing_zeros() as usize,
        );
        (q_out, pool_k, pool_v)
    }

    fn paged_attention_decode(
        q: CubeTensor,
        pool_k: CubeTensor,
        pool_v: CubeTensor,
        tables: CubeTensor,
        ranges: CubeTensor,
        call: PagedLaunch,
    ) -> CubeTensor {
        // The kernels index the buffers linearly.
        let q = into_contiguous(q);
        let pool_k = into_contiguous(pool_k);
        let pool_v = into_contiguous(pool_v);
        let tables = into_contiguous(tables);
        let ranges = into_contiguous(ranges);
        let [rows, n_head, dk] = q.shape().dims::<3>();
        let [_, n_kv, block, k_row] = pool_k.shape().dims::<4>();
        let v_row = pool_v.shape().dims::<4>()[3];
        let dv = call.v_width;
        debug_assert_eq!(dk, k_row);
        debug_assert!(dv <= v_row);
        debug_assert_eq!(block, BLOCK_SIZE);
        let max_blocks = tables.shape().dims::<2>()[1];
        // One block per split spreads a long context over many cubes (one
        // cube has only the query heads of a KV head as units). The count
        // depends on the table width alone.
        let splits = max_blocks.clamp(1, MAX_SPLITS);
        let client = q.client.clone();
        let part = f32_tensor(&q, Shape::new([rows * n_head * splits * (dv + 2)]));
        let out = f32_tensor(&q, Shape::new([rows, n_head, dv]));
        if v_row == dv && dv <= MAX_VALUE_UNITS {
            // Values in their own pool: the scores of every key in one
            // launch (one unit per key), then one unit per value column.
            let scores = f32_tensor(&q, Shape::new([rows * n_head * max_blocks * BLOCK_SIZE]));
            paged_scores_kernel::launch(
                &client,
                CubeCount::Static((n_kv * splits) as u32, rows as u32, 1),
                CubeDim::new_1d(SCORE_UNITS as u32),
                q.into_tensor_arg(),
                pool_k.into_tensor_arg(),
                tables.clone().into_tensor_arg(),
                ranges.clone().into_tensor_arg(),
                scores.clone().into_tensor_arg(),
                call.scale,
                n_head as u32,
                n_kv as u32,
                max_blocks as u32,
                splits as u32,
                dk,
                n_head / n_kv,
                score_lanes(dk),
                SCORE_UNITS,
            );
            paged_values_kernel::launch(
                &client,
                CubeCount::Static((n_head * splits) as u32, rows as u32, 1),
                CubeDim::new_1d(dv as u32),
                scores.into_tensor_arg(),
                pool_v.into_tensor_arg(),
                tables.into_tensor_arg(),
                ranges.into_tensor_arg(),
                part.clone().into_tensor_arg(),
                n_head as u32,
                n_kv as u32,
                max_blocks as u32,
                splits as u32,
                dv,
            );
        } else {
            paged_decode_kernel::launch(
                &client,
                CubeCount::Static((n_kv * splits) as u32, rows as u32, 1),
                CubeDim::new_1d((n_head / n_kv) as u32),
                q.into_tensor_arg(),
                pool_k.into_tensor_arg(),
                pool_v.into_tensor_arg(),
                tables.into_tensor_arg(),
                ranges.into_tensor_arg(),
                part.clone().into_tensor_arg(),
                call.scale,
                n_head as u32,
                n_kv as u32,
                max_blocks as u32,
                splits as u32,
                v_row as u32,
                dk,
                dv,
            );
        }
        let jobs = rows * n_head;
        let dim = CubeDim::new(&client, jobs * dv);
        let count = calculate_cube_count_elemwise(&client, jobs * dv, dim);
        paged_merge_kernel::launch(
            &client,
            count,
            dim,
            part.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            jobs as u32,
            splits as u32,
            dv,
        );
        out
    }
}

// ---------------------------------------------------------- tensor wrappers

use burn::backend::Dispatch;
use burn::tensor::{Int, Tensor as BTensor};

/// [`PagedKernels::paged_attention_decode`] on tensors: `q` is `[rows,
/// n_head, key_width]`, the pools `[n_blocks, n_kv_head, 16, row_width]`
/// (`key_width` wide keys), `tables` `[rows, max_blocks]` and `ranges`
/// `[rows * 2]`. The result is `[rows, n_head, value_width]`: the key width
/// unless `call.v_width` says the values are the leading columns of a wider
/// (key) row.
pub(crate) fn decode(
    q: BTensor<3>,
    pool_k: BTensor<4>,
    pool_v: BTensor<4>,
    tables: BTensor<2, Int>,
    ranges: BTensor<1, Int>,
    call: &PagedCall,
) -> BTensor<3> {
    let [rows, n_head, dk] = q.dims();
    let launch = PagedLaunch {
        scale: call.scale,
        rows,
        n_head,
        v_width: call.v_width.unwrap_or(dk),
    };
    BTensor::from_dispatch(<Dispatch as PagedKernels>::paged_attention_decode(
        q.into_dispatch(),
        pool_k.into_dispatch(),
        pool_v.into_dispatch(),
        tables.into_dispatch(),
        ranges.into_dispatch(),
        launch,
    ))
}

/// [`PagedKernels::attn_prep`] on tensors: `y` `[rows, width]`, the norm
/// weights `[d]` (any tensor when the call has none), the RoPE rows `[1, 1,
/// rows, n_dims / 2]` (any tensor when it does not rotate), the pools and
/// the pool row of every row, `dest` `[rows]`. Returns the query heads
/// `[rows, n_head, d]` and the written pools.
#[expect(
    clippy::too_many_arguments,
    reason = "the row, the weights, the RoPE rows and both pools are independent tensors"
)]
pub(crate) fn attn_prep(
    y: BTensor<2>,
    q_norm: BTensor<1>,
    k_norm: BTensor<1>,
    cos: BTensor<4>,
    sin: BTensor<4>,
    pool_k: BTensor<4>,
    pool_v: BTensor<4>,
    dest: BTensor<1, Int>,
    call: &AttnPrep,
) -> (BTensor<3>, BTensor<4>, BTensor<4>) {
    assert!(
        call.d <= MAX_PREP_DIM && call.n_dims <= call.d,
        "head of {}",
        call.d
    );
    let (q, k, v) = <Dispatch as PagedKernels>::attn_prep(
        y.into_dispatch(),
        q_norm.into_dispatch(),
        k_norm.into_dispatch(),
        cos.into_dispatch(),
        sin.into_dispatch(),
        pool_k.into_dispatch(),
        pool_v.into_dispatch(),
        dest.into_dispatch(),
        call.clone(),
    );
    (
        BTensor::from_dispatch(q),
        BTensor::from_dispatch(k),
        BTensor::from_dispatch(v),
    )
}
