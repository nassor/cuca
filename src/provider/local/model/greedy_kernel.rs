//! The greedy choice of logits rows on the GPU (CubeCL): the token id of
//! each row's maximum, so a greedy step reads back one id per row instead of
//! a row of the whole vocabulary (a megabyte for a 248,320-id head), and the
//! host does not scan it.
//!
//! One cube of [`UNITS`] units per row. Each unit walks the columns `u, u +
//! UNITS, ...` and keeps the best `(value, id)` it saw; the units' pairs then
//! meet in a shared-memory tree of fixed shape. The choice is the host's
//! [`greedy`](crate::provider::local::sampler::greedy) on the same values,
//! ties included:
//!
//! - a value beats another when it is larger (`>`: a NaN never wins, `-0.0`
//!   and `0.0` are equal), and of two equal values the lower token id wins,
//!   so the pick is the first maximum in token-id order;
//! - a row with no value above `-inf` picks id 0.
//!
//! A masked id (`tokenizer.ggml.suppress_tokens`, bits of `mask`, 31 per
//! word) counts as `-inf`, as `mask_suppressed` sets it on the host. A row
//! whose columns are not the ids `0..width` (a draft vocabulary list) maps
//! column `c` to the id `ids[c]`, the id the tie and the result use.
//!
//! With `prob`, the launch also returns the pick's probability under a
//! softmax at temperature 1 over the row's values above `-inf`, `1 / Σ
//! exp(v - max)` (0 when the maximum or the sum is not finite), what
//! [`greedy_with_prob`](crate::provider::local::sampler::greedy_with_prob)
//! computes on the host up to float rounding (the sum's order differs). A
//! row's result does not depend on the rows beside it.
//!
//! The kernel is safe Rust (`#[cube(launch)]`, the checked `launch`) reached
//! through burn's `backend_extension`, like
//! [`norm_kernel`](super::norm_kernel).

// The `#[cube]` kernel is Rust the CubeCL macro translates: it needs runtime
// values built from runtime values, plain `x = x / 2` and nested `if`s.
#![allow(
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]

use burn::backend::{backend_extension, tensor::FloatTensor, tensor::IntTensor};
use burn::cubecl::CubeDim;
use burn::cubecl::prelude::*;
use burn::tensor::Shape;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};

use super::gpu::f32_tensor;

/// Units of a row's cube (a power of two: the reduction tree is the same
/// for every row) and the depth of the tree.
const UNITS: usize = 1024;
const STEPS: usize = 10;

/// Ids of one word of the mask (31: a word stays a non-negative `i32`).
pub(crate) const MASK_BITS: u32 = 31;

/// Most rows of one launch (one cube per row along the grid's first
/// dimension).
const MAX_ROWS: usize = 65_535;

/// The shape of one [`greedy`] launch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GreedyCall {
    pub(crate) rows: usize,
    /// Columns of a row.
    pub(crate) width: usize,
    /// `mask` holds suppressed ids.
    pub(crate) masked: bool,
    /// `ids` maps the columns to token ids.
    pub(crate) mapped: bool,
    /// The pick's probability is computed too.
    pub(crate) prob: bool,
}

// ---------------------------------------------------------------- kernels

/// Cube `r` is row `r`; see the module docs. `out[2r]` holds the pick's id
/// (its bits) and `out[2r + 1]` its probability (0 without `prob`).
#[cube(launch)]
fn greedy_kernel(
    logits: &Tensor<f32>,
    mask: &Tensor<i32>,
    ids: &Tensor<i32>,
    out: &mut Tensor<f32>,
    width: u32,
    #[comptime] masked: bool,
    #[comptime] mapped: bool,
    #[comptime] prob: bool,
    #[comptime] units: usize,
    #[comptime] steps: usize,
) {
    let row = CUBE_POS_X as usize;
    let u = UNIT_POS_X as usize;
    let w = usize::cast_from(width);
    let at = row * w;
    let ninf = f32::reinterpret(0xFF80_0000u32);
    let iters = (w + units - 1usize) / units;
    let mut best = ninf;
    let mut key = width - width;
    for k in 0..iters {
        let c = k * units + u;
        if c < w {
            let mut v = logits[at + c];
            let mut id = u32::cast_from(c);
            if comptime![mapped] {
                id = u32::cast_from(ids[c]);
            }
            if comptime![masked] {
                let word = u32::cast_from(mask[usize::cast_from(id / 31u32)]);
                if ((word >> (id % 31u32)) & 1u32) != 0u32 {
                    v = ninf;
                }
            }
            if v > best {
                best = v;
                key = id;
            } else if v == best {
                if id < key {
                    key = id;
                }
            }
        }
    }
    let mut vals = Shared::<[f32]>::new_slice(units);
    let mut keys = Shared::<[u32]>::new_slice(units);
    vals[u] = best;
    keys[u] = key;
    sync_cube();
    let mut st = (u - u) + units / 2usize;
    for _ in 0..steps {
        if u < st {
            let vb = vals[u + st];
            let kb = keys[u + st];
            let va = vals[u];
            if vb > va {
                vals[u] = vb;
                keys[u] = kb;
            } else if vb == va {
                if kb < keys[u] {
                    keys[u] = kb;
                }
            }
        }
        sync_cube();
        st = st / 2usize;
    }
    let max = vals[0];
    let mut pick = width - width;
    if max > ninf {
        pick = keys[0];
    }
    let pinf = f32::reinterpret(0x7F80_0000u32);

    let mut p = max - max;
    if comptime![prob] {
        let zero = max - max;
        let mut sum = zero;
        if max > ninf {
            for k in 0..iters {
                let c = k * units + u;
                if c < w {
                    let mut v = logits[at + c];
                    if comptime![masked] {
                        let mut id = u32::cast_from(c);
                        if comptime![mapped] {
                            id = u32::cast_from(ids[c]);
                        }
                        let word = u32::cast_from(mask[usize::cast_from(id / 31u32)]);
                        if ((word >> (id % 31u32)) & 1u32) != 0u32 {
                            v = ninf;
                        }
                    }
                    if v > ninf {
                        sum += (v - max).exp();
                    }
                }
            }
        }
        sync_cube();
        vals[u] = sum;
        sync_cube();
        let mut st = (u - u) + units / 2usize;
        for _ in 0..steps {
            if u < st {
                vals[u] = vals[u] + vals[u + st];
            }
            sync_cube();
            st = st / 2usize;
        }
        let total = vals[0];
        // `max` finite (below +inf too) and a finite, positive sum.
        if max > ninf && max < pinf && total > zero && total < pinf {
            p = (zero + 1.0f32) / total;
        }
    }
    if u == 0usize {
        out[2usize * row] = f32::reinterpret(pick);
        out[2usize * row + 1usize] = p;
    }
}

// --------------------------------------------------------------- extension

/// Backend operation of the greedy choice (see the module docs).
#[backend_extension(Cube, Fusion: cfg(feature = "provider-local-gpu"))]
pub trait GreedyKernels: burn::backend::Backend {
    /// `[rows, 2]`: every row's pick (the id's bits as an f32) and its
    /// probability. `mask` and `ids` are read only when `call` says so (any
    /// int tensor otherwise).
    #[fusion(dtype = logits, shape = Shape::new([call.rows, 2]))]
    fn greedy(
        logits: FloatTensor<Self>,
        mask: IntTensor<Self>,
        ids: IntTensor<Self>,
        call: GreedyCall,
    ) -> FloatTensor<Self>;
}

impl GreedyKernels for CubeBackend {
    fn greedy(
        logits: CubeTensor,
        mask: CubeTensor,
        ids: CubeTensor,
        call: GreedyCall,
    ) -> CubeTensor {
        let logits = into_contiguous(logits);
        let mask = into_contiguous(mask);
        let ids = into_contiguous(ids);
        assert!(
            call.rows <= MAX_ROWS,
            "a greedy launch of {} rows exceeds the grid",
            call.rows
        );
        let out = f32_tensor(&logits, Shape::new([call.rows, 2]));
        let client = logits.client.clone();
        greedy_kernel::launch(
            &client,
            CubeCount::Static(call.rows as u32, 1, 1),
            CubeDim::new_1d(UNITS as u32),
            logits.into_tensor_arg(),
            mask.into_tensor_arg(),
            ids.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            call.width as u32,
            call.masked,
            call.mapped,
            call.prob,
            UNITS,
            STEPS,
        );
        out
    }
}

// ---------------------------------------------------------- tensor wrappers

use burn::backend::Dispatch;
use burn::tensor::{Int, Tensor as BTensor};

/// The greedy pick of every row of `logits` `[rows, width]` and, with
/// `prob`, its probability, as `[rows, 2]` (read back with [`picks`]).
/// `mask` holds the suppressed ids ([`mask_words`]), `ids` the token id of
/// every column when the columns are not the ids `0..width`; `none` is any
/// int tensor, standing in for what the call lacks.
pub(crate) fn greedy(
    logits: BTensor<2>,
    mask: Option<&BTensor<1, Int>>,
    ids: Option<&BTensor<1, Int>>,
    none: &BTensor<1, Int>,
    prob: bool,
) -> BTensor<2> {
    let [rows, width] = logits.dims();
    let call = GreedyCall {
        rows,
        width,
        masked: mask.is_some(),
        mapped: ids.is_some(),
        prob,
    };
    BTensor::from_dispatch(<Dispatch as GreedyKernels>::greedy(
        logits.into_dispatch(),
        mask.unwrap_or(none).clone().into_dispatch(),
        ids.unwrap_or(none).clone().into_dispatch(),
        call,
    ))
}

/// The words of the mask of the suppressed `ids` over a vocabulary of
/// `vocab` ids ([`MASK_BITS`] ids per word); ids outside it are ignored.
pub(crate) fn mask_words(ids: &[u32], vocab: usize) -> Vec<i32> {
    let mut words = vec![0i32; vocab.div_ceil(MASK_BITS as usize).max(1)];
    for &id in ids {
        if (id as usize) < vocab {
            words[(id / MASK_BITS) as usize] |= 1 << (id % MASK_BITS);
        }
    }
    words
}

/// The picks and probabilities of a [`greedy`] result read back as host
/// values: `(id, probability)` per row.
pub(crate) fn picks(values: &[f32]) -> impl Iterator<Item = (u32, f32)> + '_ {
    values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[id, p]| (id.to_bits(), p))
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;

    use super::super::gpu::{kernel_test_device, read_f32};
    use super::*;
    use crate::provider::local::sampler::{greedy as host_greedy, greedy_with_prob};

    fn run(
        rows: &[Vec<f32>],
        suppress: &[u32],
        cols: Option<&[u32]>,
        vocab: usize,
    ) -> Option<Vec<(u32, f32)>> {
        let device = kernel_test_device()?;
        let width = rows[0].len();
        let flat: Vec<f32> = rows.concat();
        let logits = BTensor::<2>::from_data(TensorData::new(flat, [rows.len(), width]), &device);
        let none = BTensor::<1, Int>::zeros([1], &device);
        let mask = (!suppress.is_empty()).then(|| {
            let words = mask_words(suppress, vocab);
            let n = words.len();
            BTensor::<1, Int>::from_data(TensorData::new(words, [n]), &device)
        });
        let ids = cols.map(|c| {
            let v: Vec<i32> = c.iter().map(|&i| i as i32).collect();
            BTensor::<1, Int>::from_data(TensorData::new(v, [c.len()]), &device)
        });
        let out = greedy(logits, mask.as_ref(), ids.as_ref(), &none, true);
        Some(picks(&read_f32(out, "picks").unwrap()).collect())
    }

    /// The host's choice of a row over the whole vocabulary: the columns
    /// scattered to their ids (`-inf` elsewhere), the suppressed ids masked.
    fn host(row: &[f32], suppress: &[u32], cols: Option<&[u32]>, vocab: usize) -> (u32, f32) {
        let mut buf = vec![f32::NEG_INFINITY; vocab];
        for (c, &v) in row.iter().enumerate() {
            buf[cols.map_or(c, |m| m[c] as usize)] = v;
        }
        for &id in suppress {
            buf[id as usize] = f32::NEG_INFINITY;
        }
        let (id, prob) = greedy_with_prob(&buf);
        assert_eq!(id, host_greedy(&buf));
        (id, prob)
    }

    fn check(rows: &[Vec<f32>], suppress: &[u32], cols: Option<&[u32]>, vocab: usize) {
        let Some(got) = run(rows, suppress, cols, vocab) else {
            return;
        };
        for (row, (id, prob)) in rows.iter().zip(got) {
            let (want, want_prob) = host(row, suppress, cols, vocab);
            assert_eq!(id, want, "pick of {row:?}");
            // The sums meet in another order (and the device's `exp` may
            // round otherwise): rounding only.
            assert!(
                (prob - want_prob).abs() <= 1e-3 * want_prob.max(1e-30),
                "probability {prob} against {want_prob}"
            );
        }
    }

    #[test]
    fn greedy_picks_the_first_maximum_like_the_host() {
        let nan = f32::NAN;
        let (inf, ninf) = (f32::INFINITY, f32::NEG_INFINITY);
        // Ties between units, within a unit, signed zeros, NaN, infinities,
        // a row of -inf and a row with nothing above -inf but NaN.
        let width = 3000;
        let mut rows = Vec::new();
        let mut tie = vec![0.5f32; width];
        tie[7] = 2.0;
        tie[1031] = 2.0;
        tie[2900] = 2.0;
        rows.push(tie);
        let mut zeros = vec![-1.0f32; width];
        zeros[2047] = -0.0;
        zeros[5] = 0.0;
        zeros[3] = -0.0;
        rows.push(zeros);
        let mut nans = vec![nan; width];
        nans[1500] = -3.0;
        nans[2500] = -3.0;
        rows.push(nans);
        rows.push(vec![ninf; width]);
        rows.push(vec![nan; width]);
        let mut infs = vec![1.0f32; width];
        infs[999] = inf;
        infs[10] = inf;
        rows.push(infs);
        let ramp: Vec<f32> = (0..width)
            .map(|i| ((i * 7919) % 1013) as f32 * 0.01)
            .collect();
        rows.push(ramp);
        check(&rows, &[], None, width);
        // Suppressed ids, the maximum among them.
        let mut s = vec![0.0f32; width];
        s[42] = 9.0;
        s[2999] = 9.0;
        s[100] = 8.0;
        check(&[s], &[42, 2999, 31, 62], None, width);
    }

    #[test]
    fn greedy_maps_columns_to_ids_and_breaks_ties_by_id() {
        // Columns hold the ids in no order; equal values go to the lowest
        // id, not the lowest column.
        let vocab = 5000;
        let cols: Vec<u32> = (0..2000u32).map(|c| (c * 37 + 11) % vocab as u32).collect();
        let mut row = vec![0.25f32; cols.len()];
        row[1500] = 3.0;
        row[200] = 3.0;
        row[1999] = 3.0;
        let flat = vec![0.0f32; cols.len()];
        check(&[row.clone(), flat], &[], Some(&cols), vocab);
        check(&[row], &[cols[200]], Some(&cols), vocab);
    }
}
