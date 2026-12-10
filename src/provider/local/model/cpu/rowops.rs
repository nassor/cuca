//! Row helpers on plain `f32` slices shared by several CPU layer kinds.

#[cfg(any(
    feature = "provider-local-deepseek41",
    feature = "provider-local-qwen4"
))]
use candle_core::{Device, Tensor};

#[cfg(any(
    feature = "provider-local-deepseek41",
    feature = "provider-local-qwen4"
))]
use super::super::paged::{BLOCK_SIZE, NO_BLOCK};
#[cfg(any(
    feature = "provider-local-deepseek41",
    feature = "provider-local-qwen4"
))]
use super::QMatMul;

/// `a . b` with eight running partial sums, combined in a fixed order.
#[cfg(any(
    test,
    feature = "provider-local-deepseek41",
    feature = "provider-local-qwen4"
))]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let ((a8, ar), (b8, br)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut tail = 0.0;
    for (x, y) in ar.iter().zip(br) {
        tail += x * y;
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// `x` through the weight `w`: `rows` is `t` rows of `k` floats.
#[cfg(any(
    feature = "provider-local-deepseek41",
    feature = "provider-local-qwen4"
))]
pub(super) fn mm(w: &QMatMul, rows: &[f32], k: usize) -> candle_core::Result<Vec<f32>> {
    let t = rows.len() / k;
    let x = Tensor::from_slice(rows, (1, t, k), &Device::Cpu)?;
    w.forward(&x)?.flatten_all()?.to_vec1::<f32>()
}

/// `out = w * (x / rms(x))`.
#[cfg(any(
    feature = "provider-local-deepseek41",
    feature = "provider-local-qwen4"
))]
pub(super) fn rms_row(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let inv = 1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt();
    for ((o, &x), &w) in out.iter_mut().zip(x).zip(w) {
        *o = w * (x * inv);
    }
}

/// The row of position/row `i` of a paged pool of rows of `width` floats.
#[cfg(any(
    feature = "provider-local-deepseek41",
    feature = "provider-local-qwen4"
))]
pub(super) fn pool_row(table: &[u32], i: usize, width: usize) -> Option<usize> {
    let b = *table.get(i / BLOCK_SIZE)?;
    (b != NO_BLOCK).then(|| (b as usize * BLOCK_SIZE + i % BLOCK_SIZE) * width)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_the_plain_sum() {
        let a: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..37).map(|i| (i as f32 * 0.11).cos()).collect();
        let expected: f64 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        assert!((f64::from(dot(&a, &b)) - expected).abs() < 1e-5);
    }
}
