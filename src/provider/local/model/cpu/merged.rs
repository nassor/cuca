//! A merged or split pair of projections over one input (Qwen 3.5 and Qwen4
//! delta-net weights, Qwen4 gated sites) on the CPU.

use candle_core::{D, Tensor};

use super::{Loader, QMatMul};
use crate::error::CucaError;

/// Two projections of one input: one merged `[a | b]` matrix (the first
/// part's output rows) or the two matrices.
pub(super) enum Pair {
    Merged(QMatMul, usize),
    Split(QMatMul, QMatMul),
}

impl Pair {
    /// Both outputs over `x`, split along the last dimension.
    pub(super) fn forward(&self, x: &Tensor) -> candle_core::Result<(Tensor, Tensor)> {
        match self {
            Pair::Merged(w, first) => {
                let y = w.forward(x)?;
                let n = y.dim(D::Minus1)?;
                Ok((
                    y.narrow(D::Minus1, 0, *first)?.contiguous()?,
                    y.narrow(D::Minus1, *first, n - first)?.contiguous()?,
                ))
            }
            Pair::Split(a, b) => Ok((a.forward(x)?, b.forward(x)?)),
        }
    }
}

/// The pair `names` (full tensor names: the merged one, then the halves)
/// with `rows` output rows per part over `cols` inputs.
pub(super) fn load_pair(
    loader: &mut Loader<'_>,
    merged: bool,
    names: [&str; 3],
    rows: [usize; 2],
    cols: usize,
) -> Result<Pair, CucaError> {
    if merged {
        Ok(Pair::Merged(
            loader.matmul(names[0], &[rows[0] + rows[1], cols])?,
            rows[0],
        ))
    } else {
        Ok(Pair::Split(
            loader.matmul(names[1], &[rows[0], cols])?,
            loader.matmul(names[2], &[rows[1], cols])?,
        ))
    }
}
