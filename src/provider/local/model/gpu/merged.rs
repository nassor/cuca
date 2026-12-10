//! A merged or split pair of projections over one input (Qwen 3.5 and Qwen4
//! delta-net weights, Qwen4 gated sites) on the GPU.

#[cfg(feature = "provider-local-qwen4")]
use burn::tensor::Tensor;

#[cfg(feature = "provider-local-qwen4")]
use super::linear;
use super::{Weight, WeightReader};
use crate::error::CucaError;

/// Two projections of one input: one merged `[a | b]` matrix (with the first
/// part's output rows) or the two matrices.
pub(super) enum GPair {
    Merged(
        Weight,
        #[cfg_attr(
            not(feature = "provider-local-qwen4"),
            expect(dead_code, reason = "read only by the Qwen4 gated sites")
        )]
        usize,
    ),
    Split(Weight, Weight),
}

#[cfg(feature = "provider-local-qwen4")]
impl GPair {
    /// Both outputs over `x [t, in]`, split along the last dimension.
    pub(super) fn forward(&self, x: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        match self {
            GPair::Merged(w, first) => {
                let y = linear(x, w);
                let [_, n] = y.dims();
                (
                    y.clone().narrow(1, 0, *first),
                    y.narrow(1, *first, n - first),
                )
            }
            GPair::Split(a, b) => (linear(x.clone(), a), linear(x, b)),
        }
    }
}

/// The pair `names` (full tensor names: the merged one, then the halves)
/// with `rows` output rows per part over `cols` inputs.
pub(super) fn load_pair(
    reader: &mut WeightReader<'_>,
    merged: bool,
    names: [&str; 3],
    rows: [usize; 2],
    cols: usize,
) -> Result<GPair, CucaError> {
    if merged {
        Ok(GPair::Merged(
            reader.matrix(names[0], rows[0] + rows[1], cols)?,
            rows[0],
        ))
    } else {
        Ok(GPair::Split(
            reader.matrix(names[1], rows[0], cols)?,
            reader.matrix(names[2], rows[1], cols)?,
        ))
    }
}
