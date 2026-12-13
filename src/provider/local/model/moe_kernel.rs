//! Fused mixture-of-experts kernels for the GPU engine (CubeCL).
//!
//! burn's quantized matmuls cannot gather the weights of a data-dependent
//! subset of experts (`q_select` dequantizes), and a matmul triple per
//! selected expert would be host-bound and need the routing on the host.
//! These kernels read the experts' weights straight from a
//! per-layer *pool* of expert slots held as one `u32` tensor, indexed by the
//! router's own output:
//!
//! 1. [`MoeKernels::moe_route`]: the expert scores of the router logits
//!    (softmax, or `sqrt(softplus)`, see [`Scoring`]; [`MoeKernels::moe_route_biased`]
//!    adds a selection-only bias) and the top-`k` per token, as `[ids (tokens
//!    * k) | weights (tokens * k)]` in one f32 tensor;
//! 2. [`MoeKernels::moe_up`]: `act(gate . x) * (up . x)` for every (token,
//!    expert) pair, with an optional SwiGLU clamp;
//! 3. [`MoeKernels::moe_down`]: the down projection, scaled by the routing
//!    weight, into a per-pair scratch;
//! 4. [`MoeKernels::moe_sum`]: the scratch summed over the `k` experts of a
//!    token in expert order;
//! 5. [`MoeKernels::moe_write_slot`]: one expert's packed words into a slot.
//!
//! The dense weights (attention projections, dense FFNs, the LM head) use the
//! same block formats and dot-row arithmetic through two more operations,
//! with a block-major word order ([`DenseLayout`]) so that the threads of a
//! launch, one per output row, read consecutive blocks:
//!
//! - [`MoeKernels::dense_gemv`]: `x . w` for a few input rows (decode,
//!   batched decode, verification). With several rows a thread reads each
//!   block once for up to [`GEMV_TOKENS`] rows ([`block_tokens`]) and, for
//!   Q4_0, Q4_1, Q8_0, IQ4_NL, MXFP4, f32, Q4_K, Q5_K, Q6_K and IQ4_XS,
//!   decodes it once too (the other formats decode it per row, from the
//!   cache); each
//!   row's sum is the same f32 expression in the same order as alone, so a
//!   row's result does not depend on the rows beside it;
//! - [`MoeKernels::dense_gemv_parts`]: the same over a weight of two to
//!   four row chunks of different formats in one launch (the projections
//!   of one input stacked across dtypes: a delta-net layer's, an attention
//!   layer's `[q | k | v | gate]`);
//! - [`MoeKernels::dense_dequant`]: a slice of rows of the weight as f32,
//!   which a prefill multiplies with burn's float matmul when [`mma`] does
//!   not decode the format.
//!
//! The expert kernels keep one pair per cube row: reading an expert once for
//! all its pairs of a pass (grouping the pairs by expert, decoding a block
//! once for several pairs) measured no faster on a Radeon AI PRO R9700 even
//! with every token routed to the same experts, the cost being each pair's
//! multiply-adds rather than the weight reads.
//!
//! The prefill's products of many rows run on the device's matrix cores
//! instead ([`mma`]): the dense weights, and a resident pool's experts with
//! the pairs grouped by expert. An expert's matrices are in the dense
//! layout's block-major order too ([`pack_expert`]), so both read the
//! blocks of consecutive rows from consecutive words.
//!
//! A dense weight may also be f32 words ([`DenseLayout::f32`], 32 values per
//! block, no scale): a router and other small float projections that a
//! decode step multiplies here instead of with burn's float matmul. The
//! [`fused`] kernels run these dot products with the elementwise steps
//! around them in one launch.
//!
//! The kernels are the only code here that is not plain tensor algebra. They
//! are written in safe Rust (`#[cube(launch)]` with the checked `launch`),
//! reach the backend through burn's `backend_extension` (the generated
//! `Fusion` glue registers them as opaque operations) and read the pool in
//! this module's own layout ([`ExpertFormat`], [`pack_dense`]), not burn's
//! quantized layout, so burn's autotune keys do not apply to them.
//!
//! The sum over experts is a separate kernel with a fixed order so that the
//! result of a layer does not depend on how its experts were grouped into
//! passes (a tiered model computes the experts of a long prompt in several
//! passes): tiered placements agree bit for bit with each other. Against a
//! resident load they agree to float rounding only: the resident layer never
//! reads the router output back, a tiered one does, which splits burn's fused
//! elementwise kernels around the layer at different places.
//!
//! MXFP4 matrices (OCP microscaling FP4: 32 E2M1 values and one E8M0 scale
//! byte per 17 file bytes) are read as the file stores them, with no
//! requantization: the 16 nibble bytes of a block are 4 `u32` words (byte `j`
//! holds element `j` in its low nibble and element `j + 16` in its high one)
//! and the scale bytes follow the values, four per word. A nibble selects one
//! of the doubled E2M1 values `{0, 1, 2, 3, 4, 6, 8, 12}` (sign in bit 3) and
//! the block scale is `2^(e - 128)` (ggml's half scale of the E8M0 byte `e`).
//! The dot products multiply them with the f32 activations; the CPU engine
//! rounds the activations to Q8_0 first, so the engines agree loosely.
//!
//! The K-quants (Q2_K to Q6_K, Q8_K), the I-quants (IQ1_S, IQ1_M, IQ2_XXS,
//! IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS), the ternary types (TQ1_0, TQ2_0)
//! and NVFP4 are read as the file stores them too, one block per (thread, row
//! or lane) decoded by the `native` module: the file's bytes of every block,
//! padded to whole words (at most 3 bytes per 256 or 64 values, under 0.1
//! bit per value), in a word-major order. Their dot products decode the same
//! f32 expressions as `quant::dequant_row` and multiply them with the f32
//! activations. The grids, sign table and scale table of the I-quants are one
//! small device tensor per model load and device ([`tables_tensor`]) that
//! every call passes next to the pool. IQ4_NL (32 values) keeps the Q4_0 word
//! layout and reads its nibbles through the same table. The kernels take the
//! formats of the gate, up and down matrices as comptime arguments, so each
//! format mix compiles to a kernel of its own. Q5_0 and Q5_1 (32-value
//! blocks of 22 and 24 bytes, both held in 24) are native too, 6 bits per
//! value. Only Q8_1 and I8 are still requantized to Q8_0.

// The `#[cube]` kernels are Rust the CubeCL macro translates: it needs runtime
// values built from runtime values (`tid - tid` is a runtime zero where a
// literal would be evaluated by rustc), plain `x = x / 2` and nested `if`s.
#![allow(
    clippy::eq_op,
    clippy::assign_op_pattern,
    clippy::collapsible_if,
    clippy::manual_div_ceil,
    clippy::too_many_arguments
)]

use std::sync::Arc;

use burn::backend::{TensorMetadata, backend_extension, tensor::FloatTensor, tensor::IntTensor};
use burn::cubecl::prelude::*;
use burn::cubecl::{CubeDim, calculate_cube_count_elemwise};
use burn::tensor::Shape;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use candle_core::quantized::GgmlDType;

use super::gpu::f32_tensor;
use super::quant::dequant_row;
use crate::error::CucaError;
use crate::provider::local::gguf::GgufType;

pub(crate) mod fused;
pub(crate) mod mma;
mod native;

use native::{block_elems_of, code, is_native_code, kv4, native_block, native_dot, native_tokens};

/// Elements per quantization block (every format here).
pub(crate) const BLOCK: usize = 32;

/// A format the kernels read a matrix in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpertFormat {
    /// 4-bit values `(q - 8) * d`, an f16 scale per block.
    Q4_0,
    /// 4-bit values `q * d + m`, f16 scale and minimum per block.
    Q4_1,
    /// 8-bit values `q * d`, an f16 scale per block.
    Q8_0,
    /// f32 values.
    F32,
    /// OCP MXFP4: 4-bit E2M1 values (the doubled table of ggml's
    /// `kvalues_mxfp4`) times a power-of-two E8M0 scale byte per block, as the
    /// file stores them.
    Mxfp4,
    /// IQ4_NL: the 4-bit layout of Q4_0 (an f16 scale and 4 words of
    /// nibbles per block) read through the `kvalues_iq4nl` table.
    Iq4Nl,
    /// Q2_K, held as the file's 256-value blocks ([`native`]).
    Q2K,
    /// Q3_K, as the file's blocks.
    Q3K,
    /// Q4_K, as the file's blocks.
    Q4K,
    /// Q5_K, as the file's blocks.
    Q5K,
    /// Q6_K, as the file's blocks.
    Q6K,
    /// IQ4_XS, as the file's blocks.
    Iq4Xs,
    /// IQ2_XXS, as the file's blocks.
    Iq2Xxs,
    /// IQ2_XS, as the file's blocks.
    Iq2Xs,
    /// IQ2_S, as the file's blocks.
    Iq2S,
    /// IQ3_XXS, as the file's blocks.
    Iq3Xxs,
    /// IQ3_S, as the file's blocks.
    Iq3S,
    /// IQ1_S, as the file's blocks.
    Iq1S,
    /// IQ1_M, as the file's blocks.
    Iq1M,
    /// TQ1_0, as the file's blocks.
    Tq1_0,
    /// TQ2_0, as the file's blocks.
    Tq2_0,
    /// NVFP4, as the file's 64-value blocks.
    Nvfp4,
    /// Q8_K, as the file's blocks.
    Q8K,
    /// Q5_0, as the file's 32-value blocks.
    Q5_0,
    /// Q5_1, as the file's 32-value blocks.
    Q5_1,
}

impl ExpertFormat {
    /// The format of a matrix held as `dtype`: Q4_0, Q4_1, Q8_0, MXFP4, the
    /// K-quants and the float dtypes as they are, every other dtype
    /// requantized to Q8_0.
    pub(crate) fn of(dtype: impl Into<GgufType>) -> Self {
        match dtype.into() {
            GgufType::Ggml(GgmlDType::Q4_0) => Self::Q4_0,
            GgufType::Ggml(GgmlDType::Q4_1) => Self::Q4_1,
            GgufType::Ggml(GgmlDType::Q8_0) => Self::Q8_0,
            GgufType::Ggml(GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16) => Self::F32,
            GgufType::Ggml(GgmlDType::Q2K) => Self::Q2K,
            GgufType::Ggml(GgmlDType::Q3K) => Self::Q3K,
            GgufType::Ggml(GgmlDType::Q4K) => Self::Q4K,
            GgufType::Ggml(GgmlDType::Q5K) => Self::Q5K,
            GgufType::Ggml(GgmlDType::Q6K) => Self::Q6K,
            GgufType::Ggml(GgmlDType::Q8K) => Self::Q8K,
            GgufType::Ggml(GgmlDType::Q5_0) => Self::Q5_0,
            GgufType::Ggml(GgmlDType::Q5_1) => Self::Q5_1,
            GgufType::Mxfp4 => Self::Mxfp4,
            GgufType::Iq4Nl => Self::Iq4Nl,
            GgufType::Iq4Xs => Self::Iq4Xs,
            GgufType::Iq2Xxs => Self::Iq2Xxs,
            GgufType::Iq2Xs => Self::Iq2Xs,
            GgufType::Iq2S => Self::Iq2S,
            GgufType::Iq3Xxs => Self::Iq3Xxs,
            GgufType::Iq3S => Self::Iq3S,
            GgufType::Iq1S => Self::Iq1S,
            GgufType::Iq1M => Self::Iq1M,
            GgufType::Tq1_0 => Self::Tq1_0,
            GgufType::Tq2_0 => Self::Tq2_0,
            GgufType::Nvfp4 => Self::Nvfp4,
            _ => Self::Q8_0,
        }
    }

    /// The code the kernels branch on (a comptime argument).
    fn code(self) -> u32 {
        match self {
            Self::Q4_0 => code::Q4_0,
            Self::Q4_1 => code::Q4_1,
            Self::Q8_0 => code::Q8_0,
            Self::F32 => code::F32,
            Self::Mxfp4 => code::MXFP4,
            Self::Q2K => code::Q2_K,
            Self::Q3K => code::Q3_K,
            Self::Q4K => code::Q4_K,
            Self::Q5K => code::Q5_K,
            Self::Q6K => code::Q6_K,
            Self::Iq4Nl => code::IQ4_NL,
            Self::Iq4Xs => code::IQ4_XS,
            Self::Iq2Xxs => code::IQ2_XXS,
            Self::Iq2Xs => code::IQ2_XS,
            Self::Iq2S => code::IQ2_S,
            Self::Iq3Xxs => code::IQ3_XXS,
            Self::Iq3S => code::IQ3_S,
            Self::Iq1S => code::IQ1_S,
            Self::Iq1M => code::IQ1_M,
            Self::Tq1_0 => code::TQ1_0,
            Self::Tq2_0 => code::TQ2_0,
            Self::Nvfp4 => code::NVFP4,
            Self::Q8K => code::Q8_K,
            Self::Q5_0 => code::Q5_0,
            Self::Q5_1 => code::Q5_1,
        }
    }

    /// Whether the format is the file's blocks in the word-major layout of
    /// [`native`], scales and all, instead of values and scale arrays.
    fn is_native(self) -> bool {
        is_native_code(self.code())
    }

    /// Values per block: 32, or 256 for a native super-block format.
    pub(crate) fn block_elems(self) -> usize {
        block_elems_of(self.code())
    }

    /// `u32` words of values per block (a native block: all its words).
    fn value_words(self) -> usize {
        match self {
            Self::Q4_0 | Self::Q4_1 | Self::Mxfp4 | Self::Iq4Nl => 4,
            Self::Q8_0 => 8,
            Self::F32 => BLOCK,
            _ => native::block_words_of(self.code()),
        }
    }

    fn has_scale(self) -> bool {
        self != Self::F32 && !self.is_native()
    }

    fn has_min(self) -> bool {
        self == Self::Q4_1
    }

    /// Bits of one block scale (and minimum) in the scale words: an f16, or
    /// MXFP4's E8M0 byte.
    fn scale_bits(self) -> u32 {
        if self == Self::Mxfp4 { 8 } else { 16 }
    }
}

/// Words of `count` scales of `bits` bits each, packed from the low bits.
fn packed_words(count: usize, bits: u32) -> usize {
    count.div_ceil((32 / bits) as usize)
}

/// OR `value` (of `bits` bits) in as scale number `index` of `words`.
fn put_scale(words: &mut [u32], index: usize, value: u32, bits: u32) {
    let per = (32 / bits) as usize;
    words[index / per] |= value << (bits * (index % per) as u32);
}

/// Scale number `index` of `words`.
fn scale_at(words: &[u32], index: usize, bits: u32) -> u32 {
    let per = (32 / bits) as usize;
    (words[index / per] >> (bits * (index % per) as u32)) & (u32::MAX >> (32 - bits))
}

/// Where a `[rows, cols]` matrix of one expert sits in a slot of the pool:
/// its words in the block-major order of [`DenseLayout`], from `offset`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MatrixLayout {
    pub(crate) format: ExpertFormat,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// First word of the matrix in the slot.
    pub(crate) offset: usize,
}

impl MatrixLayout {
    fn blocks(&self) -> usize {
        self.rows * self.cols / self.format.block_elems()
    }

    /// Words of the scales (or minimums): two f16 per word, or four E8M0
    /// bytes per word.
    fn scale_words(&self) -> usize {
        if self.format.has_scale() {
            packed_words(self.blocks(), self.format.scale_bits())
        } else {
            0
        }
    }

    fn scale_offset(&self) -> usize {
        self.offset + self.blocks() * self.format.value_words()
    }

    fn min_offset(&self) -> usize {
        self.scale_offset() + self.scale_words()
    }

    /// Words the matrix occupies.
    pub(crate) fn words(&self) -> usize {
        let scales = usize::from(self.format.has_scale()) + usize::from(self.format.has_min());
        self.blocks() * self.format.value_words() + scales * self.scale_words()
    }
}

/// The three matrices of one expert and the words of a slot.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlotLayout {
    pub(crate) gate: MatrixLayout,
    pub(crate) up: MatrixLayout,
    pub(crate) down: MatrixLayout,
    pub(crate) words: usize,
}

impl SlotLayout {
    /// The layout of an expert of FFN width `ff` over `n_embd` inputs whose
    /// matrices are held as `dtypes` (gate, up, down).
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] when a row is not whole 32-element blocks.
    pub(crate) fn new<T: Into<GgufType>>(
        n_embd: usize,
        ff: usize,
        dtypes: [T; 3],
    ) -> Result<Self, CucaError> {
        let [gate_format, up_format, down_format] = dtypes.map(ExpertFormat::of);
        let formats = [
            (gate_format, n_embd),
            (up_format, n_embd),
            (down_format, ff),
        ];
        if !n_embd.is_multiple_of(BLOCK)
            || !ff.is_multiple_of(BLOCK)
            || formats
                .iter()
                .any(|(format, cols)| !cols.is_multiple_of(format.block_elems()))
        {
            return Err(CucaError::Config(format!(
                "expert matrices of {n_embd} inputs and {ff} features are not whole blocks of their formats"
            )));
        }
        let mut offset = 0;
        let mut next = |format, rows, cols| {
            let m = MatrixLayout {
                format,
                rows,
                cols,
                offset,
            };
            offset += m.words();
            m
        };
        let gate = next(gate_format, ff, n_embd);
        let up = next(up_format, ff, n_embd);
        let down = next(down_format, n_embd, ff);
        Ok(Self {
            gate,
            up,
            down,
            words: offset,
        })
    }

    /// Device bytes of one slot.
    pub(crate) fn bytes(&self) -> usize {
        self.words * 4
    }
}

/// The little-endian f16 bits at the start of `block` (a GGUF block's scale).
fn le16(block: &[u8]) -> u32 {
    u32::from(u16::from_le_bytes([block[0], block[1]]))
}

/// Append the words of the `[rows, cols]` matrix of type `dtype` whose file
/// bytes are `raw` to `out` in row-major block order (the order
/// [`pack_dense`] rearranges): the values of every block, then the scales
/// (f16, two per word; MXFP4's E8M0 bytes, four per word) and, for Q4_1, the
/// f16 minimums, two per word. Only the formats of values and scale arrays;
/// [`pack_dense`] writes the native formats itself.
///
/// # Errors
///
/// [`CucaError::Provider`] for a length that does not match the shape, a
/// native format, or a dtype the dequantizer cannot read.
fn pack_matrix(
    layout: &MatrixLayout,
    dtype: impl Into<GgufType>,
    raw: &[u8],
    out: &mut Vec<u32>,
) -> Result<(), CucaError> {
    let dtype = dtype.into();
    let err = |m: String| super::err(format!("expert matrix: {m}"));
    let blocks = layout.blocks();
    let vw = layout.format.value_words();
    let start = out.len();
    out.resize(start + layout.words(), 0);
    let (values, rest) = out[start..].split_at_mut(blocks * vw);
    let (scales, mins) = rest.split_at_mut(if layout.format.has_scale() {
        layout.scale_words()
    } else {
        0
    });
    // Bytes per row of a type that needs the dequantizer, which must hold
    // the rows of the matrix exactly.
    let row_bytes = || match dtype.byte_len(layout.cols) {
        Some(n) if n * layout.rows == raw.len() => Ok(n),
        _ => Err(err(format!("{} bytes of {}", raw.len(), dtype.name()))),
    };
    match layout.format {
        ExpertFormat::Q4_0 | ExpertFormat::Q4_1 | ExpertFormat::Iq4Nl => {
            let block_bytes = dtype.type_size().unwrap_or(0);
            if ExpertFormat::of(dtype) != layout.format || raw.len() != blocks * block_bytes {
                return Err(err(format!(
                    "{} bytes of {} for {blocks} blocks",
                    raw.len(),
                    dtype.name()
                )));
            }
            let head = if layout.format.has_min() { 4 } else { 2 };
            for (b, block) in raw.chunks_exact(block_bytes).enumerate() {
                put_scale(scales, b, le16(block), 16);
                if layout.format.has_min() {
                    put_scale(mins, b, le16(&block[2..]), 16);
                }
                let qs = &block[head..];
                for w in 0..4 {
                    let mut word = 0u32;
                    for i in 0..8 {
                        let e = 8 * w + i;
                        let byte = qs[e % 16];
                        let q = if e < 16 { byte & 0x0F } else { byte >> 4 };
                        word |= u32::from(q) << (4 * i);
                    }
                    values[b * 4 + w] = word;
                }
            }
        }
        ExpertFormat::Q8_0 => {
            // The file's own Q8_0 blocks, or any other quantized dtype
            // dequantized and requantized to them.
            let q8: Vec<u8>;
            let source: &[u8] = if dtype == GgufType::Ggml(GgmlDType::Q8_0) {
                raw
            } else {
                let row_bytes = row_bytes()?;
                let mut buf = vec![0f32; layout.cols];
                let mut bytes = Vec::with_capacity(blocks * 34);
                for row in raw.chunks_exact(row_bytes) {
                    dequant_row(dtype, row, 1.0, &mut buf).map_err(|e| err(e.to_string()))?;
                    super::gpu::quantize_q8_0(&buf, &mut bytes);
                }
                q8 = bytes;
                &q8
            };
            if source.len() != blocks * 34 {
                return Err(err(format!(
                    "{} bytes of Q8_0 for {blocks} blocks",
                    source.len()
                )));
            }
            for (b, block) in source.as_chunks::<34>().0.iter().enumerate() {
                put_scale(scales, b, le16(block), 16);
                for w in 0..8 {
                    let at = 2 + 4 * w;
                    values[b * 8 + w] = u32::from_le_bytes([
                        block[at],
                        block[at + 1],
                        block[at + 2],
                        block[at + 3],
                    ]);
                }
            }
        }
        ExpertFormat::F32 => {
            let row_bytes = row_bytes()?;
            let mut buf = vec![0f32; layout.cols];
            for (r, row) in raw.chunks_exact(row_bytes).enumerate() {
                dequant_row(dtype, row, 1.0, &mut buf).map_err(|e| err(e.to_string()))?;
                for (c, v) in buf.iter().enumerate() {
                    values[r * layout.cols + c] = v.to_bits();
                }
            }
        }
        ExpertFormat::Mxfp4 => {
            // The file's blocks as they are: the scale byte, then 16 bytes of
            // nibbles (byte `j`: element `j` low, element `j + 16` high).
            if dtype != GgufType::Mxfp4 || raw.len() != blocks * 17 {
                return Err(err(format!(
                    "{} bytes of {} for {blocks} blocks",
                    raw.len(),
                    dtype.name()
                )));
            }
            for (b, block) in raw.as_chunks::<17>().0.iter().enumerate() {
                put_scale(scales, b, u32::from(block[0]), 8);
                for w in 0..4 {
                    let at = 1 + 4 * w;
                    values[b * 4 + w] = u32::from_le_bytes([
                        block[at],
                        block[at + 1],
                        block[at + 2],
                        block[at + 3],
                    ]);
                }
            }
        }
        native => {
            return Err(err(format!("{native:?} has no row-major words")));
        }
    }
    Ok(())
}

/// The words of one expert (gate, up, down in this order, each as
/// [`pack_dense`] orders it) from its three matrices' file bytes, shared so
/// that a RAM-tier hit uploads without a copy.
///
/// # Errors
///
/// As [`pack_dense`].
pub(crate) fn pack_expert<T: Into<GgufType> + Copy>(
    layout: &SlotLayout,
    dtypes: [T; 3],
    gate: &[u8],
    up: &[u8],
    down: &[u8],
) -> Result<Arc<[u32]>, CucaError> {
    let mut words = Vec::with_capacity(layout.words);
    for (m, dtype, raw) in [
        (&layout.gate, dtypes[0], gate),
        (&layout.up, dtypes[1], up),
        (&layout.down, dtypes[2], down),
    ] {
        let dense = DenseLayout {
            format: m.format,
            rows: m.rows,
            cols: m.cols,
        };
        words.extend(pack_dense(&dense, dtype, raw)?);
    }
    Ok(words.into())
}

/// A dense `[rows, cols]` weight (an attention projection, a dense FFN
/// matrix, the LM head) in the layout of the kernels, the layout of a slot's
/// matrix too: block-major, so that the threads of a launch, one per row,
/// read consecutive blocks. The block `b` of row `r` is block `b *
/// rows + r`; the values of all blocks come first (4 words per Q4 or MXFP4
/// block, 8 per Q8 block), then the scales (f16, two per word; MXFP4's E8M0
/// bytes, four per word) and, for Q4_1, the f16 minimums, two per word, in the
/// same block order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseLayout {
    pub(crate) format: ExpertFormat,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

impl DenseLayout {
    /// The layout of a `[rows, cols]` weight held as `dtype`: every format
    /// the kernels read as it is (see [`ExpertFormat::of`]), every other
    /// quantized dtype (Q8_1, I8) requantized to Q8_0.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for a float dtype (floats stay f32 tensors) or
    /// a row that is not whole 32-element blocks.
    pub(crate) fn new(
        dtype: impl Into<GgufType>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, CucaError> {
        let dtype = dtype.into();
        let format = ExpertFormat::of(dtype);
        if format == ExpertFormat::F32 || !cols.is_multiple_of(format.block_elems()) {
            return Err(CucaError::Config(format!(
                "a dense {} weight of rows of {cols} values has no block layout",
                dtype.name()
            )));
        }
        Ok(Self { format, rows, cols })
    }

    /// The layout of a `[rows, cols]` weight held as f32 words (a router
    /// the matrix-vector kernel reads, see [`pack_dense`]).
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for a row that is not whole 32-element blocks.
    pub(crate) fn f32(rows: usize, cols: usize) -> Result<Self, CucaError> {
        if !cols.is_multiple_of(BLOCK) {
            return Err(CucaError::Config(format!(
                "an f32 dense weight of rows of {cols} values has no block layout"
            )));
        }
        Ok(Self {
            format: ExpertFormat::F32,
            rows,
            cols,
        })
    }

    pub(crate) fn blocks_per_row(&self) -> usize {
        self.cols / self.format.block_elems()
    }

    fn blocks(&self) -> usize {
        self.rows * self.blocks_per_row()
    }

    fn scale_words(&self) -> usize {
        if self.format.has_scale() {
            packed_words(self.blocks(), self.format.scale_bits())
        } else {
            0
        }
    }

    fn scale_offset(&self) -> usize {
        self.blocks() * self.format.value_words()
    }

    fn min_offset(&self) -> usize {
        self.scale_offset() + self.scale_words()
    }

    /// Words of the weight.
    pub(crate) fn words(&self) -> usize {
        self.min_offset()
            + if self.format.has_min() {
                self.scale_words()
            } else {
                0
            }
    }

    /// Device bytes of the weight.
    pub(crate) fn bytes(&self) -> usize {
        self.words() * 4
    }
}

/// The words of the `[rows, cols]` weight of type `dtype` whose file bytes
/// are `raw`, in the order of [`DenseLayout`].
///
/// # Errors
///
/// As [`pack_matrix`].
pub(crate) fn pack_dense(
    layout: &DenseLayout,
    dtype: impl Into<GgufType>,
    raw: &[u8],
) -> Result<Vec<u32>, CucaError> {
    let dtype = dtype.into();
    if layout.format.is_native() {
        if ExpertFormat::of(dtype) != layout.format {
            return Err(super::err(format!(
                "dense matrix: {} for a {:?} weight",
                dtype.name(),
                layout.format
            )));
        }
        let mut out = vec![0u32; layout.words()];
        native::pack_native(
            layout.format.code(),
            layout.rows,
            layout.cols,
            raw,
            &mut out,
        )?;
        return Ok(out);
    }
    let matrix = MatrixLayout {
        format: layout.format,
        rows: layout.rows,
        cols: layout.cols,
        offset: 0,
    };
    let mut row_major = Vec::with_capacity(matrix.words());
    pack_matrix(&matrix, dtype, raw, &mut row_major)?;
    let (rows, bpr, vw) = (
        layout.rows,
        layout.blocks_per_row(),
        layout.format.value_words(),
    );
    let bits = layout.format.scale_bits();
    let mut out = vec![0u32; layout.words()];
    let (src_values, src_rest) = row_major.split_at(layout.blocks() * vw);
    let (dst_values, dst_rest) = out.split_at_mut(layout.blocks() * vw);
    let scale_words = layout.scale_words();
    let (dst_scales, dst_mins) = dst_rest.split_at_mut(scale_words);
    for r in 0..rows {
        for b in 0..bpr {
            let (from, to) = (r * bpr + b, b * rows + r);
            dst_values[to * vw..(to + 1) * vw]
                .copy_from_slice(&src_values[from * vw..(from + 1) * vw]);
            if layout.format.has_scale() {
                put_scale(dst_scales, to, scale_at(src_rest, from, bits), bits);
            }
            if layout.format.has_min() {
                put_scale(
                    dst_mins,
                    to,
                    scale_at(&src_rest[scale_words..], from, 16),
                    16,
                );
            }
        }
    }
    Ok(out)
}

/// One call of a dense kernel: the weight, the rows of the input and (for
/// the dequantizing kernel) the rows of the weight it expands.
#[derive(Clone, Debug)]
pub(crate) struct DenseCall {
    pub(crate) layout: DenseLayout,
    /// Input rows (tokens) of the matrix-vector kernel.
    pub(crate) tokens: usize,
    /// First weight row and row count the dequantizing kernel expands.
    pub(crate) row0: usize,
    pub(crate) count: usize,
}

/// One call of [`MoeKernels::dense_gemv_parts`]: the parts' layouts, in
/// row order (two to four of them, every one `cols` wide), and the rows of
/// the input.
#[derive(Clone, Debug)]
pub(crate) struct PartsCall {
    pub(crate) layouts: Vec<DenseLayout>,
    pub(crate) tokens: usize,
}

impl PartsCall {
    /// Rows of the stacked weight.
    fn rows(&self) -> usize {
        self.layouts.iter().map(|l| l.rows).sum()
    }
}

/// What one kernel call is about: shapes, formats and offsets.
#[derive(Clone, Debug)]
pub(crate) struct MoeCall {
    /// Tokens of the pass.
    pub(crate) tokens: usize,
    pub(crate) n_used: usize,
    pub(crate) n_expert: usize,
    /// Pairs (token, expert) this call computes: `tokens * n_used`, or the
    /// length of the pair list.
    pub(crate) pairs: usize,
    /// Whether the pairs and their slots come from a list (tiered passes)
    /// instead of the route tensor (identity slots, resident).
    pub(crate) use_list: bool,
    /// 0 silu, 1 gelu.
    pub(crate) act: u32,
    /// Multiplier on the routing weights after the scoring and the optional
    /// renormalisation (`expert_weights_scale`, 1 when the file has none).
    pub(crate) scale: f32,
    pub(crate) slot: SlotLayout,
}

/// How the router logits become expert scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scoring {
    /// `exp(l - max l)`, the softmax numerator. The kept scores are divided
    /// by their sum (`norm`) or by the sum over all experts.
    Softmax,
    /// `sqrt(softplus(l))` with torch's threshold (`l` above 20 stays `l`),
    /// every expert scored on its own. The kept scores are divided by their
    /// sum plus `1e-20` (`norm`) or used as they are.
    SqrtSoftplus,
}

impl Scoring {
    /// The code the router kernel branches on.
    fn code(self) -> u32 {
        match self {
            Self::Softmax => 0,
            Self::SqrtSoftplus => 1,
        }
    }
}

/// What a router call does beyond the shapes of its [`MoeCall`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RouteSpec {
    pub(crate) scoring: Scoring,
    /// Renormalise the kept scores (see [`Scoring`]).
    pub(crate) norm: bool,
}

/// Threads of a router cube per part at most: a layer with more experts has
/// each thread loop over several.
const ROUTE_DIM: usize = 256;

/// Parts the router's scans are split into at most ([`route_kernel`]).
const ROUTE_PARTS: usize = 4;

/// Threads of a router cube at most.
const ROUTE_UNITS: usize = 1024;

/// Router output `[ids | weights]` shape of `tokens` tokens.
fn route_len(call: &MoeCall) -> usize {
    call.tokens * call.n_used * 2
}

// ---------------------------------------------------------------- kernels

/// An f16 (as its 16 bits) to f32. Inf and NaN are not expected in weights.
#[cube]
fn half_to_f32(h: u32) -> f32 {
    let sign = (h & 0x8000u32) << 16u32;
    let exp = (h >> 10u32) & 0x1Fu32;
    let man = h & 0x3FFu32;
    let mut out = f32::cast_from(man) * 5.960_464_5e-8f32;
    if sign != 0u32 {
        out = -out;
    }
    if exp != 0u32 {
        let bits = sign | ((exp + 112u32) << 23u32) | (man << 13u32);
        out = f32::reinterpret(bits);
    }
    out
}

/// The `index`th f16 of the run of f16 pairs starting at word `base`.
#[cube]
fn half_at(pool: &Tensor<u32>, base: usize, index: usize) -> f32 {
    let word = pool[base + index / 2usize];
    let shift = u32::cast_from(index % 2usize) * 16u32;
    half_to_f32((word >> shift) & 0xFFFFu32)
}

/// Byte `index` of the bytes (four per word) that start at word `base`.
#[cube]
fn byte_at(pool: &Tensor<u32>, base: usize, index: usize) -> u32 {
    let word = pool[base + index / 4usize];
    (word >> (u32::cast_from(index % 4usize) * 8u32)) & 0xFFu32
}

/// `s * 2^(e - 128)`, `e` the E8M0 scale byte of an MXFP4 block (ggml's half
/// scale, as `quant::e8m0_half`, so a finite `s` stays finite up to `e` =
/// 255). The two lowest exponents (`2^-128`, `2^-127`) are f32 denormals,
/// which a GPU may flush when they are operands: they are applied as two
/// normal factors instead (`2^-64`, then `2^-64` or `2^-63`).
#[cube]
fn mxfp4_scaled(s: f32, e: u32) -> f32 {
    let mut head = s;
    let mut bits = (e - 1u32) << 23u32;
    if e < 2u32 {
        head = s * f32::reinterpret(0x1F80_0000u32);
        bits = 0x1F80_0000u32 + (e << 23u32);
    }
    head * f32::reinterpret(bits)
}

/// The doubled E2M1 value of the MXFP4 nibble `n`: bit 3 is the sign, the
/// magnitudes `0..8` are `{0, 1, 2, 3, 4, 6, 8, 12}`, held as the nibbles of
/// one constant.
#[cube]
fn mxfp4_value(n: u32) -> f32 {
    let magnitude = f32::cast_from((0xC864_3210u32 >> ((n & 7u32) * 4u32)) & 0xFu32);
    let mut value = magnitude;
    if (n & 8u32) != 0u32 {
        value = -magnitude;
    }
    value
}

/// `2^(e - 128) * (block . x[xo..xo + 32])` of the MXFP4 block whose 4 value
/// words start at word `wb` and whose scale byte is `e`.
#[cube]
fn mxfp4_block_dot(pool: &Tensor<u32>, wb: usize, e: u32, x: &Tensor<f32>, xo: usize) -> f32 {
    let mut s = 0.0f32;
    for w in 0..4usize {
        let word = pool[wb + w];
        for k in 0..4usize {
            let byte = (word >> (u32::cast_from(k) * 8u32)) & 0xFFu32;
            let j = w * 4usize + k;
            s += mxfp4_value(byte & 0xFu32) * x[xo + j]
                + mxfp4_value(byte >> 4u32) * x[xo + j + 16usize];
        }
    }
    mxfp4_scaled(s, e)
}

/// Partial dot product of row `row` of the matrix at `matrix` (words from the
/// start of the pool, block-major: block `b` of the row is block `b * rows +
/// row`) with `x[x_base..]` over the blocks `first`, `first + step`, ...
/// (`count` of them); the matrix has `nblk` blocks in all, `sink` is only
/// the buffer the decoders of [`native`] would store values in.
#[cube]
#[allow(clippy::too_many_arguments)]
fn dot_row(
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    matrix: usize,
    scales: usize,
    mins: usize,
    #[comptime] format: u32,
    row: usize,
    blocks_per_row: usize,
    nblk: usize,
    first: usize,
    step: usize,
    count: usize,
    x: &Tensor<f32>,
    x_base: usize,
    sink: &mut Tensor<f32>,
) -> f32 {
    let elems = comptime![block_elems_of(format)];
    let rows = nblk / blocks_per_row;
    let mut acc = 0.0f32;
    for i in 0..count {
        let b = first + i * step;
        let block = b * rows + row;
        let xo = x_base + b * elems;
        if comptime![is_native_code(format)] {
            acc += native_block(
                format,
                pool,
                tables,
                matrix + block,
                nblk,
                x,
                xo,
                sink,
                0usize,
                false,
            );
        } else if comptime![format == code::F32] {
            let wb = matrix + block * 32usize;
            let mut s = 0.0f32;
            for i in 0..32usize {
                s += f32::reinterpret(pool[wb + i]) * x[xo + i];
            }
            acc += s;
        } else if comptime![format == code::Q8_0] {
            let wb = matrix + block * 8usize;
            let mut s = 0.0f32;
            for w in 0..8usize {
                let word = pool[wb + w];
                for i in 0..4usize {
                    let byte = (word >> (u32::cast_from(i) * 8u32)) & 0xFFu32;
                    let q = i32::cast_from(byte & 0x7Fu32) - i32::cast_from(byte & 0x80u32);
                    s += f32::cast_from(q) * x[xo + w * 4usize + i];
                }
            }
            acc += half_at(pool, scales, block) * s;
        } else if comptime![format == code::MXFP4] {
            let e = byte_at(pool, scales, block);
            acc += mxfp4_block_dot(pool, matrix + block * 4usize, e, x, xo);
        } else if comptime![format == code::IQ4_NL] {
            let wb = matrix + block * 4usize;
            let mut s = 0.0f32;
            for w in 0..4usize {
                let word = pool[wb + w];
                for i in 0..8usize {
                    let q = (word >> (u32::cast_from(i) * 4u32)) & 0xFu32;
                    s += kv4(tables, q) * x[xo + w * 8usize + i];
                }
            }
            acc += half_at(pool, scales, block) * s;
        } else {
            let wb = matrix + block * 4usize;
            let mut s = 0.0f32;
            let mut sx = 0.0f32;
            for w in 0..4usize {
                let word = pool[wb + w];
                for i in 0..8usize {
                    let q = (word >> (u32::cast_from(i) * 4u32)) & 0xFu32;
                    let xv = x[xo + w * 8usize + i];
                    s += f32::cast_from(q) * xv;
                    sx += xv;
                }
            }
            if comptime![format == code::Q4_0] {
                acc += half_at(pool, scales, block) * (s - 8.0f32 * sx);
            } else {
                acc += half_at(pool, scales, block) * s + half_at(pool, mins, block) * sx;
            }
        }
    }
    acc
}

/// Block `block` of the matrix at `matrix` (words from the start of the
/// pool; `nblk` blocks in all, block-major) dotted with each of the `n_tok`
/// (at most `toks`) slices `x[xo[t] + bo..]` (the block's values of each
/// input row), added to `acc[t]`: per slice the f32 expression [`dot_row`]
/// and [`dense_dot`] compute for the block, in their order, so a row's sum
/// is the same bits whatever rows share the cube. The legacy formats, F32,
/// MXFP4 and the native formats [`native::native_tokens`] lists decode the
/// block once for every slice; the weight's words come from memory once.
#[cube]
#[allow(clippy::too_many_arguments)]
fn block_tokens(
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    matrix: usize,
    scales: usize,
    mins: usize,
    #[comptime] format: u32,
    block: usize,
    nblk: usize,
    x: &Tensor<f32>,
    xo: &Array<usize>,
    bo: usize,
    acc: &mut Array<f32>,
    n_tok: usize,
    #[comptime] toks: usize,
    sink: &mut Tensor<f32>,
) {
    if comptime![is_native_code(format)] {
        native_tokens(
            format,
            pool,
            tables,
            matrix + block,
            nblk,
            x,
            xo,
            bo,
            acc,
            n_tok,
            toks,
            sink,
        );
    } else if comptime![format == code::F32] {
        let wb = matrix + block * 32usize;
        let mut v = Array::<f32>::new(32usize);
        #[unroll]
        for i in 0..32usize {
            v[i] = f32::reinterpret(pool[wb + i]);
        }
        #[unroll]
        for t in 0..toks {
            if t < n_tok {
                let o = xo[t] + bo;
                let mut s = 0.0f32;
                #[unroll]
                for i in 0..32usize {
                    s += v[i] * x[o + i];
                }
                acc[t] += s;
            }
        }
    } else if comptime![format == code::Q8_0] {
        let wb = matrix + block * 8usize;
        let mut q = Array::<f32>::new(32usize);
        #[unroll]
        for w in 0..8usize {
            let word = pool[wb + w];
            #[unroll]
            for k in 0..4usize {
                let byte = (word >> (u32::cast_from(k) * 8u32)) & 0xFFu32;
                q[w * 4usize + k] =
                    f32::cast_from(i32::cast_from(byte & 0x7Fu32) - i32::cast_from(byte & 0x80u32));
            }
        }
        let d = half_at(pool, scales, block);
        #[unroll]
        for t in 0..toks {
            if t < n_tok {
                let o = xo[t] + bo;
                let mut s = 0.0f32;
                #[unroll]
                for j in 0..32usize {
                    s += q[j] * x[o + j];
                }
                acc[t] += d * s;
            }
        }
    } else if comptime![format == code::MXFP4] {
        let e = byte_at(pool, scales, block);
        let wb = matrix + block * 4usize;
        let mut lo = Array::<f32>::new(16usize);
        let mut hi = Array::<f32>::new(16usize);
        #[unroll]
        for w in 0..4usize {
            let word = pool[wb + w];
            #[unroll]
            for k in 0..4usize {
                let byte = (word >> (u32::cast_from(k) * 8u32)) & 0xFFu32;
                lo[w * 4usize + k] = mxfp4_value(byte & 0xFu32);
                hi[w * 4usize + k] = mxfp4_value(byte >> 4u32);
            }
        }
        #[unroll]
        for t in 0..toks {
            if t < n_tok {
                let o = xo[t] + bo;
                let mut s = 0.0f32;
                #[unroll]
                for j in 0..16usize {
                    s += lo[j] * x[o + j] + hi[j] * x[o + j + 16usize];
                }
                acc[t] += mxfp4_scaled(s, e);
            }
        }
    } else {
        // Q4_0, Q4_1 and IQ4_NL: four words of nibbles.
        let wb = matrix + block * 4usize;
        let mut q = Array::<f32>::new(32usize);
        #[unroll]
        for w in 0..4usize {
            let word = pool[wb + w];
            #[unroll]
            for k in 0..8usize {
                let n = (word >> (u32::cast_from(k) * 4u32)) & 0xFu32;
                if comptime![format == code::IQ4_NL] {
                    q[w * 8usize + k] = kv4(tables, n);
                } else {
                    q[w * 8usize + k] = f32::cast_from(n);
                }
            }
        }
        let d = half_at(pool, scales, block);
        #[unroll]
        for t in 0..toks {
            if t < n_tok {
                let o = xo[t] + bo;
                let mut s = 0.0f32;
                if comptime![format == code::IQ4_NL] {
                    #[unroll]
                    for j in 0..32usize {
                        s += q[j] * x[o + j];
                    }
                    acc[t] += d * s;
                } else {
                    let mut sx = 0.0f32;
                    #[unroll]
                    for j in 0..32usize {
                        let xv = x[o + j];
                        s += q[j] * xv;
                        sx += xv;
                    }
                    if comptime![format == code::Q4_0] {
                        acc[t] += d * (s - 8.0f32 * sx);
                    } else {
                        acc[t] += d * s + half_at(pool, mins, block) * sx;
                    }
                }
            }
        }
    }
}

/// The score of the router logit `l` of a row whose largest logit is `top`:
/// `exp(l - top)` (the softmax numerator) for `scoring == 0`,
/// `sqrt(softplus(l))` for `scoring == 1`. The softplus is torch's: `l` above
/// 20, else `ln(1 + e^l)`, as `ln(u) * y / (u - 1)` with `u = 1 + y` (Goldberg's
/// `log1p`) so that the score of a very negative logit keeps its digits.
#[cube]
fn route_score(l: f32, top: f32, scoring: u32) -> f32 {
    let mut score = (l - top).exp();
    if scoring == 1u32 {
        let mut softplus = l;
        if l <= 20.0f32 {
            let y = l.exp();
            let u = 1.0f32 + y;
            softplus = y;
            if u != 1.0f32 {
                softplus = u.ln() * y / (u - 1.0f32);
            }
        }
        score = softplus.sqrt();
    }
    score
}

/// Scores and top-`n_used` per token: one cube of `dim * parts` threads per
/// token (`dim` a power of two, at most [`ROUTE_DIM`]); thread `(part, t)`
/// holds the experts `t`, `t + dim`, ... (`per` of them, so any number of
/// experts fits) and part `part` of every scan: the experts `part * chunk..`
/// (`chunk = ceil(n_expert / parts)`). The row's logits go to shared memory
/// once; the largest is the maximum of the parts' maxima (exact in any
/// order), and, once the keys (the score plus the bias) are in shared
/// memory, each thread counts the experts of its part that come before each
/// of its own in the selection order (higher key first, lower expert first on
/// ties, a total order); the parts' counts, added, are the expert's rank, and
/// an expert whose rank is below `n_used` is the `rank`th pick. The softmax
/// divisor is summed in expert order by one thread and the kept scores in
/// pick order: the result is the host's `route_with` up to the `exp`, `ln`
/// and `sqrt` implementations.
#[cube(launch)]
fn route_kernel(
    logits: &Tensor<f32>,
    bias: &Tensor<f32>,
    out: &mut Tensor<f32>,
    tokens: u32,
    stride: u32,
    norm: u32,
    scoring: u32,
    has_bias: u32,
    scale: f32,
    #[comptime] n_expert: usize,
    #[comptime] n_used: usize,
    #[comptime] dim: usize,
    #[comptime] per: usize,
    #[comptime] parts: usize,
) {
    let chunk = comptime![n_expert.div_ceil(parts)];
    let tok = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize % dim;
    let part = UNIT_POS_X as usize / dim;
    let base = tok * usize::cast_from(stride);
    let mut vals = Shared::<[f32]>::new_slice(n_expert);
    let mut keys = Shared::<[f32]>::new_slice(n_expert);
    let mut tops = Shared::<[f32]>::new_slice(parts);
    let mut ranks = Shared::<[u32]>::new_slice(n_expert * parts);
    let mut picked = Shared::<[f32]>::new_slice(n_used);
    let mut picked_id = Shared::<[u32]>::new_slice(n_used);
    if part == 0usize {
        for j in 0..per {
            let e = tid + j * dim;
            if e < n_expert {
                vals[e] = logits[base + e];
            }
        }
    }
    sync_cube();

    // This part's largest logit (every thread of the part finds the same;
    // the first logit joins every part, which leaves the row's maximum as it
    // is). A part past the last expert has an empty range.
    let lo = part * chunk;
    let mut hi = lo + chunk;
    if hi > n_expert {
        hi = n_expert;
    }
    let mut top = vals[0];
    for e in lo..hi {
        if vals[e] > top {
            top = vals[e];
        }
    }
    if tid == 0usize {
        tops[part] = top;
    }
    sync_cube();
    top = tops[0];
    for p in 1..parts {
        if tops[p] > top {
            top = tops[p];
        }
    }
    if part == 0usize {
        for j in 0..per {
            let e = tid + j * dim;
            if e < n_expert {
                let mut key = route_score(vals[e], top, scoring);
                if has_bias != 0u32 {
                    key = key + bias[e];
                }
                keys[e] = key;
            }
        }
    }
    sync_cube();

    for j in 0..per {
        let e = tid + j * dim;
        if e < n_expert {
            let key = keys[e];
            let mut rank = 0u32;
            for o in lo..hi {
                let other = keys[o];
                if other > key || (other == key && o < e) {
                    rank += 1u32;
                }
            }
            ranks[e * parts + part] = rank;
        }
    }
    sync_cube();
    if part == 0usize {
        for j in 0..per {
            let e = tid + j * dim;
            if e < n_expert {
                let mut rank = 0u32;
                for p in 0..parts {
                    rank += ranks[e * parts + p];
                }
                let r = usize::cast_from(rank);
                if r < n_used {
                    picked[r] = route_score(vals[e], top, scoring);
                    picked_id[r] = u32::cast_from(e);
                }
            }
        }
    }
    sync_cube();

    if tid == 0usize && part == 0usize {
        let weights_at = usize::cast_from(tokens) * n_used;
        let mut kept = top - top;
        for i in 0..n_used {
            kept += picked[i];
        }
        let mut denom = (top - top) + 1.0f32;
        if norm != 0u32 {
            denom = kept;
            if scoring == 1u32 {
                denom = kept + 1.0e-20f32;
            }
        } else if scoring == 0u32 {
            // The softmax divisor: the sum of `exp(l - top)` over the
            // experts in order (the keys when there is no bias).
            let mut total = top - top;
            for e in 0..n_expert {
                if has_bias != 0u32 {
                    total += (vals[e] - top).exp();
                } else {
                    total += keys[e];
                }
            }
            denom = total;
        }
        for i in 0..n_used {
            out[tok * n_used + i] = f32::cast_from(picked_id[i]);
            out[weights_at + tok * n_used + i] = picked[i] / denom * scale;
        }
    }
}

/// Threads of a cube of [`up_kernel`] and [`down_kernel`].
const EXPERT_GROUP: usize = 64;

/// Threads per output row of the expert kernels for a matrix of
/// `blocks_per_row` blocks per row: [`EXPERT_LANES`] or fewer for a short
/// row. A function of the layout alone, so that a row's result does not
/// depend on how many rows share the launch.
fn expert_lanes(blocks_per_row: usize) -> usize {
    let mut lanes = 1;
    while lanes < EXPERT_LANES && lanes * 2 <= blocks_per_row {
        lanes *= 2;
    }
    lanes
}

/// Lanes of an output row of the expert kernels (a power of two dividing
/// [`EXPERT_GROUP`]): the blocks of a row are split over the lanes, which
/// makes the weight reads of a cube coalesced (lane `l` of the cube's
/// consecutive rows reads consecutive blocks) and gives a launch of a few
/// pairs, a decode step, enough threads to fill the device.
const EXPERT_LANES: usize = 8;

/// `hidden[pair] = act(gate . x) * (up . x)`. A cube of [`EXPERT_GROUP`]
/// threads serves `EXPERT_GROUP / lanes` rows of one pair, `lanes` threads per
/// row: thread `tid` is lane `tid % lanes` of row `tid / lanes`. Lane `l`
/// takes the blocks `l`, `l + lanes`, ... in f32 and lane 0 adds the lanes'
/// partial sums in lane order. The gate and up matrices have `gate_bpr` and
/// `up_bpr` blocks per row, in the formats `gate_fmt` and `up_fmt`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn up_kernel(
    x: &Tensor<f32>,
    route: &Tensor<f32>,
    list: &Tensor<u32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    hidden: &mut Tensor<f32>,
    use_list: u32,
    n_used: u32,
    n_embd: u32,
    ff: u32,
    act: u32,
    slot_words: u32,
    gate_at: u32,
    gate_scales: u32,
    gate_mins: u32,
    gate_bpr: u32,
    up_at: u32,
    up_scales: u32,
    up_mins: u32,
    up_bpr: u32,
    clamp: f32,
    lanes: u32,
    #[comptime] gate_fmt: u32,
    #[comptime] up_fmt: u32,
    #[comptime] group: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lanes = usize::cast_from(lanes);
    let lane = tid % lanes;
    let row = CUBE_POS_X as usize * (group / lanes) + tid / lanes;
    let pi = CUBE_POS_Y as usize;
    let mut gate_part = Shared::<[f32]>::new_slice(group);
    let mut up_part = Shared::<[f32]>::new_slice(group);
    let mut g_acc = f32::cast_from(tid - tid);
    let mut u_acc = f32::cast_from(tid - tid);
    if row < usize::cast_from(ff) {
        let mut pair = pi;
        let mut slot = usize::cast_from(route[pi]);
        if use_list != 0u32 {
            pair = usize::cast_from(list[2usize * pi]);
            slot = usize::cast_from(list[2usize * pi + 1usize]);
        }
        let token = pair / usize::cast_from(n_used);
        let gbpr = usize::cast_from(gate_bpr);
        let ubpr = usize::cast_from(up_bpr);
        let base = slot * usize::cast_from(slot_words);
        let x_base = token * usize::cast_from(n_embd);
        let mut gcount = 0usize;
        if lane < gbpr {
            gcount = (gbpr - lane + lanes - 1usize) / lanes;
        }
        let mut ucount = 0usize;
        if lane < ubpr {
            ucount = (ubpr - lane + lanes - 1usize) / lanes;
        }
        g_acc = dot_row(
            pool,
            tables,
            base + usize::cast_from(gate_at),
            base + usize::cast_from(gate_scales),
            base + usize::cast_from(gate_mins),
            gate_fmt,
            row,
            gbpr,
            usize::cast_from(ff) * gbpr,
            lane,
            lanes,
            gcount,
            x,
            x_base,
            hidden,
        );
        u_acc = dot_row(
            pool,
            tables,
            base + usize::cast_from(up_at),
            base + usize::cast_from(up_scales),
            base + usize::cast_from(up_mins),
            up_fmt,
            row,
            ubpr,
            usize::cast_from(ff) * ubpr,
            lane,
            lanes,
            ucount,
            x,
            x_base,
            hidden,
        );
    }
    gate_part[tid] = g_acc;
    up_part[tid] = u_acc;
    sync_cube();
    if lane == 0usize && row < usize::cast_from(ff) {
        let mut g = gate_part[tid];
        let mut u = up_part[tid];
        for l in 1..lanes {
            g += gate_part[tid + l];
            u += up_part[tid + l];
        }
        hidden[pi * usize::cast_from(ff) + row] = glu(g, u, act, clamp);
    }
}

/// `act(gate) * up` with the SwiGLU clamp (`Glu::apply`): the gate from
/// above, the up branch to `[-clamp, clamp]`, before the activation; a
/// `clamp` of 0 is none. `act` 0 is SiLU, else the tanh GELU.
#[cube]
fn glu(gate: f32, up: f32, act: u32, clamp: f32) -> f32 {
    let mut g = gate;
    let mut u = up;
    if clamp > 0.0f32 {
        if g > clamp {
            g = clamp;
        }
        if u > clamp {
            u = clamp;
        }
        if u < -clamp {
            u = -clamp;
        }
    }
    let mut a = g / (1.0f32 + (-g).exp());
    if act != 0u32 {
        let z = 0.797_884_6f32 * (g + 0.044_715f32 * g * g * g);
        let e = (-2.0f32 * f32::abs(z)).exp();
        let t = (1.0f32 - e) / (1.0f32 + e);
        let th = if z < 0.0f32 { -t } else { t };
        a = 0.5f32 * g * (1.0f32 + th);
    }
    a * u
}

/// `scratch[pair] = weight * (down . hidden[pair])`, the lanes of a row
/// as in [`up_kernel`]; the down matrix has `bpr` blocks per row in the
/// format `fmt`.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn down_kernel(
    hidden: &Tensor<f32>,
    route: &Tensor<f32>,
    list: &Tensor<u32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    scratch: &mut Tensor<f32>,
    use_list: u32,
    tokens: u32,
    n_used: u32,
    n_embd: u32,
    ff: u32,
    slot_words: u32,
    at: u32,
    scales: u32,
    mins: u32,
    bpr: u32,
    lanes: u32,
    #[comptime] fmt: u32,
    #[comptime] group: usize,
) {
    let tid = UNIT_POS_X as usize;
    let lanes = usize::cast_from(lanes);
    let lane = tid % lanes;
    let row = CUBE_POS_X as usize * (group / lanes) + tid / lanes;
    let pi = CUBE_POS_Y as usize;
    let mut part = Shared::<[f32]>::new_slice(group);
    let mut acc = f32::cast_from(tid - tid);
    let mut pair = pi;
    let mut slot = usize::cast_from(route[pi]);
    if use_list != 0u32 {
        pair = usize::cast_from(list[2usize * pi]);
        slot = usize::cast_from(list[2usize * pi + 1usize]);
    }
    if row < usize::cast_from(n_embd) {
        let base = slot * usize::cast_from(slot_words);
        let blocks = usize::cast_from(bpr);
        let mut count = 0usize;
        if lane < blocks {
            count = (blocks - lane + lanes - 1usize) / lanes;
        }
        acc = dot_row(
            pool,
            tables,
            base + usize::cast_from(at),
            base + usize::cast_from(scales),
            base + usize::cast_from(mins),
            fmt,
            row,
            blocks,
            usize::cast_from(n_embd) * blocks,
            lane,
            lanes,
            count,
            hidden,
            pi * usize::cast_from(ff),
            scratch,
        );
    }
    part[tid] = acc;
    sync_cube();
    if lane == 0usize && row < usize::cast_from(n_embd) {
        let mut d = part[tid];
        for l in 1..lanes {
            d += part[tid + l];
        }
        let weight = route[usize::cast_from(tokens) * usize::cast_from(n_used) + pair];
        scratch[pair * usize::cast_from(n_embd) + row] = weight * d;
    }
}

/// `out[token] = sum over experts of scratch[token, expert]`, in expert
/// order: one thread per output element.
#[cube(launch)]
fn sum_kernel(scratch: &Tensor<f32>, out: &mut Tensor<f32>, total: u32, n_used: u32, n_embd: u32) {
    let i = ABSOLUTE_POS;
    if i < usize::cast_from(total) {
        let token = i / usize::cast_from(n_embd);
        let row = i % usize::cast_from(n_embd);
        let mut acc = 0.0f32;
        for j in 0..usize::cast_from(n_used) {
            acc += scratch[(token * usize::cast_from(n_used) + j) * usize::cast_from(n_embd) + row];
        }
        out[i] = acc;
    }
}

/// `pool[offset + i] = data[i]`.
#[cube(launch)]
fn write_kernel(pool: &mut Tensor<u32>, data: &Tensor<u32>, offset: u32, words: u32) {
    let i = ABSOLUTE_POS;
    if i < usize::cast_from(words) {
        pool[usize::cast_from(offset) + i] = data[i];
    }
}

/// Threads of a cube of [`dense_gemv_kernel`].
const GEMV_GROUP: usize = 64;

/// Input rows a cube of the token-blocked matrix-vector kernels
/// ([`dense_gemv_tokens_kernel`], [`dense_gemv_parts_kernel`] and the
/// [`fused`] ones) serves at most: the rows of a verification call or a
/// drafter's block read the weight's blocks once per this many. Four beat
/// one, two and eight over whole passes of 6 and 8 rows on a Radeon AI PRO
/// R9700 (Gemma 4 E2B Q4_0, Qwen3.5 0.8B Q8_0): eight rows per cube leave
/// fewer cubes and longer serial work per thread than the shared reads save.
const GEMV_TOKENS: usize = 4;

/// Input rows per cube of a token-blocked launch of `tokens` rows: the
/// power of two from 2 to [`GEMV_TOKENS`] that holds them (or
/// [`GEMV_TOKENS`] for more), one compiled kernel per size. A short batch
/// takes a small cube, whose registers and shared memory keep the device as
/// busy as the one-row kernel does; a row's sum is the same bits whatever
/// the size.
pub(super) fn cube_tokens(tokens: usize) -> usize {
    tokens.next_power_of_two().clamp(2, GEMV_TOKENS)
}

/// Threads per row of [`dense_gemv_kernel`] for a weight of `rows` rows of
/// `blocks_per_row` blocks: a power of two up to [`GEMV_GROUP`] and the
/// blocks per row, growing while one input row's launch has fewer than 256
/// cubes, so that a weight with few rows still fills the device. A function
/// of the layout alone, so that a row's sum does not depend on how many
/// input rows share the launch.
fn gemv_lanes(rows: usize, blocks_per_row: usize) -> usize {
    let mut lanes = 1;
    while lanes < GEMV_GROUP
        && lanes * 2 <= blocks_per_row
        && rows.div_ceil(GEMV_GROUP / lanes) < 256
    {
        lanes *= 2;
    }
    lanes
}

/// Partial dot product of row `row` of the dense weight (block-major, see
/// [`DenseLayout`]) with `x[x_base..]` over the blocks `first`, `first +
/// step`, ... (`count` of them); `sink` is only the buffer the decoders of
/// [`native`] would store values in.
#[cube]
#[allow(clippy::too_many_arguments)]
fn dense_dot(
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    row: usize,
    rows: usize,
    blocks_per_row: usize,
    first: usize,
    step: usize,
    count: usize,
    #[comptime] format: u32,
    scales: usize,
    mins: usize,
    x: &Tensor<f32>,
    x_base: usize,
    sink: &mut Tensor<f32>,
) -> f32 {
    let elems = comptime![block_elems_of(format)];
    let mut acc = 0.0f32;
    for i in 0..count {
        let b = first + i * step;
        let block = b * rows + row;
        let xo = x_base + b * elems;
        if comptime![is_native_code(format)] {
            acc += native_dot(
                format,
                pool,
                tables,
                block,
                rows * blocks_per_row,
                x,
                xo,
                sink,
            );
        } else if comptime![format == code::F32] {
            let wb = block * 32usize;
            let mut s = 0.0f32;
            for i in 0..32usize {
                s += f32::reinterpret(pool[wb + i]) * x[xo + i];
            }
            acc += s;
        } else if comptime![format == code::MXFP4] {
            let e = byte_at(pool, scales, block);
            acc += mxfp4_block_dot(pool, block * 4usize, e, x, xo);
        } else if comptime![format == code::Q8_0] {
            let wb = block * 8usize;
            let mut s = 0.0f32;
            for w in 0..8usize {
                let word = pool[wb + w];
                for k in 0..4usize {
                    let byte = (word >> (u32::cast_from(k) * 8u32)) & 0xFFu32;
                    let q = i32::cast_from(byte & 0x7Fu32) - i32::cast_from(byte & 0x80u32);
                    s += f32::cast_from(q) * x[xo + w * 4usize + k];
                }
            }
            acc += half_at(pool, scales, block) * s;
        } else if comptime![format == code::IQ4_NL] {
            let wb = block * 4usize;
            let mut s = 0.0f32;
            for w in 0..4usize {
                let word = pool[wb + w];
                for k in 0..8usize {
                    let q = (word >> (u32::cast_from(k) * 4u32)) & 0xFu32;
                    s += kv4(tables, q) * x[xo + w * 8usize + k];
                }
            }
            acc += half_at(pool, scales, block) * s;
        } else {
            let wb = block * 4usize;
            let mut s = 0.0f32;
            let mut sx = 0.0f32;
            for w in 0..4usize {
                let word = pool[wb + w];
                for k in 0..8usize {
                    let q = (word >> (u32::cast_from(k) * 4u32)) & 0xFu32;
                    let xv = x[xo + w * 8usize + k];
                    s += f32::cast_from(q) * xv;
                    sx += xv;
                }
            }
            if comptime![format == code::Q4_0] {
                acc += half_at(pool, scales, block) * (s - 8.0f32 * sx);
            } else {
                acc += half_at(pool, scales, block) * s + half_at(pool, mins, block) * sx;
            }
        }
    }
    acc
}

/// `out[token, row] = weight[row] . x[token]`. A cube of `group` threads
/// serves `group / lanes` rows, `lanes` threads per row: thread `tid` is
/// lane `tid / (group / lanes)` of row `tid % (group / lanes)`, so the
/// threads of a wavefront read the consecutive blocks of consecutive rows.
/// Lane `l` takes the blocks `l`, `l + lanes`, ... in f32; the lanes'
/// partial sums meet in a tree of fixed shape (`lane_steps` halvings). Short
/// weights (few rows) take more lanes to fill the device.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn dense_gemv_kernel(
    x: &Tensor<f32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    out: &mut Tensor<f32>,
    rows: u32,
    blocks_per_row: u32,
    scales: u32,
    mins: u32,
    lanes: u32,
    lane_steps: u32,
    #[comptime] format: u32,
    #[comptime] group: usize,
) {
    let elems = comptime![block_elems_of(format)];
    let tid = UNIT_POS_X as usize;
    let lanes = usize::cast_from(lanes);
    let per_group = group / lanes;
    let local = tid % per_group;
    let lane = tid / per_group;
    let rows = usize::cast_from(rows);
    let row = CUBE_POS_X as usize * per_group + local;
    let token = CUBE_POS_Y as usize;
    let bpr = usize::cast_from(blocks_per_row);
    let mut partial = Shared::<[f32]>::new_slice(group);
    let mut acc = f32::cast_from(tid - tid);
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
    // The lanes' partial sums through a tree of fixed shape.
    let mut s = lanes / 2usize;
    for _ in 0..usize::cast_from(lane_steps) {
        if lane < s {
            partial[tid] += partial[tid + s * per_group];
        }
        sync_cube();
        s = s / 2usize;
    }
    if lane == 0usize && row < rows {
        out[token * rows + row] = partial[local];
    }
}

/// [`dense_gemv_kernel`] for several input rows at once: cube `y` serves
/// the rows from `y * toks` (at most `toks`, the comptime capacity, below
/// `tokens`), each thread decoding a block once and taking its dot product
/// with every row's slice in the order the one-row kernel does
/// ([`block_tokens`]), so a row's sum is the same bits whatever the rows
/// beside it. The weight comes from memory once for all of them.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn dense_gemv_tokens_kernel(
    x: &Tensor<f32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    out: &mut Tensor<f32>,
    rows: u32,
    blocks_per_row: u32,
    scales: u32,
    mins: u32,
    lanes: u32,
    lane_steps: u32,
    tokens: u32,
    #[comptime] format: u32,
    #[comptime] toks: usize,
    #[comptime] group: usize,
) {
    gemv_tokens(
        x,
        pool,
        tables,
        out,
        CUBE_POS_X as usize,
        rows,
        blocks_per_row,
        scales,
        mins,
        lanes,
        lane_steps,
        tokens,
        0usize,
        usize::cast_from(rows),
        format,
        toks,
        group,
    );
}

/// The body of [`dense_gemv_tokens_kernel`] for cube `cube` along the
/// weight's rows: row `r` of the weight goes to column `col0 + r` of `out`,
/// whose rows are `stride` wide.
#[cube]
#[allow(clippy::too_many_arguments)]
fn gemv_tokens(
    x: &Tensor<f32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    out: &mut Tensor<f32>,
    cube: usize,
    rows: u32,
    blocks_per_row: u32,
    scales: u32,
    mins: u32,
    lanes: u32,
    lane_steps: u32,
    tokens: u32,
    col0: usize,
    stride: usize,
    #[comptime] format: u32,
    #[comptime] toks: usize,
    #[comptime] group: usize,
) {
    let elems = comptime![block_elems_of(format)];
    let tid = UNIT_POS_X as usize;
    let lanes = usize::cast_from(lanes);
    let per_group = group / lanes;
    let local = tid % per_group;
    let lane = tid / per_group;
    let rows = usize::cast_from(rows);
    let row = cube * per_group + local;
    let token0 = CUBE_POS_Y as usize * toks;
    let mut n_tok = usize::cast_from(tokens) - token0;
    if n_tok > toks {
        n_tok = toks;
    }
    let bpr = usize::cast_from(blocks_per_row);
    let mut acc = Array::<f32>::new(toks);
    let mut xo = Array::<usize>::new(toks);
    #[unroll]
    for k in 0..toks {
        acc[k] = f32::cast_from(tid - tid);
        xo[k] = (token0 + k) * bpr * elems;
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
    let mut partial = Shared::<[f32]>::new_slice(group * toks);
    #[unroll]
    for t in 0..toks {
        partial[t * group + tid] = acc[t];
    }
    sync_cube();
    // The lanes' partial sums through a tree of fixed shape, every row's.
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
    if lane == 0usize && row < rows {
        for t in 0..n_tok {
            out[(token0 + t) * stride + col0 + row] = partial[t * group + local];
        }
    }
}

/// Most parts of a weight [`dense_gemv_parts_kernel`] multiplies in one
/// launch.
pub(crate) const GEMV_PARTS: usize = 4;

/// [`dense_gemv_tokens_kernel`] over a weight of up to [`GEMV_PARTS`]
/// parts, stacked along the rows, each with its own pool, format and
/// layout (`rows*`, `bpr*`, `scales*`, `mins*`, `lanes*`, `steps*`), in one
/// launch: the cubes from `start1` serve part 1, from `start2` part 2, from
/// `start3` part 3 (a missing part has no rows and no cubes), and part
/// `p`'s rows land after the earlier parts' in `out [tokens, rows0 + .. +
/// rows3]`. Each part's rows are the same bits as its own launch
/// of [`dense_gemv`] gives (one input row included: [`block_tokens`] is
/// [`dense_dot`]'s expression).
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn dense_gemv_parts_kernel(
    x: &Tensor<f32>,
    pool0: &Tensor<u32>,
    pool1: &Tensor<u32>,
    pool2: &Tensor<u32>,
    pool3: &Tensor<u32>,
    tables: &Tensor<u32>,
    out: &mut Tensor<f32>,
    rows0: u32,
    bpr0: u32,
    scales0: u32,
    mins0: u32,
    lanes0: u32,
    steps0: u32,
    rows1: u32,
    bpr1: u32,
    scales1: u32,
    mins1: u32,
    lanes1: u32,
    steps1: u32,
    rows2: u32,
    bpr2: u32,
    scales2: u32,
    mins2: u32,
    lanes2: u32,
    steps2: u32,
    rows3: u32,
    bpr3: u32,
    scales3: u32,
    mins3: u32,
    lanes3: u32,
    steps3: u32,
    start1: u32,
    start2: u32,
    start3: u32,
    tokens: u32,
    #[comptime] f0: u32,
    #[comptime] f1: u32,
    #[comptime] f2: u32,
    #[comptime] f3: u32,
    #[comptime] toks: usize,
    #[comptime] group: usize,
) {
    let cube = CUBE_POS_X as usize;
    let (r0, r1, r2, r3) = (
        usize::cast_from(rows0),
        usize::cast_from(rows1),
        usize::cast_from(rows2),
        usize::cast_from(rows3),
    );
    let stride = r0 + r1 + r2 + r3;
    let (s1, s2, s3) = (
        usize::cast_from(start1),
        usize::cast_from(start2),
        usize::cast_from(start3),
    );
    if cube < s1 {
        gemv_tokens(
            x, pool0, tables, out, cube, rows0, bpr0, scales0, mins0, lanes0, steps0, tokens,
            0usize, stride, f0, toks, group,
        );
    } else if cube < s2 {
        gemv_tokens(
            x,
            pool1,
            tables,
            out,
            cube - s1,
            rows1,
            bpr1,
            scales1,
            mins1,
            lanes1,
            steps1,
            tokens,
            r0,
            stride,
            f1,
            toks,
            group,
        );
    } else if cube < s3 {
        gemv_tokens(
            x,
            pool2,
            tables,
            out,
            cube - s2,
            rows2,
            bpr2,
            scales2,
            mins2,
            lanes2,
            steps2,
            tokens,
            r0 + r1,
            stride,
            f2,
            toks,
            group,
        );
    } else {
        gemv_tokens(
            x,
            pool3,
            tables,
            out,
            cube - s3,
            rows3,
            bpr3,
            scales3,
            mins3,
            lanes3,
            steps3,
            tokens,
            r0 + r1 + r2,
            stride,
            f3,
            toks,
            group,
        );
    }
}

/// `out[r, c]` = element `c` of row `row0 + r` of the weight, for `count`
/// rows: one thread per (row, block). `like` is a dummy input the native
/// decoders take where the matrix-vector kernels take the activations.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn dense_dequant_kernel(
    like: &Tensor<f32>,
    pool: &Tensor<u32>,
    tables: &Tensor<u32>,
    out: &mut Tensor<f32>,
    rows: u32,
    row0: u32,
    count: u32,
    blocks_per_row: u32,
    scales: u32,
    mins: u32,
    #[comptime] format: u32,
) {
    let elems = comptime![block_elems_of(format)];
    let i = ABSOLUTE_POS;
    let bpr = usize::cast_from(blocks_per_row);
    if i < usize::cast_from(count) * bpr {
        let r = i / bpr;
        let b = i % bpr;
        let block = b * usize::cast_from(rows) + usize::cast_from(row0) + r;
        let dst = i * elems;
        if comptime![is_native_code(format)] {
            native_block(
                format,
                pool,
                tables,
                block,
                usize::cast_from(rows) * bpr,
                like,
                0usize,
                out,
                dst,
                true,
            );
        } else if comptime![format == code::F32] {
            for j in 0..32usize {
                out[dst + j] = f32::reinterpret(pool[block * 32usize + j]);
            }
        } else if comptime![format == code::MXFP4] {
            let e = byte_at(pool, usize::cast_from(scales), block);
            for w in 0..4usize {
                let word = pool[block * 4usize + w];
                for k in 0..4usize {
                    let byte = (word >> (u32::cast_from(k) * 8u32)) & 0xFFu32;
                    let j = w * 4usize + k;
                    out[dst + j] = mxfp4_scaled(mxfp4_value(byte & 0xFu32), e);
                    out[dst + j + 16usize] = mxfp4_scaled(mxfp4_value(byte >> 4u32), e);
                }
            }
        } else if comptime![format == code::Q8_0] {
            let d = half_at(pool, usize::cast_from(scales), block);
            for w in 0..8usize {
                let word = pool[block * 8usize + w];
                for k in 0..4usize {
                    let byte = (word >> (u32::cast_from(k) * 8u32)) & 0xFFu32;
                    let q = i32::cast_from(byte & 0x7Fu32) - i32::cast_from(byte & 0x80u32);
                    out[dst + w * 4usize + k] = d * f32::cast_from(q);
                }
            }
        } else if comptime![format == code::IQ4_NL] {
            let d = half_at(pool, usize::cast_from(scales), block);
            for w in 0..4usize {
                let word = pool[block * 4usize + w];
                for k in 0..8usize {
                    let q = (word >> (u32::cast_from(k) * 4u32)) & 0xFu32;
                    out[dst + w * 8usize + k] = d * kv4(tables, q);
                }
            }
        } else {
            let d = half_at(pool, usize::cast_from(scales), block);
            let mut m = 0.0f32;
            if comptime![format == code::Q4_1] {
                m = half_at(pool, usize::cast_from(mins), block);
            }
            for w in 0..4usize {
                let word = pool[block * 4usize + w];
                for k in 0..8usize {
                    let q = f32::cast_from((word >> (u32::cast_from(k) * 4u32)) & 0xFu32);
                    if comptime![format == code::Q4_0] {
                        out[dst + w * 8usize + k] = d * (q - 8.0f32);
                    } else {
                        out[dst + w * 8usize + k] = d * q + m;
                    }
                }
            }
        }
    }
}

// --------------------------------------------------------------- extension

/// Backend operations of the MoE kernels (see the module docs).
#[backend_extension(Cube, Fusion: cfg(feature = "provider-local-gpu"))]
pub trait MoeKernels: burn::backend::Backend {
    /// Router logits `[tokens, n_expert]` (or wider: the first `n_expert`
    /// columns are the experts') to `[ids | weights]`, `tokens * n_used`
    /// each.
    #[fusion(dtype = logits, shape = Shape::new([call.tokens * call.n_used * 2]))]
    fn moe_route(logits: FloatTensor<Self>, call: MoeCall, spec: RouteSpec) -> FloatTensor<Self>;

    /// [`Self::moe_route`] with a per-expert selection bias `[n_expert]`
    /// added to the scores to pick the experts; the weights are the scores
    /// themselves.
    #[fusion(dtype = logits, shape = Shape::new([call.tokens * call.n_used * 2]))]
    fn moe_route_biased(
        logits: FloatTensor<Self>,
        bias: FloatTensor<Self>,
        call: MoeCall,
        spec: RouteSpec,
    ) -> FloatTensor<Self>;

    /// `act(gate . x) * (up . x)` of every pair: `[pairs, ff]`, with the
    /// SwiGLU clamp `clamp` (0: none).
    #[fusion(dtype = x, shape = Shape::new([call.pairs, call.slot.gate.rows]))]
    fn moe_up(
        x: FloatTensor<Self>,
        route: FloatTensor<Self>,
        list: IntTensor<Self>,
        pool: IntTensor<Self>,
        tables: IntTensor<Self>,
        call: MoeCall,
        clamp: f32,
    ) -> FloatTensor<Self>;

    /// The scaled down projections of the pairs, written into `scratch`
    /// `[tokens * n_used, n_embd]`, which is returned.
    #[fusion(dtype = hidden, shape = scratch)]
    fn moe_down(
        hidden: FloatTensor<Self>,
        route: FloatTensor<Self>,
        list: IntTensor<Self>,
        pool: IntTensor<Self>,
        tables: IntTensor<Self>,
        scratch: FloatTensor<Self>,
        call: MoeCall,
    ) -> FloatTensor<Self>;

    /// `scratch` summed over each token's experts: `[tokens, n_embd]`.
    #[fusion(dtype = scratch, shape = Shape::new([call.tokens, call.slot.down.rows]))]
    fn moe_sum(scratch: FloatTensor<Self>, call: MoeCall) -> FloatTensor<Self>;

    /// `pool` with `data` written at word `offset`.
    #[fusion(dtype = pool, shape = pool)]
    fn moe_write_slot(
        pool: IntTensor<Self>,
        data: IntTensor<Self>,
        offset: usize,
    ) -> IntTensor<Self>;

    /// `x [tokens, cols]` through the dense weight in `pool`: `[tokens,
    /// rows]`.
    #[fusion(dtype = x, shape = Shape::new([call.tokens, call.layout.rows]))]
    fn dense_gemv(
        x: FloatTensor<Self>,
        pool: IntTensor<Self>,
        tables: IntTensor<Self>,
        call: DenseCall,
    ) -> FloatTensor<Self>;

    /// `x [tokens, cols]` through the weight of the parts `call.layouts`
    /// (two to four, stacked along the rows) in `pool0` to `pool3` (a pool
    /// past the layouts is never read): `[tokens, rows]` in one launch
    /// ([`dense_gemv_parts_kernel`]).
    #[fusion(dtype = x, shape = Shape::new([call.tokens, call.rows()]))]
    fn dense_gemv_parts(
        x: FloatTensor<Self>,
        pool0: IntTensor<Self>,
        pool1: IntTensor<Self>,
        pool2: IntTensor<Self>,
        pool3: IntTensor<Self>,
        tables: IntTensor<Self>,
        call: PartsCall,
    ) -> FloatTensor<Self>;

    /// Rows `call.row0..call.row0 + call.count` of the dense weight in
    /// `pool` as f32 `[count, cols]` (`like` only carries the output's
    /// dtype).
    #[fusion(dtype = like, shape = Shape::new([call.count, call.layout.cols]))]
    fn dense_dequant(
        like: FloatTensor<Self>,
        pool: IntTensor<Self>,
        tables: IntTensor<Self>,
        call: DenseCall,
    ) -> FloatTensor<Self>;
}

/// The router kernel over `logits`; `bias` is read only when it is given.
fn route_launch(
    logits: CubeTensor,
    bias: Option<CubeTensor>,
    call: &MoeCall,
    spec: RouteSpec,
) -> CubeTensor {
    // The kernels index the buffers linearly: a transposed view (the
    // router matmul's output for several tokens) is made row-major.
    let logits = into_contiguous(logits);
    let has_bias = bias.is_some();
    // Without a bias the kernel never reads the buffer it is bound to.
    let bias = bias.map_or_else(|| f32_tensor(&logits, Shape::new([1])), into_contiguous);
    let out = f32_tensor(&logits, Shape::new([route_len(call)]));
    // A router weight may carry more rows than experts (the shared expert's
    // gate): the scores are the first `n_expert` columns of each row.
    let stride = logits.meta.shape()[1];
    let client = logits.client.clone();
    let dim = call.n_expert.next_power_of_two().clamp(1, ROUTE_DIM);
    let per = call.n_expert.div_ceil(dim);
    let parts = (ROUTE_UNITS / dim).clamp(1, ROUTE_PARTS);
    route_kernel::launch(
        &client,
        CubeCount::Static(call.tokens as u32, 1, 1),
        CubeDim::new_1d((dim * parts) as u32),
        logits.into_tensor_arg(),
        bias.into_tensor_arg(),
        out.clone().into_tensor_arg(),
        call.tokens as u32,
        stride as u32,
        u32::from(spec.norm),
        spec.scoring.code(),
        u32::from(has_bias),
        call.scale,
        call.n_expert,
        call.n_used,
        dim,
        per,
        parts,
    );
    out
}

impl MoeKernels for CubeBackend {
    fn moe_route(logits: CubeTensor, call: MoeCall, spec: RouteSpec) -> CubeTensor {
        route_launch(logits, None, &call, spec)
    }

    fn moe_route_biased(
        logits: CubeTensor,
        bias: CubeTensor,
        call: MoeCall,
        spec: RouteSpec,
    ) -> CubeTensor {
        route_launch(logits, Some(bias), &call, spec)
    }

    fn moe_up(
        x: CubeTensor,
        route: CubeTensor,
        list: CubeTensor,
        pool: CubeTensor,
        tables: CubeTensor,
        call: MoeCall,
        clamp: f32,
    ) -> CubeTensor {
        let (g, u) = (&call.slot.gate, &call.slot.up);
        let x = into_contiguous(x);
        let out = f32_tensor(&x, Shape::new([call.pairs, g.rows]));
        let client = x.client.clone();
        let lanes = expert_lanes(g.cols / g.format.block_elems());
        let rows = g.rows.div_ceil(EXPERT_GROUP / lanes) as u32;
        up_kernel::launch(
            &client,
            CubeCount::Static(rows, call.pairs as u32, 1),
            CubeDim::new_1d(EXPERT_GROUP as u32),
            x.into_tensor_arg(),
            route.into_tensor_arg(),
            list.into_tensor_arg(),
            pool.into_tensor_arg(),
            tables.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            u32::from(call.use_list),
            call.n_used as u32,
            g.cols as u32,
            g.rows as u32,
            call.act,
            call.slot.words as u32,
            g.offset as u32,
            g.scale_offset() as u32,
            g.min_offset() as u32,
            (g.cols / g.format.block_elems()) as u32,
            u.offset as u32,
            u.scale_offset() as u32,
            u.min_offset() as u32,
            (u.cols / u.format.block_elems()) as u32,
            clamp,
            lanes as u32,
            g.format.code(),
            u.format.code(),
            EXPERT_GROUP,
        );
        out
    }

    fn moe_down(
        hidden: CubeTensor,
        route: CubeTensor,
        list: CubeTensor,
        pool: CubeTensor,
        tables: CubeTensor,
        scratch: CubeTensor,
        call: MoeCall,
    ) -> CubeTensor {
        let d = &call.slot.down;
        let client = hidden.client.clone();
        let lanes = expert_lanes(d.cols / d.format.block_elems());
        let rows = d.rows.div_ceil(EXPERT_GROUP / lanes) as u32;
        down_kernel::launch(
            &client,
            CubeCount::Static(rows, call.pairs as u32, 1),
            CubeDim::new_1d(EXPERT_GROUP as u32),
            hidden.into_tensor_arg(),
            route.into_tensor_arg(),
            list.into_tensor_arg(),
            pool.into_tensor_arg(),
            tables.into_tensor_arg(),
            scratch.clone().into_tensor_arg(),
            u32::from(call.use_list),
            call.tokens as u32,
            call.n_used as u32,
            d.rows as u32,
            d.cols as u32,
            call.slot.words as u32,
            d.offset as u32,
            d.scale_offset() as u32,
            d.min_offset() as u32,
            (d.cols / d.format.block_elems()) as u32,
            lanes as u32,
            d.format.code(),
            EXPERT_GROUP,
        );
        scratch
    }

    fn moe_sum(scratch: CubeTensor, call: MoeCall) -> CubeTensor {
        let n_embd = call.slot.down.rows;
        let total = call.tokens * n_embd;
        let out = f32_tensor(&scratch, Shape::new([call.tokens, n_embd]));
        let client = scratch.client.clone();
        let dim = CubeDim::new(&client, total);
        let count = calculate_cube_count_elemwise(&client, total, dim);
        sum_kernel::launch(
            &client,
            count,
            dim,
            scratch.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            total as u32,
            call.n_used as u32,
            n_embd as u32,
        );
        out
    }

    fn dense_gemv(
        x: CubeTensor,
        pool: CubeTensor,
        tables: CubeTensor,
        call: DenseCall,
    ) -> CubeTensor {
        let x = into_contiguous(x);
        let l = &call.layout;
        let out = f32_tensor(&x, Shape::new([call.tokens, l.rows]));
        let lanes = gemv_lanes(l.rows, l.blocks_per_row());
        let per_group = GEMV_GROUP / lanes;
        let client = x.client.clone();
        if call.tokens > 1 {
            let toks = cube_tokens(call.tokens);
            dense_gemv_tokens_kernel::launch(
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
                l.rows as u32,
                l.blocks_per_row() as u32,
                l.scale_offset() as u32,
                l.min_offset() as u32,
                lanes as u32,
                lanes.trailing_zeros(),
                call.tokens as u32,
                l.format.code(),
                toks,
                GEMV_GROUP,
            );
            return out;
        }
        dense_gemv_kernel::launch(
            &client,
            CubeCount::Static(l.rows.div_ceil(per_group) as u32, call.tokens as u32, 1),
            CubeDim::new_1d(GEMV_GROUP as u32),
            x.into_tensor_arg(),
            pool.into_tensor_arg(),
            tables.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            l.rows as u32,
            l.blocks_per_row() as u32,
            l.scale_offset() as u32,
            l.min_offset() as u32,
            lanes as u32,
            lanes.trailing_zeros(),
            l.format.code(),
            GEMV_GROUP,
        );
        out
    }

    fn dense_gemv_parts(
        x: CubeTensor,
        pool0: CubeTensor,
        pool1: CubeTensor,
        pool2: CubeTensor,
        pool3: CubeTensor,
        tables: CubeTensor,
        call: PartsCall,
    ) -> CubeTensor {
        let x = into_contiguous(x);
        let ls = &call.layouts;
        assert!((2..=GEMV_PARTS).contains(&ls.len()), "{} parts", ls.len());
        let out = f32_tensor(&x, Shape::new([call.tokens, call.rows()]));
        // Per part: rows, blocks per row, scale and min offsets, lanes,
        // lane steps and cubes; a missing part is empty (never read).
        let part = |l: &DenseLayout| {
            let lanes = gemv_lanes(l.rows, l.blocks_per_row());
            (
                l.rows as u32,
                l.blocks_per_row() as u32,
                l.scale_offset() as u32,
                l.min_offset() as u32,
                lanes as u32,
                lanes.trailing_zeros(),
                l.rows.div_ceil(GEMV_GROUP / lanes) as u32,
            )
        };
        let p0 = part(&ls[0]);
        let p1 = part(&ls[1]);
        let none = (0, 1, 0, 0, 1, 0, 0);
        let p2 = ls.get(2).map_or(none, part);
        let p3 = ls.get(3).map_or(none, part);
        let f2 = ls.get(2).unwrap_or(&ls[1]).format.code();
        let f3 = ls.get(3).unwrap_or(&ls[1]).format.code();
        let toks = if call.tokens > 1 {
            cube_tokens(call.tokens)
        } else {
            1
        };
        let client = x.client.clone();
        dense_gemv_parts_kernel::launch(
            &client,
            CubeCount::Static(
                p0.6 + p1.6 + p2.6 + p3.6,
                call.tokens.div_ceil(toks) as u32,
                1,
            ),
            CubeDim::new_1d(GEMV_GROUP as u32),
            x.into_tensor_arg(),
            pool0.into_tensor_arg(),
            pool1.into_tensor_arg(),
            pool2.into_tensor_arg(),
            pool3.into_tensor_arg(),
            tables.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            p0.0,
            p0.1,
            p0.2,
            p0.3,
            p0.4,
            p0.5,
            p1.0,
            p1.1,
            p1.2,
            p1.3,
            p1.4,
            p1.5,
            p2.0,
            p2.1,
            p2.2,
            p2.3,
            p2.4,
            p2.5,
            p3.0,
            p3.1,
            p3.2,
            p3.3,
            p3.4,
            p3.5,
            p0.6,
            p0.6 + p1.6,
            p0.6 + p1.6 + p2.6,
            call.tokens as u32,
            ls[0].format.code(),
            ls[1].format.code(),
            f2,
            f3,
            toks,
            GEMV_GROUP,
        );
        out
    }

    fn dense_dequant(
        like: CubeTensor,
        pool: CubeTensor,
        tables: CubeTensor,
        call: DenseCall,
    ) -> CubeTensor {
        let l = &call.layout;
        let out = f32_tensor(&like, Shape::new([call.count, l.cols]));
        let client = like.client.clone();
        let threads = call.count * l.blocks_per_row();
        let dim = CubeDim::new(&client, threads);
        let count = calculate_cube_count_elemwise(&client, threads, dim);
        dense_dequant_kernel::launch(
            &client,
            count,
            dim,
            like.into_tensor_arg(),
            pool.into_tensor_arg(),
            tables.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            l.rows as u32,
            call.row0 as u32,
            call.count as u32,
            l.blocks_per_row() as u32,
            l.scale_offset() as u32,
            l.min_offset() as u32,
            l.format.code(),
        );
        out
    }

    fn moe_write_slot(pool: CubeTensor, data: CubeTensor, offset: usize) -> CubeTensor {
        // In place when nothing else holds the pool, else into a copy.
        let pool = if pool.can_mut() { pool } else { pool.copy() };
        let words = data.shape().num_elements();
        let client = pool.client.clone();
        let dim = CubeDim::new(&client, words);
        let count = calculate_cube_count_elemwise(&client, words, dim);
        write_kernel::launch(
            &client,
            count,
            dim,
            pool.clone().into_tensor_arg(),
            data.into_tensor_arg(),
            offset as u32,
            words as u32,
        );
        pool
    }
}

// ---------------------------------------------------------- tensor wrappers

use burn::backend::Dispatch;
use burn::tensor::{Device, Int, Tensor as BTensor, TensorData};

/// The lookup tables of the native formats ([`native::table_words`]) as a
/// device tensor: one per device and model load, shared by every weight and
/// expert bank, which pass it to the kernels next to their pool.
pub(crate) fn tables_tensor(device: &Device) -> BTensor<1, Int> {
    let words: Vec<i32> = native::table_words()
        .into_iter()
        .map(|w| w as i32)
        .collect();
    let len = words.len();
    BTensor::from_data(TensorData::new(words, [len]), device)
}

/// [`MoeKernels::moe_route`] on tensors: the softmax scores, no bias.
pub(crate) fn route(logits: BTensor<2>, call: &MoeCall, norm: bool) -> BTensor<1> {
    route_scored(logits, None, call, Scoring::Softmax, norm)
}

/// [`MoeKernels::moe_route`] on tensors with the scoring function `scoring`
/// and an optional selection bias `[n_expert]` (added to the scores to pick
/// the experts, not to the weights).
pub(crate) fn route_scored(
    logits: BTensor<2>,
    bias: Option<BTensor<1>>,
    call: &MoeCall,
    scoring: Scoring,
    norm: bool,
) -> BTensor<1> {
    let spec = RouteSpec { scoring, norm };
    BTensor::from_dispatch(match bias {
        None => <Dispatch as MoeKernels>::moe_route(logits.into_dispatch(), call.clone(), spec),
        Some(bias) => <Dispatch as MoeKernels>::moe_route_biased(
            logits.into_dispatch(),
            bias.into_dispatch(),
            call.clone(),
            spec,
        ),
    })
}

/// [`MoeKernels::moe_up`] on tensors, without the SwiGLU clamp.
#[cfg(test)]
pub(crate) fn up(
    x: BTensor<2>,
    route: BTensor<1>,
    list: BTensor<1, Int>,
    pool: BTensor<1, Int>,
    tables: BTensor<1, Int>,
    call: &MoeCall,
) -> BTensor<2> {
    up_clamped(x, route, list, pool, tables, call, 0.0)
}

/// [`MoeKernels::moe_up`] on tensors with the SwiGLU clamp `clamp` (0: none).
pub(crate) fn up_clamped(
    x: BTensor<2>,
    route: BTensor<1>,
    list: BTensor<1, Int>,
    pool: BTensor<1, Int>,
    tables: BTensor<1, Int>,
    call: &MoeCall,
    clamp: f32,
) -> BTensor<2> {
    BTensor::from_dispatch(<Dispatch as MoeKernels>::moe_up(
        x.into_dispatch(),
        route.into_dispatch(),
        list.into_dispatch(),
        pool.into_dispatch(),
        tables.into_dispatch(),
        call.clone(),
        clamp,
    ))
}

/// [`MoeKernels::moe_down`] on tensors.
pub(crate) fn down(
    hidden: BTensor<2>,
    route: BTensor<1>,
    list: BTensor<1, Int>,
    pool: BTensor<1, Int>,
    tables: BTensor<1, Int>,
    scratch: BTensor<2>,
    call: &MoeCall,
) -> BTensor<2> {
    BTensor::from_dispatch(<Dispatch as MoeKernels>::moe_down(
        hidden.into_dispatch(),
        route.into_dispatch(),
        list.into_dispatch(),
        pool.into_dispatch(),
        tables.into_dispatch(),
        scratch.into_dispatch(),
        call.clone(),
    ))
}

/// [`MoeKernels::moe_sum`] on tensors.
pub(crate) fn sum(scratch: BTensor<2>, call: &MoeCall) -> BTensor<2> {
    BTensor::from_dispatch(<Dispatch as MoeKernels>::moe_sum(
        scratch.into_dispatch(),
        call.clone(),
    ))
}

/// [`MoeKernels::moe_write_slot`] on tensors.
pub(crate) fn write_slot(
    pool: BTensor<1, Int>,
    data: BTensor<1, Int>,
    offset: usize,
) -> BTensor<1, Int> {
    BTensor::from_dispatch(<Dispatch as MoeKernels>::moe_write_slot(
        pool.into_dispatch(),
        data.into_dispatch(),
        offset,
    ))
}

/// [`MoeKernels::dense_gemv`] on tensors.
pub(crate) fn dense_gemv(
    x: BTensor<2>,
    pool: BTensor<1, Int>,
    tables: BTensor<1, Int>,
    call: &DenseCall,
) -> BTensor<2> {
    BTensor::from_dispatch(<Dispatch as MoeKernels>::dense_gemv(
        x.into_dispatch(),
        pool.into_dispatch(),
        tables.into_dispatch(),
        call.clone(),
    ))
}

/// [`MoeKernels::dense_gemv_parts`] on tensors: `pools` and `call.layouts`
/// are the parts', two to four of them.
pub(crate) fn dense_gemv_parts(
    x: BTensor<2>,
    pools: &[BTensor<1, Int>],
    tables: BTensor<1, Int>,
    call: &PartsCall,
) -> BTensor<2> {
    assert_eq!(pools.len(), call.layouts.len());
    let pool = |i: usize| pools.get(i).unwrap_or(&pools[1]).clone();
    BTensor::from_dispatch(<Dispatch as MoeKernels>::dense_gemv_parts(
        x.into_dispatch(),
        pools[0].clone().into_dispatch(),
        pools[1].clone().into_dispatch(),
        pool(2).into_dispatch(),
        pool(3).into_dispatch(),
        tables.into_dispatch(),
        call.clone(),
    ))
}

/// [`MoeKernels::dense_dequant`] on tensors; `like` is any f32 tensor.
pub(crate) fn dense_dequant(
    like: BTensor<1>,
    pool: BTensor<1, Int>,
    tables: BTensor<1, Int>,
    call: &DenseCall,
) -> BTensor<2> {
    BTensor::from_dispatch(<Dispatch as MoeKernels>::dense_dequant(
        like.into_dispatch(),
        pool.into_dispatch(),
        tables.into_dispatch(),
        call.clone(),
    ))
}

#[cfg(test)]
pub(crate) mod tests {
    use std::time::Instant;

    use burn::tensor::{Device, TensorData};

    use super::*;
    use crate::provider::local::model::csa::Gating;
    use crate::provider::local::model::gpu::{kernel_test_device, quantize_q8_0, read_f32};
    use crate::provider::local::model::moe::route_with;
    use crate::provider::local::model::params::MoeSpec;
    use crate::provider::local::model::quant::e8m0_half;
    use crate::provider::local::model::tiny::mxfp4_bytes;

    const MXFP4: GgufType = GgufType::Mxfp4;
    const Q8_0: GgufType = GgufType::Ggml(GgmlDType::Q8_0);

    /// A small deterministic generator (the same sequence on every run).
    struct Rng(u64);

    impl Rng {
        fn bits(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        /// Uniform in `[-0.5, 0.5)`.
        fn unit(&mut self) -> f32 {
            self.bits() as f32 / (1u64 << 31) as f32 - 0.5
        }

        fn below(&mut self, n: usize) -> usize {
            self.bits() as usize % n
        }
    }

    /// `f(0), .., f(n - 1)` computed on every core, in order.
    fn par_collect<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let threads = std::thread::available_parallelism()
            .map_or(1, |p| p.get())
            .min(n.max(1));
        let chunk = n.div_ceil(threads);
        std::thread::scope(|s| {
            let f = &f;
            let handles: Vec<_> = (0..threads)
                .map(|i| {
                    s.spawn(move || {
                        (i * chunk..((i + 1) * chunk).min(n))
                            .map(f)
                            .collect::<Vec<T>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        })
    }

    /// `elems` values of `dtype` as random blocks with finite scales, the
    /// same bytes for the same `seed` (for tests of other modules).
    pub(crate) fn random_blocks_seeded(dtype: GgufType, elems: usize, seed: u64) -> Vec<u8> {
        Raw::random_blocks(dtype, elems, &mut Rng(seed))
    }

    /// A `[rows, cols]` matrix as the file bytes of a type.
    struct Raw {
        dtype: GgufType,
        bytes: Vec<u8>,
    }

    impl Raw {
        /// Random values in `[-amp / 2, amp / 2)` quantized to `dtype` (MXFP4
        /// by the tiny model's quantizer, Q8_0 by the engine's), or, for a
        /// native block format, random blocks with finite f16 scales
        /// ([`random_blocks`]).
        fn random(dtype: GgufType, seed: u64, rows: usize, cols: usize, amp: f32) -> Self {
            let mut rng = Rng(seed);
            let bytes = if dtype == MXFP4 || dtype == Q8_0 {
                let values: Vec<f32> = (0..rows * cols).map(|_| rng.unit() * amp).collect();
                if dtype == MXFP4 {
                    mxfp4_bytes(&values)
                } else {
                    let mut bytes = Vec::new();
                    quantize_q8_0(&values, &mut bytes);
                    bytes
                }
            } else {
                Self::random_blocks(dtype, rows * cols, &mut rng)
            };
            Self { dtype, bytes }
        }

        /// Random blocks of `dtype` holding `elems` values: random bytes, with
        /// every f16 scale set to a finite value in `[0.002, 0.012)`.
        fn random_blocks(dtype: GgufType, elems: usize, rng: &mut Rng) -> Vec<u8> {
            let (block, size) = (dtype.block_size().unwrap(), dtype.type_size().unwrap());
            let mut bytes = vec![0u8; elems / block * size];
            for b in bytes.chunks_exact_mut(size) {
                for w in b.chunks_mut(4) {
                    let r = rng.bits().to_le_bytes();
                    w.copy_from_slice(&r[..w.len()]);
                }
                let scale =
                    |rng: &mut Rng| half::f16::from_f32(0.007 + 0.01 * rng.unit()).to_bits();
                match dtype {
                    GgufType::Ggml(GgmlDType::Q2K) => {
                        let (d, m) = (scale(rng), scale(rng));
                        b[80..82].copy_from_slice(&d.to_le_bytes());
                        b[82..84].copy_from_slice(&m.to_le_bytes());
                    }
                    GgufType::Ggml(GgmlDType::Q4K | GgmlDType::Q5K) => {
                        let (d, m) = (scale(rng), scale(rng));
                        b[0..2].copy_from_slice(&d.to_le_bytes());
                        b[2..4].copy_from_slice(&m.to_le_bytes());
                    }
                    GgufType::Iq1M => {
                        // The f16 is spread over the top nibbles of the four
                        // 16-bit scale words.
                        let bits = scale(rng);
                        for k in 0..4 {
                            let at = 48 + 2 * k;
                            let w = u16::from_le_bytes([b[at], b[at + 1]]) & 0x0FFF;
                            let w = w | (((bits >> (4 * k)) & 0xF) << 12);
                            b[at..at + 2].copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    GgufType::Nvfp4 => {}
                    GgufType::Ggml(GgmlDType::Q5_1) => {
                        let (d, m) = (scale(rng), scale(rng));
                        b[0..2].copy_from_slice(&d.to_le_bytes());
                        b[2..4].copy_from_slice(&m.to_le_bytes());
                    }
                    GgufType::Ggml(GgmlDType::Q8K) => {
                        b[0..4].copy_from_slice(&(0.007f32 + 0.01 * rng.unit()).to_le_bytes());
                    }
                    other => {
                        let at = match other {
                            GgufType::Ggml(GgmlDType::Q3K) => 108,
                            GgufType::Ggml(GgmlDType::Q6K) => 208,
                            GgufType::Tq1_0 => 52,
                            GgufType::Tq2_0 => 64,
                            _ => 0,
                        };
                        b[at..at + 2].copy_from_slice(&scale(rng).to_le_bytes());
                    }
                }
            }
            bytes
        }

        fn row_bytes(&self, cols: usize) -> usize {
            self.dtype.byte_len(cols).unwrap()
        }

        /// Row `r`, dequantized.
        fn row(&self, r: usize, cols: usize) -> Vec<f32> {
            let n = self.row_bytes(cols);
            let mut out = vec![0f32; cols];
            dequant_row(self.dtype, &self.bytes[r * n..(r + 1) * n], 1.0, &mut out).unwrap();
            out
        }

        /// The whole matrix, dequantized.
        fn dequantized(&self, rows: usize, cols: usize) -> Vec<f32> {
            (0..rows).flat_map(|r| self.row(r, cols)).collect()
        }

        /// `self . x` of every row, accumulated in f64.
        fn mat_vec(&self, rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
            par_collect(rows, |r| dot64(&self.row(r, cols), x))
        }
    }

    fn dot64(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum::<f64>() as f32
    }

    /// An expert of the three matrices as file bytes.
    struct Expert {
        gate: Raw,
        up: Raw,
        down: Raw,
    }

    impl Expert {
        fn dtypes(&self) -> [GgufType; 3] {
            [self.gate.dtype, self.up.dtype, self.down.dtype]
        }

        /// `down . (swiglu(gate . x, up . x))` on the host.
        fn forward(&self, x: &[f32], ff: usize, act: u32, clamp: f32) -> Vec<f32> {
            let n_embd = x.len();
            let g = self.gate.mat_vec(ff, n_embd, x);
            let u = self.up.mat_vec(ff, n_embd, x);
            let h: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(g, u)| swiglu(*g, *u, act, clamp))
                .collect();
            self.down.mat_vec(n_embd, ff, &h)
        }
    }

    /// `Glu::apply` of the CPU engine (the activations as the kernel's).
    fn swiglu(g: f32, u: f32, act: u32, clamp: f32) -> f32 {
        let (g, u) = if clamp > 0.0 {
            (g.min(clamp), u.clamp(-clamp, clamp))
        } else {
            (g, u)
        };
        let g = f64::from(g);
        let a = if act == 0 {
            g / (1.0 + (-g).exp())
        } else {
            0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044_715 * g * g * g)).tanh())
        };
        (a * f64::from(u)) as f32
    }

    /// `slots` experts of the given types, the weights in `[-amp / 2, amp / 2)`.
    fn experts(
        dtypes: [GgufType; 3],
        n_embd: usize,
        ff: usize,
        slots: usize,
        seed: u64,
        amp: f32,
    ) -> Vec<Expert> {
        let mut matrices = par_collect(slots * 3, |i| {
            let (rows, cols) = if i % 3 == 2 {
                (n_embd, ff)
            } else {
                (ff, n_embd)
            };
            Raw::random(dtypes[i % 3], seed + 7919 * i as u64, rows, cols, amp)
        })
        .into_iter();
        (0..slots)
            .map(|_| Expert {
                gate: matrices.next().unwrap(),
                up: matrices.next().unwrap(),
                down: matrices.next().unwrap(),
            })
            .collect()
    }

    fn upload_pool(device: &Device, layout: &SlotLayout, experts: &[Expert]) -> BTensor<1, Int> {
        let mut words: Vec<i32> = Vec::with_capacity(experts.len() * layout.words);
        for e in experts {
            let packed = pack_expert(
                layout,
                e.dtypes(),
                &e.gate.bytes,
                &e.up.bytes,
                &e.down.bytes,
            )
            .unwrap();
            words.extend(packed.iter().map(|w| *w as i32));
        }
        let n = words.len();
        BTensor::<1, Int>::from_data(TensorData::new(words, [n]), device)
    }

    /// Rows `[t, n]` of `[-1, 1)` whose row `i` does not depend on `t`.
    fn random_x(t: usize, n: usize) -> Vec<f32> {
        (0..t)
            .flat_map(|tok| {
                let mut rng = Rng(2000 + tok as u64);
                (0..n).map(move |_| rng.unit() * 2.0).collect::<Vec<_>>()
            })
            .collect()
    }

    /// `[ids | weights]` of `t` tokens of `n_used` distinct slots out of
    /// `slots`, the weights positive and summing to one per token; the row of a
    /// token does not depend on `t`.
    fn random_route(t: usize, n_used: usize, slots: usize) -> Vec<f32> {
        let mut out = vec![0f32; t * n_used * 2];
        for tok in 0..t {
            let mut rng = Rng(1000 + tok as u64);
            let mut order: Vec<usize> = (0..slots).collect();
            let mut weights = Vec::with_capacity(n_used);
            for j in 0..n_used {
                let pick = j + rng.below(slots - j);
                order.swap(j, pick);
                out[tok * n_used + j] = order[j] as f32;
                weights.push(rng.unit() + 0.6);
            }
            let sum: f32 = weights.iter().sum();
            for (j, w) in weights.iter().enumerate() {
                out[t * n_used + tok * n_used + j] = w / sum;
            }
        }
        out
    }

    /// The up, down and sum kernels over a resident pool (identity slots).
    fn run_experts(
        device: &Device,
        layout: &SlotLayout,
        pool: &BTensor<1, Int>,
        x: &[f32],
        route: &[f32],
        (t, n_used, slots): (usize, usize, usize),
        act: u32,
        clamp: f32,
    ) -> Vec<f32> {
        let n_embd = layout.down.rows;
        let call = MoeCall {
            tokens: t,
            n_used,
            n_expert: slots,
            pairs: t * n_used,
            use_list: false,
            act,
            scale: 1.0,
            slot: *layout,
        };
        let x = BTensor::<2>::from_data(TensorData::new(x.to_vec(), [t, n_embd]), device);
        let route = BTensor::<1>::from_data(TensorData::new(route.to_vec(), [route.len()]), device);
        let none = BTensor::<1, Int>::zeros([2], device);
        let tables = tables_tensor(device);
        let hidden = up_clamped(
            x,
            route.clone(),
            none.clone(),
            pool.clone(),
            tables.clone(),
            &call,
            clamp,
        );
        let scratch = BTensor::<2>::zeros([t * n_used, n_embd], device);
        let scratch = down(hidden, route, none, pool.clone(), tables, scratch, &call);
        read_f32(sum(scratch, &call), "experts").unwrap()
    }

    /// Milliseconds per layer of `reps` layers of up, down and sum queued
    /// back to back over one pool (one read back at the end), the way a
    /// resident decode step runs them: the kernels' time without a host
    /// round trip per layer.
    fn queued_experts_ms(
        device: &Device,
        layout: &SlotLayout,
        pool: &BTensor<1, Int>,
        (t, n_used, slots): (usize, usize, usize),
        reps: usize,
    ) -> f64 {
        let n_embd = layout.down.rows;
        let call = MoeCall {
            tokens: t,
            n_used,
            n_expert: slots,
            pairs: t * n_used,
            use_list: false,
            act: 0,
            scale: 1.0,
            slot: *layout,
        };
        let x = BTensor::<2>::from_data(TensorData::new(random_x(t, n_embd), [t, n_embd]), device);
        let route = random_route(t, n_used, slots);
        let route = BTensor::<1>::from_data(TensorData::new(route.clone(), [route.len()]), device);
        let none = BTensor::<1, Int>::zeros([2], device);
        let tables = tables_tensor(device);
        let run = |x: BTensor<2>| {
            let hidden = up_clamped(
                x,
                route.clone(),
                none.clone(),
                pool.clone(),
                tables.clone(),
                &call,
                0.0,
            );
            let scratch = BTensor::<2>::zeros([t * n_used, n_embd], device);
            let scratch = down(
                hidden,
                route.clone(),
                none.clone(),
                pool.clone(),
                tables.clone(),
                scratch,
                &call,
            );
            sum(scratch, &call)
        };
        read_f32(run(x.clone()), "warm").unwrap();
        let started = Instant::now();
        let mut y = x.clone();
        for _ in 0..reps {
            y = run(y);
        }
        read_f32(y, "queued").unwrap();
        started.elapsed().as_secs_f64() * 1e3 / reps as f64
    }

    /// `|got - want| <= tol * (|want| + 1% of the largest |want|)` everywhere.
    fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol * (w.abs() + 0.01 * max),
                "{what}: element {i}: gpu {g} vs host {w} (largest {max})"
            );
        }
    }

    /// The host expectation for the tokens `check` of a pass: `sum_j w_j *
    /// expert_j(x)`.
    fn host_moe(
        experts: &[Expert],
        x: &[f32],
        route: &[f32],
        (t, n_used, ff): (usize, usize, usize),
        (act, clamp): (u32, f32),
        tok: usize,
    ) -> Vec<f32> {
        let n_embd = x.len() / t;
        let mut out = vec![0f64; n_embd];
        for j in 0..n_used {
            let e = route[tok * n_used + j] as usize;
            let w = f64::from(route[t * n_used + tok * n_used + j]);
            let y = experts[e].forward(&x[tok * n_embd..(tok + 1) * n_embd], ff, act, clamp);
            for (o, y) in out.iter_mut().zip(&y) {
                *o += w * f64::from(*y);
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    }

    // ------------------------------------------------------------ packing

    /// The 32 values of block `block` read back from kernel words the way the
    /// kernels read them: values at word `block * 4`, the scale byte `block`
    /// of the byte run at word `scales`.
    fn unpack_block(words: &[u32], scales: usize, block: usize) -> Vec<f32> {
        const TABLE: [f32; 16] = [
            0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
        ];
        let d = e8m0_half(scale_at(&words[scales..], block, 8) as u8);
        let mut out = vec![0f32; 32];
        for j in 0..16 {
            let byte = (words[block * 4 + j / 4] >> (8 * (j % 4))) & 0xFF;
            out[j] = TABLE[(byte & 0xF) as usize] * d;
            out[j + 16] = TABLE[(byte >> 4) as usize] * d;
        }
        out
    }

    #[test]
    fn mxfp4_words_unpack_to_dequant_row_in_both_layouts() {
        let (rows, cols) = (5usize, 96usize);
        let raw = Raw::random(MXFP4, 7, rows, cols, 2.0);
        let want = raw.dequantized(rows, cols);
        let bpr = cols / BLOCK;
        let blocks = rows * bpr;

        // The row-major words `pack_dense` rearranges: blocks, then the
        // scale bytes.
        let m = MatrixLayout {
            format: ExpertFormat::Mxfp4,
            rows,
            cols,
            offset: 0,
        };
        let mut words = Vec::new();
        pack_matrix(&m, MXFP4, &raw.bytes, &mut words).unwrap();
        assert_eq!(words.len(), m.words());
        assert_eq!(m.words(), blocks * 4 + blocks.div_ceil(4));
        assert_eq!(m.scale_offset(), blocks * 4);
        for block in 0..blocks {
            let got = unpack_block(&words, m.scale_offset(), block);
            assert_eq!(
                got,
                want[block * BLOCK..(block + 1) * BLOCK],
                "block {block}"
            );
        }

        // The dense layout: block `b` of row `r` is block `b * rows + r`; 15
        // blocks leave the last scale word partly empty.
        let d = DenseLayout::new(MXFP4, rows, cols).unwrap();
        assert_eq!(d.words(), blocks * 4 + blocks.div_ceil(4));
        let words = pack_dense(&d, MXFP4, &raw.bytes).unwrap();
        assert_eq!(words.len(), d.words());
        for r in 0..rows {
            for b in 0..bpr {
                let got = unpack_block(&words, d.scale_offset(), b * rows + r);
                let at = r * cols + b * BLOCK;
                assert_eq!(got, want[at..at + BLOCK], "row {r} block {b}");
            }
        }

        // MXFP4 is read as MXFP4 only.
        assert_eq!(ExpertFormat::of(MXFP4), ExpertFormat::Mxfp4);
        assert_eq!(ExpertFormat::of(GgmlDType::Q4_0), ExpertFormat::Q4_0);
        let mut sink = Vec::new();
        assert!(pack_matrix(&m, Q8_0, &raw.bytes, &mut sink).is_err());
        assert!(pack_matrix(&m, MXFP4, &raw.bytes[17..], &mut sink).is_err());
        let q4 = MatrixLayout {
            format: ExpertFormat::Q4_0,
            ..m
        };
        assert!(pack_matrix(&q4, MXFP4, &raw.bytes, &mut sink).is_err());
    }

    #[test]
    fn mxfp4_slot_bytes_at_the_real_shape() {
        // 3 matrices of 2304 x 5120 values: 17 bytes per 32 values.
        let layout = SlotLayout::new(5120, 2304, [MXFP4; 3]).unwrap();
        assert_eq!(layout.bytes(), 3 * 2304 * 5120 / 32 * 17);
        assert_eq!(layout.bytes(), 18_800_640);
    }

    // ------------------------------------------------------------ experts

    #[test]
    fn mxfp4_experts_match_the_host_at_tiny_shapes() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        // Square, wide and narrow experts, and a slot that mixes formats.
        let configs = [
            (64usize, 64usize, [MXFP4; 3]),
            (96, 160, [MXFP4; 3]),
            (32, 96, [MXFP4; 3]),
            (64, 64, [MXFP4, MXFP4, Q8_0]),
            (64, 96, [Q8_0, MXFP4, MXFP4]),
            // 13 and 9 blocks per row: the blocks do not divide over the lanes.
            (416, 288, [MXFP4; 3]),
            (416, 288, [Q8_0; 3]),
        ];
        let (slots, n_used) = (6usize, 2usize);
        for (n_embd, ff, dtypes) in configs {
            let layout = SlotLayout::new(n_embd, ff, dtypes).unwrap();
            let all = experts(dtypes, n_embd, ff, slots, 11, 1.0);
            let pool = upload_pool(&device, &layout, &all);
            for act in [0u32, 1] {
                for t in [1usize, 3, 5] {
                    let x = random_x(t, n_embd);
                    let route = random_route(t, n_used, slots);
                    let got = run_experts(
                        &device,
                        &layout,
                        &pool,
                        &x,
                        &route,
                        (t, n_used, slots),
                        act,
                        0.0,
                    );
                    for tok in 0..t {
                        let want = host_moe(&all, &x, &route, (t, n_used, ff), (act, 0.0), tok);
                        assert_close(
                            &got[tok * n_embd..(tok + 1) * n_embd],
                            &want,
                            1e-4,
                            &format!("{dtypes:?} {n_embd}x{ff} act={act} t={t} token {tok}"),
                        );
                    }
                }
            }
        }
    }

    /// Every block format the engine keeps native on the device (the file's
    /// bits per weight): Q5_0, Q5_1, K-quants, I-quants, ternary and NVFP4.
    const NATIVE: [GgufType; 20] = [
        GgufType::Ggml(GgmlDType::Q5_0),
        GgufType::Ggml(GgmlDType::Q5_1),
        GgufType::Ggml(GgmlDType::Q8K),
        GgufType::Ggml(GgmlDType::Q2K),
        GgufType::Ggml(GgmlDType::Q3K),
        GgufType::Ggml(GgmlDType::Q4K),
        GgufType::Ggml(GgmlDType::Q5K),
        GgufType::Ggml(GgmlDType::Q6K),
        GgufType::Iq4Nl,
        GgufType::Iq4Xs,
        GgufType::Iq2Xxs,
        GgufType::Iq2Xs,
        GgufType::Iq2S,
        GgufType::Iq3Xxs,
        GgufType::Iq3S,
        GgufType::Iq1S,
        GgufType::Iq1M,
        GgufType::Tq1_0,
        GgufType::Tq2_0,
        GgufType::Nvfp4,
    ];

    /// No native format is requantized, and a matrix keeps the file's size
    /// (the 4-byte word padding of the block formats aside: at most 3 bytes
    /// per block, 0.5 bit per value for Q5_0's 22-byte block).
    #[test]
    fn native_formats_keep_the_files_bits_per_weight() {
        let (rows, cols) = (24usize, 1536usize);
        for dtype in NATIVE {
            let format = ExpertFormat::of(dtype);
            assert_ne!(format, ExpertFormat::Q8_0, "{dtype:?} is requantized");
            let file = dtype.byte_len(cols).unwrap() * rows;
            let blocks = rows * cols / dtype.block_size().unwrap();
            let dense = DenseLayout::new(dtype, rows, cols).unwrap();
            let slot = SlotLayout::new(cols, 512, [dtype; 3]).unwrap();
            // The block formats pad each block to words; IQ4_NL keeps the
            // Q4_0 word layout (the scale as an f16, 20 bytes per 32 values
            // before the padding of the scale words).
            let extra = if dtype == GgufType::Iq4Nl {
                blocks * 4 / 2
            } else {
                blocks * 3
            };
            assert!(dense.bytes() >= file, "{dtype:?}");
            assert!(
                dense.bytes() <= file + extra,
                "{dtype:?}: {} vs {file}",
                dense.bytes()
            );
            let bits = |bytes: usize| bytes as f64 * 8.0 / (rows * cols) as f64;
            assert!(
                bits(dense.bytes()) - bits(file) <= 0.5 + 1e-9,
                "{dtype:?}: {} bits per weight over the file's {}",
                bits(dense.bytes()),
                bits(file)
            );
            assert_eq!(slot.gate.format, format);
        }
    }

    /// The expert slots of Qwen3-30B-A3B (2048 inputs, 768 features; the mixes
    /// of its IQ2_XXS and Q4_K_M files) hold the file's bytes plus at most 3
    /// bytes of word padding per block, and a layer's 128 slots fit one device
    /// buffer: the 10 GB IQ2_XXS file must stay near 10 GB on a 16 GB card.
    #[test]
    fn native_expert_slots_at_the_real_shape_hold_the_files_bytes() {
        let (n_embd, ff, n_expert) = (2048usize, 768usize, 128usize);
        let mixes = [
            [GgufType::Iq2Xxs, GgufType::Iq2Xxs, GgufType::Iq3Xxs],
            [GgufType::Iq2Xxs, GgufType::Iq2Xxs, GgufType::Iq4Xs],
            [
                GgufType::Ggml(GgmlDType::Q4K),
                GgufType::Ggml(GgmlDType::Q4K),
                GgufType::Ggml(GgmlDType::Q6K),
            ],
        ];
        for dtypes in mixes {
            let layout = SlotLayout::new(n_embd, ff, dtypes).unwrap();
            let [gate, up, down] = dtypes;
            let file = gate.byte_len(n_embd).unwrap() * ff
                + up.byte_len(n_embd).unwrap() * ff
                + down.byte_len(ff).unwrap() * n_embd;
            let blocks = ff * n_embd / gate.block_size().unwrap()
                + ff * n_embd / up.block_size().unwrap()
                + n_embd * ff / down.block_size().unwrap();
            assert!(
                layout.bytes() >= file && layout.bytes() - file <= 3 * blocks,
                "{dtypes:?}: {} device bytes for {file} file bytes",
                layout.bytes()
            );
            assert!(n_expert * layout.bytes() <= 1 << 30, "{dtypes:?}");
        }
    }

    /// The word-major words read back as the file's bytes, block `b` of row
    /// `r` at block `b * rows + r`.
    #[test]
    fn native_words_are_the_files_bytes_word_major() {
        let (rows, cols) = (5usize, 768usize);
        for dtype in NATIVE {
            let format = ExpertFormat::of(dtype);
            if !format.is_native() {
                continue;
            }
            let raw = Raw::random(dtype, 3, rows, cols, 1.0);
            let size = dtype.type_size().unwrap();
            let (bpr, nblk) = (
                cols / dtype.block_size().unwrap(),
                rows * cols / dtype.block_size().unwrap(),
            );
            let words = format.value_words();
            let dense = DenseLayout::new(dtype, rows, cols).unwrap();
            let packed = pack_dense(&dense, dtype, &raw.bytes).unwrap();
            assert_eq!(packed.len(), nblk * words, "{dtype:?}");
            for idx in 0..nblk {
                let (r, b) = (idx / bpr, idx % bpr);
                let file = &raw.bytes[idx * size..(idx + 1) * size];
                let mut back = Vec::new();
                for w in 0..words {
                    back.extend_from_slice(&packed[w * nblk + b * rows + r].to_le_bytes());
                }
                assert_eq!(&back[..size], file, "{dtype:?} block {idx}");
                assert!(back[size..].iter().all(|b| *b == 0), "{dtype:?} padding");
            }
        }
    }

    /// The expert kernels over every native format (and mixes like a
    /// Q4_K_M file's) against the host's dequantization.
    #[test]
    fn native_format_experts_match_the_host() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let q = |d| GgufType::Ggml(d);
        let mut configs: Vec<(usize, usize, [GgufType; 3])> = Vec::new();
        for dtype in NATIVE {
            // 2 blocks per row up, 1 block per row down; and 3 and 2 (lanes
            // that do not divide the blocks).
            configs.push((512, 256, [dtype; 3]));
            configs.push((768, 512, [dtype; 3]));
        }
        configs.push((
            512,
            256,
            [q(GgmlDType::Q4K), q(GgmlDType::Q4K), q(GgmlDType::Q6K)],
        ));
        configs.push((512, 256, [q(GgmlDType::Q4K), q(GgmlDType::Q5K), Q8_0]));
        configs.push((
            512,
            256,
            [GgufType::Iq2Xxs, GgufType::Iq2S, GgufType::Iq3Xxs],
        ));
        configs.push((512, 256, [GgufType::Iq4Xs, GgufType::Iq4Nl, MXFP4]));
        let (slots, n_used) = (4usize, 2usize);
        for (n_embd, ff, dtypes) in configs {
            let layout = SlotLayout::new(n_embd, ff, dtypes).unwrap();
            let all = experts(dtypes, n_embd, ff, slots, 11, 1.0);
            let pool = upload_pool(&device, &layout, &all);
            for t in [1usize, 3] {
                let x = random_x(t, n_embd);
                let route = random_route(t, n_used, slots);
                let got = run_experts(
                    &device,
                    &layout,
                    &pool,
                    &x,
                    &route,
                    (t, n_used, slots),
                    0,
                    0.0,
                );
                for tok in 0..t {
                    let want = host_moe(&all, &x, &route, (t, n_used, ff), (0, 0.0), tok);
                    assert_close(
                        &got[tok * n_embd..(tok + 1) * n_embd],
                        &want,
                        5e-4,
                        &format!("{dtypes:?} {n_embd}x{ff} t={t} token {tok}"),
                    );
                }
            }
        }
    }

    /// The lanes of a row follow the row's blocks, never the launch.
    #[test]
    fn expert_lanes_depend_on_the_layout_alone() {
        for (blocks, want) in [(1, 1), (2, 2), (3, 2), (7, 4), (8, 8), (72, 8), (160, 8)] {
            assert_eq!(expert_lanes(blocks), want, "{blocks} blocks");
        }
        assert!(EXPERT_GROUP.is_multiple_of(EXPERT_LANES));
    }

    #[test]
    fn swiglu_clamp_matches_the_host() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let (n_embd, ff, slots, n_used, t) = (64usize, 64usize, 6usize, 3usize, 4usize);
        let layout = SlotLayout::new(n_embd, ff, [MXFP4; 3]).unwrap();
        // Large weights, so that the gate and up outputs cross the limit.
        let all = experts([MXFP4; 3], n_embd, ff, slots, 31, 3.0);
        let pool = upload_pool(&device, &layout, &all);
        let x = random_x(t, n_embd);
        let route = random_route(t, n_used, slots);
        for act in [0u32, 1] {
            let run = |clamp: f32| {
                run_experts(
                    &device,
                    &layout,
                    &pool,
                    &x,
                    &route,
                    (t, n_used, slots),
                    act,
                    clamp,
                )
            };
            let plain = run(0.0);
            for clamp in [0.5f32, 2.0, 10.0] {
                let got = run(clamp);
                for tok in 0..t {
                    let want = host_moe(&all, &x, &route, (t, n_used, ff), (act, clamp), tok);
                    assert_close(
                        &got[tok * n_embd..(tok + 1) * n_embd],
                        &want,
                        1e-4,
                        &format!("act={act} clamp={clamp} token {tok}"),
                    );
                }
                if clamp < 5.0 {
                    let max = plain.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let moved = got
                        .iter()
                        .zip(&plain)
                        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(moved > 1e-2 * max, "clamp {clamp} changed nothing");
                }
            }
            // Zero is no clamp.
            assert_eq!(run(0.0), plain);
        }
    }

    #[test]
    fn mxfp4_experts_match_the_host_at_the_real_shape() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let (n_embd, ff, slots, n_used) = (5120usize, 2304usize, 8usize, 6usize);
        let layout = SlotLayout::new(n_embd, ff, [MXFP4; 3]).unwrap();
        let started = Instant::now();
        let all = experts([MXFP4; 3], n_embd, ff, slots, 5, 0.1);
        let pool = upload_pool(&device, &layout, &all);
        println!(
            "real-shape pool of {slots} slots ({} bytes each) built and uploaded in {:.1} s",
            layout.bytes(),
            started.elapsed().as_secs_f64()
        );
        let mut first: Option<Vec<f32>> = None;
        for (t, check) in [
            (1usize, vec![0usize]),
            (4, vec![0, 3]),
            (33, vec![0, 17, 32]),
        ] {
            let x = random_x(t, n_embd);
            let route = random_route(t, n_used, slots);
            let run = || {
                run_experts(
                    &device,
                    &layout,
                    &pool,
                    &x,
                    &route,
                    (t, n_used, slots),
                    0,
                    0.0,
                )
            };
            println!(
                "real-shape queued, t={t}: {:.3} ms per layer",
                queued_experts_ms(&device, &layout, &pool, (t, n_used, slots), 20)
            );
            let _warm = run();
            // Median of 15 runs, each including the read back.
            let mut times = Vec::new();
            let mut got = Vec::new();
            for _ in 0..15 {
                let started = Instant::now();
                got = run();
                times.push(started.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            println!(
                "real-shape up+down+sum, t={t} ({} pairs): median {:.2} ms, best {:.2} ms",
                t * n_used,
                times[times.len() / 2],
                times[0]
            );
            for tok in check {
                let want = host_moe(&all, &x, &route, (t, n_used, ff), (0, 0.0), tok);
                assert_close(
                    &got[tok * n_embd..(tok + 1) * n_embd],
                    &want,
                    1e-4,
                    &format!("real shape t={t} token {tok}"),
                );
            }
            // A row's result does not depend on the other rows of the launch.
            let token0 = got[..n_embd].to_vec();
            match &first {
                None => first = Some(token0),
                Some(f) => assert_eq!(&token0, f, "token 0 at t={t}"),
            }
        }
    }

    // ------------------------------------------------------------- dense

    fn upload_dense(
        device: &Device,
        layout: &DenseLayout,
        dtype: GgufType,
        raw: &[u8],
    ) -> BTensor<1, Int> {
        let words: Vec<i32> = pack_dense(layout, dtype, raw)
            .unwrap()
            .into_iter()
            .map(|w| w as i32)
            .collect();
        let n = words.len();
        BTensor::<1, Int>::from_data(TensorData::new(words, [n]), device)
    }

    /// `dense_gemv` of `ts` input rows and `dense_dequant` of the row ranges
    /// `slices` against the host, on the rows `sample` (all of them when
    /// empty). Returns the milliseconds of the last gemv.
    fn check_dense(
        device: &Device,
        raw: &Raw,
        (rows, cols): (usize, usize),
        ts: &[usize],
        sample: &[usize],
        slices: &[(usize, usize)],
    ) -> f64 {
        let layout = if raw.dtype == GgufType::Ggml(GgmlDType::F32) {
            DenseLayout::f32(rows, cols)
        } else {
            DenseLayout::new(raw.dtype, rows, cols)
        }
        .unwrap();
        let pool = upload_dense(device, &layout, raw.dtype, &raw.bytes);
        let tables = tables_tensor(device);
        let all: Vec<usize> = (0..rows).collect();
        let sample = if sample.is_empty() { &all } else { sample };
        let host_rows: Vec<Vec<f32>> = sample.iter().map(|&r| raw.row(r, cols)).collect();
        let mut ms = 0.0;
        for &t in ts {
            let x = random_x(t, cols);
            let xt = BTensor::<2>::from_data(TensorData::new(x.clone(), [t, cols]), device);
            let call = DenseCall {
                layout,
                tokens: t,
                row0: 0,
                count: rows,
            };
            let run = || {
                read_f32(
                    dense_gemv(xt.clone(), pool.clone(), tables.clone(), &call),
                    "gemv",
                )
                .unwrap()
            };
            let _warm = run();
            let started = Instant::now();
            let got = run();
            ms = started.elapsed().as_secs_f64() * 1e3;
            for tok in 0..t {
                let want: Vec<f32> = host_rows
                    .iter()
                    .map(|row| dot64(row, &x[tok * cols..(tok + 1) * cols]))
                    .collect();
                let have: Vec<f32> = sample.iter().map(|&r| got[tok * rows + r]).collect();
                assert_close(&have, &want, 1e-4, &format!("gemv {rows}x{cols} t={t}"));
            }
            // A row's sum is the same bits whatever rows share the launch.
            for tok in [0, t / 2, t - 1] {
                let one = BTensor::<2>::from_data(
                    TensorData::new(x[tok * cols..(tok + 1) * cols].to_vec(), [1, cols]),
                    device,
                );
                let call = DenseCall { tokens: 1, ..call };
                let alone =
                    read_f32(dense_gemv(one, pool.clone(), tables.clone(), &call), "gemv").unwrap();
                assert_eq!(
                    alone,
                    got[tok * rows..(tok + 1) * rows],
                    "{:?} gemv {rows}x{cols} t={t}: row {tok} alone",
                    raw.dtype
                );
            }
        }
        let like = BTensor::<1>::zeros([1], device);
        for &(row0, count) in slices {
            let call = DenseCall {
                layout,
                tokens: 1,
                row0,
                count,
            };
            let got = read_f32(
                dense_dequant(like.clone(), pool.clone(), tables.clone(), &call),
                "dequant",
            )
            .unwrap();
            assert_eq!(got.len(), count * cols);
            for r in 0..count {
                let want = raw.row(row0 + r, cols);
                // MXFP4 and the legacy formats decode exactly; the block
                // formats may differ by a rounding of a fused multiply-add
                // (`d * q - m` in one step).
                let slack = if raw.dtype == MXFP4 {
                    0.0
                } else {
                    1e-6 * want.iter().fold(0f32, |m, v| m.max(v.abs()))
                };
                for (c, (g, w)) in got[r * cols..(r + 1) * cols].iter().zip(&want).enumerate() {
                    // A denormal result may be flushed to zero.
                    assert!(
                        (g - w).abs() <= slack
                            || (w.abs() < f32::MIN_POSITIVE && g.abs() <= w.abs()),
                        "{:?} dequant {rows}x{cols} row {} column {c}: gpu {g} vs host {w}",
                        raw.dtype,
                        row0 + r
                    );
                }
            }
        }
        ms
    }

    #[test]
    fn mxfp4_dense_matches_the_host() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        // Odd block counts (the last scale word is partly empty), one block
        // per row, and the query projection of the real model.
        for (rows, cols, ts) in [
            (7usize, 96usize, vec![1usize, 3]),
            (70, 64, vec![1, 5]),
            (33, 32, vec![1, 2]),
            (1280, 5120, vec![1, 4, 33]),
        ] {
            let raw = Raw::random(MXFP4, 3, rows, cols, 2.0);
            check_dense(
                &device,
                &raw,
                (rows, cols),
                &ts,
                &[],
                &[(0, rows), (rows / 3, rows / 2)],
            );
        }
    }

    /// The dense kernels (matrix-vector and dequantizing) over every native
    /// format against the host, at odd row counts and widths of 3 and 1
    /// blocks per row, with one input row and with batches that fill a cube
    /// of the token-blocked kernel, leave it short and take several.
    #[test]
    fn native_format_dense_kernels_match_the_host() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        for dtype in NATIVE {
            for (rows, cols) in [(37usize, 768usize), (130, 256)] {
                let raw = Raw::random(dtype, 5, rows, cols, 1.0);
                check_dense(
                    &device,
                    &raw,
                    (rows, cols),
                    &[1, 3, 8, 17],
                    &[],
                    &[(0, rows), (rows / 3, rows / 2)],
                );
            }
        }
    }

    /// The legacy formats and f32 words through the dense matrix-vector
    /// kernel against the host, one input row and batches of up to 40.
    #[test]
    fn legacy_dense_kernels_match_the_host() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let f32_type = GgufType::Ggml(GgmlDType::F32);
        for dtype in [
            GgufType::Ggml(GgmlDType::Q4_0),
            GgufType::Ggml(GgmlDType::Q4_1),
            Q8_0,
            f32_type,
        ] {
            for (rows, cols) in [(37usize, 768usize), (130, 256)] {
                let raw = if dtype == f32_type {
                    let mut rng = Rng(5);
                    Raw {
                        dtype,
                        bytes: (0..rows * cols)
                            .flat_map(|_| rng.unit().to_le_bytes())
                            .collect(),
                    }
                } else {
                    mma_raw(dtype, 5, rows, cols)
                };
                check_dense(&device, &raw, (rows, cols), &[1, 2, 8, 17, 40], &[], &[]);
            }
        }
    }

    /// The rows of a random `[rows, cols]` matrix of `dtype` for the fused
    /// kernel tests: Q4_1's minimums finite, the native formats' scales
    /// finite.
    fn fused_raw(dtype: GgufType, rows: usize, cols: usize) -> Raw {
        if dtype == Q8_0 || dtype == MXFP4 {
            Raw::random(dtype, 7, rows, cols, 1.0)
        } else {
            mma_raw(dtype, 7, rows, cols)
        }
    }

    /// A weight of parts of different formats in one launch: each part's
    /// columns are its own launch's, bit for bit, for one input row and
    /// batches.
    #[test]
    fn stacked_parts_equal_their_own_launches() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let cols = 512;
        let q = |d| GgufType::Ggml(d);
        let f32_ = q(GgmlDType::F32);
        let sets: [&[(GgufType, usize)]; 4] = [
            &[(q(GgmlDType::Q4K), 96), (Q8_0, 40), (f32_, 32)],
            &[
                (Q8_0, 48),
                (q(GgmlDType::Q4K), 16),
                (q(GgmlDType::Q6K), 16),
                (f32_, 32),
            ],
            &[(Q8_0, 200), (q(GgmlDType::Q6K), 16)],
            &[
                (GgufType::Iq4Xs, 64),
                (q(GgmlDType::Q4_0), 8),
                (q(GgmlDType::Q5K), 72),
            ],
        ];
        let tables = tables_tensor(&device);
        for set in sets {
            let mut layouts = Vec::new();
            let mut pools = Vec::new();
            for &(dtype, rows) in set {
                let raw = if dtype == f32_ {
                    Raw::random(dtype, 3, rows, cols, 1.0)
                } else {
                    fused_raw(dtype, rows, cols)
                };
                let layout = if dtype == f32_ {
                    DenseLayout::f32(rows, cols)
                } else {
                    DenseLayout::new(dtype, rows, cols)
                }
                .unwrap();
                pools.push(upload_dense(&device, &layout, raw.dtype, &raw.bytes));
                layouts.push(layout);
            }
            let total: usize = layouts.iter().map(|l| l.rows).sum();
            for t in [1usize, 3, 17] {
                let x =
                    BTensor::<2>::from_data(TensorData::new(random_x(t, cols), [t, cols]), &device);
                let call = PartsCall {
                    layouts: layouts.clone(),
                    tokens: t,
                };
                let got = read_f32(
                    dense_gemv_parts(x.clone(), &pools, tables.clone(), &call),
                    "parts",
                )
                .unwrap();
                let mut col0 = 0;
                for (layout, pool) in layouts.iter().zip(&pools) {
                    let call = DenseCall {
                        layout: *layout,
                        tokens: t,
                        row0: 0,
                        count: layout.rows,
                    };
                    let alone = read_f32(
                        dense_gemv(x.clone(), pool.clone(), tables.clone(), &call),
                        "part",
                    )
                    .unwrap();
                    for tok in 0..t {
                        let row = &got[tok * total + col0..tok * total + col0 + layout.rows];
                        let want = &alone[tok * layout.rows..(tok + 1) * layout.rows];
                        assert!(
                            row.iter()
                                .zip(want)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{:?} t={t} token {tok}: the stacked part differs",
                            layout.format
                        );
                    }
                    col0 += layout.rows;
                }
            }
        }
    }

    /// `out[token, ...]` of a fused kernel call and of the same call on each
    /// of its rows alone: every row the same bits.
    fn assert_rows_alone(got: &[f32], alone: &[Vec<f32>], what: &str) {
        let width = alone[0].len();
        for (tok, one) in alone.iter().enumerate() {
            assert_eq!(
                one[..],
                got[tok * width..(tok + 1) * width],
                "{what}: row {tok} alone"
            );
        }
    }

    /// The fused gate/up and grouped kernels (`glu_gemv`, and
    /// `grouped_gemv` in its three modes) against the host for one input
    /// row and batches that fill a token cube, leave it short and take
    /// several; a row's result is the same bits alone and in a batch.
    #[test]
    fn fused_kernels_match_the_host() {
        use fused::{GluCall, GroupedCall, GroupedMode};
        let Some(device) = kernel_test_device() else {
            return;
        };
        let tables = tables_tensor(&device);
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        let upload_x = |x: &[f32], t: usize, cols: usize| {
            BTensor::<2>::from_data(TensorData::new(x.to_vec(), [t, cols]), &device)
        };
        for dtype in [
            GgufType::Ggml(GgmlDType::Q4_0),
            Q8_0,
            MXFP4,
            GgufType::Ggml(GgmlDType::Q4K),
            GgufType::Ggml(GgmlDType::Q5K),
            GgufType::Ggml(GgmlDType::Q6K),
            GgufType::Iq4Xs,
            GgufType::Ggml(GgmlDType::Q2K),
        ] {
            let cols = 512;
            // Gate/up pairs, rows alternating.
            let ff = 37;
            let raw = fused_raw(dtype, 2 * ff, cols);
            let layout = DenseLayout::new(dtype, 2 * ff, cols).unwrap();
            let pool = upload_dense(&device, &layout, dtype, &raw.bytes);
            let host = raw.dequantized(2 * ff, cols);
            let row = |r: usize| &host[r * cols..(r + 1) * cols];
            for t in [1usize, 3, 8, 17] {
                let x = random_x(t, cols);
                let run = |x: &[f32], t: usize| {
                    let call = GluCall {
                        layout,
                        tokens: t,
                        act: 0,
                        clamp: 0.0,
                    };
                    read_f32(
                        fused::glu_gemv(upload_x(x, t, cols), pool.clone(), tables.clone(), &call),
                        "glu",
                    )
                    .unwrap()
                };
                let got = run(&x, t);
                let what = format!("{dtype:?} glu t={t}");
                for tok in 0..t {
                    let xs = &x[tok * cols..(tok + 1) * cols];
                    let want: Vec<f32> = (0..ff)
                        .map(|i| silu(dot64(row(2 * i), xs)) * dot64(row(2 * i + 1), xs))
                        .collect();
                    assert_close(&got[tok * ff..(tok + 1) * ff], &want, 2e-3, &what);
                }
                let alone: Vec<Vec<f32>> = (0..t)
                    .map(|tok| run(&x[tok * cols..(tok + 1) * cols], 1))
                    .collect();
                assert_rows_alone(&got, &alone, &what);
            }
            // Grouped weights: a site's down projection, a stream mix and a
            // gate/up pair, rows grouped as `i + j * groups`.
            let groups = 37;
            for (g, mode) in [
                (
                    1usize,
                    GroupedMode::SiteLo {
                        split: 20,
                        scale: 0.5,
                    },
                ),
                (4, GroupedMode::Mix { scale: 0.75 }),
                (2, GroupedMode::Glu { act: 0, clamp: 0.0 }),
                (
                    1,
                    GroupedMode::Mul {
                        act: 1,
                        at: 0,
                        stride: groups,
                    },
                ),
            ] {
                let rows = g * groups;
                let raw = fused_raw(dtype, rows, cols);
                let layout = DenseLayout::new(dtype, rows, cols).unwrap();
                let pool = upload_dense(&device, &layout, dtype, &raw.bytes);
                let host = raw.dequantized(rows, cols);
                let row = |r: usize| &host[r * cols..(r + 1) * cols];
                for t in [1usize, 3, 8, 17] {
                    let x = random_x(t, cols);
                    let aux = random_x(t, g * groups);
                    let run = |x: &[f32], aux: &[f32], t: usize| {
                        let call = GroupedCall {
                            layout,
                            tokens: t,
                            g,
                            mode,
                        };
                        let (a, b) = fused::grouped_gemv(
                            upload_x(x, t, cols),
                            pool.clone(),
                            tables.clone(),
                            upload_x(aux, t, g * groups),
                            &call,
                        );
                        let mut a = read_f32(a, "grouped").unwrap();
                        if let GroupedMode::SiteLo { .. } = mode {
                            a.extend(read_f32(b, "grouped").unwrap());
                        }
                        a
                    };
                    let got = run(&x, &aux, t);
                    let what = format!("{dtype:?} grouped {mode:?} t={t}");
                    for tok in 0..t {
                        let xs = &x[tok * cols..(tok + 1) * cols];
                        let v = |i: usize, j: usize| dot64(row(i + j * groups), xs);
                        match mode {
                            GroupedMode::SiteLo { split, scale } => {
                                let lo: Vec<f32> = (0..split)
                                    .map(|i| {
                                        let s = v(i, 0) * scale;
                                        s * sigmoid(s)
                                    })
                                    .collect();
                                let back: Vec<f32> = (split..groups)
                                    .map(|i| 2.0 * sigmoid(v(i, 0) * scale))
                                    .collect();
                                assert_close(
                                    &got[tok * split..(tok + 1) * split],
                                    &lo,
                                    2e-3,
                                    &what,
                                );
                                let at = t * split + tok * (groups - split);
                                assert_close(&got[at..at + groups - split], &back, 2e-3, &what);
                            }
                            GroupedMode::Mix { scale } => {
                                let a = &aux[tok * g * groups..(tok + 1) * g * groups];
                                let want: Vec<f32> = (0..groups)
                                    .map(|i| {
                                        scale
                                            * (0..g)
                                                .map(|j| sigmoid(v(i, j)) * a[i + j * groups])
                                                .sum::<f32>()
                                    })
                                    .collect();
                                assert_close(
                                    &got[tok * groups..(tok + 1) * groups],
                                    &want,
                                    2e-3,
                                    &what,
                                );
                            }
                            GroupedMode::Glu { .. } => {
                                let want: Vec<f32> =
                                    (0..groups).map(|i| silu(v(i, 0)) * v(i, 1)).collect();
                                assert_close(
                                    &got[tok * groups..(tok + 1) * groups],
                                    &want,
                                    2e-3,
                                    &what,
                                );
                            }
                            GroupedMode::Mul { .. } => {
                                // The tanh GELU of the dot times the aux row.
                                let gelu = |x: f32| {
                                    let z = 0.797_884_6 * (x + 0.044_715 * x * x * x);
                                    0.5 * x * (1.0 + z.tanh())
                                };
                                let want: Vec<f32> = (0..groups)
                                    .map(|i| gelu(v(i, 0)) * aux[tok * groups + i])
                                    .collect();
                                assert_close(
                                    &got[tok * groups..(tok + 1) * groups],
                                    &want,
                                    2e-3,
                                    &what,
                                );
                            }
                        }
                    }
                    let alone: Vec<Vec<f32>> = (0..t)
                        .map(|tok| {
                            run(
                                &x[tok * cols..(tok + 1) * cols],
                                &aux[tok * g * groups..(tok + 1) * g * groups],
                                1,
                            )
                        })
                        .collect();
                    match mode {
                        // The two outputs, each row-major over the batch.
                        GroupedMode::SiteLo { split, .. } => {
                            let lo: Vec<Vec<f32>> =
                                alone.iter().map(|a| a[..split].to_vec()).collect();
                            let back: Vec<Vec<f32>> =
                                alone.iter().map(|a| a[split..].to_vec()).collect();
                            assert_rows_alone(&got[..t * split], &lo, &what);
                            assert_rows_alone(&got[t * split..], &back, &what);
                        }
                        _ => assert_rows_alone(&got, &alone, &what),
                    }
                }
            }
        }
    }

    // ------------------------------------------------------- matrix cores

    /// The file types of the formats [`mma::supports`] decodes.
    const MMA: [GgufType; 14] = [
        GgufType::Ggml(GgmlDType::Q4_0),
        GgufType::Ggml(GgmlDType::Q4_1),
        GgufType::Ggml(GgmlDType::Q5_0),
        GgufType::Ggml(GgmlDType::Q5_1),
        Q8_0,
        GgufType::Iq4Nl,
        MXFP4,
        GgufType::Ggml(GgmlDType::Q2K),
        GgufType::Ggml(GgmlDType::Q3K),
        GgufType::Ggml(GgmlDType::Q4K),
        GgufType::Ggml(GgmlDType::Q5K),
        GgufType::Ggml(GgmlDType::Q6K),
        GgufType::Ggml(GgmlDType::Q8K),
        GgufType::Iq4Xs,
    ];

    /// Random blocks of `dtype` for the matrix-core tests: Q4_1's minimums
    /// made finite too.
    fn mma_raw(dtype: GgufType, seed: u64, rows: usize, cols: usize) -> Raw {
        let mut raw = Raw::random(dtype, seed, rows, cols, 1.0);
        if dtype == GgufType::Ggml(GgmlDType::Q4_1) {
            let min = half::f16::from_f32(-0.004).to_bits().to_le_bytes();
            for block in raw.bytes.as_chunks_mut::<20>().0 {
                block[2..4].copy_from_slice(&min);
            }
        }
        raw
    }

    /// `|got - want| <= tol * sum |w x|` of each output: the bound of
    /// operands rounded to f16.
    fn assert_rounded(got: f32, want: f32, magnitude: f32, what: &str) {
        assert!(
            (got - want).abs() <= 2e-3 * magnitude + 1e-6,
            "{what}: gpu {got} vs host {want} (sum of |w x| {magnitude})"
        );
    }

    /// [`mma::dense_mm`] of `rows x cols` weights of `dtype` against the
    /// host for each token count of `ts` (descending), every `step`th output
    /// row checked; a token's rows equal those of a pass with more tokens.
    #[expect(
        clippy::too_many_arguments,
        reason = "the geometry of one checked product"
    )]
    fn check_dense_mm(
        device: &Device,
        tables: &BTensor<1, Int>,
        dtype: GgufType,
        rows: usize,
        cols: usize,
        ts: &[usize],
        step: usize,
        what: &str,
    ) {
        let raw = mma_raw(dtype, 5, rows, cols);
        let layout = DenseLayout::new(dtype, rows, cols).unwrap();
        assert!(mma::supports(layout.format));
        let pool = upload_dense(device, &layout, dtype, &raw.bytes);
        let host = raw.dequantized(rows, cols);
        let mut first: Option<Vec<f32>> = None;
        for &t in ts {
            let x = random_x(t, cols);
            let xt = BTensor::<2>::from_data(TensorData::new(x.clone(), [t, cols]), device);
            let call = DenseCall {
                layout,
                tokens: t,
                row0: 0,
                count: rows,
            };
            let got = read_f32(
                mma::dense_mm(xt, pool.clone(), tables.clone(), &call),
                "dense_mm",
            )
            .unwrap();
            for tok in 0..t {
                let xs = &x[tok * cols..(tok + 1) * cols];
                for r in (0..rows).step_by(step) {
                    let w = &host[r * cols..(r + 1) * cols];
                    let magnitude: f32 = w.iter().zip(xs).map(|(w, x)| (w * x).abs()).sum();
                    assert_rounded(
                        got[tok * rows + r],
                        dot64(w, xs),
                        magnitude,
                        &format!("{what} {dtype:?} {rows}x{cols} t={t} token {tok} row {r}"),
                    );
                }
            }
            match &first {
                None => first = Some(got),
                Some(f) => assert_eq!(&got[..], &f[..t * rows], "{what} {dtype:?} t={t}"),
            }
        }
    }

    /// The matrix-core dense product of every format it decodes against the
    /// host, at row and token counts that are not whole tiles; a row's
    /// result does not depend on the other rows of the pass.
    #[test]
    fn matrix_core_dense_matches_the_host() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let tables = tables_tensor(&device);
        for dtype in MMA {
            for (rows, cols) in [(130usize, 512usize), (70, 256)] {
                check_dense_mm(&device, &tables, dtype, rows, cols, &[70, 33], 1, "small");
            }
        }
    }

    /// Products large enough for the dense tiles of 64 x 128 (8192 rows,
    /// 256 tokens) and 32 x 64 (4096 rows, 128 tokens; see
    /// `mma::tests::large_products_take_the_large_tiles`) against the host,
    /// every format, with a token count past the last whole tile.
    #[test]
    fn matrix_core_dense_large_tiles_match_the_host() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let tables = tables_tensor(&device);
        for dtype in MMA {
            check_dense_mm(&device, &tables, dtype, 8192, 256, &[256, 250], 7, "64x128");
            check_dense_mm(&device, &tables, dtype, 4096, 256, &[128, 121], 3, "32x64");
        }
    }

    /// The f32 multiply-add fallback of a device without matrix cores
    /// against the host, every format, at a small and a large product.
    #[test]
    fn multiply_add_dense_matches_the_host() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let tables = tables_tensor(&device);
        mma::without_cores(|| {
            for dtype in MMA {
                check_dense_mm(&device, &tables, dtype, 130, 512, &[70, 33], 1, "fma");
                check_dense_mm(&device, &tables, dtype, 8192, 256, &[256, 250], 7, "fma");
            }
        });
    }

    /// The experts of a resident pool by matrix cores against the host, the
    /// model's format mix and others, with tiles of 16 and 32 pairs; a
    /// token's result does not depend on the other tokens of the pass.
    #[test]
    fn matrix_core_experts_match_the_host() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let q = |d| GgufType::Ggml(d);
        let configs = [
            [GgufType::Iq4Xs, GgufType::Iq4Xs, q(GgmlDType::Q5K)],
            [q(GgmlDType::Q4K), q(GgmlDType::Q4K), q(GgmlDType::Q6K)],
            [Q8_0, GgufType::Iq4Nl, MXFP4],
        ];
        let (n_embd, ff, slots, n_used) = (512usize, 256usize, 8usize, 2usize);
        let tables = tables_tensor(&device);
        for dtypes in configs {
            let layout = SlotLayout::new(n_embd, ff, dtypes).unwrap();
            let all = experts(dtypes, n_embd, ff, slots, 11, 1.0);
            let pool = upload_pool(&device, &layout, &all);
            let mut first: Option<Vec<f32>> = None;
            for (t, clamp) in [(70usize, 0.0f32), (60, 0.0), (20, 0.5)] {
                // Activations of a model's scale for these weights.
                let x: Vec<f32> = random_x(t, n_embd).iter().map(|v| v * 0.01).collect();
                let route = random_route(t, n_used, slots);
                let call = MoeCall {
                    tokens: t,
                    n_used,
                    n_expert: slots,
                    pairs: t * n_used,
                    use_list: false,
                    act: 0,
                    scale: 1.0,
                    slot: layout,
                };
                let got = read_f32(
                    mma::experts(
                        BTensor::<2>::from_data(TensorData::new(x.clone(), [t, n_embd]), &device),
                        BTensor::<1>::from_data(
                            TensorData::new(route.clone(), [route.len()]),
                            &device,
                        ),
                        pool.clone(),
                        tables.clone(),
                        &call,
                        clamp,
                    ),
                    "experts",
                )
                .unwrap();
                for tok in 0..t {
                    let want = host_moe(&all, &x, &route, (t, n_used, ff), (0, clamp), tok);
                    // f16 operands: an error of their rounding against the
                    // token's largest output, not each element's.
                    let largest = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                    for (i, (g, w)) in got[tok * n_embd..(tok + 1) * n_embd]
                        .iter()
                        .zip(&want)
                        .enumerate()
                    {
                        assert!(
                            (g - w).abs() <= 3e-3 * largest,
                            "{dtypes:?} t={t} token {tok} element {i}: gpu {g} vs host {w} (largest {largest})"
                        );
                    }
                }
                if clamp == 0.0 {
                    match &first {
                        None => first = Some(got),
                        Some(f) => assert_eq!(&got[..], &f[..t * n_embd], "{dtypes:?} t={t}"),
                    }
                }
            }
        }
    }

    #[test]
    fn mxfp4_dense_dequant_handles_every_scale_byte() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        // Scale bytes from the denormal exponents (0, 1) to the overflowing
        // ones, as `quant::e8m0_half` reads them.
        let (rows, cols) = (13usize, 96usize);
        let mut raw = Raw::random(MXFP4, 9, rows, cols, 2.0);
        let scales = [0u8, 1, 2, 3, 100, 126, 127, 128, 200, 250, 254, 255, 130];
        for (b, block) in raw.bytes.as_chunks_mut::<17>().0.iter_mut().enumerate() {
            block[0] = scales[b % scales.len()];
        }
        let layout = DenseLayout::new(MXFP4, rows, cols).unwrap();
        let pool = upload_dense(&device, &layout, MXFP4, &raw.bytes);
        let call = DenseCall {
            layout,
            tokens: 1,
            row0: 0,
            count: rows,
        };
        let got = read_f32(
            dense_dequant(
                BTensor::<1>::zeros([1], &device),
                pool,
                tables_tensor(&device),
                &call,
            ),
            "dequant",
        )
        .unwrap();
        let want = raw.dequantized(rows, cols);
        let (mut flushed, mut exact) = (0, 0);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let block = i / BLOCK;
            if g == w {
                exact += 1;
            } else if w.abs() < f32::MIN_POSITIVE && g.abs() <= w.abs() {
                flushed += 1;
            } else {
                panic!(
                    "element {i} (scale byte {}): gpu {g} vs host {w}",
                    raw.bytes[block * 17]
                );
            }
        }
        println!("every-scale dequant: {exact} exact, {flushed} flushed denormals");
    }

    /// A weight the size of the model's LM head (129280 x 5120, 351 MB),
    /// random blocks.
    #[test]
    fn mxfp4_dense_matches_the_host_at_the_lm_head_shape() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let (rows, cols) = (129_280usize, 5120usize);
        let mut rng = Rng(77);
        let mut bytes = vec![0u8; rows * cols / BLOCK * 17];
        for block in bytes.as_chunks_mut::<17>().0 {
            block[0] = 118 + rng.below(8) as u8;
            for pair in block[1..].as_chunks_mut::<4>().0 {
                pair.copy_from_slice(&rng.bits().to_le_bytes());
            }
        }
        let raw = Raw {
            dtype: MXFP4,
            bytes,
        };
        let sample = [0usize, 1, 63, 64, 12_345, 65_535, 65_536, 100_001, rows - 1];
        let ms = check_dense(
            &device,
            &raw,
            (rows, cols),
            &[1, 4],
            &sample,
            &[(0, 70), (rows - 280, 280)],
        );
        println!("lm-head-shape dense_gemv t=4: {ms:.2} ms");
    }

    // ------------------------------------------------------------ router

    /// Logits with many exact ties, values beyond softplus's threshold of 20
    /// and very negative ones.
    const LOGITS: [f32; 13] = [
        -40.0, -3.0, -1.0, 0.0, 0.5, 1.0, 2.0, 2.0, 5.0, 19.0, 21.0, 25.0, 30.0,
    ];
    const BIASES: [f32; 4] = [-0.25, 0.0, 0.125, 0.5];

    /// Whether the (biased) scores of a row separate the `k`th from the
    /// `k + 1`th expert by more than float noise (or tie exactly), so that the
    /// host and the device must agree on the picks.
    fn picks_are_stable(row: &[f32], bias: Option<&[f32]>, scoring: Scoring, k: usize) -> bool {
        let max = row.iter().fold(f32::MIN, |m, v| m.max(*v));
        let mut keys: Vec<f64> = row
            .iter()
            .map(|&l| {
                let l = f64::from(l);
                match scoring {
                    Scoring::Softmax => (l - f64::from(max)).exp(),
                    Scoring::SqrtSoftplus => (if l > 20.0 { l } else { l.exp().ln_1p() }).sqrt(),
                }
            })
            .collect();
        if let Some(bias) = bias {
            for (key, b) in keys.iter_mut().zip(bias) {
                *key += f64::from(*b);
            }
        }
        keys.sort_by(|a, b| b.total_cmp(a));
        k >= keys.len() || {
            let gap = keys[k - 1] - keys[k];
            gap == 0.0 || gap > 1e-4 * keys[k - 1].abs()
        }
    }

    #[test]
    fn the_router_matches_route_with() {
        let Some(device) = kernel_test_device() else {
            return;
        };
        let slot = SlotLayout::new(32, 32, [MXFP4; 3]).unwrap();
        // (kernel scoring, host gating, renormalise, selection bias).
        let modes = [
            (Scoring::Softmax, Gating::Softmax, true, false),
            (Scoring::Softmax, Gating::Softmax, false, false),
            (Scoring::Softmax, Gating::Softmax, true, true),
            (Scoring::SqrtSoftplus, Gating::SqrtSoftplus, true, false),
            (Scoring::SqrtSoftplus, Gating::SqrtSoftplus, false, false),
            (Scoring::SqrtSoftplus, Gating::SqrtSoftplus, true, true),
            (Scoring::SqrtSoftplus, Gating::SqrtSoftplus, false, true),
        ];
        let (mut compared, mut skipped) = ([0usize; 7], [0usize; 7]);
        // The real router has 384 experts: two rounds of the widest cube (256
        // threads), the second one partly empty. 512 fills both, 100 is not a
        // power of two.
        for n_expert in [8usize, 64, 100, 384, 512] {
            let mut rng = Rng(n_expert as u64);
            let logits: Vec<f32> = (0..33 * n_expert)
                .map(|_| LOGITS[rng.below(LOGITS.len())])
                .collect();
            let bias: Vec<f32> = (0..n_expert)
                .map(|_| BIASES[rng.below(BIASES.len())])
                .collect();
            for n_used in [3usize, 6, 8] {
                for (mode, (scoring, gating, norm, with_bias)) in modes.into_iter().enumerate() {
                    let bias = with_bias.then_some(bias.as_slice());
                    let scale = if norm { 1.0 } else { 1.5 };
                    // The picks of the 33-token pass, bit for bit, which the
                    // shorter passes must repeat.
                    let mut whole: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
                    for t in [33usize, 5, 1] {
                        let call = MoeCall {
                            tokens: t,
                            n_used,
                            n_expert,
                            pairs: t * n_used,
                            use_list: false,
                            act: 0,
                            scale,
                            slot,
                        };
                        let rows = &logits[..t * n_expert];
                        let logits_t = BTensor::<2>::from_data(
                            TensorData::new(rows.to_vec(), [t, n_expert]),
                            &device,
                        );
                        let bias_t = bias.map(|b| {
                            BTensor::<1>::from_data(
                                TensorData::new(b.to_vec(), [n_expert]),
                                &device,
                            )
                        });
                        let got = read_f32(
                            route_scored(logits_t, bias_t, &call, scoring, norm),
                            "route",
                        )
                        .unwrap();
                        let spec = MoeSpec {
                            n_expert,
                            n_used,
                            norm_weights: norm,
                            scale,
                        };
                        let host = route_with(rows, t, &spec, gating, bias);
                        for tok in 0..t {
                            let at =
                                |base: usize| &got[base + tok * n_used..base + (tok + 1) * n_used];
                            let (ids, weights) = (at(0), at(t * n_used));
                            let bits =
                                |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                            // A token's picks do not depend on the other rows.
                            if t == 33 {
                                whole.push((bits(ids), bits(weights)));
                            } else {
                                assert_eq!(
                                    (bits(ids), bits(weights)),
                                    whole[tok],
                                    "{scoring:?} norm={norm} bias={with_bias} {n_expert}x{n_used}: token {tok} at t={t} differs from t=33"
                                );
                            }
                            let row = &rows[tok * n_expert..(tok + 1) * n_expert];
                            if !picks_are_stable(row, bias, scoring, n_used) {
                                skipped[mode] += 1;
                                continue;
                            }
                            compared[mode] += 1;
                            let mut got: Vec<(usize, f32)> = ids
                                .iter()
                                .map(|&i| i as usize)
                                .zip(weights.iter().copied())
                                .collect();
                            got.sort_by_key(|p| p.0);
                            let want: Vec<(usize, f32)> = host
                                .per_expert
                                .iter()
                                .enumerate()
                                .flat_map(|(e, p)| {
                                    p.iter()
                                        .filter(move |q| q.0 as usize == tok)
                                        .map(move |q| (e, q.1))
                                })
                                .collect();
                            let label = format!(
                                "{scoring:?} norm={norm} bias={with_bias} {n_expert} experts top {n_used} t={t} token {tok}"
                            );
                            assert_eq!(
                                got.iter().map(|p| p.0).collect::<Vec<_>>(),
                                want.iter().map(|p| p.0).collect::<Vec<_>>(),
                                "{label}: experts"
                            );
                            for (g, w) in got.iter().zip(&want) {
                                assert!(
                                    (g.1 - w.1).abs() <= 1e-4 * w.1.abs() + 1e-6,
                                    "{label}: expert {} weight {} vs {}",
                                    g.0,
                                    g.1,
                                    w.1
                                );
                            }
                        }
                    }
                }
            }
        }
        println!(
            "router: tokens compared with route_with per mode {compared:?}, skipped as near ties {skipped:?}"
        );
        // The modes without a bias have no ties but the exact ones.
        assert!(
            skipped[0] + skipped[1] + skipped[3] + skipped[4] == 0,
            "unbiased routes skipped"
        );
        assert!(
            compared.iter().sum::<usize>() > 10 * skipped.iter().sum::<usize>(),
            "too many tokens skipped"
        );
    }
}
