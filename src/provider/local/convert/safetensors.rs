//! Safetensors shards read with positional file reads.
//!
//! The crate forbids `unsafe`, so the shards are not memory-mapped
//! (`MmapedSafetensors::multi` is an `unsafe fn` because a file written while
//! mapped is undefined behaviour). [`Shards`] parses each shard's header (an
//! 8-byte little-endian length and a JSON object of `dtype`, `shape` and
//! `data_offsets` per tensor) and reads tensor bytes on demand with
//! `read_exact_at`, in row blocks ([`Shards::append_rows`] reads any row
//! range, so a caller that must see a whole tensor reads it whole).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::error::CucaError;
use crate::provider::local::model::tier::read_exact_at;

/// Largest header accepted (the format's own convention is 100 MB).
const MAX_HEADER: u64 = 100_000_000;

/// Bytes read from a shard and decoded at a time (at least one row).
const READ_PIECE: usize = 1 << 20;

/// A stored element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StDtype {
    F32,
    F16,
    Bf16,
    /// 8-bit float, 4 exponent and 3 mantissa bits (`float8_e4m3fn`: no
    /// infinities, one NaN per sign). Read through its `_scale_inv` companion
    /// tensor, see [`Shards::read_rows`], or its `.scale` grid, see
    /// `Shards::block_scaled_rows`.
    F8E4m3,
    /// An unsigned 8-bit exponent, `2^(byte - 127)` (`float8_e8m0fnu`): the
    /// block scales of DeepSeek-V4.1's FP8 weights and FP4 experts. Read as
    /// bytes only.
    F8E8m0,
    /// Signed 64-bit integers (DSpine's scalar version markers). Read via
    /// [`Shards::read_i64_scalar`].
    I64,
    /// Signed bytes (DeepSeek-V4.1 stores its packed FP4 expert weights as
    /// `I8`). Read as bytes only.
    I8,
    /// Unsigned bytes. Read as bytes only.
    U8,
    /// Any other safetensors dtype, by name; not convertible.
    Other(&'static str),
}

impl StDtype {
    fn parse(s: &str) -> Self {
        match s {
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::Bf16,
            "F64" => Self::Other("F64"),
            "I64" => Self::I64,
            "I32" => Self::Other("I32"),
            "I16" => Self::Other("I16"),
            "I8" => Self::I8,
            "U8" => Self::U8,
            "BOOL" => Self::Other("BOOL"),
            "F8_E4M3" => Self::F8E4m3,
            "F8_E8M0" => Self::F8E8m0,
            "F8_E5M2" => Self::Other("F8_E5M2"),
            _ => Self::Other("unknown"),
        }
    }

    /// Bytes per element, `None` for dtypes that cannot be sized.
    fn size(self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::F16 | Self::Bf16 => Some(2),
            Self::F8E4m3 | Self::F8E8m0 | Self::I8 | Self::U8 => Some(1),
            Self::I64 => Some(8),
            Self::Other(_) => None,
        }
    }

    /// Whether [`Shards::read_rows`] can decode the dtype to `f32`.
    pub(crate) fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::Bf16 | Self::F8E4m3)
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F8E4m3 => "F8_E4M3",
            Self::F8E8m0 => "F8_E8M0",
            Self::I64 => "I64",
            Self::I8 => "I8",
            Self::U8 => "U8",
            Self::Other(n) => n,
        }
    }
}

/// `float8_e4m3fn` to `f32`, indexed by the byte: bias 7, subnormals below
/// exponent 1, and `S.1111.111` the only NaN.
pub(crate) const E4M3: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        let sign = if i & 0x80 != 0 { -1.0f32 } else { 1.0 };
        let exp = (i >> 3) & 0xF;
        let man = (i & 7) as u32;
        lut[i] = if exp == 0xF && man == 7 {
            f32::NAN
        } else if exp == 0 {
            sign * (man as f32 / 512.0)
        } else {
            // (1 + man / 8) * 2^(exp - 7), the power built from its bits.
            sign * (8 + man) as f32 * f32::from_bits(((exp as u32 + 117) & 0xFF) << 23)
        };
        i += 1;
    }
    lut
};

/// Rows and columns per scale of a block-scaled FP8 weight (`weight_block_size`
/// `[32, 32]`), and elements per scale along the contraction axis of an FP4
/// expert.
#[cfg(feature = "provider-local-deepseek41")]
pub(crate) const BLOCK: usize = 32;

/// `2^(byte - 127)`, the value of an `F8_E8M0` scale (`float8_e8m0fnu`: no sign,
/// no zero, `255` is NaN), exact in `f32` over its whole range.
#[cfg(feature = "provider-local-deepseek41")]
pub(crate) fn e8m0(byte: u8) -> f32 {
    match byte {
        255 => f32::NAN,
        // 2^-127 is the one subnormal.
        0 => f32::from_bits(0x0040_0000),
        e => f32::from_bits(u32::from(e) << 23),
    }
}

/// Where one tensor lives.
#[derive(Debug, Clone)]
pub(crate) struct TensorMeta {
    shard: usize,
    pub(crate) dtype: StDtype,
    pub(crate) shape: Vec<usize>,
    /// Absolute byte offset of the tensor's data in its shard.
    start: u64,
    /// Data length in bytes.
    len: u64,
}

impl TensorMeta {
    /// Number of elements.
    pub(crate) fn elems(&self) -> usize {
        self.shape.iter().product()
    }

    /// Elements of one row: the last dimension of a matrix or stack, 1 for a
    /// vector (whose rows are its elements).
    pub(crate) fn row_len(&self) -> usize {
        if self.shape.len() <= 1 {
            1
        } else {
            self.shape.last().copied().unwrap_or(1)
        }
    }

    /// Rows: every dimension but the last flattened (a `[E, R, C]` stack has
    /// `E * R` rows of `C`), the element count for a vector.
    pub(crate) fn rows(&self) -> usize {
        self.elems().checked_div(self.row_len()).unwrap_or(0)
    }
}

/// The tensors of one or more safetensors files.
pub(crate) struct Shards {
    files: Vec<File>,
    paths: Vec<PathBuf>,
    index: HashMap<String, TensorMeta>,
}

fn bad(path: &Path, why: impl std::fmt::Display) -> CucaError {
    CucaError::Config(format!("safetensors file `{}`: {why}", path.display()))
}

impl Shards {
    /// Open every shard and index its tensors. A tensor name in two shards is
    /// an error.
    ///
    /// The shards must not be modified while a [`Shards`] over them is alive:
    /// a read would see a mix of old and new bytes (never a memory-safety
    /// problem, since nothing is mapped).
    pub(crate) fn open(paths: &[PathBuf]) -> Result<Self, CucaError> {
        let mut files = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();
        for (shard, path) in paths.iter().enumerate() {
            let file = File::open(path)?;
            let size = file.metadata()?.len();
            let mut len = [0u8; 8];
            read_exact_at(&file, 0, &mut len).map_err(|_| bad(path, "shorter than its header"))?;
            let header_len = u64::from_le_bytes(len);
            if header_len > MAX_HEADER || 8 + header_len > size {
                return Err(bad(path, format!("header length {header_len} is invalid")));
            }
            let mut header = vec![0u8; header_len as usize];
            read_exact_at(&file, 8, &mut header)?;
            let json: Value = serde_json::from_slice(&header)
                .map_err(|e| bad(path, format!("header is not JSON: {e}")))?;
            let Value::Object(map) = json else {
                return Err(bad(path, "header is not a JSON object"));
            };
            let base = 8 + header_len;
            for (name, entry) in map {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = entry
                    .get("dtype")
                    .and_then(Value::as_str)
                    .map(StDtype::parse)
                    .ok_or_else(|| bad(path, format!("tensor `{name}` has no dtype")))?;
                let shape = entry
                    .get("shape")
                    .and_then(Value::as_array)
                    .and_then(|a| a.iter().map(|d| d.as_u64().map(|d| d as usize)).collect())
                    .ok_or_else(|| bad(path, format!("tensor `{name}` has no shape")))?;
                let offsets = entry
                    .get("data_offsets")
                    .and_then(Value::as_array)
                    .and_then(|a| Some((a.first()?.as_u64()?, a.get(1)?.as_u64()?)))
                    .ok_or_else(|| bad(path, format!("tensor `{name}` has no data_offsets")))?;
                if offsets.0 > offsets.1 || base + offsets.1 > size {
                    return Err(bad(path, format!("tensor `{name}` lies outside the file")));
                }
                let meta = TensorMeta {
                    shard,
                    dtype,
                    shape,
                    start: base + offsets.0,
                    len: offsets.1 - offsets.0,
                };
                if let Some(size) = dtype.size()
                    && meta.elems() as u64 * size as u64 != meta.len
                {
                    return Err(bad(
                        path,
                        format!("tensor `{name}`: shape and data size disagree"),
                    ));
                }
                if index.insert(name.clone(), meta).is_some() {
                    return Err(bad(path, format!("tensor `{name}` appears in two shards")));
                }
            }
            files.push(file);
        }
        Ok(Self {
            files,
            paths: paths.to_vec(),
            index,
        })
    }

    /// Every tensor name, sorted.
    pub(crate) fn names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.index.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    pub(crate) fn tensor(&self, name: &str) -> Option<&TensorMeta> {
        self.index.get(name)
    }

    fn require(&self, name: &str) -> Result<&TensorMeta, CucaError> {
        self.tensor(name)
            .ok_or_else(|| CucaError::Config(format!("checkpoint has no tensor `{name}`")))
    }

    /// The dequantization factors of the `F8_E4M3` tensor `name`: its
    /// `{name}_scale_inv` companion (`...weight_scale_inv`,
    /// `...gate_up_proj_scale_inv`), or, in a Mistral-format checkpoint, the
    /// `{module}.qscale_weight` next to `{module}.weight`; either one value
    /// for the whole tensor
    /// or one per index of the first dimension (`[E, 1, 1]` for `[E, R, C]`
    /// experts), as the converter's `dequant_simple` broadcasts them.
    fn fp8_scales(&self, name: &str, meta: &TensorMeta) -> Result<Vec<f32>, CucaError> {
        let hf = format!("{name}_scale_inv");
        let scale_name = match name
            .strip_suffix(".weight")
            .map(|module| format!("{module}.qscale_weight"))
        {
            Some(native) if self.tensor(&hf).is_none() && self.tensor(&native).is_some() => native,
            _ => hf,
        };
        let scale = self.tensor(&scale_name).ok_or_else(|| {
            CucaError::Config(format!(
                "FP8 tensor `{name}` has no `{scale_name}` companion"
            ))
        })?;
        let lead = meta.shape.first().copied().unwrap_or(1);
        let per_lead =
            scale.shape.first() == Some(&lead) && scale.shape[1..].iter().all(|d| *d == 1);
        if scale.elems() != 1 && !per_lead {
            return Err(CucaError::Config(format!(
                "`{scale_name}` has shape {:?}: only one scale per tensor or per first-dimension index of {:?} is supported (block-scaled FP8 is not)",
                scale.shape, meta.shape
            )));
        }
        let mut out = Vec::new();
        self.read_rows(&scale_name, 0, scale.rows(), &mut out)?;
        Ok(out)
    }

    /// Read `n_rows` rows starting at row `first` of tensor `name` into `out`
    /// as `f32` (`F32`, `F16`, `BF16` and `F8_E4M3` sources, the last
    /// multiplied by its scale, see [`Shards::fp8_scales`]); `out` is cleared
    /// first. Any other dtype is a [`CucaError::Config`] naming the tensor and
    /// the dtype.
    pub(crate) fn read_rows(
        &self,
        name: &str,
        first: usize,
        n_rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), CucaError> {
        out.clear();
        self.append_rows(name, first, n_rows, out)
    }

    /// [`Shards::read_rows`] appending to `out` instead of replacing it.
    ///
    /// The file is read and decoded in pieces of about [`READ_PIECE`] bytes,
    /// so the raw bytes never take more than that, whatever the row count.
    pub(crate) fn append_rows(
        &self,
        name: &str,
        first: usize,
        n_rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), CucaError> {
        let meta = self.require(name)?;
        let Some(size) = meta.dtype.size().filter(|_| meta.dtype.is_float()) else {
            return Err(CucaError::Config(format!(
                "tensor `{name}` has dtype {}, which the converter cannot read",
                meta.dtype.name()
            )));
        };
        if first + n_rows > meta.rows() {
            return Err(CucaError::Config(format!(
                "tensor `{name}`: rows {first}..{} exceed its {} rows",
                first + n_rows,
                meta.rows()
            )));
        }
        let row_len = meta.row_len();
        if n_rows == 0 || row_len == 0 {
            return Ok(());
        }
        let row_bytes = row_len * size;
        let piece_rows = (READ_PIECE / row_bytes).clamp(1, n_rows);
        let scales = if meta.dtype == StDtype::F8E4m3 {
            Some(self.fp8_scales(name, meta)?)
        } else {
            None
        };
        // Rows covered by one scale entry.
        let per_scale = scales.as_ref().map_or(1, |s| meta.rows() / s.len());
        let mut raw = vec![0u8; piece_rows * row_bytes];
        let mut offset = meta.start + (first * row_bytes) as u64;
        out.reserve(n_rows * row_len);
        for row0 in (0..n_rows).step_by(piece_rows) {
            let rows = piece_rows.min(n_rows - row0);
            let raw = &mut raw[..rows * row_bytes];
            read_exact_at(&self.files[meta.shard], offset, raw)
                .map_err(|e| bad(&self.paths[meta.shard], format!("reading `{name}`: {e}")))?;
            offset += raw.len() as u64;
            match (meta.dtype, &scales) {
                (StDtype::F32, _) => {
                    out.extend(
                        raw.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|b| f32::from_le_bytes(*b)),
                    );
                }
                (StDtype::F16, _) => out.extend(
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| half::f16::from_le_bytes(*b).to_f32()),
                ),
                (StDtype::Bf16, _) => out.extend(
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| half::bf16::from_le_bytes(*b).to_f32()),
                ),
                (StDtype::F8E4m3, Some(scales)) => {
                    for (i, row) in raw.chunks_exact(row_len).enumerate() {
                        let scale = scales[(first + row0 + i) / per_scale];
                        out.extend(row.iter().map(|b| E4M3[usize::from(*b)] * scale));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Read `buf.len()` bytes of tensor `name`'s data starting `offset` bytes
    /// into it, whatever its dtype.
    #[cfg(any(
        feature = "provider-local-drafters",
        feature = "provider-local-deepseek41",
        feature = "provider-local-qwen4"
    ))]
    pub(crate) fn read_bytes(
        &self,
        name: &str,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), CucaError> {
        let meta = self.require(name)?;
        if offset + buf.len() as u64 > meta.len {
            return Err(CucaError::Config(format!(
                "tensor `{name}`: bytes {offset}..{} exceed its {} bytes",
                offset + buf.len() as u64,
                meta.len
            )));
        }
        read_exact_at(&self.files[meta.shard], meta.start + offset, buf)
            .map_err(|e| bad(&self.paths[meta.shard], format!("reading `{name}`: {e}")))
    }

    /// Read rows `first..first + n_rows` of the 1-byte tensor `name` (viewed as
    /// `[rows, row_len]`) into `out`, which is cleared first; `row_len` is
    /// [`TensorMeta::row_len`].
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) fn read_byte_rows(
        &self,
        name: &str,
        first: usize,
        n_rows: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), CucaError> {
        let meta = self.require(name)?;
        if meta.dtype.size() != Some(1) {
            return Err(CucaError::Config(format!(
                "tensor `{name}` has dtype {}, not a 1-byte type",
                meta.dtype.name()
            )));
        }
        if first + n_rows > meta.rows() {
            return Err(CucaError::Config(format!(
                "tensor `{name}`: rows {first}..{} exceed its {} rows",
                first + n_rows,
                meta.rows()
            )));
        }
        let row_len = meta.row_len();
        out.clear();
        out.resize(n_rows * row_len, 0);
        self.read_bytes(name, (first * row_len) as u64, out)
    }

    /// Read a 0-D `I64` scalar tensor (DSpine's checkpoint version markers).
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn read_i64_scalar(&self, name: &str) -> Result<i64, CucaError> {
        let meta = self.require(name)?;
        if meta.dtype != StDtype::I64 || !meta.shape.is_empty() || meta.len != 8 {
            return Err(CucaError::Config(format!(
                "tensor `{name}` is {} {:?} ({} bytes), expected scalar I64 []",
                meta.dtype.name(),
                meta.shape,
                meta.len
            )));
        }
        let mut buf = [0u8; 8];
        self.read_bytes(name, 0, &mut buf)?;
        Ok(i64::from_le_bytes(buf))
    }

    /// The `.scale` grid of the block-scaled FP8 weight `name` (`<module>.weight`
    /// has `<module>.scale`): an `F8_E8M0` matrix of `[ceil(rows / 32),
    /// ceil(cols / 32)]` exponents, one per 32x32 block.
    #[cfg(feature = "provider-local-deepseek41")]
    fn block_scale_name(&self, name: &str, meta: &TensorMeta) -> Result<String, CucaError> {
        let scale_name = name
            .strip_suffix(".weight")
            .map(|module| format!("{module}.scale"))
            .ok_or_else(|| {
                CucaError::Config(format!(
                    "FP8 tensor `{name}` is not named `<module>.weight`, so it has no `.scale` grid"
                ))
            })?;
        let scale = self.tensor(&scale_name).ok_or_else(|| {
            CucaError::Config(format!(
                "FP8 tensor `{name}` has no `{scale_name}` companion"
            ))
        })?;
        let want = [meta.rows().div_ceil(BLOCK), meta.row_len().div_ceil(BLOCK)];
        if scale.dtype != StDtype::F8E8m0 || scale.shape != want {
            return Err(CucaError::Config(format!(
                "`{scale_name}` is {} {:?}, expected F8_E8M0 {want:?}: one exponent per {BLOCK}x{BLOCK} block of `{name}` {:?}",
                scale.dtype.name(),
                scale.shape,
                meta.shape
            )));
        }
        Ok(scale_name)
    }

    /// Rows `first..first + n_rows` of the matrix `name` as `f32`: a float
    /// tensor as it is, an `F8_E4M3` tensor multiplied by the `2^(e - 127)` of
    /// its 32x32 block (the checkpoint's `.scale` grid, see
    /// [`Shards::block_scale_name`]); `out` is cleared first. The product of an
    /// e4m3 value and a power of two is exact in `f32`.
    ///
    /// A caller that reads a whole tensor in row blocks sees the same values
    /// whatever the blocking, since each row's scale row is read with it.
    #[cfg(feature = "provider-local-deepseek41")]
    pub(crate) fn block_scaled_rows(
        &self,
        name: &str,
        first: usize,
        n_rows: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), CucaError> {
        let meta = self.require(name)?;
        if meta.dtype != StDtype::F8E4m3 {
            return self.read_rows(name, first, n_rows, out);
        }
        if meta.shape.len() != 2 {
            return Err(CucaError::Config(format!(
                "FP8 tensor `{name}` has shape {:?}, expected a matrix",
                meta.shape
            )));
        }
        let scale_name = self.block_scale_name(name, meta)?;
        let cols = meta.row_len();
        let mut raw = Vec::new();
        self.read_byte_rows(name, first, n_rows, &mut raw)?;
        let (first_grid, end_grid) = (first / BLOCK, (first + n_rows).div_ceil(BLOCK));
        let mut grid = Vec::new();
        self.read_byte_rows(&scale_name, first_grid, end_grid - first_grid, &mut grid)?;
        let grid_cols = cols.div_ceil(BLOCK);
        out.clear();
        out.reserve(raw.len());
        for (i, row) in raw.chunks_exact(cols.max(1)).enumerate() {
            let grid_row = &grid[((first + i) / BLOCK - first_grid) * grid_cols..][..grid_cols];
            for (bytes, &exponent) in row.chunks(BLOCK).zip(grid_row) {
                let scale = e8m0(exponent);
                out.extend(bytes.iter().map(|b| E4M3[usize::from(*b)] * scale));
            }
        }
        Ok(())
    }

    /// The whole tensor as `f32`.
    #[cfg(test)]
    pub(crate) fn f32(&self, name: &str) -> Result<Vec<f32>, CucaError> {
        let rows = self.require(name)?.rows();
        let mut out = Vec::new();
        self.read_rows(name, 0, rows, &mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Write a safetensors file holding `tensors` (name, dtype, shape, raw
    /// bytes) at `path`.
    pub(crate) fn write_file(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes.len()],
                }),
            );
            offset += bytes.len();
        }
        let header = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        for (_, _, _, bytes) in tensors {
            file.extend_from_slice(bytes);
        }
        std::fs::write(path, file).unwrap();
    }

    pub(crate) fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    pub(crate) fn temp_dir(tag: &str) -> PathBuf {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "cuca-convert-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reads_dtypes_and_row_blocks_across_shards() {
        let dir = temp_dir("st");
        let a = dir.join("a.safetensors");
        let b = dir.join("b.safetensors");
        let bf: Vec<u8> = [1.5f32, -2.0, 0.25, 8.0]
            .iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
            .collect();
        let f16: Vec<u8> = [0.5f32, 3.0]
            .iter()
            .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
            .collect();
        write_file(
            &a,
            &[
                ("w", "F32", &[3, 2], f32_bytes(&[1., 2., 3., 4., 5., 6.])),
                ("n", "BF16", &[4], bf),
            ],
        );
        write_file(
            &b,
            &[("h", "F16", &[2, 1], f16), ("ids", "I64", &[1], vec![0; 8])],
        );
        let shards = Shards::open(&[a, b]).unwrap();
        assert_eq!(shards.names(), ["h", "ids", "n", "w"]);
        assert_eq!(shards.f32("w").unwrap(), [1., 2., 3., 4., 5., 6.]);
        let mut rows = Vec::new();
        shards.read_rows("w", 1, 2, &mut rows).unwrap();
        assert_eq!(rows, [3., 4., 5., 6.]);
        assert_eq!(shards.f32("n").unwrap(), [1.5, -2.0, 0.25, 8.0]);
        assert_eq!(shards.f32("h").unwrap(), [0.5, 3.0]);
        let err = shards.f32("ids").unwrap_err().to_string();
        assert!(err.contains("`ids`") && err.contains("I64"), "{err}");
        assert!(shards.read_rows("w", 2, 2, &mut rows).is_err());
        assert!(shards.f32("missing").is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn e4m3_table_matches_the_format() {
        for byte in 0u32..256 {
            let (sign, exp, man) = (byte >> 7, (byte >> 3) & 0xF, byte & 7);
            let sign = if sign == 1 { -1.0f64 } else { 1.0 };
            let want = if exp == 0xF && man == 7 {
                f64::NAN
            } else if exp == 0 {
                sign * f64::from(man) / 8.0 * 2f64.powi(-6)
            } else {
                sign * (1.0 + f64::from(man) / 8.0) * 2f64.powi(exp as i32 - 7)
            };
            let got = f64::from(E4M3[byte as usize]);
            assert!(
                got == want || (got.is_nan() && want.is_nan()),
                "byte {byte:#04x}: {got} != {want}"
            );
        }
        // Largest finite value and the smallest subnormal.
        assert_eq!(E4M3[0x7E], 448.0);
        assert_eq!(E4M3[0x01], 2f32.powi(-9));
    }

    #[test]
    fn fp8_tensors_are_scaled_by_their_scale_inv() {
        let dir = temp_dir("st-fp8");
        let p = dir.join("m.safetensors");
        let bf = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                .collect()
        };
        write_file(
            &p,
            &[
                // 0, 2^-9, 2^-6, 0.5, 1, 448, -1, -448.
                (
                    "v",
                    "F8_E4M3",
                    &[8],
                    vec![0x00, 0x01, 0x08, 0x30, 0x38, 0x7E, 0xB8, 0xFE],
                ),
                ("v_scale_inv", "BF16", &[], bf(&[2.0])),
                // `[E, R, C]` experts, one scale per expert.
                ("e", "F8_E4M3", &[2, 2, 2], vec![0x38; 8]),
                ("e_scale_inv", "BF16", &[2, 1, 1], bf(&[0.5, 4.0])),
                // A block-scaled tensor, and one with no scale at all.
                ("b", "F8_E4M3", &[2, 2], vec![0x38; 4]),
                ("b_scale_inv", "BF16", &[2, 2], bf(&[1.0; 4])),
                ("n", "F8_E4M3", &[1], vec![0x38]),
            ],
        );
        let shards = Shards::open(&[p]).unwrap();
        assert_eq!(
            shards.f32("v").unwrap(),
            [
                0.0,
                2f32.powi(-8),
                2f32.powi(-5),
                1.0,
                2.0,
                896.0,
                -2.0,
                -896.0
            ]
        );
        assert_eq!(
            shards.f32("e").unwrap(),
            [0.5, 0.5, 0.5, 0.5, 4.0, 4.0, 4.0, 4.0]
        );
        // A row block that starts inside the second expert.
        let mut rows = Vec::new();
        shards.read_rows("e", 1, 2, &mut rows).unwrap();
        assert_eq!(rows, [0.5, 0.5, 4.0, 4.0]);
        let err = shards.f32("b").unwrap_err().to_string();
        assert!(err.contains("block-scaled"), "{err}");
        let err = shards.f32("n").unwrap_err().to_string();
        assert!(err.contains("n_scale_inv"), "{err}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A Mistral-format checkpoint names the scale `<module>.qscale_weight`
    /// next to `<module>.weight`; the HF `_scale_inv` name wins when both
    /// exist, and the error for a missing one names the HF companion.
    #[test]
    fn fp8_tensors_are_scaled_by_their_qscale_weight() {
        let dir = temp_dir("st-qscale");
        let p = dir.join("consolidated.safetensors");
        let bf = |v: &[f32]| -> Vec<u8> {
            v.iter()
                .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                .collect()
        };
        write_file(
            &p,
            &[
                ("m.weight", "F8_E4M3", &[2, 2], vec![0x38, 0x38, 0xB8, 0x30]),
                ("m.qscale_weight", "BF16", &[], bf(&[4.0])),
                ("m.qscale_act", "BF16", &[], bf(&[0.75])),
                ("both.weight", "F8_E4M3", &[1, 1], vec![0x38]),
                ("both.weight_scale_inv", "BF16", &[], bf(&[2.0])),
                ("both.qscale_weight", "BF16", &[], bf(&[8.0])),
                ("lone.weight", "F8_E4M3", &[1, 1], vec![0x38]),
            ],
        );
        let shards = Shards::open(&[p]).unwrap();
        assert_eq!(shards.f32("m.weight").unwrap(), [4.0, 4.0, -4.0, 2.0]);
        assert_eq!(shards.f32("both.weight").unwrap(), [2.0]);
        let err = shards.f32("lone.weight").unwrap_err().to_string();
        assert!(err.contains("lone.weight_scale_inv"), "{err}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_corrupt_files() {
        let dir = temp_dir("st-bad");
        let p = dir.join("x.safetensors");
        std::fs::write(&p, [1u8, 2, 3]).unwrap();
        assert!(Shards::open(std::slice::from_ref(&p)).is_err());
        let mut huge = u64::MAX.to_le_bytes().to_vec();
        huge.extend_from_slice(b"{}");
        std::fs::write(&p, huge).unwrap();
        assert!(Shards::open(std::slice::from_ref(&p)).is_err());
        write_file(&p, &[("w", "F32", &[2], f32_bytes(&[1.0]))]);
        // Shape says 2 elements, data holds 1.
        assert!(Shards::open(&[p]).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
