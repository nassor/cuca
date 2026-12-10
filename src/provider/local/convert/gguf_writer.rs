//! A streaming GGUF v3 writer.
//!
//! The converter knows every tensor's name, shape and storage type before it
//! reads any weight (from the safetensors headers and the name mapping), so
//! the whole header (magic, counts, the key/value section and the tensor
//! infos) is written first by [`GgufWriter::start`], and the tensor data
//! follows one tensor at a time through [`GgufWriter::write`]: the writer
//! itself holds no tensor data, so the model is never resident. Data is aligned to
//! `general.alignment` (32) between tensors and before the first one, exactly
//! as `gguf::write` lays a file out, so
//! `gguf::Content::read` loads either.

use std::collections::VecDeque;
use std::io::Write;

use crate::provider::local::gguf::Value;

use crate::error::CucaError;

/// `GGUF` in little-endian ASCII.
const MAGIC: u32 = 0x4655_4747;
/// The format version written.
const VERSION: u32 = 3;
/// Tensor data alignment, the value of `general.alignment`.
pub(crate) const ALIGNMENT: u64 = 32;
/// Dimensions a tensor may have in GGUF.
pub(crate) const MAX_DIMS: usize = 4;
/// Zero bytes to pad with; padding is always shorter than [`ALIGNMENT`].
const ZEROS: [u8; ALIGNMENT as usize] = [0; ALIGNMENT as usize];

/// How a tensor's elements are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dtype {
    F32,
    F16,
    Q4_0,
    Q5_0,
    Q5_1,
    Q8_0,
    /// 256 values in 144 bytes: 4-bit levels, 6-bit scales and minimums per 32.
    Q4K,
    /// 256 values in 176 bytes: 5-bit levels, 6-bit scales and minimums per 32.
    Q5K,
    /// 256 values in 210 bytes: 6-bit levels, 8-bit scales per 16.
    Q6K,
    /// OCP MXFP4: 17 bytes per 32 values (one E8M0 scale byte, then 16 bytes of
    /// nibbles). The converter repacks the checkpoint's FP4 experts into raw
    /// blocks; `tensors::encode` also quantizes floats to them.
    #[cfg(any(test, feature = "provider-local-deepseek41"))]
    Mxfp4,
    /// bfloat16, two bytes per value.
    Bf16,
}

impl Dtype {
    /// The GGML type id stored in the tensor info.
    fn ggml_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            #[cfg(any(test, feature = "provider-local-deepseek41"))]
            Self::Mxfp4 => 39,
            Self::Bf16 => 30,
        }
    }

    /// Elements per storage block.
    pub(crate) fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 => 32,
            #[cfg(any(test, feature = "provider-local-deepseek41"))]
            Self::Mxfp4 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    /// Bytes per storage block.
    pub(crate) fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q4_0 => 18,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            #[cfg(any(test, feature = "provider-local-deepseek41"))]
            Self::Mxfp4 => 17,
        }
    }

    /// Bytes of a row of `cols` elements.
    pub(crate) fn row_bytes(self, cols: usize) -> usize {
        cols / self.block_size() * self.type_size()
    }
}

/// One tensor to be written: its name, its shape in row-major order (GGUF
/// stores the dimensions reversed) and its storage type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorSpec {
    pub(crate) name: String,
    pub(crate) dims: Vec<usize>,
    pub(crate) dtype: Dtype,
}

impl TensorSpec {
    /// Bytes the tensor's data occupies.
    pub(crate) fn byte_len(&self) -> usize {
        let cols = self.dims.last().copied().unwrap_or(1);
        let rows: usize = self.dims.iter().rev().skip(1).product();
        rows * self.dtype.row_bytes(cols)
    }
}

fn write_str<W: Write>(w: &mut W, s: &str) -> Result<(), CucaError> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

/// GGUF value type ids.
fn value_type(v: &Value) -> u32 {
    match v {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn write_value<W: Write>(w: &mut W, v: &Value) -> Result<(), CucaError> {
    match v {
        Value::U8(x) => w.write_all(&[*x])?,
        Value::I8(x) => w.write_all(&x.to_le_bytes())?,
        Value::U16(x) => w.write_all(&x.to_le_bytes())?,
        Value::I16(x) => w.write_all(&x.to_le_bytes())?,
        Value::U32(x) => w.write_all(&x.to_le_bytes())?,
        Value::I32(x) => w.write_all(&x.to_le_bytes())?,
        Value::U64(x) => w.write_all(&x.to_le_bytes())?,
        Value::I64(x) => w.write_all(&x.to_le_bytes())?,
        Value::F32(x) => w.write_all(&x.to_le_bytes())?,
        Value::F64(x) => w.write_all(&x.to_le_bytes())?,
        Value::Bool(x) => w.write_all(&[u8::from(*x)])?,
        Value::String(s) => write_str(w, s)?,
        Value::Array(items) => {
            let ty = items.first().map_or(4, value_type);
            if items.iter().any(|i| value_type(i) != ty) {
                return Err(CucaError::Config(
                    "GGUF array values must all have one type".into(),
                ));
            }
            w.write_all(&ty.to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for item in items {
                write_value(w, item)?;
            }
        }
    }
    Ok(())
}

/// A tensor copied as it is stored in another GGUF file: its dimensions in
/// GGUF order (fastest-varying first), the raw GGML type id (any, known to
/// this engine or not) and the number of data bytes it occupies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawTensorSpec {
    pub(crate) name: String,
    pub(crate) gguf_dims: Vec<u64>,
    pub(crate) ggml_type: u32,
    pub(crate) bytes: u64,
}

/// Streams a GGUF file: header first, then tensor data in the order the
/// tensors were given.
pub(crate) struct GgufWriter<W: Write> {
    out: W,
    /// Bytes written so far.
    pos: u64,
    /// Tensors still to be written, with the bytes each still needs.
    pending: VecDeque<(String, u64)>,
    /// Bytes still needed by the tensor being written.
    left: u64,
    /// Padding bytes owed after the current tensor.
    pad: u64,
}

impl<W: Write> GgufWriter<W> {
    /// Write the header, the metadata and the tensor infos.
    ///
    /// `general.alignment` is appended to `metadata`. The tensor data follows
    /// with [`GgufWriter::write`], tensor by tensor in `tensors` order.
    pub(crate) fn start(
        out: W,
        metadata: &[(String, Value)],
        tensors: &[TensorSpec],
    ) -> Result<Self, CucaError> {
        let mut raw = Vec::with_capacity(tensors.len());
        for t in tensors {
            let cols = t.dims.last().copied().unwrap_or(0);
            if !t.dims.is_empty() && !cols.is_multiple_of(t.dtype.block_size()) {
                return Err(CucaError::Config(format!(
                    "tensor `{}`: row length {cols} is not a multiple of the {:?} block size",
                    t.name, t.dtype
                )));
            }
            raw.push(RawTensorSpec {
                name: t.name.clone(),
                gguf_dims: t.dims.iter().rev().map(|&d| d as u64).collect(),
                ggml_type: t.dtype.ggml_id(),
                bytes: t.byte_len() as u64,
            });
        }
        Self::start_raw(out, metadata, &raw)
    }

    /// [`GgufWriter::start`] for tensors described by their stored form
    /// (a merge of split files copies tensors of any GGML type).
    pub(crate) fn start_raw(
        mut out: W,
        metadata: &[(String, Value)],
        tensors: &[RawTensorSpec],
    ) -> Result<Self, CucaError> {
        let mut pos = 0u64;
        let alignment = Value::U32(ALIGNMENT as u32);
        let has_alignment = metadata.iter().any(|(k, _)| k == "general.alignment");
        let n_kv = metadata.len() + usize::from(!has_alignment);
        put(&mut out, &mut pos, &MAGIC.to_le_bytes())?;
        put(&mut out, &mut pos, &VERSION.to_le_bytes())?;
        put(&mut out, &mut pos, &(tensors.len() as u64).to_le_bytes())?;
        put(&mut out, &mut pos, &(n_kv as u64).to_le_bytes())?;

        // Keys and tensor infos are small; serialising into a scratch buffer
        // keeps the position bookkeeping in one place.
        let mut scratch: Vec<u8> = Vec::new();
        let extra = (!has_alignment).then_some(("general.alignment", &alignment));
        for (key, value) in metadata.iter().map(|(k, v)| (k.as_str(), v)).chain(extra) {
            scratch.clear();
            write_str(&mut scratch, key)?;
            scratch.extend_from_slice(&value_type(value).to_le_bytes());
            write_value(&mut scratch, value)?;
            put(&mut out, &mut pos, &scratch)?;
        }
        let mut offset = 0u64;
        for t in tensors {
            if t.gguf_dims.is_empty() || t.gguf_dims.len() > MAX_DIMS {
                return Err(CucaError::Config(format!(
                    "tensor `{}` has {} dimensions; GGUF stores 1 to {MAX_DIMS}",
                    t.name,
                    t.gguf_dims.len()
                )));
            }
            scratch.clear();
            write_str(&mut scratch, &t.name)?;
            scratch.extend_from_slice(&(t.gguf_dims.len() as u32).to_le_bytes());
            for d in &t.gguf_dims {
                scratch.extend_from_slice(&d.to_le_bytes());
            }
            scratch.extend_from_slice(&t.ggml_type.to_le_bytes());
            scratch.extend_from_slice(&offset.to_le_bytes());
            put(&mut out, &mut pos, &scratch)?;
            offset += pad_to(t.bytes);
        }
        let padding = (pad_to(pos) - pos) as usize;
        put(&mut out, &mut pos, &ZEROS[..padding])?;

        let pending: VecDeque<(String, u64)> =
            tensors.iter().map(|t| (t.name.clone(), t.bytes)).collect();
        let mut writer = Self {
            out,
            pos,
            pending,
            left: 0,
            pad: 0,
        };
        writer.advance()?;
        Ok(writer)
    }

    /// Begin the next tensor (skipping the ones with no data).
    fn advance(&mut self) -> Result<(), CucaError> {
        while self.left == 0 {
            if self.pad > 0 {
                self.out.write_all(&ZEROS[..self.pad as usize])?;
                self.pos += self.pad;
                self.pad = 0;
            }
            let Some((_, len)) = self.pending.pop_front() else {
                return Ok(());
            };
            self.left = len;
            self.pad = pad_to(len) - len;
        }
        Ok(())
    }

    /// Append bytes to the current tensor; the writer moves to the next
    /// tensor by itself once the current one is complete. Bytes past the end
    /// of the last tensor are an error.
    pub(crate) fn write(&mut self, mut bytes: &[u8]) -> Result<(), CucaError> {
        while !bytes.is_empty() {
            if self.left == 0 {
                return Err(CucaError::Config(
                    "converter wrote more tensor data than it declared".into(),
                ));
            }
            let n = bytes
                .len()
                .min(usize::try_from(self.left).unwrap_or(usize::MAX));
            self.out.write_all(&bytes[..n])?;
            self.pos += n as u64;
            self.left -= n as u64;
            bytes = &bytes[n..];
            if self.left == 0 {
                self.advance()?;
            }
        }
        Ok(())
    }

    /// Flush and return the sink; every declared tensor must be complete.
    pub(crate) fn finish(mut self) -> Result<W, CucaError> {
        if self.left != 0 || !self.pending.is_empty() {
            let name = self
                .pending
                .front()
                .map_or("the last tensor", |(n, _)| n.as_str());
            return Err(CucaError::Config(format!(
                "converter ended before writing the data of `{name}`"
            )));
        }
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Write `bytes` and count them.
fn put<W: Write>(out: &mut W, pos: &mut u64, bytes: &[u8]) -> Result<(), CucaError> {
    out.write_all(bytes)?;
    *pos += bytes.len() as u64;
    Ok(())
}

/// `n` rounded up to the alignment.
pub(crate) fn pad_to(n: u64) -> u64 {
    n.div_ceil(ALIGNMENT) * ALIGNMENT
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::provider::local::gguf::{self, Content};
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Tensor};

    use super::*;
    use crate::provider::local::model::tiny::Lcg;

    fn qtensor(rng: &mut Lcg, dims: &[usize], dtype: GgmlDType) -> QTensor {
        let n: usize = dims.iter().product();
        let t = Tensor::from_vec(rng.values(n, 1.0), dims.to_vec(), &Device::Cpu).unwrap();
        QTensor::quantize(&t, dtype).unwrap()
    }

    /// A model-shaped file written by `GgufWriter` reads back, through
    /// `gguf::Content::read`, with the metadata, shapes, types and bytes
    /// `gguf::write` stores for the same tensors.
    #[test]
    fn matches_candles_writer() {
        let mut rng = Lcg(5);
        let tensors: Vec<(String, QTensor)> = vec![
            (
                "token_embd.weight".into(),
                qtensor(&mut rng, &[16, 64], GgmlDType::Q8_0),
            ),
            (
                "blk.0.attn_norm.weight".into(),
                qtensor(&mut rng, &[64], GgmlDType::F32),
            ),
            (
                "blk.0.attn_q.weight".into(),
                qtensor(&mut rng, &[32, 64], GgmlDType::Q4_0),
            ),
            (
                "blk.0.ffn_gate_exps.weight".into(),
                qtensor(&mut rng, &[3, 8, 64], GgmlDType::F16),
            ),
            (
                "blk.0.odd.weight".into(),
                qtensor(&mut rng, &[5, 7], GgmlDType::F32),
            ),
        ];
        let metadata: Vec<(String, Value)> = vec![
            ("general.architecture".into(), Value::String("llama".into())),
            ("llama.block_count".into(), Value::U32(1)),
            ("llama.rope.freq_base".into(), Value::F32(10000.0)),
            ("llama.flag".into(), Value::Bool(true)),
            (
                "tokenizer.ggml.tokens".into(),
                Value::Array(vec![Value::String("a".into()), Value::String("b".into())]),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                Value::Array(vec![Value::I32(1), Value::I32(3)]),
            ),
        ];

        let mut reference = Cursor::new(Vec::new());
        let meta_ref: Vec<(&str, &Value)> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let tensor_ref: Vec<(&str, &QTensor)> =
            tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        gguf::write(&mut reference, &meta_ref, &tensor_ref).unwrap();

        let specs: Vec<TensorSpec> = tensors
            .iter()
            .map(|(n, t)| TensorSpec {
                name: n.clone(),
                dims: t.shape().dims().to_vec(),
                dtype: match t.dtype() {
                    GgmlDType::F32 => Dtype::F32,
                    GgmlDType::F16 => Dtype::F16,
                    GgmlDType::Q4_0 => Dtype::Q4_0,
                    GgmlDType::Q8_0 => Dtype::Q8_0,
                    other => panic!("unexpected {other:?}"),
                },
            })
            .collect();
        let mut writer = GgufWriter::start(Cursor::new(Vec::new()), &metadata, &specs).unwrap();
        for (_, t) in &tensors {
            let data = t.data().unwrap();
            // Two chunks per tensor exercise the chunked path.
            let mid = data.len() / 2;
            writer.write(&data[..mid]).unwrap();
            writer.write(&data[mid..]).unwrap();
        }
        let written = writer.finish().unwrap().into_inner();

        let reference = reference.into_inner();
        let ca = Content::from_reader(&mut Cursor::new(&reference)).unwrap();
        let cb = Content::from_reader(&mut Cursor::new(&written)).unwrap();
        let raw = |c: &Content, bytes: &[u8], name: &str| {
            let info = &c.tensor_infos[name];
            let at = c.location(info).1 as usize;
            bytes[at..at + info.byte_len().unwrap()].to_vec()
        };
        assert_eq!(cb.tensor_infos.len(), ca.tensor_infos.len());
        for (key, va) in &ca.metadata {
            assert_eq!(
                format!("{va:?}"),
                format!("{:?}", cb.metadata[key]),
                "{key}"
            );
        }
        assert_eq!(cb.metadata["general.alignment"].to_u32().unwrap(), 32);
        for (name, qt) in &tensors {
            let ia = &ca.tensor_infos[name];
            let ib = &cb.tensor_infos[name];
            assert_eq!(ia.shape.dims(), ib.shape.dims(), "{name}");
            assert_eq!(ia.dtype, ib.dtype, "{name}");
            let (ta, tb) = (raw(&ca, &reference, name), raw(&cb, &written, name));
            assert_eq!(ta, tb, "{name}");
            assert_eq!(qt.data().unwrap().as_ref(), tb.as_slice(), "{name}");
        }
    }

    #[test]
    fn rejects_short_and_long_data() {
        let spec = TensorSpec {
            name: "t".into(),
            dims: vec![2, 3],
            dtype: Dtype::F32,
        };
        assert_eq!(spec.byte_len(), 24);
        let mut w = GgufWriter::start(Vec::new(), &[], std::slice::from_ref(&spec)).unwrap();
        w.write(&[0u8; 10]).unwrap();
        assert!(w.finish().is_err());
        let mut w = GgufWriter::start(Vec::new(), &[], &[spec]).unwrap();
        w.write(&[0u8; 24]).unwrap();
        assert!(w.write(&[0u8; 1]).is_err());
    }

    #[test]
    fn rejects_rows_that_do_not_fill_blocks() {
        let spec = TensorSpec {
            name: "t".into(),
            dims: vec![2, 33],
            dtype: Dtype::Q8_0,
        };
        assert!(GgufWriter::start(Vec::new(), &[], &[spec]).is_err());
    }
}
