//! Tiny random-weight models written to a temporary GGUF file: small enough
//! to run in a unit test, structured like the real architectures they stand
//! for.
//!
//! [`write_tiny_model_with`] builds the Gemma 4 model (shared K/V layers,
//! sliding and full layers with a window shorter than the prompt, partial
//! RoPE factors, per-layer embeddings). [`write_spec`] builds the others from
//! a [`TinySpec`]: Llama (NORM RoPE, Llama 3 factors), Ministral 3 (YaRN,
//! query scaling), Qwen 2 (biases), Qwen 3 (QK-norm, query width different
//! from the embedding width), Phi 4 mini (fused QKV and gate-up, LongRoPE, partial
//! rotary), SmolLM 3 (NoPE layers), Granite (scales), OLMoE and Qwen 3 MoE
//! (experts), OLMo 2 (post-norms only), ERNIE 4.5, Gemma 3 (post-norms,
//! sliding pattern) and Muse Glimmer (attention gate, sandwich norms).
//! [`write_qwen35`] builds the hybrid Qwen 3.5 model from a [`TinyQwen35`]:
//! delta-net, delta-net, delta-net, gated attention, delta-net, then a
//! trailing multi-token-prediction block with its `nextn.*` tensors, four
//! value heads over two key heads of different widths so every index of the
//! recurrence is exercised. [`write_mistral4`] builds the latent-attention
//! MoE model, and the drafters ([`write_tiny_drafter`], [`write_tiny_dflash`],
//! [`write_tiny_eagle`]) pair with the models above.
//!
//! Weights are drawn in a fixed order, so two specs that differ only in
//! storage (fused or split, NORM or NEOX row order) hold the same values.

use std::fs::File;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::provider::local::gguf::{self, GgufType, RawTensor, Value, write_raw};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use half::f16;

use super::cpu::Transformer;
use super::paged::Sizing;

#[cfg(feature = "provider-local-deepseek41")]
mod deepseek41;
#[cfg(all(
    feature = "provider-local-drafters",
    feature = "provider-local-deepseek41"
))]
mod dspark;
#[cfg(feature = "provider-local-drafters")]
mod eagle;
#[cfg(feature = "provider-local-qwen4")]
pub(crate) mod qwen4;
#[cfg(feature = "provider-local-deepseek41")]
pub(crate) use deepseek41::{TinyDeepseek41, write_deepseek41};
#[cfg(all(
    feature = "provider-local-drafters",
    feature = "provider-local-deepseek41"
))]
pub(crate) use dspark::{TinyDspark, write_tiny_dspark};
#[cfg(feature = "provider-local-drafters")]
pub(crate) use eagle::{TinyEagle, write_tiny_eagle};
#[cfg(feature = "provider-local-qwen4")]
pub(crate) use qwen4::{TinyQwen4, write_qwen4};

pub(crate) const VOCAB: usize = 16;
pub(crate) const CONTEXT: usize = 32;
pub(crate) const N_EMBD: usize = 64;

/// The tiny `qwen4exp` model's `ple.eos_token_id`; the GPU drafter tests
/// put it in their prompts too.
#[cfg(any(
    feature = "provider-local-qwen4",
    all(feature = "provider-local-gpu", feature = "provider-local-drafters")
))]
pub(crate) const Q4_EOS: u32 = 1;

/// Deterministic pseudo-random values in `[-scale, scale]`.
pub(crate) struct Lcg(pub(crate) u64);

impl Lcg {
    pub(crate) fn values(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let unit = (self.0 >> 40) as f32 / (1u64 << 24) as f32;
                (unit * 2.0 - 1.0) * scale
            })
            .collect()
    }
}

pub(crate) struct TinyModel {
    pub(crate) path: std::path::PathBuf,
}

impl Drop for TinyModel {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn temp_path(tag: &str) -> std::path::PathBuf {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    std::env::temp_dir().join(format!(
        "cuca-tiny-{tag}-{}-{}.gguf",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ))
}

fn quantize(values: Vec<f32>, dims: &[usize], dtype: GgmlDType) -> QTensor {
    let t = Tensor::from_vec(values, dims, &Device::Cpu).unwrap();
    QTensor::quantize(&t, dtype).unwrap()
}

/// Weights whose type candle cannot hold, by tensor name: the file's type and
/// the blocks' bytes ([`mix_dtypes`]).
pub(crate) type Retyped = Vec<(String, GgufType, Vec<u8>)>;

/// Every type [`mix_dtypes`] rotates through, K-quants first: the quantized
/// matrix types the CPU kernel serves.
pub(crate) const MIXED_TYPES: [GgufType; 24] = [
    GgufType::Ggml(GgmlDType::Q2K),
    GgufType::Ggml(GgmlDType::Q3K),
    GgufType::Ggml(GgmlDType::Q4K),
    GgufType::Ggml(GgmlDType::Q5K),
    GgufType::Ggml(GgmlDType::Q6K),
    GgufType::Ggml(GgmlDType::Q4_0),
    GgufType::Ggml(GgmlDType::Q4_1),
    GgufType::Ggml(GgmlDType::Q5_0),
    GgufType::Ggml(GgmlDType::Q5_1),
    GgufType::Ggml(GgmlDType::Q8_0),
    GgufType::Ggml(GgmlDType::Q8K),
    GgufType::Iq4Nl,
    GgufType::Mxfp4,
    GgufType::Nvfp4,
    GgufType::Iq2Xxs,
    GgufType::Iq2Xs,
    GgufType::Iq2S,
    GgufType::Iq3Xxs,
    GgufType::Iq3S,
    GgufType::Iq1S,
    GgufType::Iq1M,
    GgufType::Iq4Xs,
    GgufType::Tq1_0,
    GgufType::Tq2_0,
];

/// Retype every Q4_0 or Q8_0 `.weight` tensor through a rotation of the types
/// whose blocks its rows hold whole (`forced`: that type alone, where it
/// fits): the legacy formats, MXFP4 and IQ4_NL where the rows are whole
/// 32-value blocks, NVFP4 where they are 64-value ones, and the K-quants,
/// I-quants and ternary types where they are 256-value ones. A model written
/// this way mixes dtypes the way a K-quant or I-quant GGUF does, so every
/// format of the row-batched kernel runs in one forward pass and the engine's
/// invariants are checked across them.
///
/// A type candle can quantize is requantized from the tensor's values; the
/// others (I-quants, ternary, MXFP4, NVFP4) get random valid blocks, returned
/// for [`write_retyped`].
pub(crate) fn mix_dtypes(tensors: &mut [(String, QTensor)], forced: Option<GgufType>) -> Retyped {
    let mut retyped = Retyped::new();
    // The next type of the rotation, per class of row length.
    let mut next = [0usize; 3];
    for (name, qt) in tensors.iter_mut() {
        if !name.ends_with(".weight") || !matches!(qt.dtype(), GgmlDType::Q4_0 | GgmlDType::Q8_0) {
            continue;
        }
        let dims = qt.shape().dims().to_vec();
        let inner = dims.last().copied().unwrap_or(0);
        let fits: Vec<GgufType> = MIXED_TYPES
            .into_iter()
            .filter(|t| t.block_size().is_some_and(|b| inner % b == 0))
            .collect();
        let ty = match forced {
            Some(t) if fits.contains(&t) => t,
            Some(_) => continue,
            None => {
                let class = if inner % 256 == 0 {
                    0
                } else if inner % 64 == 0 {
                    1
                } else {
                    2
                };
                let n = &mut next[class];
                *n += 1;
                fits[(*n - 1) % fits.len()]
            }
        };
        match ty {
            GgufType::Ggml(dtype) => {
                let values = qt.dequantize(&Device::Cpu).unwrap();
                *qt = QTensor::quantize(&values, dtype).unwrap();
            }
            other => {
                let rows: usize = dims[..dims.len() - 1].iter().product();
                let seed = name
                    .bytes()
                    .fold(7u64, |h, b| h.wrapping_mul(131).wrapping_add(u64::from(b)));
                retyped.push((
                    name.clone(),
                    other,
                    random_blocks(other, rows, inner, seed, 4e-4),
                ));
            }
        }
    }
    retyped
}

/// Make the scale fields of `block` (a block of `ty`) finite and modest: an
/// f16 of `base` to 3 `base`, an E8M0 byte of 120 to 124, a UE4M3 byte with an
/// exponent of at most 3. The quant bytes are left as they are.
pub(crate) fn fix_scales(ty: GgufType, block: &mut [u8], pick: u32, base: f32) {
    let set16 = |block: &mut [u8], at: usize, v: u32| {
        let h = f16::from_f32(base * (1.0 + (v % 64) as f32 / 32.0));
        block[at..at + 2].copy_from_slice(&h.to_le_bytes());
    };
    match ty {
        GgufType::Ggml(GgmlDType::Q4_0 | GgmlDType::Q5_0 | GgmlDType::Q8_0)
        | GgufType::Iq2Xxs
        | GgufType::Iq2Xs
        | GgufType::Iq2S
        | GgufType::Iq3Xxs
        | GgufType::Iq3S
        | GgufType::Iq1S
        | GgufType::Iq4Nl
        | GgufType::Iq4Xs => set16(block, 0, pick),
        GgufType::Ggml(GgmlDType::Q4_1 | GgmlDType::Q5_1 | GgmlDType::Q4K | GgmlDType::Q5K) => {
            set16(block, 0, pick);
            set16(block, 2, pick / 7);
        }
        GgufType::Ggml(GgmlDType::Q2K) => {
            set16(block, 80, pick);
            set16(block, 82, pick / 7);
        }
        GgufType::Ggml(GgmlDType::Q3K) => set16(block, 108, pick),
        GgufType::Ggml(GgmlDType::Q6K) => set16(block, 208, pick),
        GgufType::Ggml(GgmlDType::Q8K) => {
            block[..4].copy_from_slice(&(base * (1.0 + (pick % 64) as f32 / 32.0)).to_le_bytes());
        }
        GgufType::Tq1_0 => set16(block, 52, pick),
        GgufType::Tq2_0 => set16(block, 64, pick),
        GgufType::Iq1M => {
            // The f16 scale is spread over the top nibbles of the four 16-bit
            // scale words at the end of the block.
            let bits = f16::from_f32(base * (1.0 + (pick % 64) as f32 / 32.0)).to_bits();
            for i in 0..4 {
                let at = 48 + 2 * i;
                let word = u16::from_le_bytes([block[at], block[at + 1]]);
                let word = (word & 0x0FFF) | (((bits >> (4 * i)) & 0xF) << 12);
                block[at..at + 2].copy_from_slice(&word.to_le_bytes());
            }
        }
        // E8M0 bytes 120 to 124 (a half scale of 2^-8 to 2^-4); UE4M3 bytes
        // with an exponent of at most 3 (no NaN code, at most 0.12): the
        // quants reach 12, so a weight stays below 1.
        GgufType::Mxfp4 => block[0] = 120 + (pick % 5) as u8,
        GgufType::Nvfp4 => block[..4].iter_mut().for_each(|s| *s &= 0x1F),
        _ => {}
    }
}

/// MXFP4 blocks (17 bytes per 32 values: the E8M0 scale, then the nibbles of
/// the first and second half) of `values`, whose length is a multiple of 32.
pub(crate) fn mxfp4_bytes(values: &[f32]) -> Vec<u8> {
    const GRID: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];
    let nearest = |v: f32| {
        let m = GRID
            .iter()
            .enumerate()
            .min_by(|a, b| (v.abs() - a.1).abs().total_cmp(&(v.abs() - b.1).abs()))
            .map_or(0, |(i, _)| i as u8);
        if v < 0.0 && m != 0 { m | 8 } else { m }
    };
    let mut out = Vec::with_capacity(values.len() / 32 * 17);
    for block in values.as_chunks::<32>().0 {
        let amax = block.iter().fold(0f32, |m, x| m.max(x.abs()));
        let e = if amax > 0.0 {
            ((amax.log2().floor() as i32) - 2 + 127).clamp(0, 254) as u8
        } else {
            0
        };
        let inv = 1.0 / crate::provider::local::model::quant::e8m0_half(e);
        out.push(e);
        let (lo, hi) = block.split_at(16);
        for (a, b) in lo.iter().zip(hi) {
            out.push(nearest(a * inv) | (nearest(b * inv) << 4));
        }
    }
    out
}

/// `rows` rows of `cols` values of type `ty` as random but valid blocks (the
/// scales per [`fix_scales`]): a type no quantizer here produces.
pub(crate) fn random_blocks(
    ty: GgufType,
    rows: usize,
    cols: usize,
    seed: u64,
    base: f32,
) -> Vec<u8> {
    let size = ty.type_size().unwrap();
    let total = rows * ty.byte_len(cols).unwrap();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut bytes: Vec<u8> = (0..total)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 32) as u8
        })
        .collect();
    for (i, block) in bytes.chunks_exact_mut(size).enumerate() {
        fix_scales(ty, block, (i as u32).wrapping_mul(2_654_435_761) >> 7, base);
    }
    bytes
}

fn quantized(rng: &mut Lcg, dims: &[usize], dtype: GgmlDType, scale: f32) -> QTensor {
    quantize(rng.values(dims.iter().product(), scale), dims, dtype)
}

fn norm(rng: &mut Lcg, len: usize) -> QTensor {
    let values: Vec<f32> = rng.values(len, 0.25).iter().map(|v| 1.0 + v).collect();
    quantize(values, &[len], GgmlDType::F32)
}

fn f32_tensor(values: Vec<f32>) -> QTensor {
    let n = values.len();
    quantize(values, &[n], GgmlDType::F32)
}

fn write(path: &std::path::Path, meta: &[(String, Value)], tensors: &[(String, QTensor)]) {
    write_retyped(path, meta, tensors, &Retyped::new());
}

/// [`write`] with the tensors of `retyped` stored in their own type and bytes
/// (the tensor of the same name in `tensors` only gives the shape).
fn write_retyped(
    path: &std::path::Path,
    meta: &[(String, Value)],
    tensors: &[(String, QTensor)],
    retyped: &Retyped,
) {
    let meta_refs: Vec<(&str, &Value)> = meta.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let own = |name: &str| retyped.iter().find(|(n, ..)| n == name);
    let data: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(n, t)| match own(n) {
            Some((_, _, bytes)) => bytes.clone(),
            None => t.data().unwrap().into_owned(),
        })
        .collect();
    let raw: Vec<RawTensor> = tensors
        .iter()
        .zip(&data)
        .map(|((n, t), data)| RawTensor {
            name: n,
            dims: t.shape().dims(),
            dtype: own(n).map_or(GgufType::Ggml(t.dtype()), |(_, ty, _)| *ty),
            data,
        })
        .collect();
    let mut file = File::create(path).unwrap();
    write_raw(&mut file, &meta_refs, &raw).unwrap();
}

fn kv(key: &str, value: Value) -> (String, Value) {
    (key.to_string(), value)
}

/// `extra` (keys relative to `p.`) written over `meta`: a key already there
/// is replaced, any other is appended.
fn overlay(meta: &mut Vec<(String, Value)>, p: &str, extra: &[(String, Value)]) {
    for (key, value) in extra {
        let full = format!("{p}.{key}");
        match meta.iter_mut().find(|(k, _)| *k == full) {
            Some(entry) => entry.1 = value.clone(),
            None => meta.push((full, value.clone())),
        }
    }
}

fn u(n: usize) -> Value {
    Value::U32(n as u32)
}

// ---------------------------------------------------------------------------
// Gemma 4
// ---------------------------------------------------------------------------

const G4_N_LAYER: usize = 6;
const G4_N_LAYER_KV: usize = 3;
const G4_N_HEAD: usize = 2;
const G4_HEAD_FULL: usize = 64;
const G4_HEAD_SWA: usize = 32;
const G4_WINDOW: usize = 4;
const G4_PLE: usize = 32;
const G4_SLIDING: [bool; G4_N_LAYER] = [true, true, false, true, true, false];

/// Head counts and embedding dtypes of the tiny Gemma 4 model.
#[derive(Clone, Copy)]
pub(crate) struct TinyOptions {
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    /// Dtype of `token_embd.weight` (rows of `N_EMBD` = 64).
    pub(crate) embd_dtype: GgmlDType,
    /// Dtype of `per_layer_token_embd.weight` (rows of 192).
    pub(crate) ple_dtype: GgmlDType,
}

impl Default for TinyOptions {
    fn default() -> Self {
        Self {
            n_head: G4_N_HEAD,
            n_kv_head: 1,
            embd_dtype: GgmlDType::Q8_0,
            ple_dtype: GgmlDType::Q4_0,
        }
    }
}

pub(crate) fn write_tiny_model() -> TinyModel {
    write_tiny_model_with(TinyOptions::default())
}

pub(crate) fn write_tiny_model_with(o: TinyOptions) -> TinyModel {
    write_tiny_model_with_meta(o, &[])
}

pub(crate) fn write_tiny_model_with_meta(o: TinyOptions, extra: &[(String, Value)]) -> TinyModel {
    let path = temp_path("gemma4");
    let mut rng = Lcg(7);
    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    let mut add = |n: &str, t: QTensor| tensors.push((n.to_string(), t));

    add(
        "token_embd.weight",
        quantized(&mut rng, &[VOCAB, N_EMBD], o.embd_dtype, 0.5),
    );
    add(
        "per_layer_token_embd.weight",
        quantized(&mut rng, &[VOCAB, G4_N_LAYER * G4_PLE], o.ple_dtype, 0.5),
    );
    add(
        "per_layer_model_proj.weight",
        quantized(
            &mut rng,
            &[G4_N_LAYER * G4_PLE, N_EMBD],
            GgmlDType::BF16,
            0.2,
        ),
    );
    add("per_layer_proj_norm.weight", norm(&mut rng, G4_PLE));
    add("output_norm.weight", norm(&mut rng, N_EMBD));
    let mut factors = vec![1.0f32; G4_HEAD_FULL / 4];
    factors.resize(G4_HEAD_FULL / 2, 1e30);
    add("rope_freqs.weight", f32_tensor(factors));
    for (il, &sliding) in G4_SLIDING.iter().enumerate() {
        let d = if sliding { G4_HEAD_SWA } else { G4_HEAD_FULL };
        let ff = if il < G4_N_LAYER_KV { 64 } else { 128 };
        let b = |part: &str| format!("blk.{il}.{part}.weight");
        let q4 = GgmlDType::Q4_0;
        add(&b("attn_norm"), norm(&mut rng, N_EMBD));
        add(
            &b("attn_q"),
            quantized(&mut rng, &[o.n_head * d, N_EMBD], q4, 0.3),
        );
        add(&b("attn_q_norm"), norm(&mut rng, d));
        if il < G4_N_LAYER_KV {
            add(
                &b("attn_k"),
                quantized(&mut rng, &[o.n_kv_head * d, N_EMBD], q4, 0.3),
            );
            add(&b("attn_k_norm"), norm(&mut rng, d));
            add(
                &b("attn_v"),
                quantized(&mut rng, &[o.n_kv_head * d, N_EMBD], q4, 0.3),
            );
        }
        add(
            &b("attn_output"),
            quantized(&mut rng, &[N_EMBD, o.n_head * d], q4, 0.3),
        );
        add(&b("post_attention_norm"), norm(&mut rng, N_EMBD));
        add(&b("ffn_norm"), norm(&mut rng, N_EMBD));
        add(&b("ffn_gate"), quantized(&mut rng, &[ff, N_EMBD], q4, 0.3));
        add(&b("ffn_up"), quantized(&mut rng, &[ff, N_EMBD], q4, 0.3));
        add(&b("ffn_down"), quantized(&mut rng, &[N_EMBD, ff], q4, 0.3));
        add(&b("post_ffw_norm"), norm(&mut rng, N_EMBD));
        add(
            &b("inp_gate"),
            quantized(&mut rng, &[G4_PLE, N_EMBD], q4, 0.3),
        );
        add(&b("proj"), quantized(&mut rng, &[N_EMBD, G4_PLE], q4, 0.3));
        add(&b("post_norm"), norm(&mut rng, N_EMBD));
        add(&b("layer_output_scale"), f32_tensor(vec![0.9]));
    }

    let pattern = Value::Array(G4_SLIDING.iter().copied().map(Value::Bool).collect());
    let meta = vec![
        kv("general.architecture", Value::String("gemma4".into())),
        kv("gemma4.block_count", u(G4_N_LAYER)),
        kv("gemma4.context_length", u(CONTEXT)),
        kv("gemma4.embedding_length", u(N_EMBD)),
        kv("gemma4.attention.head_count", u(o.n_head)),
        kv("gemma4.attention.head_count_kv", u(o.n_kv_head)),
        kv("gemma4.attention.key_length", u(G4_HEAD_FULL)),
        kv("gemma4.attention.key_length_swa", u(G4_HEAD_SWA)),
        kv("gemma4.attention.sliding_window", u(G4_WINDOW)),
        kv("gemma4.attention.sliding_window_pattern", pattern),
        kv(
            "gemma4.attention.shared_kv_layers",
            u(G4_N_LAYER - G4_N_LAYER_KV),
        ),
        kv("gemma4.embedding_length_per_layer_input", u(G4_PLE)),
        kv("gemma4.rope.freq_base", Value::F32(1e6)),
        kv("gemma4.rope.freq_base_swa", Value::F32(1e4)),
        kv("gemma4.rope.dimension_count", u(G4_HEAD_FULL)),
        kv("gemma4.rope.dimension_count_swa", u(G4_HEAD_SWA)),
        kv("gemma4.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        kv("gemma4.final_logit_softcapping", Value::F32(30.0)),
    ];
    let mut meta = meta;
    meta.extend(extra.iter().cloned());
    write(&path, &meta, &tensors);
    TinyModel { path }
}

/// A tiny Gemma 4 mixture-of-experts model in the dialect of the 26B-A4B
/// GGUF: a dense gated FFN beside fused routed experts in every layer, the
/// three extra FFN norms, the router and per-expert scales, per-layer
/// key/value head counts, no per-layer embeddings, no shared K/V, and no
/// `attn_v` on the full-attention layers (their values are their keys).
#[derive(Clone)]
pub(crate) struct TinyGemma4Moe {
    pub(crate) n_expert: usize,
    pub(crate) n_used: usize,
    /// Dtype of the attention, dense FFN and expert matrices.
    pub(crate) weight_dtype: GgmlDType,
    /// Rotate the dtypes of the quantized matrices ([`mix_dtypes`]).
    pub(crate) mixed: bool,
    /// Seed of the random weights.
    pub(crate) seed: u64,
}

impl Default for TinyGemma4Moe {
    fn default() -> Self {
        Self {
            n_expert: 8,
            n_used: 2,
            weight_dtype: GgmlDType::Q4_0,
            mixed: false,
            seed: 21,
        }
    }
}

/// Layers, head counts and sizes of [`TinyGemma4Moe`].
pub(crate) const G4M_SLIDING: [bool; 4] = [true, true, true, false];
pub(crate) const G4M_N_KV: [usize; 4] = [2, 2, 2, 1];
pub(crate) const G4M_N_HEAD: usize = 4;
pub(crate) const G4M_FF: usize = 64;
pub(crate) const G4M_EXPERT_FF: usize = 32;
pub(crate) const G4M_WINDOW: usize = 6;

pub(crate) fn write_gemma4_moe(s: &TinyGemma4Moe) -> TinyModel {
    let path = temp_path("gemma4moe");
    let mut rng = Lcg(s.seed);
    let dt = s.weight_dtype;
    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    tensors.push((
        "token_embd.weight".into(),
        quantized(&mut rng, &[VOCAB, N_EMBD], GgmlDType::Q8_0, 0.5),
    ));
    tensors.push(("output_norm.weight".into(), norm(&mut rng, N_EMBD)));
    let mut factors = vec![1.0f32; G4_HEAD_FULL / 4];
    factors.resize(G4_HEAD_FULL / 2, 1e30);
    tensors.push(("rope_freqs.weight".into(), f32_tensor(factors)));
    for (il, &sliding) in G4M_SLIDING.iter().enumerate() {
        let d = if sliding { G4_HEAD_SWA } else { G4_HEAD_FULL };
        let nkv = G4M_N_KV[il];
        let b = |part: &str| format!("blk.{il}.{part}.weight");
        let scale = |part: &str| format!("blk.{il}.{part}.scale");
        tensors.push((b("attn_norm"), norm(&mut rng, N_EMBD)));
        tensors.push((
            b("attn_q"),
            quantized(&mut rng, &[G4M_N_HEAD * d, N_EMBD], dt, 0.3),
        ));
        tensors.push((b("attn_q_norm"), norm(&mut rng, d)));
        tensors.push((
            b("attn_k"),
            quantized(&mut rng, &[nkv * d, N_EMBD], dt, 0.3),
        ));
        tensors.push((b("attn_k_norm"), norm(&mut rng, d)));
        if sliding {
            tensors.push((
                b("attn_v"),
                quantized(&mut rng, &[nkv * d, N_EMBD], dt, 0.3),
            ));
        }
        tensors.push((
            b("attn_output"),
            quantized(&mut rng, &[N_EMBD, G4M_N_HEAD * d], dt, 0.3),
        ));
        tensors.push((b("post_attention_norm"), norm(&mut rng, N_EMBD)));
        tensors.push((b("ffn_norm"), norm(&mut rng, N_EMBD)));
        for (part, dims) in [
            ("ffn_gate", [G4M_FF, N_EMBD]),
            ("ffn_up", [G4M_FF, N_EMBD]),
            ("ffn_down", [N_EMBD, G4M_FF]),
        ] {
            tensors.push((b(part), quantized(&mut rng, &dims, dt, 0.3)));
        }
        tensors.push((b("post_ffw_norm_1"), norm(&mut rng, N_EMBD)));
        tensors.push((b("pre_ffw_norm_2"), norm(&mut rng, N_EMBD)));
        tensors.push((b("post_ffw_norm_2"), norm(&mut rng, N_EMBD)));
        tensors.push((b("post_ffw_norm"), norm(&mut rng, N_EMBD)));
        tensors.push((
            b("ffn_gate_inp"),
            quantized(&mut rng, &[s.n_expert, N_EMBD], GgmlDType::F32, 0.8),
        ));
        tensors.push((scale("ffn_gate_inp"), norm(&mut rng, N_EMBD)));
        tensors.push((
            b("ffn_gate_up_exps"),
            quantized(&mut rng, &[s.n_expert, 2 * G4M_EXPERT_FF, N_EMBD], dt, 0.3),
        ));
        tensors.push((
            b("ffn_down_exps"),
            quantized(&mut rng, &[s.n_expert, N_EMBD, G4M_EXPERT_FF], dt, 0.3),
        ));
        tensors.push((scale("ffn_down_exps"), norm(&mut rng, s.n_expert)));
        tensors.push((
            b("layer_output_scale"),
            f32_tensor(vec![0.7 + 0.05 * il as f32]),
        ));
    }
    let retyped = if s.mixed {
        mix_dtypes(&mut tensors, None)
    } else {
        Retyped::new()
    };

    let pattern = Value::Array(G4M_SLIDING.iter().copied().map(Value::Bool).collect());
    let kv_heads = Value::Array(G4M_N_KV.iter().map(|&n| u(n)).collect());
    let meta = vec![
        kv("general.architecture", Value::String("gemma4".into())),
        kv("gemma4.block_count", u(G4M_SLIDING.len())),
        kv("gemma4.context_length", u(CONTEXT)),
        kv("gemma4.embedding_length", u(N_EMBD)),
        kv("gemma4.feed_forward_length", u(G4M_FF)),
        kv("gemma4.attention.head_count", u(G4M_N_HEAD)),
        kv("gemma4.attention.head_count_kv", kv_heads),
        kv("gemma4.attention.key_length", u(G4_HEAD_FULL)),
        kv("gemma4.attention.value_length", u(G4_HEAD_FULL)),
        kv("gemma4.attention.key_length_swa", u(G4_HEAD_SWA)),
        kv("gemma4.attention.value_length_swa", u(G4_HEAD_SWA)),
        kv("gemma4.attention.sliding_window", u(G4M_WINDOW)),
        kv("gemma4.attention.sliding_window_pattern", pattern),
        kv("gemma4.attention.shared_kv_layers", u(0)),
        kv("gemma4.embedding_length_per_layer_input", u(0)),
        kv("gemma4.expert_count", u(s.n_expert)),
        kv("gemma4.expert_used_count", u(s.n_used)),
        kv("gemma4.expert_feed_forward_length", u(G4M_EXPERT_FF)),
        kv("gemma4.rope.freq_base", Value::F32(1e6)),
        kv("gemma4.rope.freq_base_swa", Value::F32(1e4)),
        kv("gemma4.rope.dimension_count", u(G4_HEAD_FULL)),
        kv("gemma4.rope.dimension_count_swa", u(G4_HEAD_SWA)),
        kv("gemma4.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
        kv("gemma4.final_logit_softcapping", Value::F32(30.0)),
    ];
    write_retyped(&path, &meta, &tensors, &retyped);
    TinyModel { path }
}

// ---------------------------------------------------------------------------
// Every other architecture
// ---------------------------------------------------------------------------

/// A tiny model of the `arch` family. Defaults describe a plain Llama; the
/// constructors below set the features of the other architectures.
#[derive(Clone)]
pub(crate) struct TinySpec {
    /// `general.architecture` and the metadata key prefix.
    pub(crate) arch: &'static str,
    pub(crate) n_layer: usize,
    pub(crate) n_head: usize,
    pub(crate) n_kv_head: usize,
    pub(crate) head_dim: usize,
    pub(crate) ff: usize,
    pub(crate) qk_norm: bool,
    pub(crate) bias: bool,
    pub(crate) fused_qkv: bool,
    pub(crate) fused_gate_up: bool,
    pub(crate) post_norms: bool,
    /// `attn_norm` and `ffn_norm` exist (false for OLMo 2).
    pub(crate) pre_norms: bool,
    /// The Q/K norm weights span the whole projection (OLMo 2).
    pub(crate) qk_norm_full: bool,
    /// Every layer has an `attn_gate` projection (Muse Glimmer).
    pub(crate) attn_gate: bool,
    /// No `output.weight`: the LM head is the token embedding.
    pub(crate) tied: bool,
    /// `(experts, used)`; the FFN is then a mixture of experts of width `ff`.
    pub(crate) moe: Option<(usize, usize)>,
    pub(crate) embd_dtype: GgmlDType,
    pub(crate) weight_dtype: GgmlDType,
    /// Permute the rows of Q and K per head from adjacent-pair order to
    /// half-split order: a NORM model written this way, loaded as a NEOX
    /// architecture, computes the same function.
    pub(crate) neox_rows: bool,
    /// Extra metadata keys, relative to the architecture prefix.
    pub(crate) meta: Vec<(String, Value)>,
    pub(crate) rope_freqs: Option<Vec<f32>>,
    pub(crate) rope_long_short: Option<(Vec<f32>, Vec<f32>)>,
    /// `context_length` metadata: the most positions the model loads with.
    pub(crate) context: usize,
    /// Mix the weight dtypes ([`mix_dtypes`]); give `ff` a multiple of 256 so
    /// the FFN down projections hold the 256-value types.
    pub(crate) mixed: bool,
    /// With `mixed`: every matrix that can is this one type.
    pub(crate) forced: Option<GgufType>,
}

impl TinySpec {
    fn base(arch: &'static str) -> Self {
        Self {
            arch,
            n_layer: 4,
            n_head: 4,
            n_kv_head: 2,
            head_dim: N_EMBD / 4,
            ff: 96,
            qk_norm: false,
            bias: false,
            fused_qkv: false,
            fused_gate_up: false,
            post_norms: false,
            pre_norms: true,
            qk_norm_full: false,
            attn_gate: false,
            tied: false,
            moe: None,
            embd_dtype: GgmlDType::Q8_0,
            weight_dtype: GgmlDType::Q4_0,
            neox_rows: false,
            meta: Vec::new(),
            rope_freqs: None,
            rope_long_short: None,
            context: CONTEXT,
            mixed: false,
            forced: None,
        }
    }

    /// Llama: NORM RoPE with Llama 3 per-pair factors, separate output head.
    pub(crate) fn llama() -> Self {
        let mut s = Self::base("llama");
        s.rope_freqs = Some(
            (0..s.head_dim / 2)
                .map(|i| if i < 4 { 1.0 } else { 2.0 + i as f32 * 0.25 })
                .collect(),
        );
        s.meta.push(kv("rope.freq_base", Value::F32(500_000.0)));
        s
    }

    /// Ministral 3: Llama layers with a tied head, YaRN (factor 2 over an
    /// original context of 16, `yarn_log_multiplier` 1) and the Llama 4 query
    /// scaling from position 16, inside the tiny context.
    pub(crate) fn mistral3() -> Self {
        let mut s = Self::base("mistral3");
        s.tied = true;
        s.meta.push(kv("rope.freq_base", Value::F32(1_000_000.0)));
        s.meta
            .push(kv("rope.scaling.type", Value::String("yarn".into())));
        s.meta.push(kv("rope.scaling.factor", Value::F32(2.0)));
        s.meta
            .push(kv("rope.scaling.original_context_length", u(16)));
        s.meta
            .push(kv("rope.scaling.yarn_beta_fast", Value::F32(32.0)));
        s.meta
            .push(kv("rope.scaling.yarn_beta_slow", Value::F32(1.0)));
        s.meta
            .push(kv("rope.scaling.yarn_log_multiplier", Value::F32(1.0)));
        s.meta
            .push(kv("attention.temperature_scale", Value::F32(0.3)));
        s
    }

    /// Qwen 2: NEOX RoPE, Q/K/V biases, tied head.
    pub(crate) fn qwen2() -> Self {
        let mut s = Self::base("qwen2");
        s.bias = true;
        s.tied = true;
        s.meta.push(kv("rope.freq_base", Value::F32(1_000_000.0)));
        s
    }

    /// Qwen 3: QK-norm, head dimension 32 so the query is wider than the
    /// embedding (128 vs 64).
    pub(crate) fn qwen3() -> Self {
        let mut s = Self::base("qwen3");
        s.head_dim = 32;
        s.qk_norm = true;
        s.tied = true;
        s.meta.push(kv("rope.freq_base", Value::F32(1_000_000.0)));
        s
    }

    /// Phi 4 mini: fused QKV and gate-up, partial rotary (24 of 32 dimensions),
    /// LongRoPE factors (the model's original context is 16 < `CONTEXT`, so
    /// the long list applies) and an attention factor.
    pub(crate) fn phi3() -> Self {
        let mut s = Self::base("phi3");
        s.head_dim = 32;
        s.n_kv_head = 4;
        s.fused_qkv = true;
        s.fused_gate_up = true;
        s.meta.push(kv("rope.dimension_count", u(24)));
        s.meta.push(kv("rope.freq_base", Value::F32(10_000.0)));
        s.meta
            .push(kv("rope.scaling.original_context_length", u(16)));
        s.meta
            .push(kv("rope.scaling.attn_factor", Value::F32(1.19)));
        s.meta.push(kv("attention.sliding_window", u(262_144)));
        s.rope_long_short = Some((
            (0..12).map(|i| 1.5 + i as f32 * 0.5).collect(),
            (0..12).map(|i| 1.0 + i as f32 * 0.1).collect(),
        ));
        s
    }

    /// SmolLM 3: NORM RoPE and every fourth layer without any.
    pub(crate) fn smollm3() -> Self {
        let mut s = Self::base("smollm3");
        s.n_layer = 8;
        s.meta.push(kv("rope.freq_base", Value::F32(5_000_000.0)));
        s
    }

    /// Qwen 3 MoE: the Qwen 3 attention with four experts, two used.
    pub(crate) fn qwen3moe() -> Self {
        let mut s = Self::qwen3();
        s.arch = "qwen3moe";
        s.moe = Some((4, 2));
        s.ff = 64;
        s
    }

    /// OLMoE: pre-norms, full-width Q/K norms, NEOX RoPE, four experts, two
    /// used, selected weights not renormalised.
    pub(crate) fn olmoe() -> Self {
        let mut s = Self::base("olmoe");
        s.qk_norm = true;
        s.qk_norm_full = true;
        s.moe = Some((4, 2));
        s.ff = 64;
        s.meta.push(kv("rope.freq_base", Value::F32(10_000.0)));
        s
    }

    /// Granite dense: the Granite scales without experts.
    pub(crate) fn granite() -> Self {
        let mut s = Self::base("granite");
        s.meta.push(kv("attention.scale", Value::F32(0.1)));
        s.meta.push(kv("embedding_scale", Value::F32(2.0)));
        s.meta.push(kv("residual_scale", Value::F32(0.5)));
        s.meta.push(kv("logit_scale", Value::F32(2.0)));
        s.meta.push(kv("rope.freq_base", Value::F32(10_000_000.0)));
        s.tied = true;
        s
    }

    /// OLMo 2: no pre-norms, post-norms, full-width Q/K norms, NEOX RoPE.
    pub(crate) fn olmo2() -> Self {
        let mut s = Self::base("olmo2");
        s.qk_norm = true;
        s.qk_norm_full = true;
        s.post_norms = true;
        s.pre_norms = false;
        s.meta.push(kv("rope.freq_base", Value::F32(500_000.0)));
        s
    }

    /// ERNIE 4.5 dense: a head dimension of 32 (wider than the embedding
    /// split), tied head.
    pub(crate) fn ernie4_5() -> Self {
        let mut s = Self::base("ernie4_5");
        s.head_dim = 32;
        s.tied = true;
        s.meta.push(kv("rope.freq_base", Value::F32(500_000.0)));
        s
    }

    /// Gemma 3: QK-norm, post-norms, three-layer sliding pattern (two
    /// sliding, one full) with a window shorter than the prompt.
    pub(crate) fn gemma3() -> Self {
        let mut s = Self::base("gemma3");
        s.n_layer = 6;
        s.n_kv_head = 1;
        s.head_dim = 32;
        s.qk_norm = true;
        s.post_norms = true;
        s.tied = true;
        s.meta.push(kv("attention.sliding_window", u(4)));
        s.meta.push(kv("attention.sliding_window_pattern", u(3)));
        s.meta.push(kv("rope.freq_base", Value::F32(1_000_000.0)));
        s
    }

    /// Muse Glimmer: sliding layers (window 4, shorter than the prompt) with
    /// rotary embedding and a full layer without, a separate attention gate
    /// projection, a head dimension of 32 (the query is wider than the
    /// embedding), QK-norm, sandwich norms, embedding norm, a logit
    /// multiplier and the final soft-cap.
    pub(crate) fn muse_glimmer() -> Self {
        let mut s = Self::base("muse-glimmer");
        s.head_dim = 32;
        s.qk_norm = true;
        s.post_norms = true;
        s.attn_gate = true;
        s.meta.push(kv("attention.sliding_window", u(4)));
        s.meta.push(kv(
            "attention.sliding_window_pattern",
            Value::Array(vec![
                Value::Bool(true),
                Value::Bool(true),
                Value::Bool(true),
                Value::Bool(false),
            ]),
        ));
        s.meta.push(kv("final_logit_softcapping", Value::F32(20.0)));
        s.meta.push(kv("logit_scale", Value::F32(0.35)));
        s.meta.push(kv("rope.freq_base", Value::F32(500_000.0)));
        s
    }

    /// Every spec the cross-architecture tests run.
    pub(crate) fn all() -> Vec<Self> {
        vec![
            Self::llama(),
            Self::qwen2(),
            Self::qwen3(),
            Self::phi3(),
            Self::smollm3(),
            Self::qwen3moe(),
            Self::olmoe(),
            Self::gemma3(),
            Self::granite(),
            Self::olmo2(),
            Self::ernie4_5(),
            Self::muse_glimmer(),
            Self::mistral3(),
        ]
    }
}

/// Permute the `rows = heads * head_dim` rows of `[rows, cols]` row-major
/// values so each head's adjacent pairs `(2i, 2i + 1)` land at `(i, i + d/2)`.
fn neox_row_order(values: &[f32], heads: usize, d: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; values.len()];
    for h in 0..heads {
        for i in 0..d / 2 {
            for (dst, src) in [(i, 2 * i), (i + d / 2, 2 * i + 1)] {
                let to = (h * d + dst) * cols;
                let from = (h * d + src) * cols;
                out[to..to + cols].copy_from_slice(&values[from..from + cols]);
            }
        }
    }
    out
}

/// Write the model `s` describes.
pub(crate) fn write_spec(s: &TinySpec) -> TinyModel {
    let path = temp_path(s.arch);
    let mut rng = Lcg(11);
    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    let dt = s.weight_dtype;
    let (nh, nkv, d, ff) = (s.n_head, s.n_kv_head, s.head_dim, s.ff);
    let qw = nh * d;
    let kw = nkv * d;

    tensors.push((
        "token_embd.weight".into(),
        quantized(&mut rng, &[VOCAB, N_EMBD], s.embd_dtype, 0.5),
    ));
    tensors.push(("output_norm.weight".into(), norm(&mut rng, N_EMBD)));
    if !s.tied {
        tensors.push((
            "output.weight".into(),
            quantized(&mut rng, &[VOCAB, N_EMBD], GgmlDType::Q8_0, 0.5),
        ));
    }
    if let Some(f) = &s.rope_freqs {
        tensors.push(("rope_freqs.weight".into(), f32_tensor(f.clone())));
    }
    if let Some((long, short)) = &s.rope_long_short {
        tensors.push(("rope_factors_long.weight".into(), f32_tensor(long.clone())));
        tensors.push((
            "rope_factors_short.weight".into(),
            f32_tensor(short.clone()),
        ));
    }

    for il in 0..s.n_layer {
        let b = |part: &str| format!("blk.{il}.{part}.weight");
        let bb = |part: &str| format!("blk.{il}.{part}.bias");
        if s.pre_norms {
            tensors.push((b("attn_norm"), norm(&mut rng, N_EMBD)));
        }

        let mut q = rng.values(qw * N_EMBD, 0.3);
        let mut k = rng.values(kw * N_EMBD, 0.3);
        let v = rng.values(kw * N_EMBD, 0.3);
        if s.neox_rows {
            q = neox_row_order(&q, nh, d, N_EMBD);
            k = neox_row_order(&k, nkv, d, N_EMBD);
        }
        let mut bq = s.bias.then(|| rng.values(qw, 0.2));
        let mut bk = s.bias.then(|| rng.values(kw, 0.2));
        let bv = s.bias.then(|| rng.values(kw, 0.2));
        if s.neox_rows {
            bq = bq.map(|b| neox_row_order(&b, nh, d, 1));
            bk = bk.map(|b| neox_row_order(&b, nkv, d, 1));
        }
        if s.fused_qkv {
            let fused: Vec<f32> = q.iter().chain(&k).chain(&v).copied().collect();
            tensors.push((b("attn_qkv"), quantize(fused, &[qw + 2 * kw, N_EMBD], dt)));
            if let (Some(bq), Some(bk), Some(bv)) = (&bq, &bk, &bv) {
                let fb: Vec<f32> = bq.iter().chain(bk).chain(bv).copied().collect();
                tensors.push((bb("attn_qkv"), f32_tensor(fb)));
            }
        } else {
            tensors.push((b("attn_q"), quantize(q, &[qw, N_EMBD], dt)));
            tensors.push((b("attn_k"), quantize(k, &[kw, N_EMBD], dt)));
            tensors.push((b("attn_v"), quantize(v, &[kw, N_EMBD], dt)));
            for (part, bias) in [("attn_q", bq), ("attn_k", bk), ("attn_v", bv)] {
                if let Some(bias) = bias {
                    tensors.push((bb(part), f32_tensor(bias)));
                }
            }
        }
        if s.qk_norm {
            let (qn, kn) = if s.qk_norm_full { (qw, kw) } else { (d, d) };
            tensors.push((b("attn_q_norm"), norm(&mut rng, qn)));
            tensors.push((b("attn_k_norm"), norm(&mut rng, kn)));
        }
        if s.attn_gate {
            tensors.push((b("attn_gate"), quantized(&mut rng, &[qw, N_EMBD], dt, 0.3)));
        }
        tensors.push((
            b("attn_output"),
            quantized(&mut rng, &[N_EMBD, qw], dt, 0.3),
        ));
        if s.post_norms {
            tensors.push((b("post_attention_norm"), norm(&mut rng, N_EMBD)));
        }
        if s.pre_norms {
            tensors.push((b("ffn_norm"), norm(&mut rng, N_EMBD)));
        }
        if let Some((n_expert, _)) = s.moe {
            tensors.push((
                b("ffn_gate_inp"),
                quantized(&mut rng, &[n_expert, N_EMBD], GgmlDType::F32, 0.8),
            ));
            for part in ["ffn_gate_exps", "ffn_up_exps"] {
                tensors.push((
                    b(part),
                    quantized(&mut rng, &[n_expert, ff, N_EMBD], dt, 0.3),
                ));
            }
            tensors.push((
                b("ffn_down_exps"),
                quantized(&mut rng, &[n_expert, N_EMBD, ff], dt, 0.3),
            ));
        } else {
            let gate = rng.values(ff * N_EMBD, 0.3);
            let up = rng.values(ff * N_EMBD, 0.3);
            if s.fused_gate_up {
                let fused: Vec<f32> = gate.iter().chain(&up).copied().collect();
                tensors.push((b("ffn_up"), quantize(fused, &[2 * ff, N_EMBD], dt)));
            } else {
                tensors.push((b("ffn_gate"), quantize(gate, &[ff, N_EMBD], dt)));
                tensors.push((b("ffn_up"), quantize(up, &[ff, N_EMBD], dt)));
            }
            tensors.push((b("ffn_down"), quantized(&mut rng, &[N_EMBD, ff], dt, 0.3)));
        }
        if s.post_norms {
            tensors.push((b("post_ffw_norm"), norm(&mut rng, N_EMBD)));
        }
    }

    let p = s.arch;
    let mut meta = vec![
        kv("general.architecture", Value::String(p.into())),
        kv(&format!("{p}.block_count"), u(s.n_layer)),
        kv(&format!("{p}.context_length"), u(s.context)),
        kv(&format!("{p}.embedding_length"), u(N_EMBD)),
        kv(&format!("{p}.attention.head_count"), u(nh)),
        kv(&format!("{p}.attention.head_count_kv"), u(nkv)),
        kv(&format!("{p}.attention.key_length"), u(d)),
        kv(
            &format!("{p}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        ),
    ];
    if let Some((n_expert, n_used)) = s.moe {
        meta.push(kv(&format!("{p}.expert_count"), u(n_expert)));
        meta.push(kv(&format!("{p}.expert_used_count"), u(n_used)));
    }
    for (key, value) in &s.meta {
        meta.push(kv(&format!("{p}.{key}"), value.clone()));
    }
    let retyped = if s.mixed {
        mix_dtypes(&mut tensors, s.forced)
    } else {
        Retyped::new()
    };
    write_retyped(&path, &meta, &tensors, &retyped);
    TinyModel { path }
}

pub(crate) fn load(model: &TinyModel, context_length: usize) -> Transformer {
    load_sized(model, context_length, &Sizing::single(context_length))
}

/// [`load`] for `sizing` sequences.
pub(crate) fn load_sized(model: &TinyModel, context_length: usize, sizing: &Sizing) -> Transformer {
    let content = gguf::Content::open(&model.path).unwrap();
    Transformer::load_placed(
        &content,
        context_length,
        &crate::provider::local::ExpertPlacement::Resident,
        sizing,
        &crate::provider::local::EngramCache::default(),
    )
    .unwrap()
}

pub(crate) const PROMPT: [u32; 11] = [3, 5, 7, 1, 9, 2, 4, 6, 8, 10, 12];

pub(crate) fn assert_close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    let scale = a.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(x.is_finite() && y.is_finite(), "logit {i} not finite");
        assert!(
            (x - y).abs() <= 2e-3 * scale,
            "logit {i}: {x} vs {y} (scale {scale})"
        );
    }
}

// ---------------------------------------------------------------------------
// Qwen 3.5 (hybrid: gated delta-net + gated full attention, trailing MTP block)
// ---------------------------------------------------------------------------

/// Query heads, KV heads and head width of the attention layers.
pub(crate) const Q35_N_HEAD: usize = 4;
pub(crate) const Q35_N_KV: usize = 2;
pub(crate) const Q35_HEAD: usize = 16;
/// Rotated dimensions of an attention head (partial rotary).
pub(crate) const Q35_ROPE_DIMS: usize = 8;
/// Delta-net query/key and value head widths (`ssm.state_size` and
/// `ssm.inner_size / ssm.time_step_rank`): different on purpose.
pub(crate) const Q35_DK: usize = 8;
pub(crate) const Q35_DV: usize = 16;
pub(crate) const Q35_FF: usize = 96;

/// The mixture-of-experts FFN of a tiny `qwen35moe` model: `n_expert`
/// routed experts of width `ff` (`n_used` per token) and a shared expert of
/// width `shared_ff`, in every block, the prediction block included.
#[derive(Clone, Copy)]
pub(crate) struct TinyMoe {
    pub(crate) n_expert: usize,
    pub(crate) n_used: usize,
    pub(crate) ff: usize,
    pub(crate) shared_ff: usize,
}

/// A tiny `qwen35` model (`qwen35moe` with [`TinyQwen35::moe`] set). The
/// defaults give five trunk layers (delta-net, delta-net, delta-net,
/// attention, delta-net) and one trailing multi-token-prediction block
/// (block 5, with its `nextn.*` tensors); four value heads share two
/// query/key heads, so the repeat-interleave is exercised.
#[derive(Clone)]
pub(crate) struct TinyQwen35 {
    pub(crate) trunk_layers: usize,
    pub(crate) nextn_layers: usize,
    pub(crate) interval: usize,
    pub(crate) n_k_heads: usize,
    pub(crate) n_v_heads: usize,
    pub(crate) conv_kernel: usize,
    pub(crate) dtype: GgmlDType,
    /// Metadata keys (relative to the architecture prefix) written over the
    /// defaults.
    pub(crate) meta: Vec<(String, Value)>,
    /// `Some`: the FFN of every block is a mixture of experts plus a shared
    /// expert, and the architecture is `qwen35moe`.
    pub(crate) moe: Option<TinyMoe>,
    /// Width of the dense FFN ([`Q35_FF`] by default).
    pub(crate) ff: usize,
    /// Mix the weight dtypes ([`mix_dtypes`]); give the experts a width that
    /// is a multiple of 256 so the down projections hold the 256-value types.
    pub(crate) mixed: bool,
    /// With `mixed`: every matrix that can is this one type.
    pub(crate) forced: Option<GgufType>,
}

impl Default for TinyQwen35 {
    fn default() -> Self {
        Self {
            trunk_layers: 5,
            nextn_layers: 1,
            interval: 4,
            n_k_heads: 2,
            n_v_heads: 4,
            conv_kernel: 4,
            dtype: GgmlDType::Q8_0,
            meta: Vec::new(),
            moe: None,
            ff: Q35_FF,
            mixed: false,
            forced: None,
        }
    }
}

impl TinyQwen35 {
    pub(crate) fn key_dim(&self) -> usize {
        self.n_k_heads * Q35_DK
    }

    pub(crate) fn value_dim(&self) -> usize {
        self.n_v_heads * Q35_DV
    }

    pub(crate) fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// Whether block `il` is an attention block (full-attention interval or
    /// the trailing prediction block).
    pub(crate) fn is_attention(&self, il: usize) -> bool {
        il >= self.trunk_layers || (il + 1).is_multiple_of(self.interval)
    }
}

/// Write the model `s` describes.
pub(crate) fn write_qwen35(s: &TinyQwen35) -> TinyModel {
    let p = if s.moe.is_some() {
        "qwen35moe"
    } else {
        "qwen35"
    };
    let path = temp_path(p);
    let mut rng = Lcg(35);
    let dt = s.dtype;
    let (nv, conv_dim, value_dim) = (s.n_v_heads, s.conv_dim(), s.value_dim());
    let q_width = Q35_N_HEAD * Q35_HEAD;
    let kv_width = Q35_N_KV * Q35_HEAD;
    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    let mut add = |n: String, t: QTensor| tensors.push((n, t));

    add(
        "token_embd.weight".into(),
        quantized(&mut rng, &[VOCAB, N_EMBD], GgmlDType::Q8_0, 0.5),
    );
    add("output_norm.weight".into(), norm(&mut rng, N_EMBD));
    for il in 0..s.trunk_layers + s.nextn_layers {
        let b = |part: &str| format!("blk.{il}.{part}.weight");
        add(b("attn_norm"), norm(&mut rng, N_EMBD));
        // `post_attention_norm` is the norm in front of the FFN.
        add(b("post_attention_norm"), norm(&mut rng, N_EMBD));
        if s.is_attention(il) {
            // `[query | gate]` per head: twice the query width.
            add(
                b("attn_q"),
                quantized(&mut rng, &[2 * q_width, N_EMBD], dt, 0.3),
            );
            add(
                b("attn_k"),
                quantized(&mut rng, &[kv_width, N_EMBD], dt, 0.3),
            );
            add(
                b("attn_v"),
                quantized(&mut rng, &[kv_width, N_EMBD], dt, 0.3),
            );
            add(b("attn_q_norm"), norm(&mut rng, Q35_HEAD));
            add(b("attn_k_norm"), norm(&mut rng, Q35_HEAD));
            add(
                b("attn_output"),
                quantized(&mut rng, &[N_EMBD, q_width], dt, 0.3),
            );
        } else {
            add(
                b("attn_qkv"),
                quantized(&mut rng, &[conv_dim, N_EMBD], dt, 0.3),
            );
            add(
                b("attn_gate"),
                quantized(&mut rng, &[value_dim, N_EMBD], dt, 0.3),
            );
            add(b("ssm_beta"), quantized(&mut rng, &[nv, N_EMBD], dt, 0.5));
            add(b("ssm_alpha"), quantized(&mut rng, &[nv, N_EMBD], dt, 0.5));
            add(
                b("ssm_out"),
                quantized(&mut rng, &[N_EMBD, value_dim], dt, 0.3),
            );
            add(
                b("ssm_conv1d"),
                quantized(&mut rng, &[conv_dim, s.conv_kernel], GgmlDType::F32, 0.6),
            );
            add(b("ssm_norm"), norm(&mut rng, Q35_DV));
            // `ssm_a` is stored as `-exp(A_log)` and has no `.weight` suffix.
            let a: Vec<f32> = rng
                .values(nv, 1.0)
                .iter()
                .map(|x| -(0.2 + 1.5 * x.abs()))
                .collect();
            add(format!("blk.{il}.ssm_a"), f32_tensor(a));
            add(
                format!("blk.{il}.ssm_dt.bias"),
                f32_tensor(rng.values(nv, 1.0)),
            );
        }
        if let Some(m) = s.moe {
            add(
                b("ffn_gate_inp"),
                quantized(&mut rng, &[m.n_expert, N_EMBD], GgmlDType::F32, 0.8),
            );
            for part in ["ffn_gate_exps", "ffn_up_exps"] {
                add(
                    b(part),
                    quantized(&mut rng, &[m.n_expert, m.ff, N_EMBD], GgmlDType::Q4_0, 0.3),
                );
            }
            add(
                b("ffn_down_exps"),
                quantized(&mut rng, &[m.n_expert, N_EMBD, m.ff], GgmlDType::Q4_0, 0.3),
            );
            for part in ["ffn_gate_shexp", "ffn_up_shexp"] {
                add(
                    b(part),
                    quantized(&mut rng, &[m.shared_ff, N_EMBD], dt, 0.3),
                );
            }
            add(
                b("ffn_down_shexp"),
                quantized(&mut rng, &[N_EMBD, m.shared_ff], dt, 0.3),
            );
            add(
                b("ffn_gate_inp_shexp"),
                quantized(&mut rng, &[N_EMBD], GgmlDType::F32, 0.8),
            );
        } else {
            add(b("ffn_gate"), quantized(&mut rng, &[s.ff, N_EMBD], dt, 0.3));
            add(b("ffn_up"), quantized(&mut rng, &[s.ff, N_EMBD], dt, 0.3));
            add(b("ffn_down"), quantized(&mut rng, &[N_EMBD, s.ff], dt, 0.3));
        }
        if il >= s.trunk_layers {
            add(
                b("nextn.eh_proj"),
                quantized(&mut rng, &[N_EMBD, 2 * N_EMBD], dt, 0.3),
            );
            add(b("nextn.enorm"), norm(&mut rng, N_EMBD));
            add(b("nextn.hnorm"), norm(&mut rng, N_EMBD));
            add(b("nextn.shared_head_norm"), norm(&mut rng, N_EMBD));
        }
    }

    let mut meta = vec![
        kv("general.architecture", Value::String(p.into())),
        kv(
            &format!("{p}.block_count"),
            u(s.trunk_layers + s.nextn_layers),
        ),
        kv(&format!("{p}.context_length"), u(CONTEXT)),
        kv(&format!("{p}.embedding_length"), u(N_EMBD)),
        kv(&format!("{p}.feed_forward_length"), u(s.ff)),
        kv(&format!("{p}.attention.head_count"), u(Q35_N_HEAD)),
        kv(&format!("{p}.attention.head_count_kv"), u(Q35_N_KV)),
        kv(&format!("{p}.attention.key_length"), u(Q35_HEAD)),
        kv(&format!("{p}.attention.value_length"), u(Q35_HEAD)),
        kv(
            &format!("{p}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-6),
        ),
        kv(
            &format!("{p}.rope.dimension_sections"),
            Value::Array(vec![u(2), u(1), u(1), u(0)]),
        ),
        kv(&format!("{p}.rope.freq_base"), Value::F32(1e7)),
        kv(&format!("{p}.rope.dimension_count"), u(Q35_ROPE_DIMS)),
        kv(&format!("{p}.ssm.conv_kernel"), u(s.conv_kernel)),
        kv(&format!("{p}.ssm.state_size"), u(Q35_DK)),
        kv(&format!("{p}.ssm.group_count"), u(s.n_k_heads)),
        kv(&format!("{p}.ssm.time_step_rank"), u(s.n_v_heads)),
        kv(&format!("{p}.ssm.inner_size"), u(value_dim)),
        kv(&format!("{p}.full_attention_interval"), u(s.interval)),
        kv(&format!("{p}.nextn_predict_layers"), u(s.nextn_layers)),
    ];
    if let Some(m) = s.moe {
        meta.push(kv(&format!("{p}.expert_count"), u(m.n_expert)));
        meta.push(kv(&format!("{p}.expert_used_count"), u(m.n_used)));
        meta.push(kv(&format!("{p}.expert_feed_forward_length"), u(m.ff)));
        meta.push(kv(
            &format!("{p}.expert_shared_feed_forward_length"),
            u(m.shared_ff),
        ));
    }
    overlay(&mut meta, p, &s.meta);
    let retyped = if s.mixed {
        mix_dtypes(&mut tensors, s.forced)
    } else {
        Retyped::new()
    };
    write_retyped(&path, &meta, &tensors, &retyped);
    TinyModel { path }
}

// ---------------------------------------------------------------------------
// Gemma 4 drafter
// ---------------------------------------------------------------------------

/// A tiny `gemma4-assistant` drafter for the tiny Gemma 4 model: width 32,
/// two layers (sliding, full) whose head dimensions (32 / 64) and single KV
/// head match the target's caches, projections to and from the target's
/// width of 64.
#[cfg(feature = "provider-local-drafters")]
pub(crate) fn write_tiny_drafter() -> TinyModel {
    const N: usize = 32;
    const HEADS: usize = 2;
    let path = temp_path("gemma4-assistant");
    let mut rng = Lcg(23);
    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    let q4 = GgmlDType::Q4_0;
    tensors.push((
        "token_embd.weight".into(),
        quantized(&mut rng, &[VOCAB, N], GgmlDType::F16, 0.5),
    ));
    tensors.push(("output_norm.weight".into(), norm(&mut rng, N)));
    tensors.push((
        "nextn.pre_projection.weight".into(),
        quantized(&mut rng, &[N, 2 * N_EMBD], q4, 0.3),
    ));
    tensors.push((
        "nextn.post_projection.weight".into(),
        quantized(&mut rng, &[N_EMBD, N], q4, 0.3),
    ));
    for (il, d) in [G4_HEAD_SWA, G4_HEAD_FULL].into_iter().enumerate() {
        let b = |part: &str| format!("blk.{il}.{part}.weight");
        tensors.push((b("attn_norm"), norm(&mut rng, N)));
        tensors.push((b("attn_q"), quantized(&mut rng, &[HEADS * d, N], q4, 0.3)));
        tensors.push((b("attn_q_norm"), norm(&mut rng, d)));
        tensors.push((
            b("attn_output"),
            quantized(&mut rng, &[N, HEADS * d], q4, 0.3),
        ));
        tensors.push((b("post_attention_norm"), norm(&mut rng, N)));
        tensors.push((b("ffn_norm"), norm(&mut rng, N)));
        tensors.push((b("ffn_gate"), quantized(&mut rng, &[64, N], q4, 0.3)));
        tensors.push((b("ffn_up"), quantized(&mut rng, &[64, N], q4, 0.3)));
        tensors.push((b("ffn_down"), quantized(&mut rng, &[N, 64], q4, 0.3)));
        tensors.push((b("post_ffw_norm"), norm(&mut rng, N)));
        tensors.push((b("layer_output_scale"), f32_tensor(vec![0.9])));
    }
    let p = "gemma4-assistant";
    let meta = vec![
        kv("general.architecture", Value::String(p.into())),
        kv(&format!("{p}.block_count"), u(2)),
        kv(&format!("{p}.context_length"), u(CONTEXT)),
        kv(&format!("{p}.embedding_length"), u(N)),
        kv(&format!("{p}.embedding_length_out"), u(N_EMBD)),
        kv(&format!("{p}.attention.head_count"), u(HEADS)),
        kv(&format!("{p}.attention.head_count_kv"), u(1)),
        kv(&format!("{p}.attention.key_length"), u(G4_HEAD_FULL)),
        kv(&format!("{p}.attention.key_length_swa"), u(G4_HEAD_SWA)),
        kv(&format!("{p}.attention.sliding_window"), u(G4_WINDOW)),
        kv(
            &format!("{p}.attention.sliding_window_pattern"),
            Value::Array(vec![Value::Bool(true), Value::Bool(false)]),
        ),
        kv(&format!("{p}.attention.shared_kv_layers"), u(2)),
        kv(&format!("{p}.embedding_length_per_layer_input"), u(0)),
        kv(&format!("{p}.rope.freq_base"), Value::F32(1e6)),
        kv(&format!("{p}.rope.freq_base_swa"), Value::F32(1e4)),
        kv(&format!("{p}.rope.dimension_count"), u(G4_HEAD_FULL)),
        kv(&format!("{p}.rope.dimension_count_swa"), u(G4_HEAD_SWA)),
        kv(
            &format!("{p}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-6),
        ),
    ];
    write(&path, &meta, &tensors);
    TinyModel { path }
}

// ---------------------------------------------------------------------------
// DFlash drafter
// ---------------------------------------------------------------------------

/// A tiny `dflash` block drafter for a tiny model of width 64 (the tiny
/// `muse-glimmer`: four layers, vocabulary 16): `layers` sliding layers of
/// width 64 with 4 query heads over 2 KV heads of 16, blocks of `block` rows
/// (the mask token is id 14) reading the outputs of the target layers
/// `target_ids`.
/// Code-bridge parameters of [`TinyDflash::dspine`].
#[cfg(feature = "provider-local-drafters")]
#[derive(Clone)]
pub(crate) struct TinyDspine {
    pub(crate) vocab: usize,
    pub(crate) code_size: usize,
    pub(crate) rank: usize,
    pub(crate) eps: f32,
    pub(crate) head_topk: usize,
}

#[cfg(feature = "provider-local-drafters")]
impl TinyDspine {
    /// Default tiny DSpine dimensions for a target vocabulary size `vocab`.
    pub(crate) fn for_vocab(vocab: usize) -> Self {
        Self {
            vocab,
            code_size: 32,
            rank: 32,
            eps: 1e-6,
            head_topk: 4,
        }
    }
}

#[cfg(feature = "provider-local-drafters")]
#[derive(Clone)]
pub(crate) struct TinyDflash {
    pub(crate) layers: usize,
    /// Sliding window of every layer; `None`: full attention.
    pub(crate) window: Option<usize>,
    pub(crate) block: usize,
    /// The target layers whose outputs feed the drafter (transformers'
    /// `target_layer_ids`; the file stores each plus one, as llama.cpp does).
    pub(crate) target_ids: Vec<usize>,
    /// Dtype of the matrices.
    pub(crate) dtype: GgmlDType,
    /// Seed of the weights.
    pub(crate) seed: u64,
    /// Whether the block uses causal attention (`dflash.block_causal`).
    pub(crate) block_causal: bool,
    /// Optional DSpine code bridge and refinement head configuration.
    pub(crate) dspine: Option<TinyDspine>,
    /// DFlash 2's convolutions and candidate selector.
    pub(crate) dflash2: Option<TinyDflash2>,
    /// Metadata entries (full keys) that replace or extend the defaults.
    pub(crate) meta: Vec<(String, Value)>,
}

/// The DFlash 2 part of a [`TinyDflash`].
#[cfg(feature = "provider-local-drafters")]
#[derive(Clone)]
pub(crate) struct TinyDflash2 {
    /// The target's vocabulary, which the selector's codebooks span.
    pub(crate) vocab: usize,
    pub(crate) conv_group: usize,
    pub(crate) rank: usize,
    pub(crate) top_k: usize,
}

#[cfg(feature = "provider-local-drafters")]
impl TinyDflash2 {
    /// A tiny selector over the `vocab` ids of a target, every id a
    /// candidate.
    #[cfg(feature = "provider-local-qwen4")]
    pub(crate) fn for_vocab(vocab: usize) -> Self {
        Self {
            vocab,
            conv_group: 16,
            rank: 32,
            top_k: vocab.min(64),
        }
    }
}

#[cfg(feature = "provider-local-drafters")]
impl Default for TinyDflash {
    fn default() -> Self {
        Self {
            layers: 2,
            window: Some(6),
            block: 8,
            target_ids: vec![0, 2],
            dtype: GgmlDType::Q4_0,
            seed: 29,
            block_causal: false,
            dspine: None,
            dflash2: None,
            meta: Vec::new(),
        }
    }
}

#[cfg(feature = "provider-local-drafters")]
pub(crate) const DFLASH_HEADS: usize = 4;
#[cfg(feature = "provider-local-drafters")]
pub(crate) const DFLASH_KV_HEADS: usize = 2;
#[cfg(feature = "provider-local-drafters")]
pub(crate) const DFLASH_HEAD_DIM: usize = 16;
#[cfg(feature = "provider-local-drafters")]
pub(crate) const DFLASH_FF: usize = 96;
/// The mask token of a tiny DFlash drafter.
#[cfg(feature = "provider-local-drafters")]
pub(crate) const DFLASH_MASK: u32 = 14;

/// Write the drafter `s` describes.
#[cfg(feature = "provider-local-drafters")]
pub(crate) fn write_tiny_dflash(s: &TinyDflash) -> TinyModel {
    let path = temp_path("dflash");
    let mut rng = Lcg(s.seed);
    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    let n = N_EMBD;
    let d = DFLASH_HEAD_DIM;
    tensors.push((
        "fc.weight".into(),
        quantized(&mut rng, &[n, s.target_ids.len() * n], s.dtype, 0.2),
    ));
    tensors.push(("enc.output_norm.weight".into(), norm(&mut rng, n)));
    tensors.push(("output_norm.weight".into(), norm(&mut rng, n)));
    for il in 0..s.layers {
        let b = |part: &str| format!("blk.{il}.{part}.weight");
        let mut push = |part: &str, dims: &[usize]| {
            tensors.push((b(part), quantized(&mut rng, dims, s.dtype, 0.3)));
        };
        push("attn_q", &[DFLASH_HEADS * d, n]);
        push("attn_k", &[DFLASH_KV_HEADS * d, n]);
        push("attn_v", &[DFLASH_KV_HEADS * d, n]);
        push("attn_output", &[n, DFLASH_HEADS * d]);
        push("ffn_gate", &[DFLASH_FF, n]);
        push("ffn_up", &[DFLASH_FF, n]);
        push("ffn_down", &[n, DFLASH_FF]);
        for (part, len) in [
            ("attn_norm", n),
            ("attn_q_norm", d),
            ("attn_k_norm", d),
            ("ffn_norm", n),
        ] {
            tensors.push((b(part), norm(&mut rng, len)));
        }
    }
    let p = "dflash";
    let mut meta = vec![
        kv("general.architecture", Value::String(p.into())),
        kv(&format!("{p}.block_count"), u(s.layers)),
        kv(&format!("{p}.context_length"), u(CONTEXT)),
        kv(&format!("{p}.embedding_length"), u(n)),
        kv(&format!("{p}.feed_forward_length"), u(DFLASH_FF)),
        kv(&format!("{p}.attention.head_count"), u(DFLASH_HEADS)),
        kv(&format!("{p}.attention.head_count_kv"), u(DFLASH_KV_HEADS)),
        kv(&format!("{p}.attention.key_length"), u(d)),
        kv(&format!("{p}.attention.value_length"), u(d)),
        kv(&format!("{p}.rope.freq_base"), Value::F32(500_000.0)),
        kv(
            &format!("{p}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        ),
        kv(&format!("{p}.block_size"), u(s.block)),
        kv(
            &format!("{p}.target_layers"),
            Value::Array(s.target_ids.iter().map(|&i| u(i + 1)).collect()),
        ),
        kv("tokenizer.ggml.mask_token_id", Value::U32(DFLASH_MASK)),
    ];
    if let Some(w) = s.window {
        meta.push(kv(&format!("{p}.attention.sliding_window"), u(w)));
        meta.push(kv(
            &format!("{p}.attention.sliding_window_pattern"),
            Value::Array(vec![Value::Bool(true); s.layers]),
        ));
    }
    if s.block_causal {
        meta.push(kv(&format!("{p}.block_causal"), Value::Bool(true)));
    }
    if let Some(ds) = &s.dspine {
        let cb_dtype = if s.dtype == GgmlDType::F16 {
            GgmlDType::F16
        } else {
            GgmlDType::Q8_0
        };
        tensors.push((
            "dspine.codebook.weight".into(),
            quantized(&mut rng, &[ds.vocab, ds.code_size], cb_dtype, 0.25),
        ));
        for il in 0..s.layers.saturating_sub(1) {
            tensors.push((
                format!("dspine.blk.{il}.early_read.weight"),
                quantized(&mut rng, &[ds.code_size, n], s.dtype, 0.2),
            ));
        }
        tensors.push((
            "dspine.read.weight".into(),
            quantized(&mut rng, &[ds.code_size, n], s.dtype, 0.2),
        ));
        tensors.push((
            "dspine.gate.weight".into(),
            quantized(&mut rng, &[ds.rank, ds.code_size], s.dtype, 0.2),
        ));
        tensors.push((
            "dspine.gate.bias".into(),
            f32_tensor(rng.values(ds.rank, 0.2)),
        ));
        tensors.push((
            "dspine.pred_gate.weight".into(),
            quantized(&mut rng, &[ds.rank, ds.code_size], s.dtype, 0.2),
        ));
        tensors.push((
            "dspine.prev.weight".into(),
            quantized(&mut rng, &[ds.rank, ds.code_size], s.dtype, 0.2),
        ));
        for il in 0..s.layers {
            tensors.push((
                format!("dspine.blk.{il}.write.weight"),
                quantized(&mut rng, &[n, ds.rank], s.dtype, 0.2),
            ));
        }
        meta.push(kv(&format!("{p}.dspine.code_size"), u(ds.code_size)));
        meta.push(kv(&format!("{p}.dspine.rank"), u(ds.rank)));
        meta.push(kv(&format!("{p}.dspine.eps"), Value::F32(ds.eps)));
        meta.push(kv(&format!("{p}.dspine.head_topk"), u(ds.head_topk)));
    }
    if let Some(d2) = &s.dflash2 {
        let groups = n / d2.conv_group;
        for il in 0..s.layers {
            for part in ["attn_conv", "ffn_conv"] {
                tensors.push((
                    format!("blk.{il}.{part}.weight"),
                    quantized(&mut rng, &[4 * groups, n], s.dtype, 0.2),
                ));
                // Base taps around one, as the trained kernels pass most of
                // the row through.
                let base: Vec<f32> = rng.values(4 * n, 0.3).iter().map(|v| v + 0.5).collect();
                tensors.push((format!("blk.{il}.{part}_base.weight"), f32_tensor(base)));
            }
        }
        tensors.push((
            "selector.proj.weight".into(),
            quantized(&mut rng, &[d2.rank, n], s.dtype, 0.3),
        ));
        for part in ["pred", "succ"] {
            tensors.push((
                format!("selector.{part}.weight"),
                quantized(&mut rng, &[d2.vocab, d2.rank], GgmlDType::Q8_0, 0.5),
            ));
        }
        meta.push(kv(&format!("{p}.conv_kernel_size"), u(2)));
        meta.push(kv(&format!("{p}.conv_group_size"), u(d2.conv_group)));
        meta.push(kv(&format!("{p}.selector_rank"), u(d2.rank)));
        meta.push(kv(&format!("{p}.selector_top_k"), u(d2.top_k)));
    }
    for (key, value) in &s.meta {
        match meta.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value.clone(),
            None => meta.push((key.clone(), value.clone())),
        }
    }
    write(&path, &meta, &tensors);
    TinyModel { path }
}

// ---------------------------------------------------------------------------
// Mistral Small 4
// ---------------------------------------------------------------------------

pub(crate) const M4_N_HEAD: usize = 4;
pub(crate) const M4_Q_LORA: usize = 32;
pub(crate) const M4_KV_LORA: usize = 16;
pub(crate) const M4_NOPE: usize = 8;
pub(crate) const M4_ROT: usize = 8;
pub(crate) const M4_V_HEAD: usize = 16;
pub(crate) const M4_N_EXPERT: usize = 8;
pub(crate) const M4_N_USED: usize = 2;
pub(crate) const M4_FF: usize = 32;
pub(crate) const M4_SHARED_FF: usize = 32;
/// Original context length of the tiny model's YaRN scaling, and the length
/// of its per-position query scaling: both inside the tiny context, so the
/// positions of a prompt cross them.
pub(crate) const M4_ORIG_CTX: usize = 16;
pub(crate) const M4_TEMP_LEN: usize = 8;

/// A tiny `mistral4` model: multi-head latent attention (4 heads of
/// `nope 8 + rot 8`, `v_head` 16, a latent of 16 and a query rank of 32),
/// YaRN with factor 2 over an original context of 16, Llama 4 query scaling
/// from position 8, and in every layer 8 softmax-routed experts (top 2, the
/// gate and up matrices fused in one tensor unless [`TinyMistral4::fused`] is
/// off), an ungated shared expert and `expert_weights_scale` 1.5.
#[derive(Clone)]
pub(crate) struct TinyMistral4 {
    pub(crate) layers: usize,
    /// `ffn_gate_up_exps` (the layout llama.cpp writes) instead of separate
    /// `ffn_gate_exps` and `ffn_up_exps` holding the same values.
    pub(crate) fused: bool,
    /// Dtype of the dense matrices.
    pub(crate) dtype: GgmlDType,
    /// Leading layers with a dense gated FFN (`leading_dense_block_count`)
    /// instead of experts.
    pub(crate) dense_layers: usize,
    /// Metadata keys (relative to `mistral4.`) written over the defaults.
    pub(crate) meta: Vec<(String, Value)>,
    /// `token_embd.weight` and `output.weight` (`VOCAB x N_EMBD` values
    /// each), stored as `f32`, in place of the random ones.
    pub(crate) embd: Option<Vec<f32>>,
    pub(crate) output: Option<Vec<f32>>,
}

/// Width of the dense FFN of a tiny `mistral4` model's leading layers.
pub(crate) const M4_DENSE_FF: usize = 96;

impl Default for TinyMistral4 {
    fn default() -> Self {
        Self {
            layers: 3,
            dense_layers: 0,
            fused: true,
            dtype: GgmlDType::Q8_0,
            meta: Vec::new(),
            embd: None,
            output: None,
        }
    }
}

/// The latent-attention tensors and `ffn_norm` of block `il` of `mistral4`
/// and of its EAGLE drafter.
pub(super) fn m4_attention(
    add: &mut impl FnMut(String, QTensor),
    rng: &mut Lcg,
    il: usize,
    dt: GgmlDType,
) {
    let q_head = M4_NOPE + M4_ROT;
    let b = |part: &str| format!("blk.{il}.{part}.weight");
    add(b("attn_norm"), norm(rng, N_EMBD));
    add(b("attn_q_a"), quantized(rng, &[M4_Q_LORA, N_EMBD], dt, 0.3));
    add(b("attn_q_a_norm"), norm(rng, M4_Q_LORA));
    add(
        b("attn_q_b"),
        quantized(rng, &[M4_N_HEAD * q_head, M4_Q_LORA], dt, 0.3),
    );
    add(
        b("attn_kv_a_mqa"),
        quantized(rng, &[M4_KV_LORA + M4_ROT, N_EMBD], dt, 0.3),
    );
    add(b("attn_kv_a_norm"), norm(rng, M4_KV_LORA));
    // The per-head up-projections stay f32 in the tiny file (their rows
    // are narrower than a quantization block).
    add(
        b("attn_k_b"),
        quantized(rng, &[M4_N_HEAD, M4_KV_LORA, M4_NOPE], GgmlDType::F32, 0.5),
    );
    add(
        b("attn_v_b"),
        quantized(
            rng,
            &[M4_N_HEAD, M4_V_HEAD, M4_KV_LORA],
            GgmlDType::F32,
            0.5,
        ),
    );
    add(
        b("attn_output"),
        quantized(rng, &[N_EMBD, M4_N_HEAD * M4_V_HEAD], dt, 0.3),
    );
    add(b("ffn_norm"), norm(rng, N_EMBD));
}

/// The dense gated FFN of block `il` of `mistral4` and of its EAGLE drafter.
pub(super) fn m4_dense_ffn(
    add: &mut impl FnMut(String, QTensor),
    rng: &mut Lcg,
    il: usize,
    dt: GgmlDType,
) {
    let b = |part: &str| format!("blk.{il}.{part}.weight");
    for part in ["ffn_gate", "ffn_up"] {
        add(b(part), quantized(rng, &[M4_DENSE_FF, N_EMBD], dt, 0.3));
    }
    add(
        b("ffn_down"),
        quantized(rng, &[N_EMBD, M4_DENSE_FF], dt, 0.3),
    );
}

/// The metadata `mistral4` and its EAGLE drafter (`p`) share.
pub(super) fn m4_meta(p: &str, layers: usize) -> Vec<(String, Value)> {
    vec![
        kv("general.architecture", Value::String(p.into())),
        kv(&format!("{p}.block_count"), u(layers)),
        kv(&format!("{p}.context_length"), u(CONTEXT)),
        kv(&format!("{p}.embedding_length"), u(N_EMBD)),
        kv(&format!("{p}.feed_forward_length"), u(M4_DENSE_FF)),
        kv(&format!("{p}.attention.head_count"), u(M4_N_HEAD)),
        kv(&format!("{p}.attention.head_count_kv"), u(1)),
        kv(&format!("{p}.attention.key_length"), u(M4_KV_LORA + M4_ROT)),
        kv(&format!("{p}.attention.value_length"), u(M4_KV_LORA)),
        kv(&format!("{p}.attention.q_lora_rank"), u(M4_Q_LORA)),
        kv(&format!("{p}.attention.kv_lora_rank"), u(M4_KV_LORA)),
        kv(
            &format!("{p}.attention.key_length_mla"),
            u(M4_NOPE + M4_ROT),
        ),
        kv(&format!("{p}.attention.value_length_mla"), u(M4_V_HEAD)),
        kv(
            &format!("{p}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-6),
        ),
        kv(&format!("{p}.rope.dimension_count"), u(M4_ROT)),
        kv(&format!("{p}.rope.freq_base"), Value::F32(10_000.0)),
        kv(
            &format!("{p}.rope.scaling.type"),
            Value::String("yarn".into()),
        ),
        kv(&format!("{p}.rope.scaling.factor"), Value::F32(2.0)),
        kv(
            &format!("{p}.rope.scaling.original_context_length"),
            u(M4_ORIG_CTX),
        ),
        kv(
            &format!("{p}.rope.scaling.yarn_beta_fast"),
            Value::F32(32.0),
        ),
        kv(&format!("{p}.rope.scaling.yarn_beta_slow"), Value::F32(1.0)),
        kv(
            &format!("{p}.rope.scaling.yarn_log_multiplier"),
            Value::F32(0.1),
        ),
        kv(&format!("{p}.attention.temperature_scale"), Value::F32(0.3)),
        kv(&format!("{p}.attention.temperature_length"), u(M4_TEMP_LEN)),
    ]
}

/// Write the model `s` describes.
pub(crate) fn write_mistral4(s: &TinyMistral4) -> TinyModel {
    let p = "mistral4";
    let path = temp_path(p);
    let mut rng = Lcg(4);
    let dt = s.dtype;
    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    let mut add = |n: String, t: QTensor| tensors.push((n, t));

    add(
        "token_embd.weight".into(),
        quantized(&mut rng, &[VOCAB, N_EMBD], GgmlDType::Q8_0, 0.5),
    );
    add("output_norm.weight".into(), norm(&mut rng, N_EMBD));
    add(
        "output.weight".into(),
        quantized(&mut rng, &[VOCAB, N_EMBD], GgmlDType::Q8_0, 0.5),
    );
    for il in 0..s.layers {
        let b = |part: &str| format!("blk.{il}.{part}.weight");
        m4_attention(&mut add, &mut rng, il, dt);
        if il < s.dense_layers {
            m4_dense_ffn(&mut add, &mut rng, il, dt);
            continue;
        }
        add(
            b("ffn_gate_inp"),
            quantized(&mut rng, &[M4_N_EXPERT, N_EMBD], GgmlDType::F32, 0.8),
        );
        // The same values either way: per expert, the gate rows then the up
        // rows.
        let gate = rng.values(M4_N_EXPERT * M4_FF * N_EMBD, 0.3);
        let up = rng.values(M4_N_EXPERT * M4_FF * N_EMBD, 0.3);
        if s.fused {
            let fused: Vec<f32> = (0..M4_N_EXPERT)
                .flat_map(|e| {
                    let span = e * M4_FF * N_EMBD..(e + 1) * M4_FF * N_EMBD;
                    gate[span.clone()].iter().chain(&up[span]).copied()
                })
                .collect();
            add(
                b("ffn_gate_up_exps"),
                quantize(fused, &[M4_N_EXPERT, 2 * M4_FF, N_EMBD], GgmlDType::Q4_0),
            );
        } else {
            for (part, values) in [("ffn_gate_exps", gate), ("ffn_up_exps", up)] {
                add(
                    b(part),
                    quantize(values, &[M4_N_EXPERT, M4_FF, N_EMBD], GgmlDType::Q4_0),
                );
            }
        }
        add(
            b("ffn_down_exps"),
            quantized(
                &mut rng,
                &[M4_N_EXPERT, N_EMBD, M4_FF],
                GgmlDType::Q4_0,
                0.3,
            ),
        );
        for part in ["ffn_gate_shexp", "ffn_up_shexp"] {
            add(
                b(part),
                quantized(&mut rng, &[M4_SHARED_FF, N_EMBD], dt, 0.3),
            );
        }
        add(
            b("ffn_down_shexp"),
            quantized(&mut rng, &[N_EMBD, M4_SHARED_FF], dt, 0.3),
        );
    }

    let mut meta = m4_meta(p, s.layers);
    meta.extend([
        kv(&format!("{p}.expert_count"), u(M4_N_EXPERT)),
        kv(&format!("{p}.expert_used_count"), u(M4_N_USED)),
        kv(&format!("{p}.expert_shared_count"), u(1)),
        kv(&format!("{p}.expert_feed_forward_length"), u(M4_FF)),
        kv(&format!("{p}.expert_weights_scale"), Value::F32(1.5)),
        kv(&format!("{p}.expert_weights_norm"), Value::Bool(true)),
        kv(&format!("{p}.leading_dense_block_count"), u(s.dense_layers)),
    ]);
    overlay(&mut meta, p, &s.meta);
    for (name, values) in [("token_embd.weight", &s.embd), ("output.weight", &s.output)] {
        if let Some(values) = values
            && let Some(entry) = tensors.iter_mut().find(|(n, _)| n == name)
        {
            entry.1 = quantize(values.clone(), &[VOCAB, N_EMBD], GgmlDType::F32);
        }
    }
    write(&path, &meta, &tensors);
    TinyModel { path }
}
