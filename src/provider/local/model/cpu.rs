//! The generic transformer on candle CPU tensors; see the [module
//! docs](super) for what it covers and what it costs in memory.
//!
//! [`Transformer::load_placed`] builds the weights from [`Hparams`] and the
//! per-layer [`LayerLayout`]; [`Transformer::forward_batch`] runs the layers
//! over the rows of several sequences against their K/V blocks. The burn GPU
//! engine follows the same operation order and shares the host-side pieces
//! (hyperparameters, RoPE tables, masks, MoE routing).
//!
//! Invariants to preserve:
//!
//! - Row independence: every weight kind computes a row from that row alone
//!   (every quantized weight on the row-batched kernel by construction, float
//!   weights and attention per row under [`RowExact`]). With
//!   `Batch::exact` a row is bit-equal to the single-token step at its
//!   position, whatever else is in the batch. Quantized matmuls round their
//!   activations to Q8_0, so a ~1e-7 float-gemm difference between batch
//!   shapes would otherwise surface as one-step jumps.
//! - K/V memory: each K/V-owning layer holds one pool of
//!   `KvLayout::blocks[group]` blocks of [`BLOCK_SIZE`] positions, allocated
//!   zeroed at load and never grown. Sequences address it through block
//!   tables, so a step allocates no K/V.
//! - Recurrent state: a hybrid model keeps one state slot per sequence and
//!   records the rows of a `Want::All` call of up to [`MAX_VERIFY_ROWS`]
//!   rows, so [`Transformer::rewind`] can return to those positions, to the
//!   slot's end, or to zero.
//! - Expert tiers: with `ExpertPlacement::Tiered` the experts stay in the
//!   file behind the RAM tier of the [`ExpertStore`], sized by `ExpertTiers`.
//! - Drafters: float weights and the LM head of a drafter are held as Q8_0,
//!   which shifts its logits by at most half a Q8_0 step. It only proposes
//!   tokens; the target's rows decide the output.

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

#[cfg(feature = "provider-local-drafters")]
use candle_core::D;
use candle_core::quantized::{GgmlDType, QMatMul as CandleMatMul, QTensor};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::ops::{rms_norm, sigmoid, softmax_last_dim};
use candle_nn::rotary_emb::{rope, rope_i};

use super::arch::Act;
use super::csa::Gating;
use super::delta::{DeltaCell, DeltaKernel, DeltaState, Rows};
use super::engram::{self, RowSource};
use super::engram_io::EngramCounters;
use super::layout::{Ffn, LayerLayout, Qkv, ffn_norm_part, name, tensor_info};
use super::moe::Routing;
use super::moe::{route, route_with};
#[cfg(test)]
use super::paged::Solo;
use super::paged::{BLOCK_SIZE, BlockTable, KvLayout, Sizing};
use super::params::{DeltaSpec, Hparams, LayerSpec, MlaSpec, MoeSpec};
use super::qmm::QmmWeight;
use super::quant::{RowTable, TokenEmbedding, dequant_row};
#[cfg(feature = "provider-local-qwen4")]
use super::rope::CosSin;
use super::rope::RopeKind;
use super::split::{Carry, LayerRange, MirrorRows, Part, StageOut, passes};
use super::tier::{BuildFn, ExpertSlice, ExpertStore, LayerExperts, TierShared, add};
use super::{
    Batch, Want, attention_mask, build_rope_tables, candle_err, check_context, err, read_hparams,
};
use crate::error::CucaError;
use crate::provider::local::gguf::{self, GgufType};
use crate::provider::local::{EngramCache, ExpertPlacement, ExpertTiers};

#[cfg(feature = "provider-local-drafters")]
pub(crate) mod dflash;
#[cfg(all(
    feature = "provider-local-drafters",
    feature = "provider-local-deepseek41"
))]
pub(crate) mod dspark;
#[cfg(all(
    test,
    feature = "provider-local-convert",
    feature = "provider-local-drafters",
    feature = "provider-local-deepseek41"
))]
mod dspark_tests;
#[cfg(feature = "provider-local-drafters")]
mod dspine;
#[cfg(feature = "provider-local-drafters")]
mod eagle;
#[cfg(feature = "provider-local-qwen4")]
mod gated;
#[cfg(test)]
mod gemma4_moe_tests;
#[cfg(feature = "provider-local-drafters")]
mod head;
#[cfg(feature = "provider-local-deepseek41")]
mod hyper;
#[cfg(all(
    test,
    feature = "provider-local-convert",
    feature = "provider-local-deepseek41"
))]
mod hyper_tests;
mod merged;
#[cfg(all(
    test,
    feature = "provider-local-convert",
    feature = "provider-local-deepseek41"
))]
pub(super) mod real_tests;

/// Run `f` with models loaded on this thread simulating no quantization (the
/// unquantized reference of the GPU oracle tests). Only hyper-connection
/// models simulate it, so without `provider-local-deepseek41` this is `f()`.
#[cfg(all(test, feature = "provider-local-gpu"))]
pub(super) fn without_qdq<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(feature = "provider-local-deepseek41")]
    let f = || hyper::without_qdq(f);
    f()
}
mod mla;
#[cfg(feature = "provider-local-qwen4")]
mod ngram;
pub(super) mod paged_attn;
#[cfg(feature = "provider-local-drafters")]
pub(crate) mod pairs;
#[cfg(feature = "provider-local-qwen4")]
mod qsa;
#[cfg(all(test, feature = "provider-local-qwen4"))]
mod qwen4_real_tests;
#[cfg(all(test, feature = "provider-local-qwen4"))]
mod qwen4_tests;
pub(super) mod rowops;
#[cfg(all(test, feature = "provider-local-deepseek41"))]
mod tier_tests;
#[cfg(feature = "provider-local-distributed")]
mod transfer;
#[cfg(feature = "provider-local-drafters")]
pub(crate) use eagle::EagleHead;
#[cfg(all(feature = "provider-local-gpu", feature = "provider-local-drafters"))]
pub(crate) use eagle::check_compat as eagle_compat;
#[cfg(feature = "provider-local-drafters")]
pub(crate) use head::NextnHead;
use paged_attn::{PoolShape, attend_paged_rows, gather, store_rows};

thread_local! {
    /// Whether the current forward pass must reproduce, row by row, exactly
    /// what single-token decoding computes; see [`RowExact`].
    static ROW_EXACT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Scope guard of the shape-stable mode.
///
/// A batched forward pass computes each row with the same arithmetic as a
/// single-row pass except where an operation's rounding depends on the batch
/// shape (a float `gemm` over `t` rows versus one row, a softmax over a
/// longer masked vector). The difference is ~1e-7 and harmless, but the
/// quantized matmuls round their activations to Q8_0, which turns it into
/// occasional one-step jumps that grow to logit differences around one.
/// Speculative verification needs batch rows that equal decode steps
/// bit for bit, so while this guard lives every float matmul runs per row and
/// every attention runs per query row over exactly its own keys, as a decode
/// step would; the quantized matmuls (see [`QMatMul::forward`]) and the
/// element-wise operations are row-independent already.
struct RowExact(bool);

impl RowExact {
    fn enter(on: bool) -> Self {
        let previous = ROW_EXACT.replace(on);
        Self(previous)
    }
}

impl Drop for RowExact {
    fn drop(&mut self) {
        ROW_EXACT.set(self.0);
    }
}

/// A matmul weight: a float matrix on candle's matmul (to which [`RowExact`]
/// applies), or a quantized one on the row-batched kernel.
enum QMatMul {
    /// A float matrix, always `CandleMatMul::Tensor`: no quantized weight runs
    /// on candle's kernel.
    Float(CandleMatMul),
    /// A weight of any quantized dtype read once for all activation rows (see
    /// [`qmm`](super::qmm)).
    RowBatched(QmmWeight),
}

impl QMatMul {
    fn tensor(t: Tensor) -> Self {
        Self::Float(CandleMatMul::Tensor(t))
    }

    /// `x * w^T`. A quantized weight is row-independent by construction (the
    /// row-batched kernel gives a row the same bits whatever the batch), so it
    /// needs no per-row split; a float one runs per row under [`RowExact`].
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let m = match self {
            Self::Float(m) => m,
            Self::RowBatched(w) => return row_batched(w, x, w.n()),
        };
        if ROW_EXACT.get() {
            return forward_per_row(m, x);
        }
        m.forward(x)
    }

    /// [`QMatMul::forward`] keeping only the first `rows` outputs (the first
    /// `rows` weight rows). The row-batched kernel computes just those; a
    /// float weight computes the whole product and drops the rest.
    #[cfg(feature = "provider-local-drafters")]
    fn forward_rows(&self, x: &Tensor, rows: usize) -> candle_core::Result<Tensor> {
        if let Self::RowBatched(w) = self {
            return row_batched(w, x, rows.min(w.n()));
        }
        let y = self.forward(x)?;
        if rows >= y.dim(D::Minus1)? {
            Ok(y)
        } else {
            y.narrow(D::Minus1, 0, rows)
        }
    }

    /// [`QMatMul::forward`] keeping only the output columns indexed by `ids`
    /// (the weight rows in `ids`). The row-batched kernel computes just those
    /// rows; a float weight computes the full product and selects `ids`.
    #[cfg(feature = "provider-local-drafters")]
    fn forward_indexed(&self, x: &Tensor, ids: &[u32]) -> candle_core::Result<Tensor> {
        if let Self::RowBatched(w) = self {
            return row_indexed(w, x, ids);
        }
        let y = self.forward(x)?;
        let Some((&_width, lead)) = y.dims().split_last() else {
            candle_core::bail!("matmul: a scalar output");
        };
        if ids.is_empty() {
            let mut shape = lead.to_vec();
            shape.push(0);
            return Tensor::zeros(shape, y.dtype(), y.device());
        }
        let idx = Tensor::from_slice(ids, ids.len(), y.device())?;
        y.index_select(&idx, y.rank() - 1)
    }
}

/// `m.forward(x)` computed one row of `x` at a time.
fn forward_per_row(m: &CandleMatMul, x: &Tensor) -> candle_core::Result<Tensor> {
    let dims = x.dims();
    let Some((&width, lead)) = dims.split_last() else {
        candle_core::bail!("matmul: a scalar input");
    };
    let rows: usize = lead.iter().product();
    if rows <= 1 {
        return m.forward(x);
    }
    let flat = x.reshape((rows, width))?;
    let parts = (0..rows)
        .map(|i| m.forward(&flat.narrow(0, i, 1)?))
        .collect::<candle_core::Result<Vec<_>>>()?;
    let out = Tensor::cat(&parts, 0)?;
    let mut shape = lead.to_vec();
    shape.push(out.dim(1)?);
    out.reshape(shape)
}

/// Run a [`QmmWeight`] projection over flattened `F32` activations and reshape
/// back to `[lead..., out_cols]`.
fn run_row_qmm(
    w: &QmmWeight,
    x: &Tensor,
    out_cols: usize,
    compute: impl FnOnce(&[f32], usize) -> candle_core::Result<Vec<f32>>,
) -> candle_core::Result<Tensor> {
    let dims = x.dims();
    let Some((&width, lead)) = dims.split_last() else {
        candle_core::bail!("matmul: a scalar input");
    };
    if width != w.k() {
        candle_core::bail!("matmul: input shape {dims:?}, weight width {}", w.k());
    }
    let n_rows: usize = lead.iter().product();
    let data = x
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let out = compute(&data, n_rows)?;
    let mut shape = lead.to_vec();
    shape.push(out_cols);
    Tensor::from_vec(out, shape, x.device())
}

/// `x * w^T` over the first `rows` rows of `w`.
fn row_batched(w: &QmmWeight, x: &Tensor, rows: usize) -> candle_core::Result<Tensor> {
    run_row_qmm(w, x, rows, |data, n_rows| {
        w.forward_rows(data, n_rows, rows)
    })
}

/// `x * w^T` over the weight rows indexed by `ids`.
#[cfg(feature = "provider-local-drafters")]
fn row_indexed(w: &QmmWeight, x: &Tensor, ids: &[u32]) -> candle_core::Result<Tensor> {
    run_row_qmm(w, x, ids.len(), |data, n_rows| {
        w.forward_indexed(data, n_rows, ids)
    })
}

/// A matrix weight with its optional bias.
struct Linear {
    w: QMatMul,
    bias: Option<Tensor>,
}

impl Linear {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = self.w.forward(x)?;
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

/// Query, key and value projections of one layer.
enum QkvWeights {
    /// One matmul whose output is `[q | k | v]`.
    Fused(Linear),
    /// Separate projections; K/V exist only on layers that own K/V.
    Split {
        q: Linear,
        /// The key projection and, unless the layer's values are its keys
        /// ([`LayerLayout::v_from_k`]), the value projection.
        kv: Option<(Linear, Option<Linear>)>,
    },
}

/// Attention weights of one layer.
struct AttnWeights {
    qkv: QkvWeights,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    /// Weights of the weightless value-norm (ones), Gemma 4 only.
    v_norm: Option<Tensor>,
    /// `attn_gate`: the sigmoid gate of the attention output computed from the
    /// normed layer input
    /// ([`Behavior::attn_gate_tensor`](super::arch::Behavior)).
    gate: Option<Box<QMatMul>>,
    wo: Linear,
    /// The block-sparse selection's indexer
    /// ([`Behavior::sparse_attention`](super::arch::Behavior)).
    #[cfg(feature = "provider-local-qwen4")]
    indexer: Option<Box<qsa::Indexer>>,
}

/// Multi-head latent attention weights of one layer (Mistral Small 4).
///
/// The query goes through a low-rank pair (`q_a`, a norm, `q_b`); `kv_a`
/// yields the latent and the shared rotary key. `k_b` and `v_b` are the
/// per-head up-projections of the latent, held as f32 because they are used
/// by the absorbed attention one row at a time ([`mla`]).
struct MlaWeights {
    q_a: Linear,
    q_a_norm: Tensor,
    q_b: Linear,
    kv_a: Linear,
    kv_a_norm: Tensor,
    /// `attn_k_b`, `[n_head][kv_lora][nope]`.
    k_b: Vec<f32>,
    /// `attn_v_b`, `[n_head][v_head][kv_lora]`.
    v_b: Vec<f32>,
    wo: Linear,
}

/// Gate and up projections of a dense FFN.
enum GateUp {
    Split {
        gate: QMatMul,
        up: QMatMul,
    },
    /// `up` yields `[gate | up]`, `ff` wide each.
    Fused {
        up: QMatMul,
        ff: usize,
    },
}

/// A gated FFN's three matmul weights: one routed expert, or a shared expert.
pub(crate) struct CpuExpert {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
}

/// The gated activation of an expert: `act(gate) * up`, with the clamp some
/// models train with (the up branch to `[-limit, limit]`, the gate branch from
/// above, before the activation).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Glu {
    act: Act,
    clamp: Option<f32>,
}

impl From<Act> for Glu {
    fn from(act: Act) -> Self {
        Self { act, clamp: None }
    }
}

impl Glu {
    /// `act` with a clamp at `limit` (none when `limit` is not positive).
    fn clamped(act: Act, limit: f32) -> Self {
        Self {
            act,
            clamp: (limit > 0.0).then_some(limit),
        }
    }

    fn apply(self, gate: &Tensor, up: &Tensor) -> candle_core::Result<Tensor> {
        match self.clamp {
            None => activate(gate, self.act)? * up,
            Some(limit) => {
                let limit = f64::from(limit);
                activate(&gate.minimum(limit)?, self.act)? * up.clamp(-limit, limit)?
            }
        }
    }
}

impl CpuExpert {
    /// `down(act(gate x) * up x)` over the rows `x`.
    fn forward(&self, x: &Tensor, glu: impl Into<Glu>) -> candle_core::Result<Tensor> {
        self.down.forward(
            &glu.into()
                .apply(&self.gate.forward(x)?, &self.up.forward(x)?)?,
        )
    }

    /// Run the expert over the rows of `flat` `(t, n_embd)` that `picks`
    /// (token row, routing weight) name, and add each weighted output row to
    /// its token's row of `out` (`t * n_embd` floats).
    fn add_picks(
        &self,
        flat: &Tensor,
        picks: &[(u32, f32)],
        glu: impl Into<Glu>,
        out: &mut [f32],
    ) -> candle_core::Result<()> {
        let n_embd = flat.dim(1)?;
        let ids = Tensor::from_vec(
            picks.iter().map(|&(token, _)| token).collect(),
            picks.len(),
            flat.device(),
        )?;
        let y = self
            .forward(&flat.index_select(&ids, 0)?, glu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (&(token, weight), y) in picks.iter().zip(y.chunks_exact(n_embd)) {
            let at = token as usize * n_embd;
            let Some(dst) = out.get_mut(at..at + n_embd) else {
                candle_core::bail!(
                    "a routed token ({token}) outside the {t} rows",
                    t = out.len() / n_embd
                );
            };
            for (o, &y) in dst.iter_mut().zip(y) {
                *o += y * weight;
            }
        }
        Ok(())
    }
}

/// The routed experts of one MoE layer in host RAM, computed on the CPU for a
/// GPU model (`ExpertPlacement::Host`): the CPU's resident experts, run with
/// the CPU engine's own expert code.
#[cfg(feature = "provider-local-gpu")]
pub(crate) struct HostExperts {
    bank: ExpertBank,
    /// The SwiGLU clamp of the layer's routed experts (0: none).
    clamp: f32,
}

#[cfg(feature = "provider-local-gpu")]
impl HostExperts {
    /// Read every expert of MoE layer `il` from the file at `path` (index
    /// `content`) into RAM; `dequantize` holds the matmul weights as f32
    /// (the exact reference of the tests: a quantized matmul rounds
    /// the activations to Q8_0).
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for a model without experts;
    /// [`CucaError::Provider`] / [`CucaError::Io`] for missing or unreadable
    /// expert tensors.
    pub(crate) fn load(
        content: &gguf::Content,
        hp: &Hparams,
        il: usize,
        dequantize: bool,
    ) -> Result<Self, CucaError> {
        let spec = hp.moe.ok_or_else(|| {
            CucaError::Config(format!(
                "host experts need a mixture-of-experts model; `{}` has no experts",
                hp.arch.name()
            ))
        })?;
        let Ffn::Moe { ff, fused, .. } = LayerLayout::read(hp, il, &hp.layers[il], content)?.ffn
        else {
            return Err(err(format!("layer {il} has no experts")));
        };
        let mut loader = Loader {
            content,
            reader: content.reader(),
            dequantize,
            requantize: false,
        };
        Ok(Self {
            bank: loader.expert_bank(il, spec.n_expert, ff, hp.n_embd, fused, None)?,
            clamp: hp.moe_ext.as_ref().map_or(0.0, |e| e.clamp[il]),
        })
    }

    /// The experts of layer `il` left in the file, behind the RAM tier of
    /// `store` (`ExpertPlacement::Tiered` without a device tier): the CPU
    /// computes the experts a pass needs as it loads them.
    pub(crate) fn tiered(hp: &Hparams, il: usize, store: Arc<ExpertStore<CpuExpert>>) -> Self {
        Self {
            bank: ExpertBank::Tiered { il, store },
            clamp: hp.moe_ext.as_ref().map_or(0.0, |e| e.clamp[il]),
        }
    }

    /// The routed experts' output `[t, n_embd]` (row-major) for the normed
    /// input `rows` and the `routing` of its tokens: every expert runs once
    /// over its own tokens, in ascending expert order, and the weighted
    /// outputs are summed per token, as the CPU engine's MoE layer does.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a failed matmul or an expert a tier cannot
    /// load.
    pub(crate) fn forward(
        &self,
        rows: &[f32],
        t: usize,
        n_embd: usize,
        routing: &Routing,
        act: Act,
    ) -> Result<Vec<f32>, CucaError> {
        let run = || -> candle_core::Result<Vec<f32>> {
            let flat = Tensor::from_slice(rows, (t, n_embd), &Device::Cpu)?;
            expert_sum(
                &self.bank,
                &flat,
                routing,
                Glu::clamped(act, self.clamp),
                t,
                n_embd,
            )
        };
        run().map_err(candle_err)
    }
}

/// The experts of one MoE layer.
enum ExpertBank {
    /// Every expert in RAM (`ExpertPlacement::Resident`).
    Resident(Vec<CpuExpert>),
    /// In the file, behind the RAM tier of the store
    /// (`ExpertPlacement::Tiered`).
    Tiered {
        il: usize,
        store: Arc<ExpertStore<CpuExpert>>,
    },
}

/// The shared expert of a MoE layer: a dense gated FFN every token runs,
/// scaled per token by `sigmoid(gate_inp . x)` (Qwen 3.5 MoE) or, without a
/// gate, added as it is (Mistral Small 4).
struct SharedExpert {
    ffn: CpuExpert,
    /// `ffn_gate_inp_shexp`, `n_embd` floats; `None` for an ungated shared
    /// expert.
    gate_inp: Option<Vec<f32>>,
}

impl SharedExpert {
    /// The shared expert's output for the rows `flat` `(t, n_embd)`.
    ///
    /// The scalar gate is a sequential host dot product per row, so a row's
    /// value never depends on how many rows share the call.
    fn forward(&self, flat: &Tensor, glu: impl Into<Glu>) -> candle_core::Result<Tensor> {
        let (t, n_embd) = flat.dims2()?;
        let y = self.ffn.forward(flat, glu)?;
        let Some(gate_inp) = &self.gate_inp else {
            return Ok(y);
        };
        let rows = flat.flatten_all()?.to_vec1::<f32>()?;
        let gates: Vec<f32> = rows
            .chunks_exact(n_embd)
            .map(|x| {
                let dot: f32 = x.iter().zip(gate_inp).map(|(a, b)| a * b).sum();
                1.0 / (1.0 + (-dot).exp())
            })
            .collect();
        y.broadcast_mul(&Tensor::from_vec(gates, (t, 1), flat.device())?)
    }
}

enum FfnWeights {
    Dense {
        gate_up: GateUp,
        down: QMatMul,
    },
    Moe {
        spec: MoeSpec,
        router: QMatMul,
        experts: ExpertBank,
        shared: Option<SharedExpert>,
        /// The router's scoring function, selection bias and the SwiGLU
        /// clamps ([`Behavior::moe_ext`](super::arch::Behavior)).
        ext: Option<Box<RouterExt>>,
    },
}

/// What a mixture-of-experts layer adds to a softmax top-k router.
struct RouterExt {
    gating: Gating,
    /// Per-expert selection bias (`exp_probs_b`).
    bias: Option<Vec<f32>>,
    /// SwiGLU clamp of the routed experts and of the shared expert (0: none).
    clamp: f32,
    clamp_shared: f32,
}

/// Per-layer-embedding block of one layer (Gemma 4).
struct PleLayer {
    inp_gate: QMatMul,
    proj: QMatMul,
    post_norm: Tensor,
}

/// Gated delta-net weights of one layer: the projections and, in
/// [`DeltaKernel`], the convolution, gate and norm parameters of its
/// recurrence; each cell holds the recurrent state of one sequence slot and
/// its rollback record.
struct DeltaWeights {
    kernel: DeltaKernel,
    /// `attn_qkv` and `attn_gate`: the convolution inputs `[q | k | v]` and
    /// the output gate `z` (one `attn_qkv_gate` matrix or the two).
    qkv_gate: merged::Pair,
    /// `ssm_beta` and `ssm_alpha`: the write strength and decay logits.
    beta_alpha: merged::Pair,
    /// `ssm_out`.
    out: QMatMul,
    /// One cell per state slot, each behind a mutex because a layer runs on a
    /// shared `&Transformer`; only the engine thread ever locks them.
    cells: Vec<Mutex<DeltaCell>>,
}

/// What mixes the tokens of one layer. The delta-net weights are boxed: they
/// are much larger than an attention layer's handles.
enum Mixer {
    Attention(Box<AttnWeights>),
    Mla(Box<MlaWeights>),
    Delta(Box<DeltaWeights>),
    /// Latent attention with compressed rows (hyper-connection models).
    #[cfg(feature = "provider-local-deepseek41")]
    Csa(Box<hyper::CsaWeights>),
}

/// Weights of one transformer block.
struct LayerWeights {
    /// The pre-attention norm; `None` when the architecture has no pre-norms.
    attn_norm: Option<Tensor>,
    mixer: Mixer,
    post_attn_norm: Option<Tensor>,
    /// The norm in front of the FFN; `None` when the architecture has no
    /// pre-norms.
    ffn_norm: Option<Tensor>,
    ffn: FfnWeights,
    /// The norms and scales around the dense and routed branches of a
    /// dual-branch mixture-of-experts layer (Gemma 4 26B-A4B).
    dual: Option<Box<DualFfn>>,
    post_ffw_norm: Option<Tensor>,
    ple: Option<PleLayer>,
    out_scale: Option<f64>,
    /// The layer's hyper-connection sites.
    #[cfg(feature = "provider-local-deepseek41")]
    hc: Option<Box<hyper::HcLayer>>,
    /// The layer's gated residual sites
    /// ([`Behavior::gated_residual`](super::arch::Behavior)).
    #[cfg(feature = "provider-local-qwen4")]
    gated: Option<Box<gated::Layer>>,
    /// The n-gram embedding the layer adds before its block
    /// ([`Behavior::ngram_embd`](super::arch::Behavior)).
    #[cfg(feature = "provider-local-qwen4")]
    ngram: Option<Box<ngram::NgramLayer>>,
}

/// The weights a [`Behavior::dual_branch_moe`](super::arch::Behavior) layer
/// adds around its dense FFN (`FfnWeights::Moe::shared`) and routed experts.
struct DualFfn {
    /// `pre_ffw_norm_2`: in front of the routed experts.
    pre_moe: Tensor,
    /// `post_ffw_norm_1`: behind the dense branch.
    post_dense: Tensor,
    /// `post_ffw_norm_2`: behind the routed branch.
    post_moe: Tensor,
    /// `ffn_gate_inp.scale`: the router input's per-channel scale.
    router_scale: Tensor,
    /// Unit weights of the router's scale-less RMSNorm.
    ones: Tensor,
    /// `ffn_down_exps.scale`: each expert's multiplier on its routing weight.
    expert_scale: Vec<f32>,
}

/// Model-level per-layer-embedding weights (Gemma 4).
struct PleWeights {
    table: RowTable,
    proj: QMatMul,
    proj_norm: Tensor,
}

/// RoPE cos/sin tensors of shape `(positions, n_dims / 2)`.
struct RopeTable {
    cos: Tensor,
    sin: Tensor,
}

/// What turns the residual stream into the rows the LM head reads.
enum FinalNorm {
    /// `output_norm`.
    Rms(Tensor),
    /// The head site of a gated-residual model (`output_hc_*`).
    #[cfg(feature = "provider-local-qwen4")]
    Gated(gated::Site),
    /// A stage that ends before the last layer: no head.
    #[cfg(feature = "provider-local-qwen4")]
    Absent,
}

/// The key and value tensors of one contiguous K/V cache: the in-trunk
/// prediction head's own (see `head`); the trunk's is paged.
type KvPair = (Tensor, Tensor);

/// What [`Transformer::trunk`] returns: the residual stream after the last
/// layer, Gemma 4's per-layer inputs, and per sequence the rows
/// [`Hidden::Layers`] captured.
type TrunkOut = (Tensor, Option<Tensor>, Vec<Vec<Vec<f32>>>);

/// The K and V data of one K/V-owning layer: `[n_blocks][n_kv_head]
/// [BLOCK_SIZE][head_dim]` floats each, indexed by the block ids of the
/// layer's group.
struct KvData {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// The paged K/V cache of one K/V-owning layer. A layer runs on a shared
/// `&Transformer`, so the data sits behind a lock that only the engine thread
/// ever takes; a drafter holds a handle (`Arc`) to read the target's data.
pub(crate) struct KvLayer {
    data: Mutex<KvData>,
    shape: PoolShape,
}

impl KvLayer {
    /// An empty pool of `blocks` blocks for the K/V-owning layer `spec`.
    fn zeros(spec: &LayerSpec, blocks: usize) -> Arc<Self> {
        let floats = blocks * spec.n_kv_head * BLOCK_SIZE * spec.head_dim;
        Arc::new(Self {
            data: Mutex::new(KvData {
                k: vec![0.0; floats],
                // A latent cache holds the value inside the key row.
                v: if spec.mla.is_some() || spec.kv_is_value {
                    Vec::new()
                } else {
                    vec![0.0; floats]
                },
            }),
            shape: PoolShape {
                n_head: spec.n_head,
                n_kv_head: spec.n_kv_head,
                head_dim: spec.head_dim,
            },
        })
    }

    /// An empty pool of `blocks` blocks of compressed rows of `width` floats.
    #[cfg(any(
        feature = "provider-local-deepseek41",
        feature = "provider-local-qwen4"
    ))]
    fn compressed(width: usize, blocks: usize) -> Arc<Self> {
        Arc::new(Self {
            data: Mutex::new(KvData {
                k: vec![0.0; blocks * BLOCK_SIZE * width],
                v: Vec::new(),
            }),
            shape: PoolShape {
                n_head: 1,
                n_kv_head: 1,
                head_dim: width,
            },
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, KvData> {
        self.data.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Reads tensors from the GGUF file, checking each against its expected shape.
struct Loader<'a> {
    content: &'a gguf::Content,
    reader: gguf::TensorReader<'a>,
    /// Hold matmul weights as dequantized f32 instead of quantized (test
    /// reference only: a quantized matmul rounds activations to Q8_0).
    dequantize: bool,
    /// Store float matrices (columns a multiple of 32) as Q8_0 (a drafter's:
    /// it only proposes tokens, so its rounding cannot change the output, and
    /// a quarter of the bytes are read per step).
    requantize: bool,
}

impl Loader<'_> {
    fn has(&self, tensor_name: &str) -> bool {
        self.content.tensor_infos.contains_key(tensor_name)
    }

    /// Tensor `tensor_name` as the file stores it: its type and its bytes,
    /// after checking the shape.
    fn raw(
        &mut self,
        tensor_name: &str,
        shape: &[usize],
    ) -> Result<(GgufType, Vec<u8>), CucaError> {
        let info = tensor_info(self.content, tensor_name)?;
        if info.shape.dims() != shape {
            return Err(err(format!(
                "tensor `{tensor_name}`: expected shape {shape:?}, found {:?}",
                info.shape.dims()
            )));
        }
        let bytes = self
            .reader
            .bytes(tensor_name)
            .map_err(|e| err(format!("tensor `{tensor_name}`: {e}")))?;
        Ok((info.dtype, bytes))
    }

    fn matmul(&mut self, tensor_name: &str, shape: &[usize]) -> Result<QMatMul, CucaError> {
        let (dtype, bytes) = self.raw(tensor_name, shape)?;
        self.to_matmul(dtype, Arc::from(bytes), shape, tensor_name)
    }

    /// The matmul weight over `bytes`, a `shape` tensor of type `dtype`.
    fn to_matmul(
        &self,
        dtype: GgufType,
        bytes: Arc<[u8]>,
        shape: &[usize],
        tensor_name: &str,
    ) -> Result<QMatMul, CucaError> {
        let float = matches!(
            dtype,
            GgufType::Ggml(GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::F32)
        );
        let matmul = match shape {
            &[rows, cols] if !self.dequantize && self.requantize && float && cols % 32 == 0 => {
                q8_0_matmul(dtype, &bytes, rows, cols)
            }
            _ => matmul_from_bytes(dtype, bytes, shape, self.dequantize),
        };
        matmul.map_err(|e| err(format!("tensor `{tensor_name}`: {e}")))
    }

    /// A matrix weight plus its bias when `bias` is set.
    fn linear(
        &mut self,
        il: usize,
        part: &str,
        shape: [usize; 2],
        bias: bool,
    ) -> Result<Linear, CucaError> {
        Ok(Linear {
            w: self.matmul(&name::blk(il, part), &shape)?,
            bias: if bias {
                Some(self.vector(&name::blk_bias(il, part), shape[0])?)
            } else {
                None
            },
        })
    }

    fn vector(&mut self, tensor_name: &str, len: usize) -> Result<Tensor, CucaError> {
        let values = self.floats(tensor_name, &[len])?;
        Tensor::from_vec(values, len, &Device::Cpu)
            .map_err(|e| err(format!("tensor `{tensor_name}`: {e}")))
    }

    /// The values of the (float or quantized) tensor `tensor_name`, whose
    /// shape must be `shape`, as row-major f32.
    fn floats(&mut self, tensor_name: &str, shape: &[usize]) -> Result<Vec<f32>, CucaError> {
        let (dtype, bytes) = self.raw(tensor_name, shape)?;
        dequantize_bytes(dtype, &bytes, shape)
            .map_err(|e| err(format!("tensor `{tensor_name}`: {e}")))
    }

    fn opt_vector(
        &mut self,
        present: bool,
        tensor_name: &str,
        len: usize,
    ) -> Result<Option<Tensor>, CucaError> {
        present.then(|| self.vector(tensor_name, len)).transpose()
    }

    fn scalar(&mut self, tensor_name: &str) -> Result<f64, CucaError> {
        let value = self
            .vector(tensor_name, 1)?
            .to_vec1::<f32>()
            .map_err(|e| err(format!("tensor `{tensor_name}`: {e}")))?
            .first()
            .copied()
            .ok_or_else(|| err(format!("tensor `{tensor_name}`: empty")))?;
        Ok(f64::from(value))
    }

    /// The `[n_expert, rows, cols]` expert tensor `tensor_name`, split into
    /// one quantized `[rows, cols]` matmul weight per expert.
    fn experts(
        &mut self,
        tensor_name: &str,
        n_expert: usize,
        rows: usize,
        cols: usize,
    ) -> Result<Vec<QMatMul>, CucaError> {
        let slice = ExpertSlice::read(self.content, tensor_name, n_expert, rows, cols)?;
        let [weights] = self.expert_weights(tensor_name, n_expert, [slice])?;
        Ok(weights)
    }

    /// The fused `[n_expert, 2 * ff, cols]` gate/up expert tensor
    /// `tensor_name`, split into one quantized `[ff, cols]` gate and one up
    /// matmul weight per expert.
    fn fused_experts(
        &mut self,
        tensor_name: &str,
        n_expert: usize,
        ff: usize,
        cols: usize,
    ) -> Result<(Vec<QMatMul>, Vec<QMatMul>), CucaError> {
        let (gate, up) = ExpertSlice::read_fused(self.content, tensor_name, n_expert, ff, cols)?;
        let [gates, ups] = self.expert_weights(tensor_name, n_expert, [gate, up])?;
        Ok((gates, ups))
    }

    /// Read the matrices `parts` of the expert tensor `tensor_name` (one
    /// stride apart per expert, `parts[0]` first in the file) in one pass
    /// and build one matmul weight per expert for each of them.
    fn expert_weights<const N: usize>(
        &mut self,
        tensor_name: &str,
        n_expert: usize,
        parts: [ExpertSlice; N],
    ) -> Result<[Vec<QMatMul>; N], CucaError> {
        let mut out: [Vec<QMatMul>; N] = std::array::from_fn(|_| Vec::with_capacity(n_expert));
        let Some(first) = parts.first() else {
            return Ok(out);
        };
        let mut raw = vec![0u8; n_expert * first.stride];
        self.reader
            .read_at(first.file(), first.offset(0), &mut raw)
            .map_err(|e| err(format!("tensor `{tensor_name}`: {e}")))?;
        for chunk in raw.chunks_exact(first.stride.max(1)) {
            for (part, weights) in parts.iter().zip(&mut out) {
                let at = (part.offset(0) - first.offset(0)) as usize;
                let bytes = &chunk[at..at + part.file_bytes];
                weights.push(self.to_matmul(
                    part.dtype,
                    Arc::from(bytes),
                    &[part.rows, part.cols],
                    tensor_name,
                )?);
            }
        }
        Ok(out)
    }

    /// The experts of MoE layer `il` (FFN width `ff`): every expert read and
    /// split now, or, with `tiers`, left in the file for the store to load.
    /// `fused` when gate and up share one tensor.
    fn expert_bank(
        &mut self,
        il: usize,
        n_expert: usize,
        ff: usize,
        n_embd: usize,
        fused: bool,
        tiers: Option<&Arc<ExpertStore<CpuExpert>>>,
    ) -> Result<ExpertBank, CucaError> {
        if let Some(store) = tiers {
            return Ok(ExpertBank::Tiered {
                il,
                store: Arc::clone(store),
            });
        }
        let blk = |part: &str| name::blk(il, part);
        let (gate, up) = if fused {
            self.fused_experts(&blk(name::FFN_GATE_UP_EXPS), n_expert, ff, n_embd)?
        } else {
            (
                self.experts(&blk(name::FFN_GATE_EXPS), n_expert, ff, n_embd)?,
                self.experts(&blk(name::FFN_UP_EXPS), n_expert, ff, n_embd)?,
            )
        };
        let down = self.experts(&blk(name::FFN_DOWN_EXPS), n_expert, n_embd, ff)?;
        Ok(ExpertBank::Resident(
            gate.into_iter()
                .zip(up)
                .zip(down)
                .map(|((gate, up), down)| CpuExpert { gate, up, down })
                .collect(),
        ))
    }
}

/// The values of a tensor of type `dtype` and shape `shape` as row-major f32,
/// decoded row by row ([`dequant_row`]; a row is the last dimension).
fn dequantize_bytes(dtype: GgufType, bytes: &[u8], shape: &[usize]) -> Result<Vec<f32>, CucaError> {
    let cols = shape.last().copied().unwrap_or(1);
    let Some(row_bytes) = dtype.byte_len(cols).filter(|&b| b > 0) else {
        return Err(err(format!(
            "a row of {cols} values is not a whole number of {} blocks",
            dtype.name()
        )));
    };
    let mut out = vec![0f32; shape.iter().product()];
    for (src, dst) in bytes
        .chunks_exact(row_bytes)
        .zip(out.chunks_exact_mut(cols))
    {
        dequant_row(dtype, src, 1.0, dst)?;
    }
    Ok(out)
}

/// The matmul weight over `bytes`, a `shape` tensor of type `dtype`: the
/// row-batched kernel over the blocks as stored for a quantized dtype, an f32
/// matrix for a float dtype or with `dequantize` (the exact reference of the
/// tests).
fn matmul_from_bytes(
    dtype: GgufType,
    bytes: Arc<[u8]>,
    shape: &[usize],
    dequantize: bool,
) -> candle_core::Result<QMatMul> {
    let float = matches!(
        dtype,
        GgufType::Ggml(GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::F32)
    );
    if float || dequantize {
        let values = dequantize_bytes(dtype, &bytes, shape)
            .map_err(|e| candle_core::Error::msg(e.to_string()))?;
        return Tensor::from_vec(values, shape, &Device::Cpu).map(QMatMul::tensor);
    }
    let &[rows, cols] = shape else {
        candle_core::bail!(
            "a {} tensor of shape {shape:?} is not a matrix",
            dtype.name()
        );
    };
    QmmWeight::from_raw(dtype, bytes, rows, cols)
        .map(QMatMul::RowBatched)
        .ok_or_else(|| {
            candle_core::Error::msg(format!(
                "a {} matrix of {rows} x {cols} is not a type the row-batched kernel serves, or does not fit its bytes",
                dtype.name()
            ))
        })
}

/// The float matrix `bytes` (`rows` x `cols`, `cols` a multiple of 32) as a
/// Q8_0 weight of the row-batched kernel: a drafter's matrices, which only
/// propose tokens, so a quarter of the bytes are read per step.
fn q8_0_matmul(
    dtype: GgufType,
    bytes: &[u8],
    rows: usize,
    cols: usize,
) -> candle_core::Result<QMatMul> {
    let values = dequantize_bytes(dtype, bytes, &[rows, cols])
        .map_err(|e| candle_core::Error::msg(e.to_string()))?;
    let dense = Tensor::from_vec(values, (rows, cols), &Device::Cpu)?;
    let q = QTensor::quantize(&dense, GgmlDType::Q8_0)?;
    let data: Arc<[u8]> = Arc::from(&*q.data()?);
    QmmWeight::from_raw(GgmlDType::Q8_0, data, rows, cols)
        .map(QMatMul::RowBatched)
        .ok_or_else(|| candle_core::Error::msg("a Q8_0 copy does not fit the kernel"))
}

/// Build one expert of `layer` from its three matrices' file bytes, as the
/// resident loader builds it (`Loader::to_matmul` without the test modes).
fn build_cpu_expert(
    layer: &LayerExperts,
    gate: &[u8],
    up: &[u8],
    down: &[u8],
) -> Result<CpuExpert, CucaError> {
    let one = |slice: &ExpertSlice, bytes: &[u8], part: &str| {
        matmul_from_bytes(
            slice.dtype,
            Arc::from(bytes),
            &[slice.rows, slice.cols],
            false,
        )
        .map_err(|e| err(format!("tensor `{}`: {e}", name::blk(layer.il, part))))
    };
    Ok(CpuExpert {
        gate: one(&layer.gate, gate, name::FFN_GATE_EXPS)?,
        up: one(&layer.up, up, name::FFN_UP_EXPS)?,
        down: one(&layer.down, down, name::FFN_DOWN_EXPS)?,
    })
}

/// The expert store of a tiered model (`ExpertPlacement::Tiered`): the
/// experts of every MoE layer in `layer_range` located in the file, the RAM
/// tier sized by `tiers`, warmed from `tiers.warm_from`.
///
/// # Errors
///
/// [`CucaError::Config`] for a model without experts, a RAM budget below
/// `n_used` experts per layer or heat of another shape; the loader's errors
/// for unreadable expert tensors.
pub(crate) fn open_expert_store(
    content: &gguf::Content,
    hp: &Hparams,
    tiers: &ExpertTiers,
    layer_range: std::ops::Range<usize>,
    shared: Option<Arc<TierShared>>,
) -> Result<Arc<ExpertStore<CpuExpert>>, CucaError> {
    let spec = hp.moe.ok_or_else(|| {
        CucaError::Config(format!(
            "expert tiers need a mixture-of-experts model; `{}` has no experts",
            hp.arch.name()
        ))
    })?;
    let mut layers = Vec::new();
    for (il, ls) in hp
        .layers
        .iter()
        .enumerate()
        .skip(layer_range.start)
        .take(layer_range.len())
    {
        if let Ffn::Moe { ff, fused, .. } = LayerLayout::read(hp, il, ls, content)?.ffn {
            let slice = |part: &str, rows, cols| {
                ExpertSlice::read(content, &name::blk(il, part), spec.n_expert, rows, cols)
            };
            let (gate, up) = if fused {
                ExpertSlice::read_fused(
                    content,
                    &name::blk(il, name::FFN_GATE_UP_EXPS),
                    spec.n_expert,
                    ff,
                    hp.n_embd,
                )?
            } else {
                (
                    slice(name::FFN_GATE_EXPS, ff, hp.n_embd)?,
                    slice(name::FFN_UP_EXPS, ff, hp.n_embd)?,
                )
            };
            let down = slice(name::FFN_DOWN_EXPS, hp.n_embd, ff)?;
            layers.push(LayerExperts {
                il,
                gate,
                up,
                down,
                stored_bytes: gate.file_bytes + up.file_bytes + down.file_bytes,
            });
        }
    }
    let shared = shared.unwrap_or_else(|| Arc::new(TierShared::new(hp.n_layer, spec.n_expert)));
    if let Some(heat) = &tiers.warm_from {
        shared.check(heat)?;
    }
    let build: Arc<BuildFn<CpuExpert>> = Arc::new(build_cpu_expert);
    let files: Vec<&Path> = content.files().iter().map(|f| f.path.as_path()).collect();
    let store = ExpertStore::open(
        &files,
        hp.n_layer,
        layers,
        spec.n_expert,
        spec.n_used,
        tiers.ram_bytes,
        false,
        tiers.loader_threads,
        build,
        Arc::clone(&shared),
    )?;
    if let Some(heat) = &tiers.warm_from {
        shared.seed(heat);
        store.warm(heat, 0, store.ram_slots())?;
    }
    Ok(Arc::new(store))
}

/// Most rows of one `Want::All` call whose intermediate positions a hybrid
/// model can still roll back to (one verification round of a drafter: the
/// pending token and up to sixteen drafts). A longer call leaves only its end
/// position restorable.
pub(crate) const MAX_VERIFY_ROWS: usize = 17;

/// What a hybrid model keeps for one sequence slot besides its K/V: where
/// the recurrent state sits and which earlier positions it can return to. The
/// recurrent state is not positional, so a position needs a snapshot. See
/// [`Transformer::rewind`].
#[derive(Debug, Default)]
struct Slot {
    /// The position the slot's state sits at: where the next forward call for
    /// the slot must start. An attention-only model reads every position
    /// from the block tables and keeps no slots.
    len: usize,
    /// First position and row count of the slot's last forward call that
    /// recorded its rows (`Want::All` over `2..=MAX_VERIFY_ROWS` rows), until
    /// the slot's next forward call: positions `first..first + rows` can be
    /// rebuilt.
    verify: Option<(usize, usize)>,
}

/// A loaded model with its K/V cache and, for hybrid models, its recurrent
/// state.
pub(crate) struct Transformer {
    hp: Hparams,
    context_length: usize,
    #[cfg(any(
        feature = "provider-local-drafters",
        all(
            test,
            feature = "provider-local-convert",
            feature = "provider-local-deepseek41"
        )
    ))]
    vocab: usize,
    /// Sorted, deduplicated token ids suppressed during decoding
    /// (`tokenizer.ggml.suppress_tokens`).
    #[cfg(feature = "provider-local-drafters")]
    suppressed: Vec<u32>,
    /// Token embedding table; `None` on a drafter, whose input is a hidden
    /// state, and on a stage that starts after layer 0.
    embed: Option<TokenEmbedding>,
    ple: Option<PleWeights>,
    /// The layers of the range `first..end` the model holds: `layers[i]` is
    /// layer `first + i`.
    layers: Vec<LayerWeights>,
    /// The first layer the model runs; `0` unless it is a later stage.
    first: usize,
    /// One past the last layer it runs; `n_layer` unless it is an earlier
    /// stage.
    end: usize,
    final_norm: FinalNorm,
    /// `None` on a stage that ends before the last layer: its layers hand
    /// their output to the stage that holds the head.
    lm_head: Option<QMatMul>,
    /// Drafter projections between the target's hidden width and its own.
    #[cfg(feature = "provider-local-drafters")]
    nextn: Option<Nextn>,
    ropes: Vec<RopeTable>,
    /// The paged K/V of every layer that owns K/V in the range, and of the
    /// layers before it that the range reads ([`Part::mirror`]), indexed by
    /// layer (`None` for the others).
    kv: Vec<Option<Arc<KvLayer>>>,
    /// The hyper-connection path's state: compressed-row pools, rotary
    /// tables, compressor state ([`Behavior::hyper_connections`](super::arch::Behavior)).
    #[cfg(feature = "provider-local-deepseek41")]
    hyper: Option<hyper::HyperModel>,
    /// The index rows of every sparse-attention layer of the range
    /// ([`Behavior::sparse_attention`](super::arch::Behavior)), indexed by
    /// layer.
    #[cfg(feature = "provider-local-qwen4")]
    index: Vec<Option<Arc<KvLayer>>>,
    /// Host copies of the rotary tables, for the indexer of a model with
    /// sparse attention (empty otherwise).
    #[cfg(feature = "provider-local-qwen4")]
    host_ropes: Vec<CosSin>,
    /// The n-gram embedding's table, when the range holds its layer.
    table: Option<Arc<dyn RowSource>>,
    layout: KvLayout,
    /// One state slot per sequence the model can run at once (hybrid models
    /// only; empty otherwise).
    slots: Vec<Slot>,
    #[cfg(test)]
    solo: Solo,
    /// The tokens of the implicit sequence (engram history).
    #[cfg(test)]
    solo_ids: Vec<u32>,
    /// Whether any layer is a delta-net layer (has a recurrent state).
    hybrid: bool,
    /// Counters and heat of the expert tiers (`ExpertPlacement::Tiered`).
    tiers: Option<Arc<TierShared>>,
    /// K/V-owning layers of the range whose new rows a later stage reads
    /// (Gemma 4's shared-K/V layers): [`Transformer::forward_stage`] returns
    /// them.
    export: Vec<usize>,
    /// The layers before the range whose rows the previous stage sends and a
    /// later one reads ([`passes`]): forwarded unchanged.
    passes: Vec<usize>,
}

/// Which hidden-state rows a forward pass returns next to the logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(feature = "provider-local-drafters"),
    expect(dead_code, reason = "only drafters ask for hidden rows")
)]
pub(crate) enum Hidden {
    None,
    /// The final-norm output the LM head reads, one row of `n_embd` floats
    /// per row of logits [`Want`] selects.
    PostNorm,
    /// The final-norm output of every row of the call, whatever `want`
    /// selects (the multi-token-prediction head reads one per position,
    /// prompt positions included): `tokens * n_embd` floats. With
    /// `Want::None` the LM head is skipped, only the norm runs. The logits
    /// `want` selects are bit-equal to what `PostNorm` returns.
    PostNormAll,
    /// The residual stream after each decoder layer of the set, for every row
    /// of the call, whatever `want` selects: row `r` of the result holds the
    /// layers' `n_embd`-wide outputs one after the other in ascending layer
    /// order (`set.len() * n_embd` floats per row, `tokens * set.len() *
    /// n_embd` in all). Nothing else changes: the logits `want` selects are
    /// bit-equal to what `PostNorm` computes, and with `Want::None` the final
    /// norm and the LM head are skipped altogether. A block-diffusion drafter
    /// reads these rows (`dflash`).
    ///
    /// For a hyper-connection model a layer's row is the mean over the
    /// residual streams of what enters the layer (after its Engram lookup),
    /// the rows a multi-token drafter of that model reads. For a
    /// gated-residual model (`qwen4exp`) layer `l`'s row is layer `l + 1`'s
    /// block input, its attention site's mixed row (after its n-gram term),
    /// the rows DFlash 2 reads: the last layer has none.
    Layers(LayerSet),
    /// The residual stream entering the final norm (or the head site of a
    /// gated-residual model), every row of the call: `tokens *
    /// stream_width()` floats. It changes nothing else: the logits `want`
    /// selects are bit-equal to what `PostNorm` computes. The in-trunk head of
    /// a gated-residual model reads these rows.
    Residual,
}

/// A set of decoder layer indices (at most 128 layers), for
/// [`Hidden::Layers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayerSet(u128);

impl LayerSet {
    /// The set of `layers`; `None` when an index does not fit (`>= 128`).
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn new(layers: impl IntoIterator<Item = usize>) -> Option<Self> {
        let mut bits = 0u128;
        for il in layers {
            if il >= u128::BITS as usize {
                return None;
            }
            bits |= 1u128 << il;
        }
        Some(Self(bits))
    }

    /// Whether layer `il` is in the set.
    pub(crate) fn contains(self, il: usize) -> bool {
        il < u128::BITS as usize && (self.0 >> il) & 1 == 1
    }

    /// Number of layers in the set.
    #[cfg(any(
        feature = "provider-local-gpu",
        all(test, feature = "provider-local-drafters")
    ))]
    pub(crate) fn len(self) -> usize {
        self.0.count_ones() as usize
    }
}

/// What a forward pass returns.
#[derive(Default)]
pub(crate) struct Forward {
    pub(crate) logits: Option<Vec<f32>>,
    pub(crate) hidden: Option<Vec<f32>>,
    /// The greedy choice of every logits row in place of `logits`, for a
    /// sequence that asked for choices only ([`SeqRows::greedy`]): the
    /// lowest token id among the row's maxima (a NaN never wins), the ids
    /// `tokenizer.ggml.suppress_tokens` names excluded, id 0 for a row with
    /// nothing above `-inf`: [`greedy`](crate::provider::local::sampler::greedy)
    /// after `mask_suppressed`.
    ///
    /// [`SeqRows::greedy`]: super::SeqRows::greedy
    pub(crate) picks: Option<Vec<u32>>,
}

/// The target's paged K/V a drafter attends to: the pools of the last
/// sliding-window layer's source and of the last full-attention layer's
/// source (the layers Gemma 4's shared-K/V layers read) with the block table
/// of the sequence being drafted for. The pools are shared handles, so the
/// target's later writes are visible without copying; the tables are copies:
/// take a fresh one per draft.
pub(crate) struct ExtKv {
    sliding: (Arc<KvLayer>, BlockTable),
    full: (Arc<KvLayer>, BlockTable),
}

/// Where one attention call finds its keys and values.
#[derive(Clone, Copy)]
enum KvAccess<'a> {
    /// One contiguous cache (the in-trunk prediction head's): the call's
    /// rows fill the slots `start..`, which are not RoPE positions.
    #[cfg(feature = "provider-local-drafters")]
    Slab(&'a KvPair),
    /// A paged layer cache: position `p` is row `p % BLOCK_SIZE` of block
    /// `table[p / BLOCK_SIZE]`.
    Paged {
        layer: &'a KvLayer,
        /// The layer owns the cache: the call stores its own keys and
        /// values first (a shared-K/V layer or a drafter layer only reads).
        write: bool,
        table: &'a [u32],
        /// A drafter layer's single query reads exactly this many positions
        /// of the target's cache; the trunk's row `i` reads up to itself.
        read_len: Option<usize>,
    },
}

/// One attention call: the rows one sequence contributes and the K/V storage it
/// uses. The trunk runs a layer at `rope_start == start` over the paged cache;
/// the multi-token-prediction head (see `head`) runs its block over its own
/// cache, whose slots are not RoPE positions.
#[derive(Clone, Copy)]
struct AttnCall<'a> {
    spec: &'a LayerSpec,
    /// Row of the call's first row among the rows of the whole forward step
    /// (the rows of several sequences are concatenated).
    offset: usize,
    /// Cache index of the first row: the call's `t` rows fill `start..`.
    start: usize,
    /// RoPE position of the first row (the rows are consecutive positions).
    rope_start: usize,
    t: usize,
    kv: KvAccess<'a>,
    /// The index rows of a sparse-attention layer.
    #[cfg(feature = "provider-local-qwen4")]
    index: Option<qsa::IndexAccess<'a>>,
}

/// What a stage's layers start from: the embedded tokens of the stage that
/// starts at layer 0, or the previous stage's output.
enum Entry {
    Embedded {
        embeddings: Vec<f32>,
        /// The per-layer-embedding token rows, before they merge with the
        /// projected embeddings.
        per_layer: Option<Vec<f32>>,
    },
    Carried(Carry),
}

/// One sequence's share of a forward step: its rows are `offset..offset + t`
/// of the step's concatenated rows.
struct Seg<'a> {
    start: usize,
    offset: usize,
    t: usize,
    tables: &'a [BlockTable],
    /// The state slot (hybrid models).
    slot: usize,
    /// A delta-net layer keeps what cache rollback needs from this call (see
    /// [`Transformer::rewind`]).
    record: bool,
    want: Want,
    hidden: Hidden,
    /// The tokens of the rows.
    #[cfg_attr(
        not(any(
            feature = "provider-local-deepseek41",
            feature = "provider-local-qwen4"
        )),
        expect(dead_code, reason = "read only by the Engram and n-gram lookups")
    )]
    tokens: &'a [u32],
    /// The sequence's tokens before `start`.
    #[cfg_attr(
        not(any(
            feature = "provider-local-deepseek41",
            feature = "provider-local-qwen4"
        )),
        expect(dead_code, reason = "read only by the Engram and n-gram lookups")
    )]
    history: &'a [u32],
}

/// A drafter's input and output projections: `pre` maps the concatenation of
/// the target's hidden state and the next token's embedding (`2 * n_embd_out`
/// wide) to the drafter width; `post` maps the drafter's output back to the
/// target's hidden width.
#[cfg(feature = "provider-local-drafters")]
struct Nextn {
    pre: QMatMul,
    post: QMatMul,
}

impl Transformer {
    /// [`Transformer::load_placed`] with every expert resident (tests).
    #[cfg(test)]
    pub(crate) fn load(content: &gguf::Content, context_length: usize) -> Result<Self, CucaError> {
        Self::load_placed(
            content,
            context_length,
            &ExpertPlacement::Resident,
            &Sizing::single(context_length),
            &EngramCache::default(),
        )
    }

    /// Load the model from the GGUF file at `path`, whose index `content`
    /// was read already, with a K/V cache for `context_length` positions and
    /// the experts of a mixture-of-experts model placed as `experts` says;
    /// `sizing` says how many sequences the pools and the recurrent-state
    /// slots serve.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] when `context_length` is zero or above the
    /// checkpoint maximum, or for tiered placement on a model without
    /// experts or with budgets below what the model needs;
    /// [`CucaError::Provider`] for unsupported or malformed checkpoints;
    /// [`CucaError::Io`] when the file cannot be read.
    pub(crate) fn load_placed(
        content: &gguf::Content,
        context_length: usize,
        experts: &ExpertPlacement,
        sizing: &Sizing,
        engram: &EngramCache,
    ) -> Result<Self, CucaError> {
        Self::load_with(
            content,
            context_length,
            false,
            false,
            experts,
            sizing,
            engram,
            None,
        )
    }

    /// Load only the layers `part.range` of the model, with the experts of
    /// those layers placed as `experts` says: a stage of a model that runs on
    /// several engines (layer offload, layer stages). The embeddings load
    /// only for a range that starts at layer 0, the final norm and the LM
    /// head only for one that ends at the last layer. `dequantize` holds
    /// every matmul weight as f32 (tests).
    ///
    /// # Errors
    ///
    /// As [`Transformer::load_placed`], plus [`CucaError::Provider`] for a
    /// range that is empty or ends past the last layer.
    #[cfg(any(feature = "provider-local-gpu", feature = "provider-local-distributed"))]
    pub(crate) fn load_range(
        content: &gguf::Content,
        context_length: usize,
        experts: &ExpertPlacement,
        sizing: &Sizing,
        part: &Part,
        dequantize: bool,
    ) -> Result<Self, CucaError> {
        Self::load_with(
            content,
            context_length,
            dequantize,
            false,
            experts,
            sizing,
            &EngramCache::default(),
            Some(part),
        )
    }

    /// Load a multi-token-prediction drafter (`gemma4-assistant`): its
    /// layers own no K/V and read the target's cache through
    /// [`Transformer::draft`].
    ///
    /// # Errors
    ///
    /// As [`Transformer::load_placed`], plus [`CucaError::Provider`] when the file
    /// is not a drafter architecture.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn load_drafter(
        content: &gguf::Content,
        context_length: usize,
    ) -> Result<Self, CucaError> {
        Self::load_with(
            content,
            context_length,
            false,
            true,
            &ExpertPlacement::Resident,
            &Sizing::single(context_length),
            &EngramCache::default(),
            None,
        )
    }

    /// [`Transformer::load`] with every matmul weight dequantized to f32: the
    /// exact-arithmetic reference the GPU engine is compared against.
    #[cfg(test)]
    pub(crate) fn load_dequantized(
        content: &gguf::Content,
        context_length: usize,
    ) -> Result<Self, CucaError> {
        Self::load_with(
            content,
            context_length,
            true,
            false,
            &ExpertPlacement::Resident,
            &Sizing::single(context_length),
            &EngramCache::default(),
            None,
        )
    }

    /// Vocabulary size.
    #[cfg(any(
        feature = "provider-local-drafters",
        all(
            test,
            feature = "provider-local-convert",
            feature = "provider-local-deepseek41"
        )
    ))]
    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }

    /// Sorted, deduplicated token ids suppressed during decoding
    /// (`tokenizer.ggml.suppress_tokens`).
    #[cfg(feature = "provider-local-drafters")]
    pub(super) fn suppressed(&self) -> &[u32] {
        &self.suppressed
    }

    /// Counters and heat of the expert tiers; `None` unless the model loaded
    /// with `ExpertPlacement::Tiered`.
    pub(crate) fn expert_tiers(&self) -> Option<Arc<TierShared>> {
        self.tiers.clone()
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the file, the placement, the sizing, the Engram cache and the test modes are independent inputs"
    )]
    fn load_with(
        content: &gguf::Content,
        context_length: usize,
        dequantize: bool,
        drafter: bool,
        experts: &ExpertPlacement,
        sizing: &Sizing,
        engram: &EngramCache,
        part: Option<&Part>,
    ) -> Result<Self, CucaError> {
        let hp = read_hparams(content)?;
        match (drafter, hp.arch.is_drafter()) {
            (false, true) => {
                return Err(err(format!(
                    "`{}` is a multi-token-prediction drafter, not a standalone model: pass it as the `drafter` of the model it was trained for",
                    hp.arch.name()
                )));
            }
            (true, false) => {
                return Err(err(format!(
                    "`{}` is not a drafter architecture",
                    hp.arch.name()
                )));
            }
            (true, true) if !hp.arch.reads_target_kv() => {
                return Err(err(format!(
                    "`{}` keeps a K/V cache of its own: it loads through `Transformer::load_eagle`, not as a shared-K/V assistant",
                    hp.arch.name()
                )));
            }
            _ => {}
        }
        check_context(&hp, context_length)?;
        let range = part.map_or_else(|| LayerRange::whole(&hp), |p| p.range);
        if range.first >= range.end || range.end > hp.n_layer {
            return Err(err(format!(
                "the layers {}..{} are no part of the {} layers of `{}`",
                range.first,
                range.end,
                hp.n_layer,
                hp.arch.name()
            )));
        }
        let mirror: &[usize] = part.map_or(&[], |p| p.mirror.as_slice());
        let store = match experts {
            ExpertPlacement::Resident => None,
            ExpertPlacement::Host { .. } => {
                return Err(CucaError::Config(
                    "ExpertPlacement::Host is for a GPU device: the CPU keeps every expert in RAM already".into(),
                ));
            }
            ExpertPlacement::Tiered(_) if dequantize || drafter => {
                return Err(CucaError::Config(
                    "expert tiers apply to a quantized main model only".into(),
                ));
            }
            ExpertPlacement::Tiered(tiers) => Some(open_expert_store(
                content,
                &hp,
                tiers,
                range.first..range.end,
                part.and_then(|p| p.shared.clone()),
            )?),
        };
        let mut loader = Loader {
            content,
            reader: content.reader(),
            dequantize,
            requantize: drafter,
        };
        let n_embd = hp.n_embd;

        // Token embedding: shared by the lookup and (when tied) the LM head.
        // A drafter never looks tokens up: its table is only the head.
        let vocab = *tensor_info(content, name::TOKEN_EMBD)?
            .shape
            .dims()
            .first()
            .ok_or_else(|| err(format!("tensor `{}`: scalar", name::TOKEN_EMBD)))?;
        #[cfg(feature = "provider-local-drafters")]
        let suppressed = if drafter {
            Vec::new()
        } else {
            crate::provider::local::tokenizer::suppressed_from_gguf(&content.metadata, vocab)?
        };
        let embd_shape = [vocab, n_embd];
        // The table serves the lookup of the stage that embeds and the tied
        // head of the stage that ends the model (which then also looks tokens
        // up for a drafter that starts from a token's embedding); a stage
        // that does neither does not read it.
        let embeds = !drafter && range.first == 0;
        let heads = range.end == hp.n_layer;
        let table = if embeds || (heads && !loader.has(name::OUTPUT)) {
            let (embd_type, embd_bytes) = loader.raw(name::TOKEN_EMBD, &embd_shape)?;
            Some((embd_type, Arc::<[u8]>::from(embd_bytes)))
        } else {
            None
        };
        let embed = match &table {
            Some((embd_type, embd)) if !drafter => Some(TokenEmbedding::new(
                *embd_type,
                Arc::clone(embd),
                vocab,
                n_embd,
            )?),
            _ => None,
        };
        let lm_head = if !heads {
            None
        } else if loader.has(name::OUTPUT) {
            Some(loader.matmul(name::OUTPUT, &[vocab, n_embd])?)
        } else if let Some((embd_type, embd)) = table {
            Some(loader.to_matmul(embd_type, embd, &embd_shape, name::TOKEN_EMBD)?)
        } else {
            return Err(err("the token embedding table is missing"));
        };
        // A gated-residual model's head site is its only output norm; a
        // stage without the head has none.
        #[cfg(feature = "provider-local-qwen4")]
        let final_norm = if hp.behavior.gated_residual {
            if heads {
                FinalNorm::Gated(gated::load_head_site(
                    &mut loader,
                    &hp,
                    [
                        name::OUTPUT_HC_NORM,
                        name::OUTPUT_HC_DOWN,
                        name::OUTPUT_HC_UP,
                    ],
                )?)
            } else {
                FinalNorm::Absent
            }
        } else {
            FinalNorm::Rms(loader.vector(name::OUTPUT_NORM, n_embd)?)
        };
        #[cfg(not(feature = "provider-local-qwen4"))]
        let final_norm = FinalNorm::Rms(loader.vector(name::OUTPUT_NORM, n_embd)?);

        // Only the stage that embeds computes the per-layer inputs; the
        // stages after it receive them.
        let ple = match hp.ple_dim {
            Some(dim) if range.first == 0 => {
                let row_len = hp.n_layer * dim;
                Some(PleWeights {
                    table: RowTable::open(
                        content,
                        name::PER_LAYER_TOKEN_EMBD,
                        "per-layer embedding table",
                        row_len,
                    )?,
                    proj: loader.matmul(name::PER_LAYER_MODEL_PROJ, &[row_len, n_embd])?,
                    proj_norm: loader.vector(name::PER_LAYER_PROJ_NORM, dim)?,
                })
            }
            _ => None,
        };

        let rope_tables = build_rope_tables(content, &hp, context_length)?;
        let ropes = rope_tables
            .iter()
            .map(|t| {
                let shape = (context_length, t.half);
                Ok(RopeTable {
                    cos: Tensor::from_slice(&t.cos, shape, &Device::Cpu).map_err(candle_err)?,
                    sin: Tensor::from_slice(&t.sin, shape, &Device::Cpu).map_err(candle_err)?,
                })
            })
            .collect::<Result<Vec<_>, CucaError>>()?;

        let kv_layout = KvLayout::sized(&hp, context_length, sizing);
        let mut layers = Vec::with_capacity(range.len());
        let mut kv_layers = Vec::with_capacity(hp.n_layer);
        #[cfg(feature = "provider-local-deepseek41")]
        let mut compressed = Vec::with_capacity(hp.n_layer);
        #[cfg(feature = "provider-local-qwen4")]
        let mut index = Vec::with_capacity(hp.n_layer);
        for (il, spec) in hp.layers.iter().enumerate() {
            let in_range = range.contains(il);
            // The pools of the layers the range reads from before it exist
            // too, filled from what the previous stage sends.
            let held = in_range || mirror.contains(&il);
            match kv_layout.layer_group[il].filter(|_| held && spec.owns_kv(il)) {
                Some(g) => kv_layers.push(Some(KvLayer::zeros(spec, kv_layout.blocks[g]))),
                None => kv_layers.push(None),
            }
            #[cfg(feature = "provider-local-deepseek41")]
            compressed.push(
                match (
                    spec.csa.filter(|c| held && c.owns_kv),
                    kv_layout.csa_group[il],
                ) {
                    (Some(c), Some(g)) => {
                        Some(KvLayer::compressed(c.row_width, kv_layout.blocks[g]))
                    }
                    _ => None,
                },
            );
            #[cfg(feature = "provider-local-qwen4")]
            index.push(
                match (spec.qsa.filter(|_| in_range), kv_layout.csa_group[il]) {
                    (Some(q), Some(g)) => {
                        Some(KvLayer::compressed(q.row_width(), kv_layout.blocks[g]))
                    }
                    _ => None,
                },
            );
            if in_range {
                let layout = LayerLayout::read(&hp, il, spec, content)?;
                layers.push(load_layer(
                    &mut loader,
                    &hp,
                    il,
                    spec,
                    &layout,
                    store.as_ref(),
                )?);
            }
        }

        #[cfg(feature = "provider-local-drafters")]
        let nextn = if drafter {
            Some(Nextn {
                pre: loader.matmul("nextn.pre_projection.weight", &[n_embd, 2 * hp.n_embd_out])?,
                post: loader.matmul("nextn.post_projection.weight", &[hp.n_embd_out, n_embd])?,
            })
        } else {
            None
        };

        // The table opens only for a range that runs an Engram layer or the
        // n-gram layer.
        let rows = match part.and_then(|p| p.engram.clone()) {
            Some(shared) => Some(shared),
            None if hp
                .engram
                .as_ref()
                .is_some_and(|es| es.layers.iter().any(|&il| range.contains(il)))
                || hp.ngram.as_ref().is_some_and(|ng| range.contains(ng.layer)) =>
            {
                engram::open_table(content, &hp, engram)?
            }
            None => None,
        };
        #[cfg(feature = "provider-local-deepseek41")]
        let (engram_rows, table) = if hp.hyper.is_some() {
            (rows, None)
        } else {
            (None, rows)
        };
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let table = rows;
        #[cfg(feature = "provider-local-qwen4")]
        let host_ropes = if hp.behavior.sparse_attention {
            rope_tables.clone()
        } else {
            Vec::new()
        };
        #[cfg(feature = "provider-local-deepseek41")]
        let hyper = hyper::HyperModel::new(
            &hp,
            &rope_tables,
            compressed,
            sizing.max_sequences,
            engram_rows,
            range,
        );
        let hybrid = hp.is_hybrid();
        for lw in &mut layers {
            if let Mixer::Delta(dw) = &mut lw.mixer {
                dw.set_slots(sizing.max_sequences);
            }
            #[cfg(feature = "provider-local-qwen4")]
            if let Some(ng) = &mut lw.ngram {
                ng.set_slots(sizing.max_sequences);
            }
        }
        let passes = passes(&hp, range);
        #[cfg(test)]
        let solo = Solo::new(&kv_layout);
        Ok(Self {
            hp,
            context_length,
            #[cfg(any(
                feature = "provider-local-drafters",
                all(
                    test,
                    feature = "provider-local-convert",
                    feature = "provider-local-deepseek41"
                )
            ))]
            vocab,
            #[cfg(feature = "provider-local-drafters")]
            suppressed,
            embed,
            ple,
            layers,
            first: range.first,
            end: range.end,
            final_norm,
            lm_head,
            #[cfg(feature = "provider-local-drafters")]
            nextn,
            ropes,
            kv: kv_layers,
            #[cfg(feature = "provider-local-deepseek41")]
            hyper,
            #[cfg(feature = "provider-local-qwen4")]
            index,
            #[cfg(feature = "provider-local-qwen4")]
            host_ropes,
            table,
            layout: kv_layout,
            #[cfg(test)]
            solo,
            #[cfg(test)]
            solo_ids: Vec::new(),
            hybrid,
            slots: (0..if hybrid {
                sizing.max_sequences.max(1)
            } else {
                0
            })
                .map(|_| Slot::default())
                .collect(),
            tiers: store.map(|s| Arc::clone(s.shared())),
            export: part.map_or_else(Vec::new, |p| p.export.clone()),
            passes,
        })
    }

    /// Run the rows of every sequence of `batch` through the model in one
    /// pass, storing their K/V in the blocks of each sequence's tables (one
    /// block table per group of the model's [`KvLayout`], already holding
    /// every block the rows write); returns, per sequence, the logits `want`
    /// selects and the final-norm hidden rows `hidden` selects. The dense
    /// layers run over all rows at once (each weight is read once for the
    /// whole step), attention per sequence. With `batch.exact`, every row
    /// equals, bit for bit, what a single-token step at its position computes
    /// (see [`RowExact`]), so the output of a sequence does not depend on the
    /// other sequences in the step.
    ///
    /// A hybrid model's recurrent state sits at one position per state slot
    /// (the end of the slot's last call): `start_pos` must equal it, and a
    /// slot appears at most once per step.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for an empty batch or a sequence without
    /// tokens, a hybrid model's `start_pos` other than its slot's position,
    /// a state slot out of range or used twice, more positions than the
    /// context length or than a sequence's tables hold, a drafter model (it
    /// has no token embedding) or a failed pass; a hybrid model then drops
    /// the recurrent state of every slot in the step.
    pub(crate) fn forward_batch(&mut self, batch: &Batch<'_>) -> Result<Vec<Forward>, CucaError> {
        match self.forward_stage(batch, None)? {
            StageOut::Done(outs) => Ok(outs),
            StageOut::Carry(_) => Err(err(format!(
                "this model holds the layers {}..{} only: it runs through `forward_stage`",
                self.first, self.end
            ))),
        }
    }

    /// [`Transformer::forward_batch`] for a model that holds the layers
    /// `first..end` only (a stage, see [`split`](super::split)): the rows go
    /// through those layers. The stage that starts at layer 0 embeds the
    /// tokens (`input` is `None`); a later one starts from the previous
    /// stage's [`Carry`] and writes the K/V rows in it into the pools of the
    /// layers it mirrors. The stage that ends at the last layer returns the
    /// logits and hidden rows; an earlier one the [`Carry`] for the stage
    /// after it: the residual stream, the per-layer inputs, and the K/V rows
    /// of the layers in [`Part::export`] next to the incoming rows the later
    /// stages read ([`passes`]). The recurrent state of its delta-net layers
    /// advances as in a whole pass.
    ///
    /// # Errors
    ///
    /// As [`Transformer::forward_batch`], plus [`CucaError::Provider`] for a
    /// `Carry` that does not fit the batch or the model, or one given to the
    /// stage that embeds (or missing from a later one).
    pub(crate) fn forward_stage(
        &mut self,
        batch: &Batch<'_>,
        input: Option<Carry>,
    ) -> Result<StageOut, CucaError> {
        let _exact = RowExact::enter(batch.exact);
        if batch.rows.is_empty() {
            return Err(err("a forward step requires at least one sequence"));
        }
        let mut tokens: Vec<u32> = Vec::new();
        let mut segs = Vec::with_capacity(batch.rows.len());
        for (i, r) in batch.rows.iter().enumerate() {
            if r.tokens.is_empty() {
                return Err(err("forward requires at least one token"));
            }
            let hi = r.start_pos + r.tokens.len();
            if hi > self.context_length {
                return Err(err(format!(
                    "{hi} positions exceed the context length {}",
                    self.context_length
                )));
            }
            if self.hybrid {
                let Some(state) = self.slots.get(r.state.0) else {
                    return Err(err(format!(
                        "state slot {} is out of range (the model has {})",
                        r.state.0,
                        self.slots.len()
                    )));
                };
                if r.start_pos != state.len {
                    return Err(err(format!(
                        "forward start {} does not match the recurrent state's position {}",
                        r.start_pos, state.len
                    )));
                }
                if batch.rows[..i].iter().any(|o| o.state == r.state) {
                    return Err(err(format!(
                        "state slot {} appears twice in one step",
                        r.state.0
                    )));
                }
            }
            segs.push(Seg {
                start: r.start_pos,
                offset: tokens.len(),
                t: r.tokens.len(),
                tables: r.tables,
                slot: r.state.0,
                record: self.hybrid
                    && r.want == Want::All
                    && (2..=MAX_VERIFY_ROWS).contains(&r.tokens.len()),
                want: r.want,
                hidden: r.hidden,
                tokens: r.tokens,
                history: r.history,
            });
            tokens.extend_from_slice(r.tokens);
        }
        let entry = if self.first == 0 {
            if input.is_some() {
                return Err(err(
                    "the stage that embeds the tokens takes no carried state",
                ));
            }
            let mut embeddings = self.embedding_rows(&tokens)?;
            self.hp.norm_embeddings(&mut embeddings);
            let per_layer = match (&mut self.ple, self.hp.ple_dim) {
                (Some(ple), Some(dim)) => Some(ple.table.rows(&tokens, (dim as f32).sqrt())?),
                _ => None,
            };
            Entry::Embedded {
                embeddings,
                per_layer,
            }
        } else {
            let carry = input.ok_or_else(|| {
                err(format!(
                    "the stage that starts at layer {} needs the output of the stage before it",
                    self.first
                ))
            })?;
            self.check_carry(&carry, &segs)?;
            Entry::Carried(carry)
        };
        // The call that recorded rows for rollback is over once another one
        // starts. A hybrid model whose pass fails half-way holds recurrent
        // states some layers advanced and others did not: they are discarded.
        if self.hybrid {
            for seg in &segs {
                self.slots[seg.slot].verify = None;
            }
        }
        let out = match self.stage_pass(entry, &segs) {
            Ok(out) => out,
            Err(e) => {
                for seg in &segs {
                    self.reset_slot(seg.slot);
                }
                return Err(candle_err(e));
            }
        };
        #[cfg(feature = "provider-local-deepseek41")]
        if let Some(hy) = &self.hyper {
            hy.commit(segs.iter().map(|s| s.slot));
        }
        if self.hybrid {
            for seg in &segs {
                let slot = &mut self.slots[seg.slot];
                slot.len = seg.start + seg.t;
                if seg.record {
                    slot.verify = Some((seg.start, seg.t));
                }
            }
        }
        Ok(out)
    }

    /// Whether `carry` fits a step over `segs` of this stage: the sizes of
    /// the stream, the per-layer inputs, the pre weights and the K/V rows.
    /// Everything is checked before anything is written.
    fn check_carry(&self, carry: &Carry, segs: &[Seg<'_>]) -> Result<(), CucaError> {
        let hp = &self.hp;
        let rows: usize = segs.iter().map(|s| s.t).sum();
        let width = hp.stream_width();
        if carry.hidden.len() != rows * width {
            return Err(err(format!(
                "the hidden state holds {} values for {rows} rows of {width}",
                carry.hidden.len()
            )));
        }
        let per_layer = hp.ple_dim.map(|dim| rows * hp.n_layer * dim);
        if carry.per_layer.as_ref().map(Vec::len) != per_layer {
            return Err(err(format!(
                "the per-layer inputs hold {:?} values, {per_layer:?} expected for {rows} rows",
                carry.per_layer.as_ref().map(Vec::len)
            )));
        }
        #[cfg(feature = "provider-local-deepseek41")]
        let pre = self.hyper.as_ref().map(|hy| rows * hy.spec.streams);
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let pre: Option<usize> = None;
        if carry.pre.as_ref().map(Vec::len) != pre {
            return Err(err(format!(
                "the pre weights hold {:?} values, {pre:?} expected for {rows} rows",
                carry.pre.as_ref().map(Vec::len)
            )));
        }
        for m in &carry.kv {
            let spec = hp
                .layers
                .get(m.layer)
                .ok_or_else(|| err(format!("layer {} does not exist", m.layer)))?;
            if m.seqs.len() != segs.len() {
                return Err(err(format!(
                    "layer {}: rows for {} sequences in a step of {}",
                    m.layer,
                    m.seqs.len(),
                    segs.len()
                )));
            }
            if !self.mirrors_layer(m.layer) {
                if self.passes.contains(&m.layer) {
                    continue;
                }
                return Err(err(format!("layer {} has no mirrored K/V pool", m.layer)));
            }
            for (seg, (k, v)) in segs.iter().zip(&m.seqs) {
                let want = spec.n_kv_head * seg.t * spec.head_dim;
                if k.len() != want || v.len() != want {
                    return Err(err(format!(
                        "layer {}: {} key and {} value values for {want} expected",
                        m.layer,
                        k.len(),
                        v.len()
                    )));
                }
            }
        }
        // Every layer this stage reads or forwards needs its rows: a pool
        // that was never written would give wrong logits, not an error.
        let needed = (0..self.first)
            .filter(|&il| self.mirrors_layer(il))
            .chain(self.passes.iter().copied());
        for il in needed {
            if !carry.kv.iter().any(|m| m.layer == il) {
                return Err(err(format!(
                    "the carry holds no K/V rows for layer {il}, which this stage reads or forwards"
                )));
            }
        }
        Ok(())
    }

    /// Whether layer `il` is before the range and this model keeps a pool
    /// for its K/V ([`Part::mirror`]).
    fn mirrors_layer(&self, il: usize) -> bool {
        il < self.first && self.kv.get(il).is_some_and(Option::is_some)
    }

    /// Write the rows a previous stage cached for the layers this stage
    /// mirrors into their pools, under the block tables of `segs`.
    fn write_mirror(&self, kv: &[MirrorRows], segs: &[Seg<'_>]) -> candle_core::Result<()> {
        for m in kv.iter().filter(|m| self.mirrors_layer(m.layer)) {
            let layer = self.cache(m.layer)?;
            let mut data = layer.lock();
            for (seg, (k, v)) in segs.iter().zip(&m.seqs) {
                let table = self.layout.layer_group[m.layer]
                    .and_then(|g| seg.tables.get(g))
                    .ok_or_else(|| candle_core::Error::msg("the sequence has no block table"))?;
                let KvData {
                    k: pool_k,
                    v: pool_v,
                } = &mut *data;
                store_rows(table, seg.start, seg.t, k, pool_k, layer.shape)?;
                store_rows(table, seg.start, seg.t, v, pool_v, layer.shape)?;
            }
        }
        Ok(())
    }

    /// The layers of the range over the rows of `entry` and what follows
    /// them: the final norm and the head, or the carry for the next stage.
    fn stage_pass(&self, entry: Entry, segs: &[Seg<'_>]) -> candle_core::Result<StageOut> {
        let hp = &self.hp;
        let mut incoming = Vec::new();
        let (x, second, captured) = match entry {
            Entry::Embedded {
                embeddings,
                per_layer,
            } => self.trunk(embeddings, per_layer, segs)?,
            Entry::Carried(carry) => {
                self.write_mirror(&carry.kv, segs)?;
                incoming = carry
                    .kv
                    .into_iter()
                    .filter(|m| self.passes.contains(&m.layer))
                    .collect();
                self.trunk_carried(carry.hidden, carry.per_layer, carry.pre, segs)?
            }
        };
        if self.end == hp.n_layer {
            return Ok(StageOut::Done(self.finish(&x, &captured, segs)?));
        }
        // The rows the pass just cached for the layers of later stages that
        // read the K/V of a layer here, then the rows they read that an
        // earlier stage computed.
        let mut kv = Vec::with_capacity(self.export.len() + incoming.len());
        for &il in &self.export {
            let layer = self.cache(il)?;
            let data = layer.lock();
            let mut seqs = Vec::with_capacity(segs.len());
            for seg in segs {
                let table = self.layout.layer_group[il]
                    .and_then(|g| seg.tables.get(g))
                    .ok_or_else(|| candle_core::Error::msg("the sequence has no block table"))?;
                let (lo, hi) = (seg.start, seg.start + seg.t);
                seqs.push((
                    gather(table, lo, hi, &data.k, layer.shape)?,
                    gather(table, lo, hi, &data.v, layer.shape)?,
                ));
            }
            kv.push(MirrorRows { layer: il, seqs });
        }
        kv.append(&mut incoming);
        let flat = |t: Tensor| t.flatten_all().and_then(|t| t.to_vec1::<f32>());
        #[cfg(feature = "provider-local-deepseek41")]
        let hyper = self.hyper.is_some();
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let hyper = false;
        Ok(StageOut::Carry(Carry {
            hidden: flat(x)?,
            per_layer: second.clone().filter(|_| !hyper).map(flat).transpose()?,
            pre: second.filter(|_| hyper).map(flat).transpose()?,
            kv,
        }))
    }

    /// The layers of the range over the stream a previous stage carried:
    /// the hyper-connection streams and their pre weights, or the residual
    /// stream and Gemma 4's per-layer inputs.
    fn trunk_carried(
        &self,
        hidden: Vec<f32>,
        per_layer: Option<Vec<f32>>,
        pre: Option<Vec<f32>>,
        segs: &[Seg<'_>],
    ) -> candle_core::Result<TrunkOut> {
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let _ = pre;
        #[cfg(feature = "provider-local-deepseek41")]
        if self.hyper.is_some() {
            let pre = pre.ok_or_else(|| candle_core::Error::msg("the pre weights are missing"))?;
            return self.hyper_trunk_from(hidden, pre, segs);
        }
        let hp = &self.hp;
        let dev = &Device::Cpu;
        let rows: usize = segs.iter().map(|s| s.t).sum();
        let x = Tensor::from_vec(hidden, (1, rows, hp.stream_width()), dev)?;
        let ple = match (per_layer, hp.ple_dim) {
            (Some(values), Some(dim)) => {
                Some(Tensor::from_vec(values, (1, rows, hp.n_layer, dim), dev)?)
            }
            _ => None,
        };
        self.trunk_from(x, ple, segs)
    }

    /// Copies of the recurrent state of every recurrent cell for `slot`
    /// (after its last forward call; [`Transformer::state_cells`] order);
    /// `None` for an attention-only model or a slot out of range.
    pub(crate) fn snapshot(&self, slot: usize) -> Option<Vec<DeltaState>> {
        (self.hybrid && slot < self.slots.len())
            .then(|| self.state_cells().map(|c| c.snapshot(slot)).collect())
    }

    /// The block pools' layout: groups and blocks per group.
    pub(crate) fn kv_layout(&self) -> &KvLayout {
        &self.layout
    }

    /// Bytes of K/V data the pools hold.
    pub(crate) fn kv_pool_bytes(&self) -> u64 {
        self.layout.pool_bytes(&self.hp)
    }

    /// The target's paged K/V a drafter reads, for the sequence whose block
    /// tables are `tables`: the pool of the last sliding-window layer's
    /// source and of the last full-attention layer's source (the layers
    /// Gemma 4's shared-K/V layers read), sharing storage with this model's
    /// cache.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when the model has no sliding or no
    /// full-attention K/V-owning layer to share.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn ext_kv(&self, tables: &[BlockTable]) -> Result<ExtKv, CucaError> {
        let source = |sliding: bool| -> Result<(Arc<KvLayer>, BlockTable), CucaError> {
            let layer = self
                .hp
                .layers
                .iter()
                .rev()
                .find(|l| l.window.is_some() == sliding)
                .ok_or_else(|| {
                    err(format!(
                        "the drafter needs a target with {} attention layers",
                        if sliding { "sliding-window" } else { "full" }
                    ))
                })?;
            let pool = self.cache(layer.kv_source).map_err(|_| {
                err(format!(
                    "the drafter reads the K/V of layer {}, which this model does not hold: a layer stage keeps only the layers it runs and the K/V those read",
                    layer.kv_source
                ))
            })?;
            let table = self.layout.layer_group[layer.kv_source]
                .and_then(|g| tables.get(g))
                .ok_or_else(|| err("the sequence has no block table for the drafter's layer"))?;
            Ok((Arc::clone(pool), table.clone()))
        };
        Ok(ExtKv {
            sliding: source(true)?,
            full: source(false)?,
        })
    }

    /// Width of the hidden state the target exchanges with a drafter.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn n_embd(&self) -> usize {
        self.hp.n_embd
    }

    /// Positions this model's caches hold.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn context_length(&self) -> usize {
        self.context_length
    }

    /// A drafter's hidden width on the target side (`embedding_length_out`).
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn n_embd_out(&self) -> usize {
        self.hp.n_embd_out
    }

    /// The architecture.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn arch(&self) -> super::arch::Arch {
        self.hp.arch
    }

    /// The embedding rows of `ids`, concatenated (scaled as the first layer
    /// sees them): a drafter's input half next to the target's hidden state.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a drafter model, which has no token
    /// embedding.
    pub(crate) fn embedding_rows(&self, ids: &[u32]) -> Result<Vec<f32>, CucaError> {
        self.embed
            .as_ref()
            .ok_or_else(|| err("a drafter has no token embedding; use `draft`"))?
            .rows(ids, self.hp.embd_scale)
    }

    /// Load the token embedding table when this stage holds none (the last
    /// stage of a chain with an untied head), so a drafter that starts from
    /// a token's embedding can look it up. A no-op when it is loaded.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when the file has no such table or it does
    /// not fit the model's shape.
    #[cfg(all(
        feature = "provider-local-distributed",
        feature = "provider-local-drafters"
    ))]
    pub(crate) fn keep_embedding(&mut self, content: &gguf::Content) -> Result<(), CucaError> {
        if self.embed.is_some() {
            return Ok(());
        }
        let (vocab, n_embd) = (self.vocab, self.hp.n_embd);
        let mut loader = Loader {
            content,
            reader: content.reader(),
            dequantize: false,
            requantize: false,
        };
        let (kind, bytes) = loader.raw(name::TOKEN_EMBD, &[vocab, n_embd])?;
        self.embed = Some(TokenEmbedding::new(
            kind,
            Arc::<[u8]>::from(bytes),
            vocab,
            n_embd,
        )?);
        Ok(())
    }

    /// The `n_embd`-wide embedding row of `token` ([`Transformer::embedding_rows`]).
    ///
    /// # Errors
    ///
    /// As [`Transformer::embedding_rows`].
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn embedding_row(&self, token: u32) -> Result<Vec<f32>, CucaError> {
        self.embedding_rows(&[token])
    }

    /// One drafting step. `input` is the drafter's `2 * n_embd_out` floats
    /// (the next token's embedding followed by the target's hidden state);
    /// the drafter's query sits at position `pos` and attends to the first
    /// `len` positions of the target's cache `ext`. Returns the drafter's logits
    /// over the vocabulary and the hidden state (`n_embd_out` floats) to feed
    /// the next step.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when the model is not a drafter, `input` has
    /// the wrong width or a layer fails.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn draft(
        &self,
        ext: &ExtKv,
        len: usize,
        input: &[f32],
        pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), CucaError> {
        let nextn = self
            .nextn
            .as_ref()
            .ok_or_else(|| err("`draft` needs a drafter model"))?;
        let hp = &self.hp;
        if input.len() != 2 * hp.n_embd_out {
            return Err(err(format!(
                "drafter input has {} floats, expected {}",
                input.len(),
                2 * hp.n_embd_out
            )));
        }
        let run = || -> candle_core::Result<(Vec<f32>, Vec<f32>)> {
            let dev = &Device::Cpu;
            let input = Tensor::from_vec(input.to_vec(), (1, 1, input.len()), dev)?;
            let mut x = nextn.pre.forward(&input)?;
            for il in 0..hp.n_layer {
                let seg = Seg {
                    start: pos,
                    offset: 0,
                    t: 1,
                    tables: &[],
                    slot: 0,
                    record: false,
                    want: Want::None,
                    hidden: Hidden::None,
                    tokens: &[],
                    history: &[],
                };
                x = self.layer(il, &x, None, &[seg], Some((ext, len)), None)?;
            }
            let normed = self.final_rows(&x)?;
            let logits = self.head(&normed)?;
            let next_hidden = nextn.post.forward(&normed)?;
            Ok((
                logits.flatten_all()?.to_vec1::<f32>()?,
                next_hidden.flatten_all()?.to_vec1::<f32>()?,
            ))
        };
        run().map_err(candle_err)
    }

    /// Take the state of `slot` back to at most `len` positions and return
    /// the position it now sits at: the next forward call of a hybrid model
    /// for the slot must start there. K/V rows are positional and live in the
    /// sequence's blocks, so an attention-only model has no state to move and
    /// returns `len`; the caller truncates its block tables to what it gets
    /// back.
    ///
    /// A hybrid model keeps a recurrent state that is not positional (it
    /// summarises everything before the current end and cannot be undone), so
    /// it retains only positions it holds a state for:
    ///
    /// - the slot's current end (`len >=` the state's position retains
    ///   everything);
    /// - every position `first..first + rows` of the slot's last forward call
    ///   that recorded its rows (`Want::All` over `2..=`[`MAX_VERIFY_ROWS`]
    ///   rows), until the slot's next forward call: the state there is
    ///   rebuilt from the pre-call copy and the logged rows, bit for bit as
    ///   the original run computed it.
    ///
    /// For any other `len` it falls back to `0` (the zero state): the caller
    /// recomputes from there, or restores a snapshot ([`Transformer::restore`]).
    pub(crate) fn rewind(&mut self, slot: usize, len: usize) -> usize {
        // A hyper-connection model keeps only the compressor's half-pooled
        // pair (see [`hyper`]): the rest of its state is positional.
        #[cfg(feature = "provider-local-deepseek41")]
        if let Some(hy) = &self.hyper {
            return hy.rewind(slot, len);
        }
        if !self.hybrid {
            return len;
        }
        let Some(state) = self.slots.get(slot) else {
            return 0;
        };
        // An empty cache always means the zero state, even when a pass that
        // died half-way left some layers' state advanced past `len`.
        if len == 0 {
            self.reset_slot(slot);
            return 0;
        }
        if len >= state.len {
            return state.len;
        }
        match state.verify {
            Some((first, rows)) if len >= first && len < first + rows => {
                let restored = self
                    .state_cells()
                    .all(|c| c.restore_prefix(slot, len - first));
                if !restored {
                    self.reset_slot(slot);
                    return 0;
                }
                self.slots[slot].len = len;
                len
            }
            _ => {
                self.reset_slot(slot);
                0
            }
        }
    }

    /// Make `snapshot` (one [`DeltaState`] per recurrent cell, from a
    /// [`Forward`] that took it) the state of `slot`, which then sits at
    /// position `len`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a model without a recurrent state, a slot
    /// out of range or a snapshot of another model.
    pub(crate) fn restore(
        &mut self,
        slot: usize,
        snapshot: &[DeltaState],
        len: usize,
    ) -> Result<(), CucaError> {
        if slot >= self.slots.len()
            || snapshot.len() != self.state_cells().count()
            || !self.state_cells().zip(snapshot).all(|(c, s)| c.fits(s))
        {
            return Err(err(
                "the snapshot does not fit this model's recurrent state",
            ));
        }
        for (cell, state) in self.state_cells().zip(snapshot) {
            cell.load(slot, state);
        }
        self.slots[slot] = Slot { len, verify: None };
        Ok(())
    }

    /// Whether the model keeps a recurrent state (see
    /// [`Transformer::rewind`]).
    pub(crate) fn is_hybrid(&self) -> bool {
        self.hybrid
    }

    /// Most rows of one forward call whose every intermediate position can be
    /// returned to afterwards: unbounded for an attention-only model,
    /// [`MAX_VERIFY_ROWS`] for a hybrid one.
    #[cfg(any(
        feature = "provider-local-drafters",
        feature = "provider-local-distributed",
        test
    ))]
    pub(crate) fn rollback_rows(&self) -> usize {
        #[cfg(feature = "provider-local-deepseek41")]
        let recurrent = self.hybrid || self.hyper.is_some();
        #[cfg(not(feature = "provider-local-deepseek41"))]
        let recurrent = self.hybrid;
        if recurrent {
            MAX_VERIFY_ROWS
        } else {
            usize::MAX
        }
    }

    /// The delta-net layers' weights and state.
    #[cfg(test)]
    fn delta_layers(&self) -> impl Iterator<Item = &DeltaWeights> {
        self.layers.iter().filter_map(|l| match &l.mixer {
            Mixer::Delta(dw) => Some(dw.as_ref()),
            Mixer::Attention(_) | Mixer::Mla(_) => None,
            #[cfg(feature = "provider-local-deepseek41")]
            Mixer::Csa(_) => None,
        })
    }

    /// Every recurrent cell of the layers this model holds, ascending by
    /// layer, a layer's n-gram cell before its delta-net cell: the order of
    /// a snapshot.
    fn state_cells(&self) -> impl Iterator<Item = Cell<'_>> {
        self.layers.iter().flat_map(|l| {
            let delta = match &l.mixer {
                Mixer::Delta(dw) => Some(Cell::Delta(dw)),
                Mixer::Attention(_) | Mixer::Mla(_) => None,
                #[cfg(feature = "provider-local-deepseek41")]
                Mixer::Csa(_) => None,
            };
            #[cfg(feature = "provider-local-qwen4")]
            let ngram = l.ngram.as_deref().map(Cell::Ngram);
            #[cfg(not(feature = "provider-local-qwen4"))]
            let ngram = None;
            ngram.into_iter().chain(delta)
        })
    }

    /// The zero state at position 0 for `slot` (a sequence start, or after a
    /// failed pass).
    pub(crate) fn reset_slot(&mut self, slot: usize) {
        #[cfg(feature = "provider-local-deepseek41")]
        if let Some(hy) = &self.hyper {
            hy.reset(slot);
        }
        if !self.hybrid || slot >= self.slots.len() {
            return;
        }
        for cell in self.state_cells() {
            cell.reset(slot);
        }
        self.slots[slot] = Slot::default();
    }

    /// Start reading, in the background, the table rows a later pass over
    /// `tokens` (the next ones of a sequence, which follow `history`) will
    /// look up, so that they are in the cache by then. A hint: a model without
    /// an engram table, or a bad id, does nothing.
    pub(crate) fn engram_prefetch(&self, history: &[u32], tokens: &[u32]) {
        #[cfg(feature = "provider-local-deepseek41")]
        self.hyper_engram_prefetch(history, tokens);
        if let (Some(ng), Some(table)) = (self.hp.ngram.as_ref(), self.table.as_deref()) {
            let mut ids = vec![0u64; tokens.len() * ng.cols()];
            super::ngram::sequence_row_ids(ng, tokens, history, &mut ids);
            table.prefetch(&ids);
        }
    }

    /// The counters of the engram (or n-gram) table, when the model has one.
    pub(crate) fn engram_counters(&self) -> Option<Arc<EngramCounters>> {
        if let Some(table) = self.table.as_deref() {
            return table.counters();
        }
        #[cfg(feature = "provider-local-deepseek41")]
        if let Some(hy) = &self.hyper {
            return hy.engram.as_deref()?.counters();
        }
        None
    }

    /// The concatenated rows `embeddings` of the sequences `segs` describe
    /// through every layer this model holds: the residual stream `(1, t,
    /// n_embd)` after them, Gemma 4's per-layer inputs and, per sequence, the
    /// rows [`Hidden::Layers`] asked for (one `t * n_embd` vector per
    /// captured layer). The stage that embeds runs this; a later one starts
    /// from [`Transformer::trunk_from`].
    fn trunk(
        &self,
        embeddings: Vec<f32>,
        per_layer: Option<Vec<f32>>,
        segs: &[Seg<'_>],
    ) -> candle_core::Result<TrunkOut> {
        #[cfg(feature = "provider-local-deepseek41")]
        if self.hyper.is_some() {
            return self.hyper_trunk(embeddings, segs);
        }
        let hp = &self.hp;
        let dev = &Device::Cpu;
        let eps = hp.eps as f32;
        let t = embeddings.len() / hp.n_embd;
        let x = Tensor::from_vec(embeddings, (1, t, hp.n_embd), dev)?;
        // A gated-residual stream starts as copies of the embedding.
        let x = match hp.gated {
            Some(g) => x.repeat((1, 1, g.streams))?,
            None => x,
        };

        // Gemma 4 per-layer inputs: projected embeddings merged with the
        // token-identity rows, `(ctx + tok) / sqrt(2)`.
        let ple = match (&self.ple, hp.ple_dim, per_layer) {
            (Some(ple), Some(dim), Some(rows)) => {
                let tokens = Tensor::from_vec(rows, (1, t, hp.n_layer, dim), dev)?;
                let ctx = ple
                    .proj
                    .forward(&x)?
                    .affine(1.0 / (hp.n_embd as f64).sqrt(), 0.0)?
                    .reshape((1, t, hp.n_layer, dim))?;
                let ctx = rms(&ctx, &ple.proj_norm, eps)?;
                Some((&ctx + &tokens)?.affine(std::f64::consts::FRAC_1_SQRT_2, 0.0)?)
            }
            _ => None,
        };
        self.trunk_from(x, ple, segs)
    }

    /// The layers of the range over the residual stream `x` `(1, t, n_embd)`
    /// (`ple` is Gemma 4's merged per-layer inputs, as [`Transformer::trunk`]
    /// builds them or as the stage before this one sent them): what
    /// [`Transformer::trunk`] returns.
    fn trunk_from(
        &self,
        mut x: Tensor,
        ple: Option<Tensor>,
        segs: &[Seg<'_>],
    ) -> candle_core::Result<TrunkOut> {
        // `Hidden::Layers`: the rows of each sequence after every layer of
        // its set, read as the layer finishes (the residual stream before
        // the final norm), per sequence and captured layer. A gated-residual
        // stack reads layer `il - 1`'s row as layer `il`'s block input (its
        // attention site's mixed row) while that layer runs.
        let gated = self.hp.gated.is_some();
        let mut captured: Vec<Vec<Vec<f32>>> = vec![Vec::new(); segs.len()];
        for il in self.first..self.end {
            let read = |seg: &Seg<'_>| match seg.hidden {
                Hidden::Layers(set) if gated => il > 0 && set.contains(il - 1),
                Hidden::Layers(set) => set.contains(il),
                _ => false,
            };
            let mut mixed = None;
            let tap = (gated && segs.iter().any(read)).then_some(&mut mixed);
            x = self.layer(il, &x, ple.as_ref(), segs, None, tap)?;
            let rows_of = mixed.as_ref().unwrap_or(&x);
            for (seg, rows) in segs.iter().zip(&mut captured) {
                if read(seg) {
                    rows.push(
                        rows_of
                            .narrow(1, seg.offset, seg.t)?
                            .flatten_all()?
                            .to_vec1::<f32>()?,
                    );
                }
            }
        }
        Ok((x, ple, captured))
    }

    /// The final norm and the LM head over the rows the sequences want, once
    /// the layers produced the residual stream `x` (`captured` the rows
    /// [`Hidden::Layers`] asked for).
    fn finish(
        &self,
        x: &Tensor,
        captured: &[Vec<Vec<f32>>],
        segs: &[Seg<'_>],
    ) -> candle_core::Result<Vec<Forward>> {
        let hp = &self.hp;

        // The final norm runs over every row of a sequence that wants all
        // logits or every position's hidden row, else over its last row
        // only. It is row-independent, so a row is the same bits either way.
        // The selected rows of all sequences share one norm and one LM head
        // pass: the head is the largest matrix of a small model.
        let mut outs: Vec<Forward> = (0..segs.len()).map(|_| Forward::default()).collect();
        for ((seg, layers), out) in segs.iter().zip(captured).zip(&mut outs) {
            match seg.hidden {
                Hidden::Layers(_) => {
                    let width = layers.first().map_or(hp.n_embd, |l| l.len() / seg.t);
                    out.hidden = Some(interleave_rows(layers, seg.t, width));
                }
                Hidden::Residual => {
                    out.hidden = Some(
                        x.narrow(1, seg.offset, seg.t)?
                            .flatten_all()?
                            .to_vec1::<f32>()?,
                    );
                }
                Hidden::None | Hidden::PostNorm | Hidden::PostNormAll => {}
            }
        }
        let mut parts = Vec::new();
        // Per sequence: first row among the normed rows, row count, whether
        // those are all of its rows.
        let mut plan = Vec::with_capacity(segs.len());
        let mut at = 0;
        for seg in segs {
            let all_hidden = seg.hidden == Hidden::PostNormAll;
            if seg.want == Want::None && !all_hidden {
                plan.push(None);
                continue;
            }
            let all_rows = all_hidden || seg.want == Want::All;
            let (from, n) = if all_rows {
                (seg.offset, seg.t)
            } else {
                (seg.offset + seg.t - 1, 1)
            };
            parts.push(x.narrow(1, from, n)?);
            plan.push(Some((at, n, all_rows)));
            at += n;
        }
        if parts.is_empty() {
            return Ok(outs);
        }
        let rows = Tensor::cat(&parts, 1)?.contiguous()?;
        let normed = self.final_rows(&rows)?;
        let mut logit_parts = Vec::new();
        // Per sequence: first logits row, row count.
        let mut spans = Vec::with_capacity(segs.len());
        let mut lat = 0;
        for (seg, p) in segs.iter().zip(&plan) {
            let Some((at, n, all_rows)) = *p else {
                spans.push(None);
                continue;
            };
            if matches!(seg.hidden, Hidden::PostNorm | Hidden::PostNormAll) {
                outs[spans.len()].hidden =
                    Some(normed.narrow(1, at, n)?.flatten_all()?.to_vec1::<f32>()?);
            }
            let (from, rows) = match seg.want {
                Want::None => {
                    spans.push(None);
                    continue;
                }
                Want::Last if all_rows => (at + n - 1, 1),
                Want::Last | Want::All => (at, n),
            };
            logit_parts.push(normed.narrow(1, from, rows)?);
            spans.push(Some((lat, rows)));
            lat += rows;
        }
        if logit_parts.is_empty() {
            return Ok(outs);
        }
        let head_in = Tensor::cat(&logit_parts, 1)?.contiguous()?;
        let logits = self.head(&head_in)?;
        let vocab = logits.dim(2)?;
        let flat = logits.flatten_all()?.to_vec1::<f32>()?;
        if let [Some((_, _))] = spans.as_slice() {
            outs[0].logits = Some(flat);
        } else {
            for (out, span) in outs.iter_mut().zip(&spans) {
                if let Some((at, n)) = *span {
                    out.logits = Some(flat[at * vocab..(at + n) * vocab].to_vec());
                }
            }
        }
        Ok(outs)
    }

    /// LM head over final-norm output rows: scale, soft-cap.
    fn head(&self, normed: &Tensor) -> candle_core::Result<Tensor> {
        self.cap_logits(self.lm_head()?.forward(normed)?)
    }

    /// The LM head.
    fn lm_head(&self) -> candle_core::Result<&QMatMul> {
        self.lm_head.as_ref().ok_or_else(|| {
            candle_core::Error::msg("this model holds the first layers only: no LM head")
        })
    }

    /// [`Transformer::head`] over the first `rows` vocabulary entries only
    /// (a proposal head that need not rank the whole vocabulary).
    #[cfg(feature = "provider-local-drafters")]
    fn head_rows(&self, normed: &Tensor, rows: usize) -> candle_core::Result<Tensor> {
        self.cap_logits(self.lm_head()?.forward_rows(normed, rows)?)
    }

    /// [`Transformer::head`] over the vocabulary entries indexed by `ids` only.
    #[cfg(feature = "provider-local-drafters")]
    fn head_indexed(&self, normed: &Tensor, ids: &[u32]) -> candle_core::Result<Tensor> {
        self.cap_logits(self.lm_head()?.forward_indexed(normed, ids)?)
    }

    /// The logit scale and soft-cap.
    fn cap_logits(&self, mut logits: Tensor) -> candle_core::Result<Tensor> {
        let hp = &self.hp;
        if hp.logit_scale != 1.0 {
            logits = logits.affine(1.0 / f64::from(hp.logit_scale), 0.0)?;
        }
        if hp.logit_mult != 1.0 {
            logits = logits.affine(f64::from(hp.logit_mult), 0.0)?;
        }
        if let Some(cap) = hp.logit_softcap {
            logits = logits.affine(1.0 / cap, 0.0)?.tanh()?.affine(cap, 0.0)?;
        }
        Ok(logits)
    }

    /// One transformer block over the concatenated rows `x` of the
    /// sequences `segs` describe; `tap` receives a gated block's input, its
    /// attention site's mixed rows `(1, t, n_embd)`.
    fn layer(
        &self,
        il: usize,
        x: &Tensor,
        ple: Option<&Tensor>,
        segs: &[Seg<'_>],
        ext: Option<(&ExtKv, usize)>,
        tap: Option<&mut Option<Tensor>>,
    ) -> candle_core::Result<Tensor> {
        #[cfg(not(feature = "provider-local-qwen4"))]
        let _ = tap;
        let lw = &self.layers[il - self.first];
        let t = x.dim(1)?;
        let mix = |h: &Tensor| match &lw.mixer {
            Mixer::Attention(aw) => self.attention_in(&self.attn_calls(il, segs, ext)?, aw, h),
            Mixer::Mla(mw) => self.mla_in(&self.attn_calls(il, segs, ext)?, mw, h),
            Mixer::Delta(dw) => dw.forward_segs(h, segs),
            #[cfg(feature = "provider-local-deepseek41")]
            Mixer::Csa(_) => Err(candle_core::Error::msg(
                "a hyper-connection layer runs through `hyper_trunk`",
            )),
        };
        #[cfg(feature = "provider-local-qwen4")]
        if let Some(g) = &lw.gated {
            return self.block_gated(lw, g, x, Some(segs), mix, tap);
        }
        self.block(lw, x, ple.map(|p| (p, il)), t, mix)
    }

    /// The block `lw` of a gated-residual model over the stream `x` `(1, t,
    /// S * D)`: the n-gram term when the layer has one (`ngram` gives the
    /// sequences; the prediction head passes `None`), then the mixer `mix`
    /// and the FFN, each between its site's mix and write-back. `tap`
    /// receives the block input `(1, t, D)` the mixer reads.
    #[cfg(feature = "provider-local-qwen4")]
    fn block_gated(
        &self,
        lw: &LayerWeights,
        g: &gated::Layer,
        x: &Tensor,
        ngram: Option<&[Seg<'_>]>,
        mix: impl FnOnce(&Tensor) -> candle_core::Result<Tensor>,
        tap: Option<&mut Option<Tensor>>,
    ) -> candle_core::Result<Tensor> {
        let hp = &self.hp;
        let spec = hp
            .gated
            .ok_or_else(|| candle_core::Error::msg("gated sites without a gated spec"))?;
        let eps = hp.eps as f32;
        let x = match (&lw.ngram, ngram) {
            (Some(layer), Some(segs)) => self.ngram(layer, x, segs)?,
            _ => x.clone(),
        };
        let (h, w) = g.attn.mix(&x, spec, eps)?;
        let w = w.ok_or_else(|| candle_core::Error::msg("a block site without weights"))?;
        if let Some(tap) = tap {
            *tap = Some(h.clone());
        }
        let x = gated::combine(&x, &mix(&h)?, &w, spec)?;
        let (f, w) = g.ffn.mix(&x, spec, eps)?;
        let w = w.ok_or_else(|| candle_core::Error::msg("a block site without weights"))?;
        gated::combine(&x, &lw.ffn.forward(&f, hp.act())?, &w, spec)
    }

    /// The final norm (or head site) over residual rows `(1, n, width)`.
    fn final_rows(&self, rows: &Tensor) -> candle_core::Result<Tensor> {
        let eps = self.hp.eps as f32;
        match &self.final_norm {
            FinalNorm::Rms(w) => rms(rows, w, eps),
            #[cfg(feature = "provider-local-qwen4")]
            FinalNorm::Gated(site) => {
                let spec = self
                    .hp
                    .gated
                    .ok_or_else(|| candle_core::Error::msg("a head site without a gated spec"))?;
                Ok(site.mix(rows, spec, eps)?.0)
            }
            #[cfg(feature = "provider-local-qwen4")]
            FinalNorm::Absent => Err(candle_core::Error::msg(
                "this model holds the first layers only: no final norm",
            )),
        }
    }

    /// The block `lw` over `x` `(1, t, n_embd)`: the normed input goes
    /// through `mix` (the layer's attention or delta-net mixer, already
    /// bound to its positions and cache), then the FFN, each with its
    /// residual; `ple` is Gemma 4's per-layer-embedding rows with the layer
    /// index. The trunk layers and the multi-token-prediction head share it.
    fn block(
        &self,
        lw: &LayerWeights,
        x: &Tensor,
        ple: Option<(&Tensor, usize)>,
        t: usize,
        mix: impl FnOnce(&Tensor) -> candle_core::Result<Tensor>,
    ) -> candle_core::Result<Tensor> {
        let hp = &self.hp;
        let eps = hp.eps as f32;
        let post_eps = hp.post_eps as f32;
        let rs = f64::from(hp.residual_scale);
        let scaled = |branch: Tensor| -> candle_core::Result<Tensor> {
            if hp.residual_scale == 1.0 {
                Ok(branch)
            } else {
                branch.affine(rs, 0.0)
            }
        };

        let h = match &lw.attn_norm {
            Some(w) => rms(x, w, eps)?,
            None => x.clone(),
        };
        let mut attn = mix(&h)?;
        if let Some(w) = &lw.post_attn_norm {
            attn = rms(&attn, w, post_eps)?;
        }
        let x = (x + scaled(attn)?)?;

        let mut f = match &lw.dual {
            Some(dual) => self.dual_ffn(lw, dual, &x)?,
            None => {
                let f = match &lw.ffn_norm {
                    Some(w) => rms(&x, w, eps)?,
                    None => x.clone(),
                };
                lw.ffn.forward(&f, hp.act())?
            }
        };
        if let Some(w) = &lw.post_ffw_norm {
            f = rms(&f, w, post_eps)?;
        }
        let mut x = (&x + scaled(f)?)?;

        if let (Some(layer), Some((ple, il)), Some(dim)) = (&lw.ple, ple, hp.ple_dim) {
            let slice = ple.narrow(2, il, 1)?.contiguous()?.reshape((1, t, dim))?;
            let g = (layer.inp_gate.forward(&x)?.gelu()? * slice)?;
            x = (&x + rms(&layer.proj.forward(&g)?, &layer.post_norm, eps)?)?;
        }
        match lw.out_scale {
            Some(s) => x.affine(s, 0.0),
            None => Ok(x),
        }
    }

    /// The FFN of a dual-branch layer over the residual stream `x`
    /// `(1, t, n_embd)`, before the layer's `post_ffw_norm`: the dense FFN of
    /// `ffn_norm(x)` behind `post_ffw_norm_1`, plus the routed experts of
    /// `pre_ffw_norm_2(x)` behind `post_ffw_norm_2`. The router reads
    /// `rmsnorm(x) * scale / sqrt(n_embd)`, softmaxes over all experts, keeps
    /// the top `n_used`, renormalises and multiplies each kept weight by its
    /// expert's output scale (transformers' `Gemma4TextRouter`).
    fn dual_ffn(
        &self,
        lw: &LayerWeights,
        dual: &DualFfn,
        x: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let hp = &self.hp;
        let eps = hp.eps as f32;
        let post_eps = hp.post_eps as f32;
        let FfnWeights::Moe {
            spec,
            router,
            experts,
            shared: Some(dense),
            ..
        } = &lw.ffn
        else {
            return Err(candle_core::Error::msg(
                "a dual-branch layer needs routed experts and a dense FFN",
            ));
        };
        let (_, t, n_embd) = x.dims3()?;
        let flat = x.reshape((t, n_embd))?;

        let dense_in = match &lw.ffn_norm {
            Some(w) => rms(&flat, w, eps)?,
            None => flat.clone(),
        };
        let dense_out = rms(
            &dense.forward(&dense_in, hp.act())?,
            &dual.post_dense,
            post_eps,
        )?;

        let scores = rms(&flat, &dual.ones, eps)?
            .broadcast_mul(&dual.router_scale)?
            .affine((n_embd as f64).sqrt().recip(), 0.0)?;
        let logits = router.forward(&scores)?.flatten_all()?.to_vec1::<f32>()?;
        let mut routing = route(&logits, t, spec);
        for (picks, &scale) in routing.per_expert.iter_mut().zip(&dual.expert_scale) {
            for pick in picks {
                pick.1 *= scale;
            }
        }
        let routed_in = rms(&flat, &dual.pre_moe, eps)?;
        let routed = expert_sum(experts, &routed_in, &routing, hp.act().into(), t, n_embd)?;
        let routed = Tensor::from_vec(routed, (t, n_embd), x.device())?;
        let routed = rms(&routed, &dual.post_moe, post_eps)?;

        (dense_out + routed)?.reshape((1, t, n_embd))
    }

    /// The attention calls of layer `il`: what each sequence of `segs`
    /// contributes and the K/V storage it reads and writes.
    fn attn_calls<'a>(
        &'a self,
        il: usize,
        segs: &'a [Seg<'a>],
        ext: Option<(&'a ExtKv, usize)>,
    ) -> candle_core::Result<Vec<AttnCall<'a>>> {
        let spec = &self.hp.layers[il];
        segs.iter()
            .map(|seg| {
                let kv = if spec.kv_source != usize::MAX {
                    let source = spec.kv_source;
                    let table = self.layout.layer_group[source]
                        .and_then(|g| seg.tables.get(g))
                        .ok_or_else(|| {
                            candle_core::Error::msg("the sequence has no block table")
                        })?;
                    KvAccess::Paged {
                        layer: self.cache(source)?,
                        write: spec.owns_kv(il),
                        table,
                        read_len: None,
                    }
                } else {
                    let (e, len) = ext.ok_or_else(|| {
                        candle_core::Error::msg("a drafter layer needs the target's K/V")
                    })?;
                    let (layer, table) = if spec.window.is_some() {
                        &e.sliding
                    } else {
                        &e.full
                    };
                    KvAccess::Paged {
                        layer,
                        write: false,
                        table,
                        read_len: Some(len),
                    }
                };
                // A sparse-attention layer's index rows sit in the
                // compressed group of its own layer.
                #[cfg(feature = "provider-local-qwen4")]
                let index = match (spec.qsa, self.index.get(il).and_then(Option::as_deref)) {
                    (Some(_), Some(layer)) => {
                        let table = self.layout.csa_group[il]
                            .and_then(|g| seg.tables.get(g))
                            .ok_or_else(|| {
                                candle_core::Error::msg("the sequence has no index block table")
                            })?;
                        Some(qsa::IndexAccess::Paged { layer, table })
                    }
                    _ => None,
                };
                Ok(AttnCall {
                    spec,
                    offset: seg.offset,
                    start: seg.start,
                    rope_start: seg.start,
                    t: seg.t,
                    kv,
                    #[cfg(feature = "provider-local-qwen4")]
                    index,
                })
            })
            .collect()
    }

    /// The attention of one layer over the normed input `h` `(1, T, n_embd)`
    /// of the rows the `calls` describe (all one layer's): the projections,
    /// QK-norm, RoPE and the output gate and projection run over all rows,
    /// the K/V cache write and the attention itself per call. The
    /// multi-token-prediction head runs it over its own cache.
    fn attention_in(
        &self,
        calls: &[AttnCall<'_>],
        aw: &AttnWeights,
        h: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let hp = &self.hp;
        let Some(first) = calls.first() else {
            return Err(candle_core::Error::msg("attention needs a sequence"));
        };
        let spec = first.spec;
        let t = h.dim(1)?;
        let eps = hp.eps as f32;
        let (nh, d) = (spec.n_head, spec.head_dim);

        let (q, projected) = aw.project(h, nh, spec.n_kv_head, d)?;
        // A full-width Q/K norm (OLMo 2) normalises the whole projection
        // before the heads are split.
        let full_qk = hp.behavior.qk_norm_full;
        let q = match &aw.q_norm {
            Some(w) if full_qk => rms(&q, w, eps)?,
            _ => q,
        };
        // A gated attention packs `[query | gate]` per head into the query
        // projection (each head's `2 * d` values contiguous).
        let (q, gate) = if hp.behavior.gated_attention {
            let packed = q.reshape((1, t, nh, 2 * d))?;
            (
                packed.narrow(3, 0, d)?.contiguous()?,
                Some(
                    packed
                        .narrow(3, d, d)?
                        .contiguous()?
                        .reshape((1, t, nh * d))?,
                ),
            )
        } else {
            (q.reshape((1, t, nh, d))?, None)
        };
        let q = match &aw.q_norm {
            Some(w) if !full_qk => rms(&q, w, eps)?,
            _ => q,
        };
        // A gate projection of its own reads the same normed input as Q.
        let gate = match &aw.gate {
            Some(w) => Some(w.forward(h)?),
            None => gate,
        };
        let q = q.transpose(1, 2)?.contiguous()?;
        let q = self.rotate_calls(spec, &q, calls)?;
        // Llama 4 query scaling (`mistral3`): each row by the factor of its
        // absolute position, after RoPE; one for the first `length` positions.
        let q = match hp.attn_temp {
            Some(temp) if spec.rope.is_some() => {
                let mut scales = vec![1f32; t];
                for call in calls {
                    for i in 0..call.t {
                        scales[call.offset + i] = temp.at(call.rope_start + i);
                    }
                }
                if scales.iter().all(|&s| s == 1.0) {
                    q
                } else {
                    q.broadcast_mul(&Tensor::from_vec(scales, (1, 1, t, 1), q.device())?)?
                }
            }
            _ => q,
        };

        if let Some((k, v)) = &projected {
            self.store_kv(calls, aw, k, v)?;
        }
        // A sparse-attention layer's selection: `None` for a call whose rows
        // all attend densely.
        #[cfg(feature = "provider-local-qwen4")]
        let selection = match &aw.indexer {
            Some(ix) => self.index_rows(calls, ix, h)?,
            None => vec![None; calls.len()],
        };

        let q_of = |call: &AttnCall<'_>| match calls {
            [_] => Ok(q.clone()),
            _ => q.narrow(2, call.offset, call.t),
        };
        #[cfg(feature = "provider-local-qwen4")]
        let mut outs = calls
            .iter()
            .zip(&selection)
            .map(|(call, runs)| match runs {
                Some(runs) => self.attend_runs(call, &q_of(call)?, runs),
                None => self.attend_call(call, &q_of(call)?),
            })
            .collect::<candle_core::Result<Vec<_>>>()?;
        #[cfg(not(feature = "provider-local-qwen4"))]
        let mut outs = calls
            .iter()
            .map(|call| self.attend_call(call, &q_of(call)?))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let attn = if outs.len() == 1 {
            outs.swap_remove(0)
        } else {
            Tensor::cat(&outs, 1)?
        };
        let attn = match gate {
            Some(gate) => (attn * sigmoid(&gate)?)?,
            None => attn,
        };
        aw.wo.forward(&attn)
    }

    /// The attention output `(1, t, n_head * d)` of one sequence's queries
    /// `q` `(1, n_head, t, d)` (RoPE applied, K/V already stored).
    fn attend_call(&self, call: &AttnCall<'_>, q: &Tensor) -> candle_core::Result<Tensor> {
        let AttnCall {
            spec, start, t, kv, ..
        } = *call;
        let (nh, nkv, d) = (spec.n_head, spec.n_kv_head, spec.head_dim);
        Ok(match kv {
            #[cfg(feature = "provider-local-drafters")]
            KvAccess::Slab((cache_k, cache_v)) => {
                let hi = start + t;
                let lo = window_lo(spec, start, hi);
                let l = hi - lo;
                let k = cache_k.narrow(2, lo, l)?;
                let v = cache_v.narrow(2, lo, l)?;
                let mask = if t > 1 {
                    let mask = attention_mask(start, t, lo, hi, spec.window);
                    Some(Tensor::from_vec(mask, (t, l), &Device::Cpu)?)
                } else {
                    None
                };
                attend(q, &k, &v, mask.as_ref(), spec.scale)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((1, t, nh * d))?
            }
            KvAccess::Paged {
                layer,
                table,
                read_len,
                ..
            } => {
                let shape = PoolShape {
                    n_head: nh,
                    ..layer.shape
                };
                let data = layer.lock();
                if t == 1 || ROW_EXACT.get() {
                    // Every query row over exactly the keys a decode step at
                    // its position reads (a drafter's `read_len` keys for all
                    // rows), straight out of the blocks.
                    let rows = q
                        .transpose(1, 2)?
                        .contiguous()?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let range = |i: usize| match read_len {
                        Some(len) => (window_lo(spec, start, len), len),
                        None => (window_lo(spec, start + i, start + i + 1), start + i + 1),
                    };
                    let out = attend_paged_rows(
                        &rows, t, range, table, &data.k, &data.v, shape, spec.scale,
                    )?;
                    Tensor::from_vec(out, (1, t, nh * d), &Device::Cpu)?
                } else {
                    // One batched matmul over the gathered keys.
                    let hi = start + t;
                    let lo = window_lo(spec, start, hi);
                    let l = hi - lo;
                    let k = Tensor::from_vec(
                        gather(table, lo, hi, &data.k, shape)?,
                        (1, nkv, l, d),
                        &Device::Cpu,
                    )?;
                    let v = Tensor::from_vec(
                        gather(table, lo, hi, &data.v, shape)?,
                        (1, nkv, l, d),
                        &Device::Cpu,
                    )?;
                    let mask = attention_mask(start, t, lo, hi, spec.window);
                    let mask = Tensor::from_vec(mask, (t, l), &Device::Cpu)?;
                    attend(q, &k, &v, Some(&mask), spec.scale)?
                        .transpose(1, 2)?
                        .contiguous()?
                        .reshape((1, t, nh * d))?
                }
            }
        })
    }

    /// Rotate the rows `m` `(1, heads, T, d)` of the concatenated rows of
    /// several sequences, each at its own RoPE positions (a NoPE layer passes
    /// them through).
    fn rotate_calls(
        &self,
        spec: &LayerSpec,
        m: &Tensor,
        calls: &[AttnCall<'_>],
    ) -> candle_core::Result<Tensor> {
        let Some(r) = spec.rope else {
            return Ok(m.clone());
        };
        let (table, rope_spec) = (&self.ropes[r], &self.hp.ropes[r]);
        let rows = |t: &Tensor| match calls {
            [only] => t.narrow(0, only.rope_start, only.t),
            _ => Tensor::cat(
                &calls
                    .iter()
                    .map(|c| t.narrow(0, c.rope_start, c.t))
                    .collect::<candle_core::Result<Vec<_>>>()?,
                0,
            ),
        };
        apply_rope(
            m,
            &rows(&table.cos)?,
            &rows(&table.sin)?,
            rope_spec.kind,
            rope_spec.n_dims,
        )
    }

    /// Normalise, rotate and store the key and value projections `k` and `v`
    /// `(1, T, n_kv * d)` of a K/V-owning layer, the rows of each call into
    /// the cache indices `start..` of its cache.
    fn store_kv(
        &self,
        calls: &[AttnCall<'_>],
        aw: &AttnWeights,
        k: &Tensor,
        v: &Tensor,
    ) -> candle_core::Result<()> {
        let Some(first) = calls.first() else {
            return Ok(());
        };
        let spec = first.spec;
        let t = k.dim(1)?;
        let eps = self.hp.eps as f32;
        let (nkv, d) = (spec.n_kv_head, spec.head_dim);
        let full_qk = self.hp.behavior.qk_norm_full;
        let k = match &aw.k_norm {
            Some(w) if full_qk => rms(k, w, eps)?,
            _ => k.clone(),
        };
        let k = k.reshape((1, t, nkv, d))?;
        let k = match &aw.k_norm {
            Some(w) if !full_qk => rms(&k, w, eps)?,
            _ => k,
        };
        let k = self.rotate_calls(spec, &k.transpose(1, 2)?.contiguous()?, calls)?;
        let v = v.reshape((1, t, nkv, d))?;
        let v = match &aw.v_norm {
            Some(ones) => rms(&v, ones, eps)?,
            None => v,
        };
        let v = v.transpose(1, 2)?.contiguous()?;
        for call in calls {
            let (k, v) = match calls {
                [_] => (k.clone(), v.clone()),
                _ => (
                    k.narrow(2, call.offset, call.t)?,
                    v.narrow(2, call.offset, call.t)?,
                ),
            };
            match call.kv {
                #[cfg(feature = "provider-local-drafters")]
                KvAccess::Slab((cache_k, cache_v)) => {
                    cache_k.slice_set(&k.contiguous()?, 2, call.start)?;
                    cache_v.slice_set(&v.contiguous()?, 2, call.start)?;
                }
                KvAccess::Paged {
                    layer,
                    write: true,
                    table,
                    ..
                } => {
                    let ks = k.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
                    let vs = v.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
                    let mut data = layer.lock();
                    let KvData {
                        k: pool_k,
                        v: pool_v,
                    } = &mut *data;
                    store_rows(table, call.start, call.t, &ks, pool_k, layer.shape)?;
                    store_rows(table, call.start, call.t, &vs, pool_v, layer.shape)?;
                }
                KvAccess::Paged { write: false, .. } => {
                    return Err(candle_core::Error::msg(
                        "a K/V projection needs a cache to store in",
                    ));
                }
            }
        }
        Ok(())
    }

    /// The paged K/V of the K/V-owning layer `il`.
    fn cache(&self, il: usize) -> candle_core::Result<&Arc<KvLayer>> {
        self.kv
            .get(il)
            .and_then(Option::as_ref)
            .ok_or_else(|| candle_core::Error::msg(format!("layer {il} owns no K/V cache")))
    }
}

/// Read every weight of layer `il`; a MoE layer's experts stay in the file
/// when `tiers` is set.
fn load_layer(
    loader: &mut Loader<'_>,
    hp: &Hparams,
    il: usize,
    spec: &LayerSpec,
    layout: &LayerLayout,
    tiers: Option<&Arc<ExpertStore<CpuExpert>>>,
) -> Result<LayerWeights, CucaError> {
    let n_embd = hp.n_embd;
    let blk = |part: &str| name::blk(il, part);
    let dense_ffn = hp.behavior.dual_branch_moe;
    let mixer = match (spec.delta(), spec.mla) {
        (Some(delta), _) => Mixer::Delta(Box::new(load_delta(loader, hp, il, delta, layout)?)),
        (None, Some(mla)) => Mixer::Mla(Box::new(load_mla(loader, hp, il, spec, &mla)?)),
        #[cfg(feature = "provider-local-deepseek41")]
        (None, None) if hp.behavior.compressed_attention => {
            Mixer::Csa(Box::new(hyper::load_csa(loader, hp, il, spec)?))
        }
        (None, None) => Mixer::Attention(Box::new(load_attention(loader, hp, il, spec, layout)?)),
    };

    let ffn = match (layout.ffn, hp.moe) {
        (Ffn::Dense { ff, fused }, _) => FfnWeights::Dense {
            gate_up: if fused {
                GateUp::Fused {
                    up: loader.matmul(&blk(name::FFN_UP), &[2 * ff, n_embd])?,
                    ff,
                }
            } else {
                GateUp::Split {
                    gate: loader.matmul(&blk(name::FFN_GATE), &[ff, n_embd])?,
                    up: loader.matmul(&blk(name::FFN_UP), &[ff, n_embd])?,
                }
            },
            down: loader.matmul(&blk(name::FFN_DOWN), &[n_embd, ff])?,
        },
        (
            Ffn::Moe {
                ff,
                shared_ff,
                fused,
            },
            Some(spec),
        ) => FfnWeights::Moe {
            spec,
            ext: match &hp.moe_ext {
                Some(ext) => Some(Box::new(RouterExt {
                    gating: ext.gating,
                    bias: if loader.has(&name::blk_bias(il, name::EXP_PROBS_B)) {
                        Some(
                            loader
                                .floats(&name::blk_bias(il, name::EXP_PROBS_B), &[spec.n_expert])?,
                        )
                    } else {
                        None
                    },
                    clamp: ext.clamp[il],
                    clamp_shared: ext.clamp_shared[il],
                })),
                None => None,
            },
            router: loader.matmul(&blk(name::FFN_GATE_INP), &[spec.n_expert, n_embd])?,
            experts: loader.expert_bank(il, spec.n_expert, ff, n_embd, fused, tiers)?,
            shared: match shared_ff {
                Some(sff) => Some(SharedExpert {
                    ffn: CpuExpert {
                        gate: loader.matmul(
                            &blk(if dense_ffn {
                                name::FFN_GATE
                            } else {
                                name::FFN_GATE_SHEXP
                            }),
                            &[sff, n_embd],
                        )?,
                        up: loader.matmul(
                            &blk(if dense_ffn {
                                name::FFN_UP
                            } else {
                                name::FFN_UP_SHEXP
                            }),
                            &[sff, n_embd],
                        )?,
                        down: loader.matmul(
                            &blk(if dense_ffn {
                                name::FFN_DOWN
                            } else {
                                name::FFN_DOWN_SHEXP
                            }),
                            &[n_embd, sff],
                        )?,
                    },
                    gate_inp: if hp.behavior.shared_expert_ungated || dense_ffn {
                        None
                    } else {
                        Some(loader.floats(&blk(name::FFN_GATE_INP_SHEXP), &[n_embd])?)
                    },
                }),
                None => None,
            },
        },
        (Ffn::Moe { .. }, None) => return Err(err("expert tensors without an expert count")),
    };

    let dual = match (hp.moe, layout.ffn) {
        (Some(spec), Ffn::Moe { .. }) if hp.behavior.dual_branch_moe => Some(Box::new(DualFfn {
            pre_moe: loader.vector(&blk(name::PRE_FFW_NORM_2), n_embd)?,
            post_dense: loader.vector(&blk(name::POST_FFW_NORM_1), n_embd)?,
            post_moe: loader.vector(&blk(name::POST_FFW_NORM_2), n_embd)?,
            router_scale: loader.vector(&name::blk_scale(il, name::FFN_GATE_INP), n_embd)?,
            ones: Tensor::ones(n_embd, DType::F32, &Device::Cpu).map_err(candle_err)?,
            expert_scale: loader
                .floats(&name::blk_scale(il, name::FFN_DOWN_EXPS), &[spec.n_expert])?,
        })),
        _ => None,
    };

    let (ple, out_scale) = if hp.behavior.gemma4_extras {
        let ple = match hp.ple_dim {
            Some(dim) => Some(PleLayer {
                inp_gate: loader.matmul(&blk(name::INP_GATE), &[dim, n_embd])?,
                proj: loader.matmul(&blk(name::PROJ), &[n_embd, dim])?,
                post_norm: loader.vector(&blk(name::POST_NORM), n_embd)?,
            }),
            None => None,
        };
        (ple, Some(loader.scalar(&blk(name::LAYER_OUTPUT_SCALE))?))
    } else {
        (None, None)
    };

    Ok(LayerWeights {
        attn_norm: loader.opt_vector(hp.behavior.pre_norms, &blk(name::ATTN_NORM), n_embd)?,
        mixer,
        post_attn_norm: loader.opt_vector(
            layout.post_attn_norm,
            &blk(name::POST_ATTENTION_NORM),
            n_embd,
        )?,
        ffn_norm: loader.opt_vector(
            hp.behavior.pre_norms,
            &blk(ffn_norm_part(hp.behavior.ffn_norm_is_post_attention)),
            n_embd,
        )?,
        ffn,
        dual,
        post_ffw_norm: loader.opt_vector(
            layout.post_ffw_norm,
            &blk(name::POST_FFW_NORM),
            n_embd,
        )?,
        ple,
        out_scale,
        #[cfg(feature = "provider-local-deepseek41")]
        hc: if hp.behavior.hyper_connections {
            Some(Box::new(hyper::load_hc_layer(loader, hp, il)?))
        } else {
            None
        },
        #[cfg(feature = "provider-local-qwen4")]
        gated: if hp.behavior.gated_residual {
            Some(Box::new(gated::load_layer_sites(loader, hp, il, layout)?))
        } else {
            None
        },
        #[cfg(feature = "provider-local-qwen4")]
        ngram: match &hp.ngram {
            Some(ng) if ng.layer == il => Some(Box::new(ngram::load(loader, hp, il)?)),
            _ => None,
        },
    })
}

/// Read the attention weights of layer `il`. A gated attention (Qwen 3.5)
/// stores `[query | gate]` per head in `attn_q`, twice the query width.
fn load_attention(
    loader: &mut Loader<'_>,
    hp: &Hparams,
    il: usize,
    spec: &LayerSpec,
    layout: &LayerLayout,
) -> Result<AttnWeights, CucaError> {
    let n_embd = hp.n_embd;
    let (nh, nkv, d) = (spec.n_head, spec.n_kv_head, spec.head_dim);
    let q_width = nh * d;
    let q_proj_width = if hp.behavior.gated_attention {
        2 * q_width
    } else {
        q_width
    };
    let kv_width = nkv * d;
    let blk = |part: &str| name::blk(il, part);
    let owns = spec.owns_kv(il);

    let qkv = match layout.qkv {
        Qkv::Fused => {
            if !owns {
                return Err(err(format!(
                    "layer {il}: a fused attn_qkv layer cannot share another layer's K/V"
                )));
            }
            QkvWeights::Fused(loader.linear(
                il,
                name::ATTN_QKV,
                [q_width + 2 * kv_width, n_embd],
                layout.biases.q,
            )?)
        }
        Qkv::Split => QkvWeights::Split {
            q: loader.linear(il, name::ATTN_Q, [q_proj_width, n_embd], layout.biases.q)?,
            kv: if owns {
                Some((
                    loader.linear(il, name::ATTN_K, [kv_width, n_embd], layout.biases.k)?,
                    if layout.v_from_k {
                        None
                    } else {
                        Some(loader.linear(
                            il,
                            name::ATTN_V,
                            [kv_width, n_embd],
                            layout.biases.v,
                        )?)
                    },
                ))
            } else {
                None
            },
        },
    };
    let v_norm = if hp.behavior.gemma4_extras && owns {
        Some(Tensor::ones(d, DType::F32, &Device::Cpu).map_err(candle_err)?)
    } else {
        None
    };
    Ok(AttnWeights {
        qkv,
        q_norm: loader.opt_vector(
            layout.q_norm,
            &blk(name::ATTN_Q_NORM),
            if hp.behavior.qk_norm_full { q_width } else { d },
        )?,
        k_norm: loader.opt_vector(
            layout.k_norm,
            &blk(name::ATTN_K_NORM),
            if hp.behavior.qk_norm_full {
                kv_width
            } else {
                d
            },
        )?,
        v_norm,
        gate: if layout.attn_gate {
            Some(Box::new(
                loader.matmul(&blk(name::ATTN_GATE), &[q_width, n_embd])?,
            ))
        } else {
            None
        },
        wo: loader.linear(il, name::ATTN_OUTPUT, [n_embd, q_width], layout.biases.o)?,
        #[cfg(feature = "provider-local-qwen4")]
        indexer: match spec.qsa {
            Some(q) => Some(Box::new(qsa::Indexer {
                q_proj: loader.matmul(&blk(name::INDEXER_Q_PROJ), &[q.heads * q.dim, n_embd])?,
                k_proj: loader.matmul(&blk(name::INDEXER_K_PROJ), &[q.dim, n_embd])?,
                q_norm: loader.floats(&blk(name::INDEXER_Q_NORM), &[q.dim])?,
                k_norm: loader.floats(&blk(name::INDEXER_K_NORM), &[q.dim])?,
                spec: q,
            })),
            None => None,
        },
    })
}

/// Read the latent attention weights of layer `il`: the low-rank query, the
/// latent projection, and the per-head up-projections as f32.
fn load_mla(
    loader: &mut Loader<'_>,
    hp: &Hparams,
    il: usize,
    spec: &LayerSpec,
    mla: &MlaSpec,
) -> Result<MlaWeights, CucaError> {
    let n_embd = hp.n_embd;
    let nh = spec.n_head;
    let blk = |part: &str| name::blk(il, part);
    Ok(MlaWeights {
        q_a: loader.linear(il, name::ATTN_Q_A, [mla.q_lora, n_embd], false)?,
        q_a_norm: loader.vector(&blk(name::ATTN_Q_A_NORM), mla.q_lora)?,
        q_b: loader.linear(il, name::ATTN_Q_B, [nh * mla.q_head(), mla.q_lora], false)?,
        kv_a: loader.linear(il, name::ATTN_KV_A_MQA, [mla.latent_width(), n_embd], false)?,
        kv_a_norm: loader.vector(&blk(name::ATTN_KV_A_NORM), mla.kv_lora)?,
        k_b: loader.floats(&blk(name::ATTN_K_B), &[nh, mla.kv_lora, mla.nope])?,
        v_b: loader.floats(&blk(name::ATTN_V_B), &[nh, mla.v_head, mla.kv_lora])?,
        wo: loader.linear(il, name::ATTN_OUTPUT, [n_embd, nh * mla.v_head], false)?,
    })
}

/// Read the gated delta-net weights of layer `il`.
///
/// The GGUF converter bakes everything into the stored values: `ssm_a` is
/// already `-exp(A_log)`, and the gated-norm weight multiplies directly. The
/// convolution tensor is `[conv_dim][conv_kernel]` (each channel's taps
/// contiguous; GGUF dims `[conv_kernel, conv_dim]`).
fn load_delta(
    loader: &mut Loader<'_>,
    hp: &Hparams,
    il: usize,
    delta: &DeltaSpec,
    layout: &LayerLayout,
) -> Result<DeltaWeights, CucaError> {
    let n_embd = hp.n_embd;
    let (nv, dv) = (delta.n_v_heads, delta.head_v_dim);
    let conv = loader.floats(
        &name::blk(il, name::SSM_CONV1D),
        &[delta.conv_dim(), delta.conv_kernel],
    )?;
    let kernel = DeltaKernel::new(
        *delta,
        &conv,
        loader.floats(&name::blk(il, name::SSM_NORM), &[dv])?,
        hp.eps as f32,
        loader.floats(&name::blk_bare(il, name::SSM_A), &[nv])?,
        loader.floats(&name::blk_bias(il, name::SSM_DT), &[nv])?,
    );
    let blk = |part: &str| name::blk(il, part);
    Ok(DeltaWeights {
        kernel,
        qkv_gate: merged::load_pair(
            loader,
            layout.qkv_gate_merged,
            [
                &blk(name::ATTN_QKV_GATE),
                &blk(name::ATTN_QKV),
                &blk(name::ATTN_GATE),
            ],
            [delta.conv_dim(), delta.value_dim()],
            n_embd,
        )?,
        beta_alpha: merged::load_pair(
            loader,
            layout.beta_alpha_merged,
            [
                &blk(name::SSM_BETA_ALPHA),
                &blk(name::SSM_BETA),
                &blk(name::SSM_ALPHA),
            ],
            [nv, nv],
            n_embd,
        )?,
        out: loader.matmul(&blk(name::SSM_OUT), &[n_embd, delta.value_dim()])?,
        cells: vec![Mutex::new(DeltaCell::new(delta))],
    })
}

/// One recurrent cell kind of a layer (see [`Transformer::state_cells`]).
enum Cell<'a> {
    #[cfg(feature = "provider-local-qwen4")]
    Ngram(&'a ngram::NgramLayer),
    Delta(&'a DeltaWeights),
}

impl Cell<'_> {
    fn snapshot(&self, slot: usize) -> DeltaState {
        match self {
            #[cfg(feature = "provider-local-qwen4")]
            Cell::Ngram(ng) => ng.with_cell(slot, |c| c.snapshot()),
            Cell::Delta(dw) => dw.with_cell(slot, |c| c.snapshot()),
        }
    }

    /// Whether `state` is a state of this cell.
    fn fits(&self, state: &DeltaState) -> bool {
        match self {
            #[cfg(feature = "provider-local-qwen4")]
            Cell::Ngram(ng) => ng.with_cell(0, |c| c.len()) == state.conv().len(),
            Cell::Delta(dw) => {
                let zero = DeltaState::zeros(dw.kernel.spec());
                zero.bytes() == state.bytes() && zero.conv().len() == state.conv().len()
            }
        }
    }

    fn load(&self, slot: usize, state: &DeltaState) {
        match self {
            #[cfg(feature = "provider-local-qwen4")]
            Cell::Ngram(ng) => ng.with_cell(slot, |c| c.load(state)),
            Cell::Delta(dw) => dw.with_cell(slot, |c| c.load(state)),
        }
    }

    fn reset(&self, slot: usize) {
        match self {
            #[cfg(feature = "provider-local-qwen4")]
            Cell::Ngram(ng) => ng.with_cell(slot, super::ngram::NgramCell::reset),
            Cell::Delta(dw) => dw.with_cell(slot, DeltaCell::reset),
        }
    }

    /// Rebuild the state after the first `n` rows of the slot's recorded
    /// call; `false` when the record does not hold them.
    fn restore_prefix(&self, slot: usize, n: usize) -> bool {
        match self {
            #[cfg(feature = "provider-local-qwen4")]
            Cell::Ngram(ng) => ng.with_cell(slot, |c| c.restore_prefix(n).is_ok()),
            Cell::Delta(dw) => {
                dw.restore_prefix(slot, n);
                true
            }
        }
    }
}

impl DeltaWeights {
    /// Run `f` on the recurrent state and rollback record of `slot`.
    fn with_cell<R>(&self, slot: usize, f: impl FnOnce(&mut DeltaCell) -> R) -> R {
        f(&mut self.cells[slot]
            .lock()
            .unwrap_or_else(PoisonError::into_inner))
    }

    /// Rebuild the state of `slot` after the first `n` rows of its recorded
    /// call.
    fn restore_prefix(&self, slot: usize, n: usize) {
        self.with_cell(slot, |cell| cell.restore_prefix(&self.kernel, n));
    }

    /// Grow to `n` state slots.
    fn set_slots(&mut self, n: usize) {
        let spec = *self.kernel.spec();
        self.cells
            .resize_with(n.max(1), || Mutex::new(DeltaCell::new(&spec)));
    }

    /// The layer's output `(1, T, n_embd)` for the normed input `h` `(1, T,
    /// n_embd)` of the concatenated rows of the sequences `segs` describe,
    /// advancing each sequence's slot by its rows. A sequence with `record`
    /// keeps its rows and the pre-call state for rollback.
    ///
    /// Everything per row (the five projections, the gates, the convolution,
    /// the recurrence, the gated norm) is a function of that row and the
    /// state alone, so the output rows and the final state are the same
    /// whatever the batch split ([`DeltaKernel`]): the projections run over
    /// all rows at once, the recurrence per sequence.
    fn forward_segs(&self, h: &Tensor, segs: &[Seg<'_>]) -> candle_core::Result<Tensor> {
        let t = h.dim(1)?;
        let (mixed, z) = self.qkv_gate.forward(h)?;
        let (mixed, z) = (
            mixed.flatten_all()?.to_vec1::<f32>()?,
            z.flatten_all()?.to_vec1::<f32>()?,
        );
        let (beta, alpha) = self.beta_alpha.forward(h)?;
        let (beta, decay) = self.kernel.gates(
            &beta.flatten_all()?.to_vec1::<f32>()?,
            &alpha.flatten_all()?.to_vec1::<f32>()?,
        );
        let spec = self.kernel.spec();
        let (cd, nv, vd) = (spec.conv_dim(), spec.n_v_heads, spec.value_dim());
        let mut out = vec![0.0f32; t * vd];
        for seg in segs {
            let (lo, hi) = (seg.offset, seg.offset + seg.t);
            let inputs = Rows {
                t: seg.t,
                mixed: &mixed[lo * cd..hi * cd],
                beta: &beta[lo * nv..hi * nv],
                decay: &decay[lo * nv..hi * nv],
            };
            let rows_out = self.with_cell(seg.slot, |cell| {
                if seg.record {
                    cell.begin_record(&inputs);
                }
                self.kernel
                    .scan(cell.live_mut(), &inputs, Some(&z[lo * vd..hi * vd]))
            });
            let rows_out = rows_out
                .ok_or_else(|| candle_core::Error::msg("delta-net scan returned no output"))?;
            out[lo * vd..hi * vd].copy_from_slice(&rows_out);
        }
        let out = Tensor::from_vec(out, (1, t, vd), h.device())?;
        self.out.forward(&out)
    }
}

impl AttnWeights {
    /// Query `(1, t, nh * d)` and, on K/V-owning layers, key and value
    /// `(1, t, nkv * d)` projections of `h`.
    fn project(
        &self,
        h: &Tensor,
        nh: usize,
        nkv: usize,
        d: usize,
    ) -> candle_core::Result<(Tensor, Option<KvPair>)> {
        match &self.qkv {
            QkvWeights::Fused(w) => {
                let y = w.forward(h)?;
                let (q, k) = (nh * d, nkv * d);
                Ok((
                    y.narrow(2, 0, q)?,
                    Some((y.narrow(2, q, k)?, y.narrow(2, q + k, k)?)),
                ))
            }
            QkvWeights::Split { q, kv } => {
                let q = q.forward(h)?;
                match kv {
                    Some((k, v)) => {
                        let k = k.forward(h)?;
                        let v = match v {
                            Some(v) => v.forward(h)?,
                            None => k.clone(),
                        };
                        Ok((q, Some((k, v))))
                    }
                    None => Ok((q, None)),
                }
            }
        }
    }

    /// Key and value `(1, t, nkv * d)` projections of `h` for a layer that
    /// owns K/V, without the query projection (a fused `attn_qkv` computes
    /// all three anyway).
    #[cfg(feature = "provider-local-drafters")]
    fn project_kv(
        &self,
        h: &Tensor,
        nh: usize,
        nkv: usize,
        d: usize,
    ) -> candle_core::Result<KvPair> {
        match &self.qkv {
            QkvWeights::Split {
                kv: Some((k, v)), ..
            } => {
                let k = k.forward(h)?;
                let v = match v {
                    Some(v) => v.forward(h)?,
                    None => k.clone(),
                };
                Ok((k, v))
            }
            _ => self
                .project(h, nh, nkv, d)?
                .1
                .ok_or_else(|| candle_core::Error::msg("this layer owns no K/V projections")),
        }
    }
}

impl FfnWeights {
    /// The FFN over `f` of shape `(1, t, n_embd)`.
    fn forward(&self, f: &Tensor, act: Act) -> candle_core::Result<Tensor> {
        match self {
            FfnWeights::Dense { gate_up, down } => {
                let (gate, up) = match gate_up {
                    GateUp::Split { gate, up } => (gate.forward(f)?, up.forward(f)?),
                    GateUp::Fused { up, ff } => {
                        let y = up.forward(f)?;
                        (y.narrow(2, 0, *ff)?, y.narrow(2, *ff, *ff)?)
                    }
                };
                down.forward(&(activate(&gate, act)? * up)?)
            }
            FfnWeights::Moe {
                spec,
                router,
                experts,
                shared,
                ext,
            } => {
                let (_, t, n_embd) = f.dims3()?;
                let flat = f.reshape((t, n_embd))?;
                let logits = router.forward(&flat)?.flatten_all()?.to_vec1::<f32>()?;
                let (routing, glu, shared_glu) = match ext.as_deref() {
                    None => (route(&logits, t, spec), act.into(), act.into()),
                    Some(ext) => (
                        route_with(&logits, t, spec, ext.gating, ext.bias.as_deref()),
                        Glu::clamped(act, ext.clamp),
                        Glu::clamped(act, ext.clamp_shared),
                    ),
                };
                let out = expert_sum(experts, &flat, &routing, glu, t, n_embd)?;
                let mut out = Tensor::from_vec(out, (t, n_embd), f.device())?;
                if let Some(shared) = shared {
                    out = (out + shared.forward(&flat, shared_glu)?)?;
                }
                out.reshape((1, t, n_embd))
            }
        }
    }
}

/// The routed experts' output `[t, n_embd]` (row-major) over the rows `flat`
/// for `routing`: every expert runs once over its own tokens, in ascending
/// expert order in both placements (so the accumulation order, and the
/// output, are the same), and the weighted outputs are summed per token.
fn expert_sum(
    experts: &ExpertBank,
    flat: &Tensor,
    routing: &Routing,
    glu: Glu,
    t: usize,
    n_embd: usize,
) -> candle_core::Result<Vec<f32>> {
    let mut pass = match experts {
        ExpertBank::Resident(_) => None,
        ExpertBank::Tiered { il, store } => {
            let shared = store.shared();
            shared.record(*il, routing, t);
            let needed: Vec<u32> = (0..routing.per_expert.len() as u32)
                .filter(|&e| !routing.per_expert[e as usize].is_empty())
                .collect();
            add(&shared.lookups, needed.len() as u64);
            Some(store.pass(*il, &needed))
        }
    };
    let mut out = vec![0f32; t * n_embd];
    for (e, picks) in routing.per_expert.iter().enumerate() {
        if picks.is_empty() {
            continue;
        }
        let fetched;
        let x = match (experts, pass.as_mut()) {
            (ExpertBank::Resident(all), _) => all
                .get(e)
                .ok_or_else(|| candle_core::Error::msg("expert out of range"))?,
            (ExpertBank::Tiered { .. }, Some(pass)) => {
                fetched = pass
                    .next(e as u32)
                    .map_err(|e| candle_core::Error::msg(e.to_string()))?;
                &*fetched
            }
            (ExpertBank::Tiered { .. }, None) => {
                return Err(candle_core::Error::msg("tiered experts without a pass"));
            }
        };
        x.add_picks(flat, picks, glu, &mut out)?;
    }
    Ok(out)
}

fn activate(x: &Tensor, act: Act) -> candle_core::Result<Tensor> {
    match act {
        Act::Silu => x.silu(),
        Act::Gelu => x.gelu(),
    }
}

/// RMSNorm with a learned weight (no `1 + w`).
fn rms(x: &Tensor, weight: &Tensor, eps: f32) -> candle_core::Result<Tensor> {
    rms_norm(&x.contiguous()?, weight, eps)
}

/// The captured layer outputs `layers` (each `t * width` floats, one row per
/// position) as `t` rows holding every layer's row one after the other
/// ([`Hidden::Layers`]).
fn interleave_rows(layers: &[Vec<f32>], t: usize, width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(t * width * layers.len());
    for r in 0..t {
        for layer in layers {
            out.extend_from_slice(&layer[r * width..(r + 1) * width]);
        }
    }
    out
}

/// Rotate the first `n_dims` values of every head of `x` `(1, heads, t, d)`
/// under `kind`; the remaining `d - n_dims` values pass through. `cos` and
/// `sin` are `(t, n_dims / 2)`.
pub(crate) fn apply_rope(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    kind: RopeKind,
    n_dims: usize,
) -> candle_core::Result<Tensor> {
    let rotate = match kind {
        RopeKind::Neox => rope,
        RopeKind::Norm => rope_i,
    };
    let d = x.dim(3)?;
    if n_dims == d {
        return rotate(&x.contiguous()?, cos, sin);
    }
    let rotated = rotate(&x.narrow(3, 0, n_dims)?.contiguous()?, cos, sin)?;
    Tensor::cat(&[&rotated, &x.narrow(3, n_dims, d - n_dims)?], 3)
}

/// Grouped-query attention: `q` is `(1, n_head, t, d)`, `k` and `v` are
/// `(1, n_kv, l, d)` and `mask` the additive `t x l` mask (`None` for a single
/// query, which sees every key). Query head `h` reads KV head
/// `h / (n_head / n_kv)`. The scores are scaled by `scale` before the mask.
/// The result is `(1, n_head, t, d)`.
///
/// The `n_head / n_kv` query heads of one KV head are stacked into the rows of
/// one matmul against that head's keys, so K and V are never repeated.
pub(crate) fn attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f32,
) -> candle_core::Result<Tensor> {
    let (_, n_head, t, d) = q.dims4()?;
    let (_, n_kv, l, _) = k.dims4()?;
    let rows = n_head / n_kv * t;
    let mut scores = q.reshape((1, n_kv, rows, d))?.matmul(&k.transpose(2, 3)?)?;
    if scale != 1.0 {
        scores = scores.affine(f64::from(scale), 0.0)?;
    }
    let scores = match mask {
        Some(mask) => scores
            .reshape((1, n_head, t, l))?
            .broadcast_add(mask)?
            .reshape((1, n_kv, rows, l))?,
        None => scores,
    };
    softmax_last_dim(&scores.contiguous()?)?
        .matmul(v)?
        .reshape((1, n_head, t, d))
}

/// The first key a query at cache slot `query` attends to when `hi` slots are
/// filled: a sliding window reaches back `window - 1` slots, a full-attention
/// layer starts at the first.
fn window_lo(spec: &LayerSpec, query: usize, hi: usize) -> usize {
    match spec.window {
        Some(w) => query.saturating_sub(w - 1).min(hi.saturating_sub(1)),
        None => 0,
    }
}

/// The single-sequence calls the unit tests use: one implicit sequence over
/// the model's own pools ([`Solo`]), so a test needs no block tables. The
/// engine passes its sequences' block tables explicitly.
#[cfg(test)]
impl Transformer {
    /// [`Transformer::forward_ext`] logits only, not exact.
    pub(crate) fn forward(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        want: Want,
    ) -> Result<Option<Vec<f32>>, CucaError> {
        Ok(self
            .forward_ext(tokens, start_pos, want, Hidden::None, false)?
            .logits)
    }

    /// [`Transformer::forward_batch`] over the implicit sequence (state slot
    /// 0): its blocks are allocated here; `start_pos` must equal its length.
    pub(crate) fn forward_ext(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        want: Want,
        hidden: Hidden,
        exact: bool,
    ) -> Result<Forward, CucaError> {
        let seq = self.solo.begin(start_pos, tokens.len())?;
        let history = self.solo_ids[..start_pos.min(self.solo_ids.len())].to_vec();
        let batch = Batch::single(
            tokens,
            start_pos,
            &history,
            &seq.tables,
            want,
            hidden,
            exact,
        );
        let out = self
            .forward_batch(&batch)
            .map(|mut outs| outs.swap_remove(0));
        self.solo
            .finish(seq, out.is_ok().then_some(start_pos + tokens.len()));
        if out.is_ok() {
            self.solo_ids.truncate(start_pos);
            self.solo_ids.extend_from_slice(tokens);
        }
        out
    }

    /// Drop the positions from `len` on of the implicit sequence and return
    /// how many it retains (see [`Transformer::rewind`] and
    /// [`KvPools::truncate`](super::paged::KvPools::truncate)).
    pub(crate) fn truncate_cache(&mut self, len: usize) -> usize {
        let state = self.rewind(0, len).min(self.solo.len());
        let kept = self.solo.truncate(state);
        if kept != state {
            self.rewind(0, kept);
        }
        self.solo_ids.truncate(kept);
        kept
    }

    /// Positions of the implicit sequence.
    pub(crate) fn cache_len(&self) -> usize {
        self.solo.len()
    }

    /// The implicit sequence's block tables, for a drafter that reads this
    /// target.
    #[cfg(all(feature = "provider-local-gpu", feature = "provider-local-drafters"))]
    pub(crate) fn solo_tables(&self) -> &[BlockTable] {
        self.solo.tables()
    }
}

#[cfg(test)]
mod tests {
    use candle_core::quantized::GgmlDType;

    use super::super::rope::{RopeKind, rotate_reference};
    use super::super::tiny::{
        PROMPT, TinyGemma4Moe, TinyMoe, TinyOptions, TinyQwen35, TinySpec, VOCAB, assert_close,
        load, write_gemma4_moe, write_qwen35, write_spec, write_tiny_model, write_tiny_model_with,
    };
    use super::*;

    fn logits(m: &mut Transformer, tokens: &[u32], start: usize) -> Vec<f32> {
        m.forward(tokens, start, Want::Last).unwrap().unwrap()
    }

    /// Cache and batching invariants every architecture must satisfy: a
    /// chunked prefill, a token-by-token decode and a replay after
    /// truncation all reproduce the single-shot logits.
    pub(super) fn check_invariants(model: &super::super::tiny::TinyModel, what: &str) {
        let mut whole = load(model, 32);
        let expected = logits(&mut whole, &PROMPT, 0);
        assert_eq!(expected.len(), VOCAB, "{what}");
        assert!(expected.iter().all(|v| v.is_finite()), "{what}: finite");
        let spread = expected.iter().fold(0f32, |m, v| m.max(v.abs()))
            - expected.iter().fold(f32::INFINITY, |m, v| m.min(v.abs()));
        assert!(spread > 1e-3, "{what}: logits vary across the vocabulary");

        let mut chunked = load(model, 32);
        assert!(
            chunked
                .forward(&PROMPT[..4], 0, Want::None)
                .unwrap()
                .is_none()
        );
        assert!(
            chunked
                .forward(&PROMPT[4..9], 4, Want::None)
                .unwrap()
                .is_none()
        );
        assert_close(&expected, &logits(&mut chunked, &PROMPT[9..], 9));

        let mut stepped = load(model, 32);
        assert!(
            stepped
                .forward(&PROMPT[..10], 0, Want::None)
                .unwrap()
                .is_none()
        );
        assert_close(&expected, &logits(&mut stepped, &PROMPT[10..], 10));

        // Truncate to 6 and replay the rest.
        let mut replay = load(model, 32);
        logits(&mut replay, &PROMPT, 0);
        replay.truncate_cache(6);
        assert_eq!(replay.cache_len(), 6);
        assert_close(&expected, &logits(&mut replay, &PROMPT[6..], 6));

        // `Want::All` row i equals the Last logits after i + 1 tokens.
        let mut all = load(model, 32);
        let rows = all.forward(&PROMPT, 0, Want::All).unwrap().unwrap();
        assert_eq!(rows.len(), PROMPT.len() * VOCAB);
        assert_close(&expected, &rows[(PROMPT.len() - 1) * VOCAB..]);
        let mut prefix = load(model, 32);
        let third = logits(&mut prefix, &PROMPT[..3], 0);
        assert_close(&third, &rows[2 * VOCAB..3 * VOCAB]);
    }

    #[test]
    fn gemma4_tiny_model_satisfies_the_invariants() {
        check_invariants(&write_tiny_model(), "gemma4");
    }

    /// The Gemma 4 mixture-of-experts layers (a dense FFN beside the routed
    /// experts, K as V on the full layer, per-layer K/V heads) keep every
    /// cache invariant, with the dtypes of the real file and with a mix.
    #[test]
    fn gemma4_moe_tiny_model_satisfies_the_invariants() {
        for mixed in [false, true] {
            let model = write_gemma4_moe(&TinyGemma4Moe {
                mixed,
                ..TinyGemma4Moe::default()
            });
            check_invariants(&model, "gemma4 moe");
        }
    }

    /// The dual-branch FFN of a Gemma 4 mixture-of-experts layer equals a
    /// scalar f64 evaluation of the formulas over the dequantized weights:
    /// `post_1(dense(ffn_norm x)) + post_2(experts(pre_2 x))`, the router on
    /// `rmsnorm(x) * scale / sqrt(n_embd)`, softmax, top-k, renormalised and
    /// multiplied by the per-expert scale, GELU experts on fused gate/up
    /// rows.
    #[test]
    fn gemma4_moe_ffn_matches_a_scalar_reference() {
        fn rms64(x: &[f64], w: Option<&[f64]>, eps: f64) -> Vec<f64> {
            let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
            let r = 1.0 / (mean + eps).sqrt();
            x.iter()
                .enumerate()
                .map(|(i, v)| v * r * w.map_or(1.0, |w| w[i]))
                .collect()
        }
        fn gelu64(x: f64) -> f64 {
            0.5 * x
                * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
        }
        fn matvec(w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
            (0..rows)
                .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
                .collect()
        }

        let model = write_gemma4_moe(&TinyGemma4Moe::default());
        let content = gguf::Content::open(&model.path).unwrap();
        let m = Transformer::load_dequantized(&content, 32).unwrap();
        let mut rd = Loader {
            content: &content,
            reader: content.reader(),
            dequantize: true,
            requantize: false,
        };
        let mut get = |full: String, shape: &[usize]| -> Vec<f64> {
            rd.floats(&full, shape)
                .unwrap()
                .into_iter()
                .map(f64::from)
                .collect()
        };
        let (n, t) = (64usize, 5usize);
        let (n_expert, n_used, eff, dff) = (8usize, 2usize, 32usize, 64usize);
        let eps = m.hp.eps;
        for il in [0usize, 3] {
            let blk = |part: &str| name::blk(il, part);
            let lw = &m.layers[il];
            let dual = lw.dual.as_ref().expect("a dual-branch layer");
            let x: Vec<f32> = (0..t * n)
                .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.15)
                .collect();
            let got = m
                .dual_ffn(
                    lw,
                    dual,
                    &Tensor::from_vec(x.clone(), (1, t, n), &Device::Cpu).unwrap(),
                )
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();

            let ffn_norm = get(blk(name::FFN_NORM), &[n]);
            let pre_2 = get(blk(name::PRE_FFW_NORM_2), &[n]);
            let post_1 = get(blk(name::POST_FFW_NORM_1), &[n]);
            let post_2 = get(blk(name::POST_FFW_NORM_2), &[n]);
            let (gate, up, down) = (
                get(blk(name::FFN_GATE), &[dff, n]),
                get(blk(name::FFN_UP), &[dff, n]),
                get(blk(name::FFN_DOWN), &[n, dff]),
            );
            let router = get(blk(name::FFN_GATE_INP), &[n_expert, n]);
            let router_scale = get(name::blk_scale(il, name::FFN_GATE_INP), &[n]);
            let expert_scale = get(name::blk_scale(il, name::FFN_DOWN_EXPS), &[n_expert]);
            let gate_up = get(blk(name::FFN_GATE_UP_EXPS), &[n_expert, 2 * eff, n]);
            let exps_down = get(blk(name::FFN_DOWN_EXPS), &[n_expert, n, eff]);

            let mut want = Vec::new();
            for row in x.chunks_exact(n) {
                let row: Vec<f64> = row.iter().copied().map(f64::from).collect();
                // dense branch
                let h = rms64(&row, Some(&ffn_norm), eps);
                let (g, u) = (matvec(&gate, dff, n, &h), matvec(&up, dff, n, &h));
                let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| gelu64(*g) * u).collect();
                let dense = rms64(&matvec(&down, n, dff, &a), Some(&post_1), eps);
                // router
                let scores: Vec<f64> = rms64(&row, None, eps)
                    .iter()
                    .zip(&router_scale)
                    .map(|(v, s)| v * s / (n as f64).sqrt())
                    .collect();
                let logits = matvec(&router, n_expert, n, &scores);
                let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let probs: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
                let mut order: Vec<usize> = (0..n_expert).collect();
                order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
                let kept = &order[..n_used];
                let total: f64 = kept.iter().map(|&e| probs[e]).sum();
                // routed branch
                let h2 = rms64(&row, Some(&pre_2), eps);
                let mut moe = vec![0f64; n];
                for &e in kept {
                    let w = probs[e] / total * expert_scale[e];
                    let gu = matvec(&gate_up[e * 2 * eff * n..][..2 * eff * n], 2 * eff, n, &h2);
                    let a: Vec<f64> = (0..eff).map(|i| gelu64(gu[i]) * gu[eff + i]).collect();
                    let y = matvec(&exps_down[e * n * eff..][..n * eff], n, eff, &a);
                    for (o, v) in moe.iter_mut().zip(&y) {
                        *o += w * v;
                    }
                }
                let moe = rms64(&moe, Some(&post_2), eps);
                want.extend(dense.iter().zip(&moe).map(|(a, b)| a + b));
            }
            let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (f64::from(*g) - w).abs() <= 1e-4 * scale,
                    "layer {il}, value {i}: {g} vs {w}"
                );
            }
        }
    }

    /// `mistral3`: the query of position `p` is scaled by `1 + beta *
    /// ln(1 + floor(p / original_context))`, so a prompt inside the original
    /// context (16 here) is unaffected and a longer one, in any chunking,
    /// equals itself in one pass.
    #[test]
    fn mistral3_scales_queries_by_absolute_position() {
        use crate::provider::local::gguf::Value;
        let on = TinySpec::mistral3();
        let mut off = TinySpec::mistral3();
        off.meta.retain(|(k, _)| k != "attention.temperature_scale");
        off.meta
            .push(("attention.temperature_scale".into(), Value::F32(0.0)));
        let (on, off) = (write_spec(&on), write_spec(&off));
        let prompt: Vec<u32> = (0..28u32).map(|i| (i * 5 + 3) % VOCAB as u32).collect();
        assert_eq!(
            logits(&mut load(&on, 32), &prompt[..16], 0),
            logits(&mut load(&off, 32), &prompt[..16], 0)
        );
        let whole = logits(&mut load(&on, 32), &prompt, 0);
        let plain = logits(&mut load(&off, 32), &prompt, 0);
        assert!(whole.iter().zip(&plain).any(|(a, b)| (a - b).abs() > 1e-3));
        let mut chunked = load(&on, 32);
        assert!(
            chunked
                .forward(&prompt[..9], 0, Want::None)
                .unwrap()
                .is_none()
        );
        assert!(
            chunked
                .forward(&prompt[9..20], 9, Want::None)
                .unwrap()
                .is_none()
        );
        assert_close(&whole, &logits(&mut chunked, &prompt[20..], 20));
    }

    #[test]
    fn every_architecture_satisfies_the_invariants() {
        for spec in TinySpec::all() {
            check_invariants(&write_spec(&spec), spec.arch);
        }
    }

    /// The rows of several sequences in one forward step equal, bit for bit,
    /// the same rows run one sequence at a time: the dense layers see all
    /// rows, attention and the recurrent state stay per sequence. The steps
    /// mix a joint prefill, decode rows, a sequence sitting one step out, a
    /// prefill chunk next to decode rows and a verification-shaped call.
    pub(super) fn check_batched(model: &super::super::tiny::TinyModel, what: &str) {
        use super::super::StateSlot;
        use super::super::paged::KvPools;
        use super::super::tiny::load_sized;
        type Call = (usize, &'static [u32], Want, Hidden);
        let steps: [&[Call]; 5] = [
            &[
                (0, &PROMPT[..5], Want::Last, Hidden::PostNorm),
                (1, &PROMPT[..9], Want::Last, Hidden::PostNorm),
                (2, &PROMPT[3..6], Want::None, Hidden::PostNormAll),
            ],
            &[
                (0, &[7], Want::Last, Hidden::PostNorm),
                (1, &[9], Want::Last, Hidden::None),
                (2, &[4, 5], Want::All, Hidden::PostNorm),
            ],
            &[
                (0, &[8], Want::Last, Hidden::PostNorm),
                (2, &[6], Want::Last, Hidden::PostNorm),
            ],
            &[
                (0, &[6, 3, 2, 5], Want::Last, Hidden::None),
                (1, &[2], Want::Last, Hidden::PostNorm),
                (2, &[3], Want::Last, Hidden::PostNormAll),
            ],
            &[
                (1, &[4, 9, 2], Want::All, Hidden::PostNormAll),
                (2, &[1], Want::Last, Hidden::PostNorm),
            ],
        ];
        let sizing = Sizing {
            max_sequences: 3,
            kv_tokens: 64,
            max_rows: 16,
        };
        let mut batched = load_sized(model, 32, &sizing);
        let mut pools = KvPools::new(batched.kv_layout());
        let mut seqs: Vec<_> = (0..3).map(|_| pools.seq()).collect();
        let mut solo: Vec<Transformer> = (0..3).map(|_| load(model, 32)).collect();
        let mut lens = [0usize; 3];
        // The tokens before each step (the n-gram layer of `qwen4exp` reads
        // them).
        let mut history: [Vec<u32>; 3] = Default::default();
        for (n, step) in steps.iter().enumerate() {
            for &(i, tokens, ..) in *step {
                pools.reserve(&mut seqs[i], lens[i] + tokens.len()).unwrap();
            }
            let batch = Batch {
                rows: step
                    .iter()
                    .map(|&(i, tokens, want, hidden)| super::super::SeqRows {
                        history: &history[i],
                        tokens,
                        start_pos: lens[i],
                        tables: &seqs[i].tables,
                        state: StateSlot(i),
                        want,
                        hidden,
                        greedy: false,
                    })
                    .collect(),
                exact: true,
            };
            let outs = batched.forward_batch(&batch).unwrap();
            for (&(i, tokens, want, hidden), out) in step.iter().zip(&outs) {
                let alone = solo[i]
                    .forward_ext(tokens, lens[i], want, hidden, true)
                    .unwrap();
                assert_eq!(out.logits, alone.logits, "{what}: step {n}, sequence {i}");
                assert_eq!(out.hidden, alone.hidden, "{what}: step {n}, sequence {i}");
                lens[i] += tokens.len();
            }
            for &(i, tokens, ..) in *step {
                history[i].extend_from_slice(tokens);
            }
        }
    }

    #[test]
    fn batched_rows_equal_solo_rows_for_every_architecture() {
        for spec in TinySpec::all() {
            check_batched(&write_spec(&spec), spec.arch);
        }
        check_batched(&write_tiny_model(), "gemma4");
        check_batched(&write_gemma4_moe(&TinyGemma4Moe::default()), "gemma4 moe");
        check_batched(&write_qwen35(&TinyQwen35::default()), "qwen35");
        #[cfg(feature = "provider-local-qwen4")]
        check_batched(
            &super::super::tiny::write_qwen4(&super::super::tiny::TinyQwen4::default()),
            "qwen4exp",
        );
    }

    #[test]
    fn a_batched_step_is_validated_before_anything_runs() {
        use super::super::StateSlot;
        use super::super::paged::KvPools;
        use super::super::tiny::load_sized;
        let model = write_qwen35(&TinyQwen35::default());
        let sizing = Sizing {
            max_sequences: 2,
            kv_tokens: 64,
            max_rows: 16,
        };
        let mut m = load_sized(&model, 32, &sizing);
        let mut pools = KvPools::new(m.kv_layout());
        let mut a = pools.seq();
        pools.reserve(&mut a, 4).unwrap();
        let rows = |slot: usize, start: usize| super::super::SeqRows {
            history: &[],
            tokens: &PROMPT[..2],
            start_pos: start,
            tables: &a.tables,
            state: StateSlot(slot),
            want: Want::Last,
            hidden: Hidden::None,
            greedy: false,
        };
        let run = |m: &mut Transformer, rows: Vec<super::super::SeqRows<'_>>| {
            m.forward_batch(&Batch { rows, exact: true })
        };
        assert!(run(&mut m, vec![]).is_err(), "empty batch");
        assert!(run(&mut m, vec![rows(2, 0)]).is_err(), "slot out of range");
        assert!(run(&mut m, vec![rows(0, 0), rows(0, 0)]).is_err(), "twice");
        assert!(run(&mut m, vec![rows(1, 3)]).is_err(), "wrong start");
        assert!(run(&mut m, vec![rows(1, 0)]).is_ok());
    }

    #[test]
    fn gqa_gemma4_model_satisfies_the_invariants() {
        let model = write_tiny_model_with(TinyOptions {
            n_head: 4,
            n_kv_head: 2,
            ..TinyOptions::default()
        });
        check_invariants(&model, "gemma4 gqa");
    }

    #[test]
    fn gemma4_loads_with_other_embedding_dtypes() {
        for (embd_dtype, ple_dtype) in [
            (GgmlDType::Q4_1, GgmlDType::Q5_0),
            (GgmlDType::Q5_1, GgmlDType::Q8_0),
            (GgmlDType::F16, GgmlDType::Q4_1),
        ] {
            let model = write_tiny_model_with(TinyOptions {
                embd_dtype,
                ple_dtype,
                ..TinyOptions::default()
            });
            let mut m = load(&model, 32);
            let l = logits(&mut m, &PROMPT, 0);
            assert!(
                l.iter().all(|v| v.is_finite()),
                "{embd_dtype:?}/{ple_dtype:?}"
            );
        }
    }

    #[test]
    fn forward_rejects_overflow_and_bad_input() {
        let model = write_tiny_model();
        let mut m = load(&model, 8);
        assert!(m.forward(&[], 0, Want::Last).is_err());
        assert!(
            m.forward(&PROMPT, 0, Want::Last).is_err(),
            "11 > 8 positions"
        );
        assert!(
            m.forward(&[3], 1, Want::Last).is_err(),
            "start != cache length"
        );
        assert!(
            m.forward(&[999], 0, Want::Last).is_err(),
            "token outside the vocabulary"
        );
    }

    #[test]
    fn load_rejects_context_length_above_the_model_maximum() {
        let model = write_tiny_model();
        let content = gguf::Content::open(&model.path).unwrap();
        for n in [0, 33] {
            let e = Transformer::load(&content, n).err().unwrap();
            assert!(matches!(e, CucaError::Config(_)), "{n}: {e}");
        }
    }

    /// A model of one family, stored with NORM rows, and the same weights with
    /// Q/K rows in half-split order loaded under a NEOX architecture, compute
    /// the same function: the two RoPE kinds are the same rotation in two
    /// layouts.
    #[test]
    fn norm_and_neox_rope_are_the_same_rotation_in_two_layouts() {
        let norm = TinySpec::llama();
        let mut neox = norm.clone();
        neox.arch = "qwen2";
        neox.neox_rows = true;
        let (a, b) = (write_spec(&norm), write_spec(&neox));
        let mut m_norm = load(&a, 32);
        let mut m_neox = load(&b, 32);
        assert_eq!(m_norm.hp.ropes[0].kind, RopeKind::Norm);
        assert_eq!(m_neox.hp.ropes[0].kind, RopeKind::Neox);
        assert_close(
            &logits(&mut m_norm, &PROMPT, 0),
            &logits(&mut m_neox, &PROMPT, 0),
        );
        // And a wrong pairing really is different.
        let mut wrong = norm.clone();
        wrong.arch = "qwen2";
        let c = write_spec(&wrong);
        let mut m_wrong = load(&c, 32);
        let y = logits(&mut m_wrong, &PROMPT, 0);
        let reference = logits(&mut load(&a, 32), &PROMPT, 0);
        let diff: f32 = reference.iter().zip(&y).map(|(p, q)| (p - q).abs()).sum();
        assert!(diff > 1e-2, "NEOX pairing of NORM rows must differ");
    }

    /// Fused `attn_qkv` / gate-up tensors hold the same values as separate
    /// ones and produce identical logits.
    #[test]
    fn fused_projections_match_separate_ones() {
        let fused = TinySpec::phi3();
        let mut split = fused.clone();
        split.fused_qkv = false;
        split.fused_gate_up = false;
        let (a, b) = (write_spec(&fused), write_spec(&split));
        assert_close(
            &logits(&mut load(&a, 32), &PROMPT, 0),
            &logits(&mut load(&b, 32), &PROMPT, 0),
        );
    }

    /// LongRoPE: the long factor list applies when the configured context
    /// exceeds the original context (16), the short list otherwise.
    #[test]
    fn longrope_picks_factors_by_context_length() {
        let model = write_spec(&TinySpec::phi3());
        let tokens = &PROMPT[..8];
        let long = logits(&mut load(&model, 32), tokens, 0);
        let short = logits(&mut load(&model, 16), tokens, 0);
        let diff: f32 = long.iter().zip(&short).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1e-3, "long and short factor lists must differ");
    }

    #[test]
    fn biases_change_the_output() {
        let with = write_spec(&TinySpec::qwen2());
        let mut without = TinySpec::qwen2();
        without.bias = false;
        let without = write_spec(&without);
        let a = logits(&mut load(&with, 32), &PROMPT, 0);
        let b = logits(&mut load(&without, 32), &PROMPT, 0);
        let diff: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff > 1e-2);
    }

    #[test]
    fn linear_adds_its_bias() {
        let w = Tensor::from_vec(vec![1f32, 0.0, 0.0, 1.0], (2, 2), &Device::Cpu).unwrap();
        let bias = Tensor::from_vec(vec![10f32, 20.0], 2, &Device::Cpu).unwrap();
        let lin = Linear {
            w: QMatMul::tensor(w),
            bias: Some(bias),
        };
        let x = Tensor::from_vec(vec![1f32, 2.0], (1, 1, 2), &Device::Cpu).unwrap();
        let y = lin
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(y, [11.0, 22.0]);
    }

    #[test]
    fn apply_rope_matches_the_direct_pair_formula() {
        let (heads, t, d, n_dims) = (2usize, 3usize, 8usize, 6usize);
        let values: Vec<f32> = (0..heads * t * d)
            .map(|i| ((i * 7 % 13) as f32) - 6.0)
            .collect();
        let x = Tensor::from_vec(values.clone(), (1, heads, t, d), &Device::Cpu).unwrap();
        let half = n_dims / 2;
        let cos_v: Vec<f32> = (0..t * half).map(|i| (i as f32 * 0.37).cos()).collect();
        let sin_v: Vec<f32> = (0..t * half).map(|i| (i as f32 * 0.37).sin()).collect();
        let cos = Tensor::from_vec(cos_v.clone(), (t, half), &Device::Cpu).unwrap();
        let sin = Tensor::from_vec(sin_v.clone(), (t, half), &Device::Cpu).unwrap();
        for kind in [RopeKind::Norm, RopeKind::Neox] {
            let got = apply_rope(&x, &cos, &sin, kind, n_dims)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for h in 0..heads {
                for p in 0..t {
                    let at = (h * t + p) * d;
                    let want = rotate_reference(
                        kind,
                        &values[at..at + d],
                        &cos_v[p * half..(p + 1) * half],
                        &sin_v[p * half..(p + 1) * half],
                    );
                    for (a, b) in got[at..at + d].iter().zip(&want) {
                        assert!(
                            (a - b).abs() < 1e-5,
                            "{kind:?} head {h} pos {p}: {a} vs {b}"
                        );
                    }
                }
            }
        }
    }

    /// The MoE FFN equals a per-token reference that runs every selected
    /// expert densely and sums with the routing weights.
    #[test]
    fn moe_ffn_matches_a_per_token_reference() {
        let model = write_spec(&TinySpec::qwen3moe());
        let content = gguf::Content::open(&model.path).unwrap();
        let hp = read_hparams(&content).unwrap();
        let mut loader = Loader {
            content: &content,
            reader: content.reader(),
            dequantize: true,
            requantize: false,
        };
        let layout = LayerLayout::read(&hp, 0, &hp.layers[0], &content).unwrap();
        let lw = load_layer(&mut loader, &hp, 0, &hp.layers[0], &layout, None).unwrap();
        let t = 5;
        let values: Vec<f32> = (0..t * 64)
            .map(|i| ((i * 31 % 17) as f32 - 8.0) * 0.1)
            .collect();
        let f = Tensor::from_vec(values, (1, t, 64), &Device::Cpu).unwrap();
        let got = lw.ffn.forward(&f, Act::Silu).unwrap();
        let FfnWeights::Moe {
            spec,
            router,
            experts: ExpertBank::Resident(experts),
            shared: None,
            ..
        } = &lw.ffn
        else {
            panic!("qwen3moe FFN is a mixture of resident experts");
        };
        let flat = f.reshape((t, 64)).unwrap();
        let logits = router
            .forward(&flat)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let routing = route(&logits, t, spec);
        let mut want = vec![0f32; t * 64];
        for (e, picks) in routing.per_expert.iter().enumerate() {
            for &(token, weight) in picks {
                let row = flat.narrow(0, token as usize, 1).unwrap();
                let h = (experts[e].gate.forward(&row).unwrap().silu().unwrap()
                    * experts[e].up.forward(&row).unwrap())
                .unwrap();
                let y = experts[e]
                    .down
                    .forward(&h)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                for (o, v) in want[token as usize * 64..][..64].iter_mut().zip(&y) {
                    *o += weight * v;
                }
            }
        }
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        // Every expert received a share of the tokens at least once overall,
        // and each token went to exactly two experts.
        let routed: usize = routing.per_expert.iter().map(Vec::len).sum();
        assert_eq!(routed, t * spec.n_used);
    }

    fn q35moe() -> TinyQwen35 {
        TinyQwen35 {
            moe: Some(TinyMoe {
                n_expert: 8,
                n_used: 2,
                ff: 64,
                shared_ff: 32,
            }),
            ..TinyQwen35::default()
        }
    }

    /// Qwen 3.5 MoE: the FFN is the routed experts (softmax over every
    /// expert, top-k, renormalised) plus the shared expert scaled by
    /// `sigmoid(ffn_gate_inp_shexp . x)`, checked against a per-token f64
    /// reference built from the raw tensors.
    #[test]
    fn qwen35moe_ffn_adds_the_gated_shared_expert() {
        let model = write_qwen35(&q35moe());
        let content = gguf::Content::open(&model.path).unwrap();
        let hp = read_hparams(&content).unwrap();
        assert_eq!(hp.arch.name(), "qwen35moe");
        let moe = hp.moe.unwrap();
        assert!(moe.norm_weights);
        let mut loader = Loader {
            content: &content,
            reader: content.reader(),
            dequantize: true,
            requantize: false,
        };
        let layout = LayerLayout::read(&hp, 0, &hp.layers[0], &content).unwrap();
        assert_eq!(
            layout.ffn,
            Ffn::Moe {
                ff: 64,
                shared_ff: Some(32),
                fused: false
            }
        );
        let lw = load_layer(&mut loader, &hp, 0, &hp.layers[0], &layout, None).unwrap();
        let t = 6;
        let values: Vec<f32> = (0..t * 64)
            .map(|i| ((i * 29 % 19) as f32 - 9.0) * 0.12)
            .collect();
        let f = Tensor::from_vec(values.clone(), (1, t, 64), &Device::Cpu).unwrap();
        let got = lw.ffn.forward(&f, Act::Silu).unwrap();
        let FfnWeights::Moe {
            spec,
            router,
            experts: ExpertBank::Resident(experts),
            shared: Some(shared),
            ..
        } = &lw.ffn
        else {
            panic!("qwen35moe FFN is resident experts plus a shared expert");
        };
        let flat = f.reshape((t, 64)).unwrap();
        let vec_of = |x: Tensor| x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let routing = route(&vec_of(router.forward(&flat).unwrap()), t, spec);
        let mut want = vec![0f64; t * 64];
        for (e, picks) in routing.per_expert.iter().enumerate() {
            for &(token, weight) in picks {
                let row = flat.narrow(0, token as usize, 1).unwrap();
                let h = (experts[e].gate.forward(&row).unwrap().silu().unwrap()
                    * experts[e].up.forward(&row).unwrap())
                .unwrap();
                let y = vec_of(experts[e].down.forward(&h).unwrap());
                for (o, v) in want[token as usize * 64..][..64].iter_mut().zip(&y) {
                    *o += f64::from(weight) * f64::from(*v);
                }
            }
        }
        // The routing weights of a token sum to one.
        for token in 0..t as u32 {
            let sum: f32 = routing
                .per_expert
                .iter()
                .flatten()
                .filter(|(tk, _)| *tk == token)
                .map(|(_, w)| *w)
                .sum();
            assert!((sum - 1.0).abs() < 1e-5, "token {token}: {sum}");
        }
        for token in 0..t {
            let row = flat.narrow(0, token, 1).unwrap();
            let y = vec_of(shared.ffn.forward(&row, Act::Silu).unwrap());
            let dot: f64 = values[token * 64..][..64]
                .iter()
                .zip(shared.gate_inp.as_ref().unwrap())
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            let gate = 1.0 / (1.0 + (-dot).exp());
            for (o, v) in want[token * 64..][..64].iter_mut().zip(&y) {
                *o += gate * f64::from(*v);
            }
        }
        for (a, b) in vec_of(got).iter().zip(&want) {
            assert!((f64::from(*a) - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    /// The trunk loads without reading the prediction block's experts, and
    /// the in-trunk head of an MoE model fails loudly instead of silently.
    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn qwen35moe_loads_and_refuses_the_in_trunk_head() {
        let model = write_qwen35(&q35moe());
        let m = load(&model, 32);
        assert!(m.is_hybrid());
        assert_eq!((m.hp.n_layer, m.hp.nextn_predict_layers), (5, 1));
        let content = gguf::Content::open(&model.path).unwrap();
        let e = m
            .load_head(&content, &crate::provider::local::DraftVocab::Prefix)
            .err()
            .unwrap();
        assert!(
            matches!(&e, CucaError::Config(msg) if msg.contains("qwen35moe") && msg.contains("mixture-of-experts")),
            "{e:?}"
        );
    }

    /// A hybrid MoE model under tiered placement computes the resident
    /// model's logits bit for bit, at the minimum budget and at one that
    /// holds a few experts per layer.
    #[test]
    fn qwen35moe_tiered_experts_match_resident_bit_for_bit() {
        let model = write_qwen35(&q35moe());
        let per_index = expert_bytes(&model);
        let want = greedy_run(&mut load(&model, 32));
        for experts in [2u64, 5] {
            let budget = experts * per_index;
            let mut tiered = load_tiered(&model, budget, None).unwrap();
            assert_eq!(greedy_run(&mut tiered), want, "{experts} experts");
            let stats = tiered.expert_tiers().unwrap().stats();
            assert!(stats.disk_reads > 0, "{stats:?}");
            assert!(stats.ram_resident_bytes <= budget, "{stats:?}");
        }
        let e = load_tiered(&model, 2 * per_index - 1, None).err().unwrap();
        assert!(
            matches!(&e, CucaError::Config(m) if m.contains(&format!("at least 2 ({} bytes)", 2 * per_index))),
            "{e:?}"
        );
    }

    /// A dense hybrid model whose FFN down projections rotate through the
    /// 256-value types, next to the other matrices' 32- and 64-value ones.
    pub(super) fn mixed_dense() -> TinyQwen35 {
        TinyQwen35 {
            ff: 256,
            mixed: true,
            ..TinyQwen35::default()
        }
    }

    /// A hybrid MoE model whose experts and shared experts hold the
    /// 256-value types in their down projections and every other format of
    /// the row-batched kernel elsewhere.
    pub(super) fn mixed_moe() -> TinyQwen35 {
        TinyQwen35 {
            moe: Some(TinyMoe {
                n_expert: 8,
                n_used: 2,
                ff: 256,
                shared_ff: 256,
            }),
            mixed: true,
            ..TinyQwen35::default()
        }
    }

    /// A Llama whose FFN down projections hold the 256-value types.
    fn mixed_llama() -> TinySpec {
        TinySpec {
            ff: 256,
            mixed: true,
            ..TinySpec::llama()
        }
    }

    /// The dtypes of the weights in a tiny GGUF.
    fn file_dtypes(model: &super::super::tiny::TinyModel) -> std::collections::BTreeSet<String> {
        let content = gguf::Content::open(&model.path).unwrap();
        content
            .tensor_infos
            .iter()
            .filter(|(name, _)| name.ends_with(".weight"))
            .map(|(_, info)| info.dtype.name())
            .collect()
    }

    /// The mixed models really mix: the legacy types and the K-quants are in
    /// them, and every one loads and runs a pass.
    #[test]
    fn mixed_dtype_models_hold_every_kernel_dtype() {
        let mut seen = std::collections::BTreeSet::new();
        for model in [
            write_spec(&mixed_llama()),
            write_qwen35(&mixed_dense()),
            write_qwen35(&mixed_moe()),
        ] {
            seen.extend(file_dtypes(&model));
            // Loads, and a pass runs.
            let mut m = load(&model, 32);
            let f = m.forward_ext(&PROMPT, 0, Want::Last, Hidden::None, true);
            assert!(f.unwrap().logits.unwrap().iter().all(|v| v.is_finite()));
        }
        for dtype in [
            "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2K", "Q3K", "Q4K", "Q5K", "Q6K",
        ] {
            assert!(seen.contains(dtype), "{dtype} missing from {seen:?}");
        }
    }

    /// Every format the row-batched kernel serves, alone in a model whose
    /// matrices all hold it where their rows fit it: the model loads, a pass
    /// runs, and batched rows equal solo rows bit for bit.
    #[test]
    fn every_kernel_dtype_loads_and_batches_like_solo() {
        for ty in super::super::tiny::MIXED_TYPES {
            let spec = TinySpec {
                ff: 256,
                mixed: true,
                forced: Some(ty),
                ..TinySpec::llama()
            };
            let model = write_spec(&spec);
            assert!(
                file_dtypes(&model).contains(&ty.name()),
                "{} is missing from the model",
                ty.name()
            );
            let mut m = load(&model, 32);
            let f = m.forward_ext(&PROMPT, 0, Want::Last, Hidden::None, true);
            assert!(
                f.unwrap().logits.unwrap().iter().all(|v| v.is_finite()),
                "{}",
                ty.name()
            );
            check_batched(&model, &ty.name());
        }
    }

    /// Batched rows equal solo rows bit for bit on models mixing every dtype.
    #[test]
    fn mixed_dtype_models_batch_like_solo() {
        check_batched(&write_spec(&mixed_llama()), "mixed llama");
        check_batched(&write_qwen35(&mixed_dense()), "mixed qwen35");
        check_batched(&write_qwen35(&mixed_moe()), "mixed qwen35moe");
    }

    /// Tiered placement of experts of every dtype, K-quants and I-quants
    /// included, computes the resident logits bit for bit.
    #[test]
    fn mixed_dtype_tiered_experts_match_resident_bit_for_bit() {
        let model = write_qwen35(&mixed_moe());
        let per_index = expert_bytes(&model);
        let want = greedy_run(&mut load(&model, 32));
        for experts in [2u64, 5] {
            let budget = experts * per_index;
            let mut tiered = load_tiered(&model, budget, None).unwrap();
            assert_eq!(greedy_run(&mut tiered), want, "{experts} experts");
            let stats = tiered.expert_tiers().unwrap().stats();
            assert!(stats.disk_reads > 0, "{stats:?}");
        }
    }

    #[test]
    fn kv_pool_bytes_follow_the_layout() {
        // At 32 positions every group holds 4 blocks (twice the context in
        // blocks of 16, a sliding group at most as many): the bytes are 64
        // positions of every K/V-owning layer.
        let per_position = |m: &Transformer| -> usize {
            m.hp.kv_owners()
                .map(|(_, l)| 2 * 4 * l.n_kv_head * l.head_dim)
                .sum()
        };
        // Gemma 4 tiny: 3 owners (two sliding, one full), one KV head.
        let m = load(&write_tiny_model(), 32);
        assert_eq!(m.kv_layout().blocks, [4, 4]);
        assert_eq!(m.kv_pool_bytes(), (64 * per_position(&m)) as u64);
        // Llama tiny: 4 layers x 2 KV heads x 16 dims.
        let m = load(&write_spec(&TinySpec::llama()), 32);
        assert_eq!(m.kv_layout().blocks, [4]);
        assert_eq!(m.kv_pool_bytes(), 64 * 4 * 2 * 4 * 2 * 16);
        // Qwen 3: head dim 32 differs from the embedding split.
        let m = load(&write_spec(&TinySpec::qwen3()), 32);
        assert_eq!(m.kv_pool_bytes(), 64 * 4 * 2 * 4 * 2 * 32);
        // Gemma 3 tiny: four sliding owners (window 4) and two full ones, one
        // KV head of 32 dims.
        let m = load(&write_spec(&TinySpec::gemma3()), 32);
        assert_eq!(m.kv_pool_bytes(), (64 * per_position(&m)) as u64);
        assert_eq!(m.kv_pool_bytes(), 2 * 4 * 32 * 64 * 6);
    }

    /// The Gemma 3 tiny model loaded for 1400 positions twice: the second
    /// keeps every block of its sliding layers (the reference a releasing
    /// sequence must match).
    fn releasing_and_unbounded() -> (Transformer, Transformer) {
        let model = write_spec(&TinySpec {
            context: 1400,
            ..TinySpec::gemma3()
        });
        let releasing = load(&model, 1400);
        let mut unbounded = load(&model, 1400);
        unbounded.solo.release = false;
        (releasing, unbounded)
    }

    /// Blocks of the sliding group that still hold a block, and the group
    /// of a model's sliding layers.
    fn live_sliding_blocks(m: &Transformer) -> usize {
        let g = m
            .kv_layout()
            .groups
            .iter()
            .position(|g| g.window.is_some())
            .unwrap();
        m.solo.tables()[g]
            .iter()
            .filter(|&&b| b != super::super::paged::NO_BLOCK)
            .count()
    }

    /// A sequence that releases the sliding blocks left behind its window
    /// computes what keeping every position computes, bit for bit; it holds
    /// a bounded number of blocks, rolls back within its verification rows
    /// and, asked for a length whose window was released, empties itself.
    #[test]
    fn sliding_blocks_released_behind_the_window_change_nothing() {
        let (mut releasing, mut unbounded) = releasing_and_unbounded();
        let tokens: Vec<u32> = (0..1350u32)
            .map(|i| (i * 7 + i / 5) % VOCAB as u32)
            .collect();
        let step = |m: &mut Transformer, chunk: &[u32], at: usize| {
            m.forward_ext(chunk, at, Want::Last, Hidden::None, true)
                .unwrap()
                .logits
                .unwrap()
        };
        for (i, chunk) in tokens.chunks(256).enumerate() {
            let at = i * 256;
            assert_eq!(
                step(&mut releasing, chunk, at),
                step(&mut unbounded, chunk, at),
                "chunk at {at}"
            );
        }
        // Window 4 needs three positions behind the end, rows of the
        // verification lag and the block they start in: a handful of blocks
        // of the 85 the whole sequence spans.
        assert!(live_sliding_blocks(&releasing) <= 4);
        assert_eq!(live_sliding_blocks(&unbounded), 1350usize.div_ceil(16));
        for (j, &token) in [3u32, 9, 1, 14, 6, 2, 11, 8, 5, 12].iter().enumerate() {
            let at = 1350 + j;
            assert_eq!(
                step(&mut releasing, &[token], at),
                step(&mut unbounded, &[token], at),
                "step at {at}"
            );
        }
        // A verification round's rollback stays inside what is held.
        assert_eq!(releasing.truncate_cache(1355), 1355);
        assert_eq!(unbounded.truncate_cache(1355), 1355);
        assert_eq!(
            step(&mut releasing, &[4], 1355),
            step(&mut unbounded, &[4], 1355)
        );
        assert_eq!(
            releasing.truncate_cache(100),
            0,
            "the window before 100 was released: emptied"
        );
        assert_eq!(unbounded.truncate_cache(100), 100);
        assert_eq!(live_sliding_blocks(&releasing), 0);
        // Refilled from scratch, the releasing model agrees again.
        for (i, chunk) in tokens[..101].chunks(64).enumerate() {
            step(&mut releasing, chunk, i * 64);
        }
        step(&mut unbounded, &tokens[100..101], 100);
        assert_eq!(
            step(&mut releasing, &[7], 101),
            step(&mut unbounded, &[7], 101)
        );
    }

    #[test]
    fn unknown_architecture_fails_the_load_by_name() {
        let mut spec = TinySpec::llama();
        spec.arch = "mamba2";
        let model = write_spec(&spec);
        let content = gguf::Content::open(&model.path).unwrap();
        let e = Transformer::load(&content, 32).err().unwrap();
        assert!(e.to_string().contains("`mamba2`"), "{e}");
    }

    /// A tiny MoE model of `spec`'s family with eight experts (two used) in
    /// four layers.
    fn moe_spec(spec: TinySpec) -> TinySpec {
        TinySpec {
            moe: Some((8, 2)),
            n_layer: 4,
            ..spec
        }
    }

    /// Bytes of one expert summed over the MoE layers of `model`.
    fn expert_bytes(model: &super::super::tiny::TinyModel) -> u64 {
        let content = gguf::Content::open(&model.path).unwrap();
        let hp = read_hparams(&content).unwrap();
        let n_expert = hp.moe.unwrap().n_expert;
        (0..hp.n_layer)
            .flat_map(|il| {
                [name::FFN_GATE_EXPS, name::FFN_UP_EXPS, name::FFN_DOWN_EXPS].map(|part| {
                    let info = tensor_info(&content, &name::blk(il, part)).unwrap();
                    let [_, rows, cols] = info.shape.dims() else {
                        panic!("expert tensors are 3-D");
                    };
                    ExpertSlice::read(&content, &name::blk(il, part), n_expert, *rows, *cols)
                        .unwrap()
                        .file_bytes as u64
                })
            })
            .sum()
    }

    /// Loads `model` with tiered experts under a `ram_bytes` budget (two
    /// loader threads, 32 positions), preloading the experts `warm_from` ranks.
    pub(super) fn load_tiered(
        model: &super::super::tiny::TinyModel,
        ram_bytes: u64,
        warm_from: Option<crate::provider::local::ExpertHeat>,
    ) -> Result<Transformer, CucaError> {
        let content = gguf::Content::open(&model.path).unwrap();
        let tiers = ExpertTiers {
            ram_bytes,
            loader_threads: 2,
            warm_from,
            ..ExpertTiers::default()
        };
        Transformer::load_placed(
            &content,
            32,
            &ExpertPlacement::Tiered(tiers),
            &Sizing::single(32),
            &EngramCache::default(),
        )
    }

    /// A 24-token prompt in chunks of 16 then 8 greedy steps: the logits of
    /// every call.
    pub(super) fn greedy_run(m: &mut Transformer) -> Vec<Vec<f32>> {
        let prompt: Vec<u32> = (0..24u32).map(|i| (i * 5 + 3) % VOCAB as u32).collect();
        let mut out: Vec<Vec<f32>> = Vec::new();
        let mut at = 0;
        for chunk in prompt.chunks(16) {
            let f = m.forward_ext(chunk, at, Want::Last, Hidden::None, true);
            out.push(f.unwrap().logits.unwrap());
            at += chunk.len();
        }
        for _ in 0..8 {
            let last = out.last().unwrap();
            let next = (0..last.len())
                .max_by(|&a, &b| last[a].total_cmp(&last[b]))
                .unwrap() as u32;
            let f = m.forward_ext(&[next], at, Want::Last, Hidden::None, true);
            out.push(f.unwrap().logits.unwrap());
            at += 1;
        }
        out
    }

    /// Placement only decides speed: at the smallest RAM budget (two of
    /// eight experts per layer, so nearly every routing evicts) the logits
    /// equal the resident load's bit for bit, for every MoE architecture.
    #[test]
    fn tiered_experts_match_resident_bit_for_bit() {
        for spec in [TinySpec::qwen3moe(), TinySpec::olmoe()] {
            let arch = spec.arch;
            let model = write_spec(&moe_spec(spec));
            let min = 2 * expert_bytes(&model);
            let want = greedy_run(&mut load(&model, 32));
            let mut tiered = load_tiered(&model, min, None).unwrap();
            assert_eq!(greedy_run(&mut tiered), want, "{arch}");
            let stats = tiered.expert_tiers().unwrap().stats();
            assert!(stats.disk_reads > 0, "{arch}: {stats:?}");
            assert!(stats.ram_resident_bytes <= min, "{arch}: {stats:?}");
            assert_eq!(
                stats.lookups,
                stats.ram_hits + stats.disk_reads,
                "{arch}: {stats:?}"
            );
        }
    }

    /// The fused gate/up experts of the Gemma 4 mixture of experts, tiered at
    /// the smallest budget, equal the resident load bit for bit (the dense
    /// branch, the router scales and the per-expert scales stay resident).
    #[test]
    fn gemma4_moe_tiered_experts_match_resident_bit_for_bit() {
        let model = write_gemma4_moe(&TinyGemma4Moe::default());
        let content = gguf::Content::open(&model.path).unwrap();
        let hp = read_hparams(&content).unwrap();
        let n_expert = hp.moe.unwrap().n_expert;
        let per_expert: u64 = (0..hp.n_layer)
            .map(|il| {
                let (gate, up) = ExpertSlice::read_fused(
                    &content,
                    &name::blk(il, name::FFN_GATE_UP_EXPS),
                    n_expert,
                    32,
                    64,
                )
                .unwrap();
                let down = ExpertSlice::read(
                    &content,
                    &name::blk(il, name::FFN_DOWN_EXPS),
                    n_expert,
                    64,
                    32,
                )
                .unwrap();
                (gate.file_bytes + up.file_bytes + down.file_bytes) as u64
            })
            .sum();
        let min = 2 * per_expert;
        let want = greedy_run(&mut load(&model, 32));
        let mut tiered = load_tiered(&model, min, None).unwrap();
        assert_eq!(greedy_run(&mut tiered), want);
        let stats = tiered.expert_tiers().unwrap().stats();
        assert!(stats.disk_reads > 0, "{stats:?}");
        assert!(stats.ram_resident_bytes <= min, "{stats:?}");
    }

    #[test]
    fn tiered_load_rejects_a_budget_below_n_used() {
        let model = write_spec(&moe_spec(TinySpec::qwen3moe()));
        let min = 2 * expert_bytes(&model);
        let e = load_tiered(&model, min - 1, None).err().unwrap();
        assert!(
            matches!(&e, CucaError::Config(m) if m.contains(&format!("at least 2 ({min} bytes)"))),
            "{e:?}"
        );
        let dense = write_spec(&TinySpec::llama());
        let e = load_tiered(&dense, 1 << 30, None).err().unwrap();
        assert!(
            matches!(&e, CucaError::Config(m) if m.contains("`llama` has no experts")),
            "{e:?}"
        );
    }

    /// Heat exported from one run, fed to the next load, preloads the hot
    /// experts: the first forward pass reads fewer from the file.
    #[test]
    fn warm_from_loads_the_hottest_experts_first() {
        let model = write_spec(&moe_spec(TinySpec::qwen3moe()));
        let budget = 4 * expert_bytes(&model);
        let first_pass_reads = |m: &mut Transformer| {
            let before = m.expert_tiers().unwrap().stats().disk_reads;
            let prompt: Vec<u32> = (0..24u32).map(|i| (i * 5 + 3) % VOCAB as u32).collect();
            m.forward_ext(&prompt[..16], 0, Want::Last, Hidden::None, true)
                .unwrap();
            m.expert_tiers().unwrap().stats().disk_reads - before
        };
        let mut cold = load_tiered(&model, budget, None).unwrap();
        let cold_reads = first_pass_reads(&mut cold);
        cold.truncate_cache(0);
        greedy_run(&mut cold);
        let heat = cold.expert_tiers().unwrap().heat();
        drop(cold);
        let mut warm = load_tiered(&model, budget, Some(heat)).unwrap();
        assert!(warm.expert_tiers().unwrap().stats().ram_resident_bytes > 0);
        let warm_reads = first_pass_reads(&mut warm);
        assert!(warm_reads < cold_reads, "{warm_reads} vs {cold_reads}");

        let other: crate::provider::local::ExpertHeat =
            serde_json::from_str(r#"{"n_layer":1,"n_expert":8,"counts":[1,0,0,0,0,0,0,0]}"#)
                .unwrap();
        let e = load_tiered(&model, budget, Some(other)).err().unwrap();
        assert!(
            matches!(&e, CucaError::Config(m) if m.contains("1x8") && m.contains("4x8")),
            "{e:?}"
        );
    }
}

/// The hybrid (gated delta-net) architecture: arithmetic against direct f64
/// references, bit-exact batching, and the cache snapshot semantics.
#[cfg(test)]
mod hybrid_tests {
    use crate::provider::local::gguf::Value;

    use super::super::delta::tests::{Inputs, reference};
    use super::super::paged::KvPools;
    #[cfg(feature = "provider-local-drafters")]
    use super::super::tiny::VOCAB;
    use super::super::tiny::{
        CONTEXT, Lcg, N_EMBD, PROMPT, Q35_DK, Q35_DV, Q35_HEAD, Q35_N_HEAD, Q35_N_KV,
        Q35_ROPE_DIMS, TinyModel, TinyQwen35, TinySpec, load, write_qwen35, write_spec,
    };
    use super::tests::{mixed_dense, mixed_moe};
    use super::*;

    /// The parsed GGUF header of `model`.
    pub(super) fn content_of(model: &TinyModel) -> gguf::Content {
        gguf::Content::open(&model.path).unwrap()
    }

    /// The model with every matmul weight dequantized to f32.
    pub(super) fn load_dequantized(model: &TinyModel) -> Transformer {
        Transformer::load_with(
            &content_of(model),
            CONTEXT,
            true,
            false,
            &ExpertPlacement::Resident,
            &Sizing::single(CONTEXT),
            &EngramCache::default(),
            None,
        )
        .unwrap()
    }

    /// Run `tokens` at `start` without asking for logits.
    fn feed(m: &mut Transformer, tokens: &[u32], start: usize) {
        m.forward_ext(tokens, start, Want::None, Hidden::None, true)
            .unwrap();
    }

    /// Run `tokens` at `start` and return the logits `want` selects.
    pub(super) fn step(m: &mut Transformer, tokens: &[u32], start: usize, want: Want) -> Vec<f32> {
        m.forward_ext(tokens, start, want, Hidden::None, true)
            .unwrap()
            .logits
            .unwrap()
    }

    /// One sequence's rows `0..t` at slot 0, as a forward step builds it.
    pub(super) fn solo_seg(t: usize, tables: &[BlockTable]) -> Seg<'_> {
        Seg {
            start: 0,
            offset: 0,
            t,
            tables,
            slot: 0,
            record: false,
            want: Want::None,
            hidden: Hidden::None,
            tokens: &[],
            history: &[],
        }
    }

    /// A model that ran `tokens` one at a time (the cold reference).
    fn cold(model: &TinyModel, tokens: &[u32]) -> Transformer {
        let mut m = load(model, CONTEXT);
        for (i, t) in tokens.iter().enumerate() {
            feed(&mut m, &[*t], i);
        }
        m
    }

    /// Every delta-net layer's live state (history, then matrices).
    fn live(m: &Transformer) -> Vec<Vec<f32>> {
        m.delta_layers()
            .map(|dw| {
                dw.with_cell(0, |c| {
                    let s = c.live();
                    [s.history(), s.matrices()].concat()
                })
            })
            .collect()
    }

    /// Floats held by every delta-net layer's state and snapshots.
    fn held(m: &Transformer) -> usize {
        m.delta_layers()
            .map(|dw| dw.with_cell(0, |c| c.held_floats()))
            .sum()
    }

    /// The tensor `name` of `model` dequantized to f64.
    pub(super) fn tensor(model: &TinyModel, name: &str) -> Vec<f64> {
        let content = content_of(model);
        content
            .reader()
            .tensor(name, &Device::Cpu)
            .unwrap()
            .dequantize(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect()
    }

    /// `w` is `rows x cols` row-major.
    pub(super) fn matvec(w: &[f64], cols: usize, x: &[f64]) -> Vec<f64> {
        w.chunks(cols)
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    #[test]
    #[cfg(feature = "provider-local-drafters")]
    fn the_trunk_loads_and_the_prediction_block_stays_in_the_file() {
        let model = write_qwen35(&TinyQwen35::default());
        let m = load(&model, CONTEXT);
        assert!(m.is_hybrid());
        assert_eq!((m.hp.n_layer, m.hp.nextn_predict_layers), (5, 1));
        let kinds: Vec<bool> = m
            .layers
            .iter()
            .map(|l| matches!(l.mixer, Mixer::Delta(_)))
            .collect();
        assert_eq!(kinds, [true, true, true, false, true]);
        // Block 5 is not a trunk layer, but its tensors stay loadable.
        let content = content_of(&model);
        let mut loader = Loader {
            content: &content,
            reader: content.reader(),
            dequantize: false,
            requantize: false,
        };
        loader
            .matmul(&name::blk(5, name::NEXTN_EH_PROJ), &[N_EMBD, 2 * N_EMBD])
            .unwrap();
        for part in [
            name::NEXTN_ENORM,
            name::NEXTN_HNORM,
            name::NEXTN_SHARED_HEAD_NORM,
        ] {
            loader.vector(&name::blk(5, part), N_EMBD).unwrap();
        }
        // The logits are finite and depend on the prompt.
        let mut m = load(&model, CONTEXT);
        let a = step(&mut m, &PROMPT, 0, Want::Last);
        assert_eq!(a.len(), VOCAB);
        assert!(a.iter().all(|v| v.is_finite()));
        let b = step(&mut load(&model, CONTEXT), &PROMPT[..8], 0, Want::Last);
        assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-3));
    }

    /// The tiny model's delta-net layer, run on random rows, equals a direct
    /// f64 implementation of Qwen3_5GatedDeltaNet (projections, gates,
    /// convolution, l2 norms, the delta rule, the gated norm, `ssm_out`) on
    /// the same dequantized weights; so do the final convolution history and
    /// state matrices.
    #[test]
    fn delta_layer_matches_an_f64_reference() {
        let model = write_qwen35(&TinyQwen35::default());
        let m = load_dequantized(&model);
        let Mixer::Delta(dw) = &m.layers[1].mixer else {
            panic!("layer 1 is a delta-net layer");
        };
        let spec = *m.hp.layers[1].delta().unwrap();
        let (vd, nv) = (spec.value_dim(), spec.n_v_heads);
        let t = 7;
        let h = Lcg(77).values(t * N_EMBD, 1.0);

        let blk = |part: &str| name::blk(1, part);
        let wqkv = tensor(&model, &blk(name::ATTN_QKV));
        let wz = tensor(&model, &blk(name::ATTN_GATE));
        let wb = tensor(&model, &blk(name::SSM_BETA));
        let wa = tensor(&model, &blk(name::SSM_ALPHA));
        let wo = tensor(&model, &blk(name::SSM_OUT));
        let a_neg = tensor(&model, &name::blk_bare(1, name::SSM_A));
        let dt_bias = tensor(&model, &name::blk_bias(1, name::SSM_DT));
        let conv: Vec<f32> = tensor(&model, &blk(name::SSM_CONV1D))
            .iter()
            .map(|&v| v as f32)
            .collect();

        let (mut mixed, mut z, mut beta, mut decay) = (vec![], vec![], vec![], vec![]);
        for row in h.chunks(N_EMBD) {
            let x: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
            mixed.extend(matvec(&wqkv, N_EMBD, &x).iter().map(|&v| v as f32));
            z.extend(matvec(&wz, N_EMBD, &x).iter().map(|&v| v as f32));
            // beta = sigmoid(ssm_beta x); g = ssm_a * softplus(ssm_alpha x + dt_bias).
            for b in matvec(&wb, N_EMBD, &x) {
                beta.push((1.0 / (1.0 + (-b).exp())) as f32);
            }
            for (head, a) in matvec(&wa, N_EMBD, &x).iter().enumerate() {
                let pre = a + dt_bias[head];
                let softplus = if pre > 20.0 { pre } else { pre.exp().ln_1p() };
                decay.push((a_neg[head] * softplus).exp() as f32);
            }
        }
        assert_eq!((beta.len(), decay.len()), (t * nv, t * nv));
        let inputs = Inputs {
            mixed,
            z,
            beta,
            decay,
        };
        let (o, want_s, want_hist) = reference(&spec, &dw.kernel, &conv, &inputs, t);
        let want: Vec<f64> = o.chunks(vd).flat_map(|r| matvec(&wo, vd, r)).collect();

        let input = Tensor::from_vec(h, (1, t, N_EMBD), &Device::Cpu).unwrap();
        let got = dw
            .forward_segs(&input, &[solo_seg(t, &[])])
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (f64::from(*g) - w).abs() <= 1e-4 * scale,
                "output {i}: {g} vs {w}"
            );
        }
        let (matrices, history) = dw.with_cell(0, |c| {
            let s = c.live();
            (s.matrices().to_vec(), s.history().to_vec())
        });
        for (what, got, want) in [("state", matrices, want_s), ("history", history, want_hist)] {
            assert_eq!(got.len(), want.len(), "{what}");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (f64::from(*g) - w).abs() <= 1e-4 * w.abs().max(1.0),
                    "{what} {i}: {g} vs {w}"
                );
            }
        }
    }

    /// The tiny model's gated attention layer equals a direct f64 attention:
    /// the `[query | gate]` per-head packing, per-head QK-RMSNorm (weight
    /// multiplies directly), partial NEOX rotary over the first
    /// `rope.dimension_count` dimensions, grouped-query causal attention, and
    /// the output gated by `sigmoid(gate)`.
    #[test]
    fn gated_attention_layer_matches_an_f64_reference() {
        let model = write_qwen35(&TinyQwen35::default());
        let m = load_dequantized(&model);
        let Mixer::Attention(aw) = &m.layers[3].mixer else {
            panic!("layer 3 is the attention layer");
        };
        let (nh, nkv, d, rd) = (Q35_N_HEAD, Q35_N_KV, Q35_HEAD, Q35_ROPE_DIMS);
        let t = 6;
        let h = Lcg(78).values(t * N_EMBD, 1.0);
        let w = |part: &str| tensor(&model, &name::blk(3, part));
        let (wq, wk, wv, wo) = (
            w(name::ATTN_Q),
            w(name::ATTN_K),
            w(name::ATTN_V),
            w(name::ATTN_OUTPUT),
        );
        let (qn, kn) = (w(name::ATTN_Q_NORM), w(name::ATTN_K_NORM));
        let eps = 1e-6f64;
        let rms = |v: &[f64], weight: &[f64]| -> Vec<f64> {
            let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64 + eps).sqrt();
            v.iter().zip(weight).map(|(x, w)| x * inv * w).collect()
        };
        // NEOX over the first `rd` values: pair (i, i + rd / 2).
        let rotate = |v: &mut [f64], pos: usize| {
            for i in 0..rd / 2 {
                let angle = pos as f64 * 1e7f64.powf(-(2.0 * i as f64) / rd as f64);
                let (c, s) = (angle.cos(), angle.sin());
                let (a, b) = (v[i], v[i + rd / 2]);
                v[i] = a * c - b * s;
                v[i + rd / 2] = b * c + a * s;
            }
        };
        let mut qs = vec![vec![0f64; nh * d]; t];
        let mut gates = vec![vec![0f64; nh * d]; t];
        let mut ks = vec![vec![0f64; nkv * d]; t];
        let mut vs = vec![vec![0f64; nkv * d]; t];
        for (pos, row) in h.chunks(N_EMBD).enumerate() {
            let x: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
            let packed = matvec(&wq, N_EMBD, &x);
            for head in 0..nh {
                let at = head * 2 * d;
                let mut q = rms(&packed[at..at + d], &qn);
                rotate(&mut q, pos);
                qs[pos][head * d..(head + 1) * d].copy_from_slice(&q);
                gates[pos][head * d..(head + 1) * d].copy_from_slice(&packed[at + d..at + 2 * d]);
            }
            let (k, v) = (matvec(&wk, N_EMBD, &x), matvec(&wv, N_EMBD, &x));
            for head in 0..nkv {
                let mut kh = rms(&k[head * d..(head + 1) * d], &kn);
                rotate(&mut kh, pos);
                ks[pos][head * d..(head + 1) * d].copy_from_slice(&kh);
            }
            vs[pos].copy_from_slice(&v);
        }
        let mut want = Vec::new();
        for pos in 0..t {
            let mut o = vec![0f64; nh * d];
            for head in 0..nh {
                let kv = head / (nh / nkv);
                let q = &qs[pos][head * d..(head + 1) * d];
                let scores: Vec<f64> = (0..=pos)
                    .map(|j| {
                        let k = &ks[j][kv * d..(kv + 1) * d];
                        q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt()
                    })
                    .collect();
                let top = scores.iter().fold(f64::MIN, |a, &b| a.max(b));
                let exps: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for (j, e) in exps.iter().enumerate() {
                    for c in 0..d {
                        o[head * d + c] += e / sum * vs[j][kv * d + c];
                    }
                }
            }
            for (x, g) in o.iter_mut().zip(&gates[pos]) {
                *x *= 1.0 / (1.0 + (-g).exp());
            }
            want.extend(matvec(&wo, nh * d, &o));
        }

        let input = Tensor::from_vec(h, (1, t, N_EMBD), &Device::Cpu).unwrap();
        let mut pools = KvPools::new(m.kv_layout());
        let mut seq = pools.seq();
        pools.reserve(&mut seq, t).unwrap();
        let segs = [solo_seg(t, &seq.tables)];
        let calls = m.attn_calls(3, &segs, None).unwrap();
        let got = m
            .attention_in(&calls, aw, &input)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (f64::from(*g) - w).abs() <= 1e-4 * scale,
                "output {i}: {g} vs {w}"
            );
        }
    }

    /// A prefill in any chunking, with any rows requested, equals token by
    /// token: the same logits and hidden rows and the same recurrent state,
    /// bit for bit.
    #[test]
    fn prefill_in_any_chunking_equals_token_by_token_bit_for_bit() {
        for spec in [TinyQwen35::default(), mixed_dense(), mixed_moe()] {
            chunking_equals_token_by_token(&write_qwen35(&spec));
        }
    }

    fn chunking_equals_token_by_token(model: &super::super::tiny::TinyModel) {
        let mut stepped = load(model, CONTEXT);
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut hidden: Vec<Vec<f32>> = Vec::new();
        for (i, t) in PROMPT.iter().enumerate() {
            let f = stepped
                .forward_ext(&[*t], i, Want::Last, Hidden::PostNorm, true)
                .unwrap();
            rows.push(f.logits.unwrap());
            hidden.push(f.hidden.unwrap());
        }
        assert!(rows[10].iter().any(|v| v.abs() > 1e-3));

        for chunks in [
            vec![11],
            vec![4, 5, 2],
            vec![1, 10],
            vec![10, 1],
            vec![3, 3, 3, 2],
        ] {
            let mut m = load(model, CONTEXT);
            let (mut at, mut got, mut got_hidden) = (0, Vec::new(), Vec::new());
            for n in &chunks {
                let f = m
                    .forward_ext(&PROMPT[at..at + n], at, Want::All, Hidden::PostNorm, true)
                    .unwrap();
                got.extend(f.logits.unwrap());
                got_hidden.extend(f.hidden.unwrap());
                at += n;
            }
            assert_eq!(got, rows.concat(), "chunks {chunks:?}");
            assert_eq!(got_hidden, hidden.concat(), "chunks {chunks:?}");
            assert_eq!(live(&m), live(&stepped), "chunks {chunks:?}");
        }

        // Only the last row requested (what prefill does).
        let mut last = load(model, CONTEXT);
        feed(&mut last, &PROMPT[..6], 0);
        assert_eq!(step(&mut last, &PROMPT[6..], 6, Want::Last), rows[10]);
    }

    /// A rejected call (a token outside the vocabulary, a wrong start) is
    /// refused before any state moves: the model carries on exactly as a
    /// cold one.
    #[test]
    fn a_rejected_call_leaves_the_state_untouched() {
        let model = write_qwen35(&TinyQwen35::default());
        let mut m = load(&model, CONTEXT);
        feed(&mut m, &PROMPT[..4], 0);
        assert!(m.forward(&[999], 4, Want::Last).is_err());
        assert!(m.forward(&PROMPT[4..], 5, Want::Last).is_err());
        assert_eq!(m.cache_len(), 4);
        assert_eq!(live(&m), live(&cold(&model, &PROMPT[..4])));
    }

    #[test]
    fn truncate_returns_the_retained_length_and_attention_models_keep_min() {
        let model = write_spec(&TinySpec::llama());
        let mut m = load(&model, CONTEXT);
        assert!(!m.is_hybrid());
        assert_eq!(m.rollback_rows(), usize::MAX);
        step(&mut m, &PROMPT, 0, Want::Last);
        assert_eq!(m.truncate_cache(99), 11);
        assert_eq!(m.truncate_cache(11), 11);
        assert_eq!(m.truncate_cache(6), 6);
        assert_eq!(m.cache_len(), 6);
        assert_eq!(m.truncate_cache(0), 0);
        assert_eq!(m.truncate_cache(5), 0);
    }

    /// A hybrid model can only return to its end (or into the rows of a
    /// recorded call) and falls back to zero for anything else; a snapshot
    /// brings back a position bit for bit.
    #[test]
    fn rewind_falls_back_to_zero_and_a_snapshot_restores_a_position() {
        let model = write_qwen35(&TinyQwen35::default());
        let want_full = step(
            &mut cold(&model, &PROMPT[..10]),
            &PROMPT[10..],
            10,
            Want::Last,
        );

        // Anything below the end restarts from zero.
        let mut m = load(&model, CONTEXT);
        step(&mut m, &PROMPT, 0, Want::Last);
        assert_eq!(m.rollback_rows(), MAX_VERIFY_ROWS);
        assert_eq!(m.truncate_cache(11), 11);
        assert_eq!(m.truncate_cache(40), 11);
        assert_eq!(m.truncate_cache(10), 0);
        assert_eq!(m.cache_len(), 0);
        assert!(live(&m).iter().flatten().all(|&v| v == 0.0));

        // A snapshot after the 6-token prefix brings that position back,
        // keys and values of the first six positions untouched.
        let mut m = load(&model, CONTEXT);
        feed(&mut m, &PROMPT[..6], 0);
        let snapshot = m.snapshot(0).unwrap();
        step(&mut m, &PROMPT[6..], 6, Want::Last);
        assert_eq!(m.rewind(0, 6), 0, "the state itself cannot go back");
        m.restore(0, &snapshot, 6).unwrap();
        assert_eq!(m.solo.truncate(6), 6);
        assert_eq!(live(&m), live(&cold(&model, &PROMPT[..6])));
        // Replaying from there reproduces the cold run bit for bit.
        feed(&mut m, &PROMPT[6..10], 6);
        assert_eq!(step(&mut m, &PROMPT[10..], 10, Want::Last), want_full);
        // The snapshot is a copy: it restores again, and a foreign one or a
        // slot out of range is refused.
        m.rewind(0, 6);
        m.restore(0, &snapshot, 6).unwrap();
        assert_eq!(live(&m), live(&cold(&model, &PROMPT[..6])));
        assert!(m.restore(1, &snapshot, 6).is_err(), "one slot only");
        assert!(m.restore(0, &snapshot[1..], 6).is_err(), "wrong layers");
    }

    /// After a `Want::All` call over several rows every intermediate length
    /// can be returned to, the state is the one a cold run has there, and
    /// the logits that follow are bit-identical to the cold run's.
    #[test]
    fn verify_rows_roll_back_to_every_prefix_bit_for_bit() {
        let model = write_qwen35(&TinyQwen35::default());
        let first = 4;
        let mut stepped = load(&model, CONTEXT);
        let mut per_row = Vec::new();
        for (i, t) in PROMPT.iter().enumerate() {
            per_row.push(step(&mut stepped, &[*t], i, Want::Last));
        }
        for keep in first..PROMPT.len() {
            let mut m = load(&model, CONTEXT);
            feed(&mut m, &PROMPT[..first], 0);
            let all = step(&mut m, &PROMPT[first..], first, Want::All);
            // The rows themselves are the single-step logits.
            assert_eq!(all, per_row[first..].concat(), "rows, keep {keep}");

            assert_eq!(m.truncate_cache(keep), keep, "keep {keep}");
            assert_eq!(m.cache_len(), keep);
            let mut reference = cold(&model, &PROMPT[..keep]);
            assert_eq!(live(&m), live(&reference), "state, keep {keep}");
            assert_eq!(
                step(&mut m, &PROMPT[keep..], keep, Want::Last),
                step(&mut reference, &PROMPT[keep..], keep, Want::Last),
                "next logits, keep {keep}"
            );
        }

        // The record survives rollbacks: back to the call's start in any
        // order, until the next forward call replaces it.
        let mut m = load(&model, CONTEXT);
        feed(&mut m, &PROMPT[..first], 0);
        step(&mut m, &PROMPT[first..], first, Want::All);
        assert_eq!(m.truncate_cache(9), 9);
        assert_eq!(m.truncate_cache(6), 6);
        assert_eq!(m.truncate_cache(first), first, "the pre-call state");
        assert_eq!(live(&m), live(&cold(&model, &PROMPT[..first])));
        step(&mut m, &PROMPT[first..8], first, Want::All);
        assert_eq!(m.truncate_cache(6), 6);
        assert_eq!(live(&m), live(&cold(&model, &PROMPT[..6])));
    }

    #[test]
    fn the_verify_record_ends_with_the_next_call_and_is_bounded() {
        let model = write_qwen35(&TinyQwen35::default());
        let tokens: Vec<u32> = (0..24).map(|i| (i % 15 + 1) as u32).collect();

        // Another forward call ends the record.
        let mut m = load(&model, CONTEXT);
        feed(&mut m, &tokens[..3], 0);
        step(&mut m, &tokens[3..8], 3, Want::All);
        step(&mut m, &tokens[8..9], 8, Want::Last);
        assert_eq!(m.truncate_cache(5), 0, "the record ended");

        // A call over one row records nothing (there is no inside).
        let mut m = load(&model, CONTEXT);
        feed(&mut m, &tokens[..3], 0);
        step(&mut m, &tokens[3..4], 3, Want::All);
        assert_eq!(m.truncate_cache(3), 0);

        // The bound: 17 rows are restorable, 18 are not.
        for (rows, restorable) in [(MAX_VERIFY_ROWS, true), (MAX_VERIFY_ROWS + 1, false)] {
            let mut m = load(&model, CONTEXT);
            feed(&mut m, &tokens[..2], 0);
            step(&mut m, &tokens[2..2 + rows], 2, Want::All);
            let kept = m.truncate_cache(10);
            assert_eq!(kept, if restorable { 10 } else { 0 }, "{rows} rows");
            if restorable {
                assert_eq!(live(&m), live(&cold(&model, &tokens[..10])));
            }
        }

        // Below the record there is no state to return to, inside it the
        // record answers.
        let prepare = || {
            let mut m = load(&model, CONTEXT);
            feed(&mut m, &tokens[..3], 0);
            feed(&mut m, &tokens[3..5], 3);
            step(&mut m, &tokens[5..10], 5, Want::All);
            m
        };
        let mut m = prepare();
        assert_eq!(m.truncate_cache(4), 0, "below the record: zero");
        assert!(live(&m).iter().flatten().all(|&v| v == 0.0));
        let mut m = prepare();
        assert_eq!(m.truncate_cache(7), 7, "inside the record");
        assert_eq!(live(&m), live(&cold(&model, &tokens[..7])));
    }

    #[test]
    fn memory_follows_the_documented_formulas() {
        let model = write_qwen35(&TinyQwen35::default());
        let mut m = load(&model, CONTEXT);
        let spec = *m.hp.layers[0].delta().unwrap();
        assert_eq!(
            (spec.conv_dim(), spec.key_dim(), spec.value_dim()),
            (96, 16, 64)
        );
        // (conv_kernel - 1) x conv_dim history plus n_v matrices dk x dv.
        assert_eq!(spec.state_floats(), 3 * 96 + 4 * Q35_DK * Q35_DV);
        assert_eq!(m.hp.recurrent_state_bytes(), 4 * 4 * spec.state_floats());
        // One attention layer (layer 3) owns K/V.
        // 4 blocks (twice the 32 positions, 16 each) of one layer's rows.
        assert_eq!(
            m.kv_pool_bytes(),
            (4 * 16 * 2 * 4 * Q35_N_KV * Q35_HEAD) as u64
        );
        assert_eq!(m.hp.kv_owners().count(), 1);

        let state = 4 * spec.state_floats();
        let per_row = spec.conv_dim() + 2 * spec.n_v_heads;
        assert_eq!(held(&m), state, "only the live state at first");
        feed(&mut m, &PROMPT[..5], 0);
        assert_eq!(held(&m), state);
        let rows = 4;
        step(&mut m, &PROMPT[5..5 + rows], 5, Want::All);
        // Plus the pre-call copy and `conv_dim + 2 n_v` floats per row.
        assert_eq!(held(&m), 2 * state + 4 * rows * per_row);
        // Nothing grows with the context: the next record reuses the buffers.
        step(&mut m, &PROMPT[9..11], 9, Want::All);
        assert_eq!(held(&m), 2 * state + 4 * 2 * per_row);
    }

    #[test]
    fn inconsistent_hybrid_files_fail_the_load_naming_the_cause() {
        let load_err = |s: TinyQwen35| {
            let model = write_qwen35(&s);
            let content = content_of(&model);
            Transformer::load(&content, CONTEXT)
                .err()
                .unwrap()
                .to_string()
        };
        // The convolution tensor holds 4 taps, the metadata says 3.
        let msg = load_err(TinyQwen35 {
            meta: vec![("ssm.conv_kernel".into(), Value::U32(3))],
            ..TinyQwen35::default()
        });
        assert!(
            msg.contains("ssm_conv1d") && msg.contains("expected shape"),
            "{msg}"
        );
        // Interval 5 makes layer 3 a delta-net layer, which has attention
        // tensors only.
        let msg = load_err(TinyQwen35 {
            meta: vec![("full_attention_interval".into(), Value::U32(5))],
            ..TinyQwen35::default()
        });
        assert!(msg.contains("blk.3.ssm_conv1d.weight"), "{msg}");
        // A value-head count the tensors do not match.
        let msg = load_err(TinyQwen35 {
            meta: vec![("ssm.time_step_rank".into(), Value::U32(8))],
            ..TinyQwen35::default()
        });
        assert!(msg.contains("expected shape"), "{msg}");
    }

    #[test]
    fn equal_head_counts_and_a_two_tap_convolution_work_too() {
        // As many key heads as value heads (the 0.8B shape) and a 2-tap
        // convolution: the generic code path, not just the defaults.
        let spec = TinyQwen35 {
            n_k_heads: 4,
            n_v_heads: 4,
            conv_kernel: 2,
            ..TinyQwen35::default()
        };
        let model = write_qwen35(&spec);
        let mut whole = load(&model, CONTEXT);
        let rows = step(&mut whole, &PROMPT, 0, Want::All);
        let mut stepped = load(&model, CONTEXT);
        let mut want = Vec::new();
        for (i, t) in PROMPT.iter().enumerate() {
            want.extend(step(&mut stepped, &[*t], i, Want::Last));
        }
        assert_eq!(rows, want);
        assert!(rows.iter().all(|v| v.is_finite()));
    }
}
