//! The generic transformer forward pass behind `provider-local`: any GGUF
//! architecture in the [`arch`] table runs through the same code, on the CPU
//! (candle, [`cpu`]) or on a GPU (burn/CubeCL, `gpu`, `provider-local-gpu`).
//!
//! Every dimension comes from the GGUF metadata and tensor shapes
//! ([`params::Hparams`], [`layout::LayerLayout`]); the loader holds no
//! checkpoint constants, and an unsupported checkpoint (unknown architecture,
//! per-layer value length different from the key length, a tensor dtype
//! candle cannot read) is rejected with an error naming the cause.
//!
//! # What the forward pass covers
//!
//! Following llama.cpp's `llm_build_*` graphs, selected per architecture by
//! [`arch::Arch::behavior`] and per layer by [`params::LayerSpec`]:
//!
//! - grouped-query attention with an optional Q/K/V/O bias, fused `attn_qkv`,
//!   per-head QK-norm, a per-layer score scale, and causal or
//!   sliding-window masks (per-layer pattern);
//! - RoPE ([`rope`]): adjacent-pair (`NORM`) or half-split (`NEOX`) pairing,
//!   partial rotary dimensions, a base per layer type, linear and YaRN
//!   scaling, per-pair factors (`rope_freqs`, LongRoPE short/long with the
//!   attention factor) and NoPE layers;
//! - RMSNorm (the weight multiplies directly: GGUF files bake Gemma's `+1`
//!   in), optional post-attention and post-FFN norms, embedding scale,
//!   residual scale, logit scale and final logit soft-cap;
//! - SwiGLU / GeGLU FFNs with separate or fused gate and up projections;
//! - top-k mixture of experts (router softmax, optional renormalisation);
//! - tied or separate output head;
//! - Gemma 4 specifics: shared K/V layers, per-layer embeddings, weightless
//!   value norm, per-layer output scale;
//! - Qwen 3.5 specifics ([`arch::Arch::Qwen35`]): a hybrid stack of gated
//!   delta-net layers ([`delta`]: a causal depthwise convolution and a
//!   recurrent delta-rule matrix state per value head, no K/V cache) and, in
//!   every `full_attention_interval`-th layer, gated full attention
//!   (`attn_q` packs `[query | gate]` per head, the output is multiplied by
//!   `sigmoid(gate)`) with partial NEOX RoPE over `rope.dimension_count`
//!   dimensions (text positions make the multimodal sections irrelevant); the
//!   FFN norm is the tensor named `post_attention_norm`; the trailing
//!   `nextn_predict_layers` blocks are a multi-token-prediction head, not
//!   trunk layers: the trunk loaders ignore them and their tensors stay in
//!   the file for the head ([`layout::name`] `nextn.*`), which
//!   `mtp::Drafter::InTrunk` drives (module docs of `cpu::NextnHead`). The
//!   final-norm hidden rows it reads, one per position, come from
//!   `forward_ext(.., Hidden::PostNormAll, ..)`. The GPU engine runs only the
//!   gated-residual head of `qwen4exp` ([`gpu::GpuNextnHead`]); a Qwen 3.5
//!   head asked for on a GPU fails to load.
//!
//! # Cache rollback
//!
//! K/V rows are positional: dropping a position just lowers the cache
//! length. A delta-net layer's state summarises every token before the
//! current end, cannot be truncated and cannot be undone, so
//! [`Model::rewind`] returns the number of positions a model really
//! retained, and a hybrid model retains only positions it holds a state for
//! (each running sequence owns a state slot, [`StateSlot`]):
//!
//! - the slot's current end (the live state);
//! - the verify record: after a `Want::All` call over `2..=17` rows
//!   ([`cpu::MAX_VERIFY_ROWS`], one drafter verification round: the pending
//!   token and up to 16 drafts) every position inside the call (`start ..
//!   start + rows`, the position before its first row included), until the
//!   next forward call. Its state is rebuilt, not stored per row: the model
//!   keeps one copy of the state before the call and the per-row inputs of
//!   the recurrence, and replays the first rows of the call on rollback,
//!   bit for bit as the original run computed them. That costs one state
//!   copy per verification round instead of one per row.
//!
//! Any other requested length falls back to `0` (recompute everything, from
//! the zero state). A forward call that fails half-way empties the slots of
//! its sequences (a partly advanced state cannot be repaired). A prefill in
//! any chunking, a token-by-token run and a restore-and-replay produce the
//! same logits and state bit for bit.
//!
//! A snapshot ([`Model::snapshot`], [`Model::restore`]) is a copy of one
//! slot's state, which the engine's prefix store keeps next to the K/V
//! blocks of the same prefix. The GPU engine follows the same rules for the
//! live state, the snapshots (its states are immutable device tensors, so
//! a snapshot is a set of handles and costs nothing) and the verify record:
//! it keeps handles to the state before the call and to the call's projected
//! rows, and replays the first rows of the call with the recurrence kernel,
//! which computes them bit for bit as the call did.
//!
//! The engine consumes the returned length: it truncates its sequence's block
//! tables to the retained prefix, prefills from there and reports that as the
//! reused prompt tokens. Every model looks a prompt up in the prefix store
//! ([`paged::KvPools::lookup`]); a hybrid model also needs the snapshot of
//! the position, so it resumes from the nearest block boundary it has one
//! for. While prefilling a prompt the engine snapshots a hybrid model's state
//! at the block boundary below the last end-of-turn token (the end of the
//! last complete message: the generation prompt that follows is what chat
//! templates rewrite on the next turn; a prompt without one is snapshotted
//! below its end), so the next turn of a conversation restarts from there and
//! the output equals a cold run's.
//!
//! # Batching
//!
//! [`Model::forward_batch`] runs the rows of several sequences ([`Batch`],
//! one [`SeqRows`] per sequence) in one pass: embeddings, projections, FFN and
//! the LM head see the concatenation of all rows (each weight is read once
//! per step), while attention, the K/V block writes and a hybrid model's
//! recurrent scan stay per sequence, against that sequence's block tables and
//! state slot. On the CPU, with `exact`, a sequence's rows are bit-identical
//! to running it alone.
//!
//! # Memory
//!
//! - Weights stay quantized (every dtype of [`qmm`]: the legacy blocks, the
//!   K-quants, the I-quants, IQ4_NL, TQ1_0, TQ2_0, MXFP4 and NVFP4, read
//!   from the file's own blocks by the row-batched kernel); norm vectors,
//!   biases and float-typed matmul
//!   weights (including `per_layer_model_proj`, BF16 in the published Gemma 4
//!   files) are held as f32, and a quantized token embedding table stays
//!   quantized and dequantizes the rows it looks up. Resident weights are
//!   about the file size.
//! - Expert tensors are split once at load into one quantized 2-D weight per
//!   expert, so a mixture-of-experts model also costs its file size, and the
//!   transient memory of a forward pass is independent of the expert count:
//!   tokens are grouped by expert, each expert runs on its own tokens
//!   only, and the FFN transient is `tokens * n_embd` f32. With
//!   `ExpertPlacement::Tiered` the experts are not loaded: [`tier`] reads
//!   them from the file on demand into bounded per-layer caches (RAM, and
//!   device memory on a GPU), so expert memory is the configured budgets.
//! - The token embedding is held once (quantized) and shared with the tied
//!   LM head. `per_layer_token_embd` (Gemma 4, 1.32 GB in E2B Q4_0) is never
//!   loaded: each token's row is read from the GGUF file with a seek and
//!   dequantized by [`quant::dequant_row`].
//! - The K/V cache is paged and preallocated ([`paged`]): only the layers
//!   that own K/V store them, in pools of blocks of 16 positions, 8 bytes
//!   times 16 times `n_kv_head` times `head_dim` per block (f32 keys and
//!   values) per K/V-owning layer, with that layer's own head count and head
//!   dimension. Layers with the same window share block ids (a group). A
//!   full-attention group holds `kv_tokens` positions (twice `context_length`
//!   by default on the CPU, one context plus at most 4096 on a GPU and in a layer-stage chain on any device) shared by every running sequence and the
//!   cached prefixes, so a finished request's blocks stay cached while the
//!   next runs; a sliding-window group holds `ceil((window - 1 + rows) / 16) +
//!   2` blocks per running sequence plus up to `kv_tokens - context_length`
//!   positions of cached prefixes ([`paged::KvLayout::new`];
//!   [`paged::KvLayout::pool_bytes`] sums it all). A sliding-window block is
//!   released once every position in it is before the window of the next
//!   query; the rollback of a draft round (at most 16 rows past the accepted
//!   length) never needs a released block. Prefix hits shorten by whole
//!   blocks until every group still holds the blocks its window needs.
//! - A hybrid model's recurrent state is independent of the context length:
//!   the state is 4 bytes times the sum, over the delta-net layers, of
//!   `(conv_kernel - 1) * conv_dim + n_v_heads * head_k_dim * head_v_dim`
//!   (Qwen3.5-0.8B: 18 layers of 1.12 MB, 20.2 MB).
//!   Every state slot (one per sequence that can run, `max_sequences`) keeps
//!   that state live and, once a model verifies drafts, the verify record: one
//!   more copy and `4 * (conv_dim + 2 * n_v_heads)` bytes per verified row per
//!   layer (at most 17 rows: 445 KB per row over the 18 layers of the 0.8B
//!   model, 7.6 MB for 17). The prefix store keeps one more copy per snapshot
//!   (at most `max_sequences + 4`).
//! - The K/V cache of a hybrid model covers its attention layers only:
//!   `kv_cache_bytes` counts just the K/V-owning layers (24,576 bytes per
//!   position for the 0.8B model: 6 attention layers with 2 KV heads of
//!   256).
//! - The K/V cache of a latent-attention model (Mistral Small 4) is one row of
//!   `kv_lora + rot` floats per position and layer (`4 * 16 * (kv_lora +
//!   rot)` bytes per block and layer, from [`params::LayerSpec::kv_floats_per_position`]):
//!   1,280 bytes per position and layer, 46,080 over its 36 layers. The value
//!   is the first `kv_lora` columns of the key row, so the pool holds no values.
//! - The multi-token-prediction head of a Qwen 3.5 `*-MTP` file, when the
//!   engine drafts with it, adds its block's quantized weights (21.7 MB for
//!   the 0.8B model) and a K/V cache of one attention layer
//!   (`2 * 4 * n_kv_head * head_dim` bytes per position, 4 KB for the 0.8B
//!   model: 33.5 MB at 8192 positions) for each state slot (the engine forks
//!   the head once per `max_sequences`); see `cpu::NextnHead`.
//! - RoPE cos/sin tables are built once for `context_length` positions, one
//!   pair per distinct rotary embedding.
//! - A prefill call processes at most [`prefill_chunk`] tokens, which bounds
//!   the transient `n_head * chunk * context_length` f32 score matrix of a
//!   full-attention layer to `n_head * 8 MB`.

pub(crate) mod arch;
#[cfg(feature = "provider-local-distributed")]
pub(crate) mod chain;
pub(crate) mod cpu;
pub(crate) mod csa;
#[cfg(feature = "provider-local-gpu")]
pub(crate) mod csa_kernel;
pub(crate) mod delta;
#[cfg(feature = "provider-local-gpu")]
pub(crate) mod delta_kernel;
#[cfg(feature = "provider-local-drafters")]
pub(crate) mod dflash2;
#[cfg(all(feature = "provider-local-gpu", feature = "provider-local-drafters"))]
pub(crate) mod dflash_kernel;
#[cfg(feature = "provider-local-drafters")]
pub(crate) mod draft_vocab;
pub(crate) mod engram;
pub(crate) mod engram_io;
pub(crate) mod gated;
#[cfg(all(feature = "provider-local-gpu", feature = "provider-local-qwen4"))]
pub(crate) mod gated_kernel;
#[cfg(feature = "provider-local-gpu")]
pub(crate) mod gpu;
#[cfg(feature = "provider-local-gpu")]
pub(crate) mod greedy_kernel;
#[cfg(feature = "provider-local-deepseek41")]
pub(crate) mod hc;
#[cfg(all(feature = "provider-local-gpu", feature = "provider-local-deepseek41"))]
pub(crate) mod hc_kernel;
#[cfg(feature = "provider-local-deepseek41")]
pub(crate) mod kvquant;
pub(crate) mod layout;
#[cfg(feature = "provider-local-gpu")]
pub(crate) mod mla_kernel;
pub(crate) mod moe;
#[cfg(feature = "provider-local-gpu")]
pub(crate) mod moe_kernel;
#[cfg(feature = "provider-local-drafters")]
pub(crate) mod mtp;
pub(crate) mod ngram;
#[cfg(feature = "provider-local-gpu")]
pub(crate) mod norm_kernel;
pub(crate) mod paged;
#[cfg(feature = "provider-local-gpu")]
pub(crate) mod paged_kernel;
pub(crate) mod params;
mod pool;
#[cfg(all(feature = "provider-local-gpu", feature = "provider-local-deepseek41"))]
pub(crate) mod qdq_kernel;
pub(crate) mod qmm;
pub(crate) mod qsa;
pub(crate) mod quant;
pub(crate) mod rope;
pub(crate) mod split;
pub(crate) mod tier;
#[cfg(test)]
pub(crate) mod tiny;
#[cfg(feature = "provider-local-gpu")]
pub(crate) mod topk_kernel;
#[cfg(feature = "provider-local-gpu")]
pub(crate) mod tp;

use crate::provider::local::gguf;
use candle_core::Device;

use self::layout::name;
use self::params::Hparams;
use self::rope::{CosSin, Factors};
use super::{EngramCache, ExpertPlacement, ExpertTiers, LocalDevice};
use crate::error::CucaError;
use crate::types::ProviderEndpoint;

pub(crate) fn err(message: impl Into<String>) -> CucaError {
    CucaError::provider(ProviderEndpoint::Local, message)
}

pub(crate) fn candle_err(e: candle_core::Error) -> CucaError {
    err(e.to_string())
}

pub(crate) fn meta_err(key: &str, e: impl std::fmt::Display) -> CucaError {
    err(format!("GGUF metadata `{key}`: {e}"))
}

/// Which logits a forward pass returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Want {
    /// None: the pass only fills the K/V cache (prefill chunks that precede
    /// the last skip the LM head).
    None,
    /// The next-token logits of the last token: `vocab` values.
    Last,
    /// The logits after every token: `tokens * vocab` values, row-major.
    /// Speculative verification reads one row per drafted position.
    All,
}

/// Which recurrent-state slot of a hybrid model a sequence's rows advance:
/// each running sequence of a hybrid model owns one (`0..max_sequences`).
/// An attention-only model has no state and ignores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateSlot(pub(crate) usize);

/// The rows one sequence contributes to a forward step.
pub(crate) struct SeqRows<'a> {
    /// The tokens, at positions `start_pos..`.
    pub(crate) tokens: &'a [u32],
    pub(crate) start_pos: usize,
    /// The sequence's tokens before `start_pos` (at least the last few; empty
    /// is allowed for a sequence that starts at 0): a model that hashes
    /// n-grams of the tokens reads the ones ahead of the first row here.
    pub(crate) history: &'a [u32],
    /// The sequence's block tables, one per K/V group of the model, holding
    /// every block the rows write.
    pub(crate) tables: &'a [paged::BlockTable],
    /// The recurrent state the rows advance (hybrid models).
    pub(crate) state: StateSlot,
    /// Which logits the step returns for this sequence.
    pub(crate) want: Want,
    /// Which final-norm hidden rows it returns next to them.
    pub(crate) hidden: cpu::Hidden,
    /// The caller reads only the greedy choice of each logits row (a greedy
    /// request): a model may return [`Forward::picks`](cpu::Forward::picks)
    /// instead of the logits. The GPU engine does, choosing on the device;
    /// the others return the logits.
    #[cfg_attr(
        not(feature = "provider-local-gpu"),
        expect(dead_code, reason = "only the GPU engine returns picks")
    )]
    pub(crate) greedy: bool,
}

/// One forward step over the rows of several sequences, see
/// [`Model::forward_batch`].
pub(crate) struct Batch<'a> {
    pub(crate) rows: Vec<SeqRows<'a>>,
    /// Every row equals, bit for bit, what a single-token step computes
    /// (guaranteed on the CPU; on a GPU the rows agree only up to float
    /// rounding).
    pub(crate) exact: bool,
}

impl<'a> Batch<'a> {
    /// A step over one sequence in state slot 0 (the unit tests).
    #[cfg(test)]
    pub(crate) fn single(
        tokens: &'a [u32],
        start_pos: usize,
        history: &'a [u32],
        tables: &'a [paged::BlockTable],
        want: Want,
        hidden: cpu::Hidden,
        exact: bool,
    ) -> Self {
        Self {
            rows: vec![SeqRows {
                tokens,
                start_pos,
                history,
                tables,
                state: StateSlot(0),
                want,
                hidden,
                greedy: false,
            }],
            exact,
        }
    }
}

/// What the scheduler knows of a sequence when it plans a step and the model
/// can use around the pass; see [`Model::forward_batch_hinting`].
pub(crate) struct StepHint<'a> {
    /// The sequence's state slot, which the step's row of it carries.
    #[cfg(feature = "provider-local-distributed")]
    pub(crate) slot: StateSlot,
    /// The sequence's tokens up to the end of this step.
    pub(crate) history: &'a [u32],
    /// The tokens of its next prompt chunk (empty when there is none): the
    /// model starts reading their Engram rows once the pass has run.
    pub(crate) next: &'a [u32],
    /// The scheduler snapshots the slot's recurrent state after this pass
    /// ([`Model::snapshot`]): a chain's workers take their copies during the
    /// pass instead of in a call of their own.
    #[cfg(feature = "provider-local-distributed")]
    pub(crate) snapshot: bool,
}

/// The recurrent state of a hybrid model at one position (a copy of every
/// delta-net layer's state), kept by the prefix store next to the K/V blocks
/// of the same prefix. On a GPU the state tensors are immutable, so a
/// snapshot is a set of handles.
pub(crate) enum RecurrentSnapshot {
    Cpu(Vec<delta::DeltaState>),
    #[cfg(feature = "provider-local-gpu")]
    Gpu(gpu::GpuSnapshot),
    /// Both halves of a model with layers offloaded to the GPU.
    #[cfg(feature = "provider-local-gpu")]
    Split(split::SplitSnapshot),
    /// The local stage's and every worker's state of a model whose first
    /// layers run on other machines (`chain`).
    #[cfg(feature = "provider-local-distributed")]
    Chain(chain::ChainSnapshot),
}

impl RecurrentSnapshot {
    /// Bytes the snapshot holds.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            RecurrentSnapshot::Cpu(layers) => layers.iter().map(delta::DeltaState::bytes).sum(),
            #[cfg(feature = "provider-local-gpu")]
            RecurrentSnapshot::Gpu(snapshot) => snapshot.bytes(),
            #[cfg(feature = "provider-local-gpu")]
            RecurrentSnapshot::Split(snapshot) => snapshot.bytes(),
            #[cfg(feature = "provider-local-distributed")]
            RecurrentSnapshot::Chain(snapshot) => snapshot.bytes(),
        }
    }
}

/// Additive attention mask for `t` queries at positions `start..start + t`
/// against the cached keys `lo..hi`, row-major `t x (hi - lo)`.
///
/// An entry is `0.0` when key position `p` satisfies `p <= query` and, for a
/// sliding layer (`window = Some(w)`), `query - p < w`; `NEG_INFINITY`
/// elsewhere.
pub(crate) fn attention_mask(
    start: usize,
    t: usize,
    lo: usize,
    hi: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let l = hi - lo;
    let mut mask = vec![f32::NEG_INFINITY; t * l];
    for (i, row) in mask.chunks_exact_mut(l.max(1)).enumerate().take(t) {
        let query = start + i;
        let first = match window {
            Some(w) => lo.max((query + 1).saturating_sub(w)),
            None => lo,
        };
        let last = query.min(hi.saturating_sub(1));
        if first <= last {
            row[first - lo..=last - lo].fill(0.0);
        }
    }
    mask
}

/// Most tokens one prefill call processes: bounds the transient score matrix
/// (`n_head * chunk * context_length` f32 per full-attention layer).
pub(crate) fn prefill_chunk(context_length: usize) -> usize {
    (2_097_152 / context_length.max(1)).clamp(16, 256)
}

/// Rows of a prefill step of a model whose routed experts are tiered, when
/// its attention keeps no context-wide score matrix ([`prefill_rows`]).
pub(crate) const TIERED_PREFILL_ROWS: usize = 4096;

/// Most tokens one prefill call of the model `hp` processes by default.
///
/// Usually [`prefill_chunk`]. With tiered experts a step costs the reads of
/// every expert some row of it routes to, and `n` rows of a model that picks
/// `k` of `E` experts touch `E (1 - (1 - k / E)^n)` distinct experts per layer
/// (98 % of them at 256 rows for `E = 384`, `k = 6`): the read cost of a step
/// is nearly independent of its rows past that, so throughput grows with the
/// rows, and the step is [`TIERED_PREFILL_ROWS`]. That is allowed only for
/// attention that never builds an `n_head * chunk * context_length` score
/// matrix (compressed sparse attention scores one row and head at a time with
/// an online softmax); any other attention keeps the [`prefill_chunk`] bound.
pub(crate) fn prefill_rows(hp: &Hparams, context_length: usize, tiered: bool) -> usize {
    let base = prefill_chunk(context_length);
    if tiered && hp.moe.is_some() && hp.csa.is_some() {
        base.max(TIERED_PREFILL_ROWS)
    } else {
        base
    }
}

/// Most rows one forward call writes: the largest [`prefill_chunk`], and the
/// widest verification call ([`cpu::MAX_VERIFY_ROWS`]). The sliding-window
/// block pools are sized for it ([`paged::KvLayout::new`]).
#[cfg(any(
    feature = "provider-local-drafters",
    feature = "provider-local-distributed",
    test
))]
pub(crate) fn max_call_rows(context_length: usize) -> usize {
    prefill_chunk(context_length).max(cpu::MAX_VERIFY_ROWS)
}

/// The per-pair factors of `spec`, read from the tensor its [`Factors`]
/// names, validated against the rotated pair count.
fn rope_factors(
    content: &gguf::Content,
    hp: &Hparams,
    spec: &rope::RopeSpec,
    context_length: usize,
) -> Result<Option<Vec<f32>>, CucaError> {
    let tensor = match spec.factors {
        Factors::None => return Ok(None),
        Factors::Freqs => name::ROPE_FREQS,
        Factors::LongShort if context_length > hp.n_ctx_orig => name::ROPE_FACTORS_LONG,
        Factors::LongShort => name::ROPE_FACTORS_SHORT,
    };
    let values = content
        .reader()
        .tensor(tensor, &Device::Cpu)
        .and_then(|q| q.dequantize(&Device::Cpu))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| err(format!("tensor `{tensor}`: {e}")))?;
    if values.len() != spec.n_dims / 2 {
        return Err(err(format!(
            "tensor `{tensor}`: {} factors for {} rotated pairs",
            values.len(),
            spec.n_dims / 2
        )));
    }
    if values.iter().any(|f| !f.is_finite() || *f <= 0.0) {
        return Err(err(format!(
            "tensor `{tensor}`: factors must be finite and positive"
        )));
    }
    Ok(Some(values))
}

/// Cosine and sine tables for every distinct rotary embedding of `hp`, for
/// `context_length` positions.
pub(crate) fn build_rope_tables(
    content: &gguf::Content,
    hp: &Hparams,
    context_length: usize,
) -> Result<Vec<CosSin>, CucaError> {
    hp.ropes
        .iter()
        .map(|spec| {
            let factors = rope_factors(content, hp, spec, context_length)?;
            Ok(spec.tables(factors.as_deref(), context_length))
        })
        .collect()
}

/// Reject a context length of zero or above the checkpoint maximum.
pub(crate) fn check_context(hp: &Hparams, context_length: usize) -> Result<(), CucaError> {
    if context_length == 0 || context_length > hp.n_ctx_train {
        return Err(CucaError::Config(format!(
            "context_length {context_length} exceeds the model maximum {}",
            hp.n_ctx_train
        )));
    }
    Ok(())
}

/// Read the hyperparameters of the file whose index is `content`.
///
/// # Errors
///
/// [`CucaError::Provider`] for a DFlash drafter file (it needs a target, see
/// `mtp::Drafter`) or whatever [`Hparams::from_metadata`] rejects.
pub(crate) fn read_hparams(content: &gguf::Content) -> Result<Hparams, CucaError> {
    if content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .is_some_and(|a| a == arch::DFLASH_ARCH)
    {
        return Err(err(format!(
            "`{}` is a block-diffusion drafter, not a standalone model: pass it as the `drafter` of the model it was trained for",
            arch::DFLASH_ARCH
        )));
    }
    Hparams::from_metadata(&content.metadata, &|n| content.tensor_infos.contains_key(n))
}

/// The placement of a model that runs entirely on the CPU, from one set for
/// a GPU device: the same tiers without the device tier.
fn cpu_experts(experts: &ExpertPlacement) -> ExpertPlacement {
    match experts {
        // The CPU keeps every expert in RAM already.
        ExpertPlacement::Resident | ExpertPlacement::Host { .. } => ExpertPlacement::Resident,
        ExpertPlacement::Tiered(tiers) => ExpertPlacement::Tiered(ExpertTiers {
            device_bytes: 0,
            ..tiers.clone()
        }),
    }
}

/// Whether an Engram layer or the n-gram layer of `hp` is in `range`: the
/// stage that holds one opens the table.
#[cfg(feature = "provider-local-distributed")]
fn holds_engram(hp: &Hparams, range: split::LayerRange) -> bool {
    hp.engram
        .as_ref()
        .is_some_and(|es| es.layers.iter().any(|&il| range.contains(il)))
        || hp.ngram.as_ref().is_some_and(|ng| range.contains(ng.layer))
}

/// What a GPU backend reports of the adapter behind a device (see
/// [`LocalDevice`](super::LocalDevice) and [`GpuInfo`](super::GpuInfo)).
#[cfg(feature = "provider-local-gpu")]
pub(crate) struct Adapter {
    /// The adapter's name as its driver reports it; empty when none.
    pub(crate) name: String,
    /// No card behind it: a CPU adapter or a software rasterizer.
    pub(crate) software: bool,
}

/// The loaded model on the device `LocalModelConfig::device` selected: candle
/// on the CPU, burn on a GPU, or both with some layers offloaded to the GPU
/// ([`split`]), or with the first layers on other machines (`chain`). All
/// expose the same calls the engine makes.
// One `Model` exists per engine, so the size gap between the variants costs
// nothing worth a box.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Model {
    Cpu(cpu::Transformer),
    #[cfg(feature = "provider-local-gpu")]
    Gpu(gpu::GpuTransformer),
    #[cfg(feature = "provider-local-gpu")]
    Split(split::SplitModel),
    /// The last layers here, the first on remote stages.
    #[cfg(feature = "provider-local-distributed")]
    Chain(chain::ChainModel),
}

/// Run `$call` with `$m` bound to the engine of whichever device the model
/// is on.
macro_rules! on_model {
    ($model:expr, $m:ident => $call:expr) => {
        match $model {
            Model::Cpu($m) => $call,
            #[cfg(feature = "provider-local-gpu")]
            Model::Gpu($m) => $call,
            #[cfg(feature = "provider-local-gpu")]
            Model::Split($m) => $call,
            #[cfg(feature = "provider-local-distributed")]
            Model::Chain($m) => $call,
        }
    };
}

// After `on_model!`, which it uses.
#[cfg(feature = "provider-local-distributed")]
pub(crate) mod transfer;

impl Model {
    /// Load the model from the GGUF file at `path`, whose index `content` was
    /// read already, onto `device`, with a K/V cache for `context_length`
    /// positions; `shards` are the devices after `device` that share the
    /// model (tensor parallelism, GPU only: empty for one device); `sizing`
    /// says how many sequences the K/V pools and the recurrent-state slots
    /// serve; `engram` sizes the Engram table's row cache and readers (a
    /// model with such a table).
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] when `context_length` is zero or above the
    /// checkpoint maximum, `device` is compiled out, or the `experts`
    /// budgets do not fit the model; [`CucaError::Provider`] for unsupported
    /// or malformed checkpoints; [`CucaError::Io`] when the file cannot be
    /// read.
    #[expect(
        clippy::too_many_arguments,
        reason = "the load's independent inputs; a struct would only rename them"
    )]
    pub(crate) fn load(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
        shards: &[LocalDevice],
        experts: &ExpertPlacement,
        sizing: &paged::Sizing,
        gpu_layers: Option<usize>,
        engram: &EngramCache,
    ) -> Result<Self, CucaError> {
        if let Some(n) = gpu_layers {
            return Self::load_offloaded(
                content,
                context_length,
                device,
                shards,
                experts,
                sizing,
                n,
                engram,
            );
        }
        match device {
            LocalDevice::Cpu => Ok(Model::Cpu(cpu::Transformer::load_placed(
                content,
                context_length,
                experts,
                sizing,
                engram,
            )?)),
            #[cfg(feature = "provider-local-gpu")]
            device => Ok(Model::Gpu(gpu::GpuTransformer::load_placed(
                content,
                context_length,
                device,
                shards,
                experts,
                sizing,
                engram,
            )?)),
            #[cfg(not(feature = "provider-local-gpu"))]
            device => {
                // Shards are GPU devices: `validate` rejects them without one.
                let _ = shards;
                Err(super::device_unavailable(device).unwrap_or_else(|| {
                    CucaError::Config(format!("device {device:?} is not available"))
                }))
            }
        }
    }

    /// [`Model::load`] with `gpu_layers` layers on `device` and the rest on
    /// the CPU (see [`split`]).
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for more layers than the model has, `shards`
    /// (tensor parallelism cannot be combined with layer offload), a CPU
    /// `device`, or a GPU compiled out; otherwise as [`Model::load`].
    #[expect(
        clippy::too_many_arguments,
        reason = "the load's independent inputs; a struct would only rename them"
    )]
    fn load_offloaded(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
        shards: &[LocalDevice],
        experts: &ExpertPlacement,
        sizing: &paged::Sizing,
        gpu_layers: usize,
        engram: &EngramCache,
    ) -> Result<Self, CucaError> {
        if !shards.is_empty() {
            return Err(CucaError::Config(
                "gpu_layers cannot be combined with tensor parallelism (`shards`)".into(),
            ));
        }
        if device == LocalDevice::Cpu {
            return Err(CucaError::Config(
                "gpu_layers needs a GPU `device`, got cpu".into(),
            ));
        }
        let hp = read_hparams(content)?;
        let placement = split::plan(&hp, gpu_layers)?;
        match placement {
            // Nothing on the GPU: a CPU model, no device opens.
            split::Placement::Cpu => Self::load(
                content,
                context_length,
                LocalDevice::Cpu,
                &[],
                &cpu_experts(experts),
                sizing,
                None,
                engram,
            ),
            split::Placement::Gpu => Self::load(
                content,
                context_length,
                device,
                &[],
                experts,
                sizing,
                None,
                engram,
            ),
            #[cfg(feature = "provider-local-gpu")]
            split::Placement::Split { first } => Ok(Model::Split(split::SplitModel::load(
                content,
                context_length,
                device,
                experts,
                sizing,
                first,
                engram,
            )?)),
            #[cfg(not(feature = "provider-local-gpu"))]
            split::Placement::Split { .. } => Err(super::device_unavailable(device)
                .unwrap_or_else(|| {
                    CucaError::Config(format!("device {device:?} is not available"))
                })),
        }
    }

    /// Load the layers `range` of the model only, onto `device`: a stage
    /// worker's model ([`chain`]). Besides the layers it keeps the K/V pools
    /// and the recurrent state of nothing else, and the rows of the layers it
    /// exports to later stages come back with every pass.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for a `device` compiled out or a range that is
    /// no part of the model; otherwise as [`Model::load`].
    #[cfg(feature = "provider-local-distributed")]
    pub(crate) fn load_stage(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
        experts: &ExpertPlacement,
        sizing: &paged::Sizing,
        engram: &EngramCache,
        range: split::LayerRange,
    ) -> Result<Self, CucaError> {
        Self::load_part(
            content,
            context_length,
            device,
            experts,
            sizing,
            engram,
            range,
            true,
        )
    }

    /// The layers `range` on `device`; `exports` says whether later stages
    /// read the K/V of its layers (a worker: they do; the last stage: no
    /// stage follows it).
    #[expect(
        clippy::too_many_arguments,
        reason = "the load's independent inputs; a struct would only rename them"
    )]
    #[cfg(feature = "provider-local-distributed")]
    fn load_part(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
        experts: &ExpertPlacement,
        sizing: &paged::Sizing,
        engram: &EngramCache,
        range: split::LayerRange,
        exports: bool,
    ) -> Result<Self, CucaError> {
        let hp = read_hparams(content)?;
        let part = split::Part {
            range,
            shared: None,
            export: if exports {
                split::exports(&hp, range)
            } else {
                Vec::new()
            },
            mirror: split::mirrors(&hp, range),
            engram: if holds_engram(&hp, range) {
                self::engram::open_table(content, &hp, engram)?
            } else {
                None
            },
        };
        match device {
            LocalDevice::Cpu => Ok(Model::Cpu(cpu::Transformer::load_range(
                content,
                context_length,
                experts,
                sizing,
                &part,
                false,
            )?)),
            #[cfg(feature = "provider-local-gpu")]
            device => Ok(Model::Gpu(gpu::GpuTransformer::load_range(
                content,
                context_length,
                device,
                experts,
                sizing,
                &part,
            )?)),
            #[cfg(not(feature = "provider-local-gpu"))]
            device => Err(super::device_unavailable(device).unwrap_or_else(|| {
                CucaError::Config(format!("device {device:?} is not available"))
            })),
        }
    }

    /// The model of a coordinator: the last layers on `device`, the first on
    /// the workers `remotes` describe (consecutive ranges from layer 0, in
    /// order), with a session opened on each ([`chain`]).
    ///
    /// # Errors
    ///
    /// The first worker's refusal (unreachable, another file, range or
    /// sizing), a range that leaves the local stage no layer, or as
    /// [`Model::load`].
    #[cfg(feature = "provider-local-distributed")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the load's independent inputs; a struct would only rename them"
    )]
    pub(crate) fn load_chain(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
        experts: &ExpertPlacement,
        sizing: &paged::Sizing,
        engram: &EngramCache,
        remotes: &[super::RemoteStage],
        embedding: bool,
        fingerprint: u64,
    ) -> Result<Self, CucaError> {
        let mut first = 0;
        let mut links: Vec<(split::LayerRange, Box<dyn chain::StageTransport>)> = Vec::new();
        for stage in remotes {
            let range = split::LayerRange {
                first,
                end: first + stage.layers,
            };
            links.push((range, Box::new(chain::HttpTransport::new(stage)?)));
            first = range.end;
        }
        Self::chain_of(
            content,
            context_length,
            device,
            experts,
            sizing,
            engram,
            links,
            embedding,
            fingerprint,
        )
    }

    /// [`Model::load_chain`] over transports the caller built (the engine
    /// tests run the workers in process).
    ///
    /// # Errors
    ///
    /// As [`Model::load_chain`].
    #[cfg(feature = "provider-local-distributed")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the load's independent inputs; a struct would only rename them"
    )]
    pub(crate) fn chain_of(
        content: &gguf::Content,
        context_length: usize,
        device: LocalDevice,
        experts: &ExpertPlacement,
        sizing: &paged::Sizing,
        engram: &EngramCache,
        links: Vec<(split::LayerRange, Box<dyn chain::StageTransport>)>,
        embedding: bool,
        fingerprint: u64,
    ) -> Result<Self, CucaError> {
        #[cfg(not(feature = "provider-local-drafters"))]
        let _ = embedding;
        let hp = read_hparams(content)?;
        let Some(first) = links.last().map(|(range, _)| range.end) else {
            return Err(CucaError::Config(
                "a chain needs at least one remote stage".into(),
            ));
        };
        let range = split::LayerRange {
            first,
            end: hp.n_layer,
        };
        let local = Self::load_part(
            content,
            context_length,
            device,
            experts,
            sizing,
            engram,
            range,
            false,
        )?;
        // A drafter starts from a token's embedding: the last stage keeps
        // the table even when its head is not tied to it.
        #[cfg(feature = "provider-local-drafters")]
        let local = {
            let mut local = local;
            if embedding && let Model::Cpu(stage) = &mut local {
                stage.keep_embedding(content)?;
            }
            local
        };
        let links = links
            .into_iter()
            .map(|(range, transport)| (range, transport, holds_engram(&hp, range)))
            .collect();
        Ok(Model::Chain(chain::ChainModel::connect(
            local,
            links,
            hp.behavior.hyper_connections,
            chain::Agreement {
                fingerprint,
                context_length,
                max_sequences: sizing.max_sequences,
                kv_tokens: sizing.kv_tokens,
                max_rows: sizing.max_rows,
            },
        )?))
    }

    /// [`Model::forward_batch`] for a stage worker's model: the rows through
    /// its layers, from the previous stage's carry (`None` for the stage
    /// that embeds), returning the carry for the next stage.
    ///
    /// # Errors
    ///
    /// As [`cpu::Transformer::forward_stage`]; [`CucaError::Provider`] for a
    /// model that is not a single-device stage.
    #[cfg(feature = "provider-local-distributed")]
    pub(crate) fn forward_stage(
        &mut self,
        batch: &Batch<'_>,
        input: Option<split::Carry>,
    ) -> Result<split::StageOut, CucaError> {
        match self {
            Model::Cpu(m) => m.forward_stage(batch, input),
            #[cfg(feature = "provider-local-gpu")]
            Model::Gpu(m) => m.forward_stage(batch, input),
            #[cfg(feature = "provider-local-gpu")]
            Model::Split(_) => Err(err("a split model is not a layer stage")),
            Model::Chain(_) => Err(err("a chain is not a layer stage")),
        }
    }

    /// The zero recurrent state at position 0 for `slot` (a sequence start,
    /// or after a failed pass), on a model that is not a chain's.
    #[cfg(feature = "provider-local-distributed")]
    pub(crate) fn reset_slot(&mut self, slot: StateSlot) {
        on_model!(self, m => m.reset_slot(slot.0));
    }

    /// The CPU engine that runs the layers a drafter reads the K/V of: the
    /// model itself, or the last stage of a chain.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn local_cpu(&self) -> Option<&cpu::Transformer> {
        match self {
            Model::Cpu(m) => Some(m),
            #[cfg(feature = "provider-local-distributed")]
            Model::Chain(m) => m.local().local_cpu(),
            #[cfg(feature = "provider-local-gpu")]
            _ => None,
        }
    }

    /// The GPU engine that runs the layers a drafter reads the K/V of: the
    /// model itself, or the last stage of a chain.
    #[cfg(all(feature = "provider-local-gpu", feature = "provider-local-drafters"))]
    pub(crate) fn local_gpu(&self) -> Option<&gpu::GpuTransformer> {
        match self {
            Model::Gpu(m) => Some(m),
            #[cfg(feature = "provider-local-distributed")]
            Model::Chain(m) => m.local().local_gpu(),
            _ => None,
        }
    }

    /// Layers on the GPU and layers in all when layers are offloaded
    /// ([`split`]); `None` for a model on one device.
    pub(crate) fn layer_split(&self) -> Option<(usize, usize)> {
        match self {
            Model::Cpu(_) => None,
            #[cfg(feature = "provider-local-gpu")]
            Model::Gpu(_) => None,
            #[cfg(feature = "provider-local-gpu")]
            Model::Split(m) => Some((m.gpu_layers(), m.n_layer())),
            #[cfg(feature = "provider-local-distributed")]
            Model::Chain(_) => None,
        }
    }

    /// The GPU adapter behind each device the model's weights sit on, shard 0
    /// first (the last stage's, for a chain); empty on the CPU, and for a
    /// model whose layers all stayed on the CPU.
    #[cfg(feature = "provider-local-gpu")]
    pub(crate) fn adapters(&self) -> Vec<Adapter> {
        match self {
            Model::Cpu(_) => Vec::new(),
            Model::Gpu(m) => m.adapters(),
            Model::Split(m) => m.adapters(),
            #[cfg(feature = "provider-local-distributed")]
            Model::Chain(m) => m.local().adapters(),
        }
    }

    /// Counters and heat of the expert tiers; `None` unless the model loaded
    /// with `ExpertPlacement::Tiered`.
    pub(crate) fn expert_tiers(&self) -> Option<std::sync::Arc<tier::TierShared>> {
        on_model!(self, m => m.expert_tiers())
    }

    /// The counters of the Engram table's row cache; `None` for a model
    /// without an Engram table (and for one on a GPU, which has none yet).
    pub(crate) fn engram_counters(&self) -> Option<std::sync::Arc<engram_io::EngramCounters>> {
        match self {
            Model::Cpu(m) => m.engram_counters(),
            #[cfg(feature = "provider-local-gpu")]
            Model::Gpu(m) => m.engram_counters(),
            #[cfg(feature = "provider-local-gpu")]
            Model::Split(m) => m.engram_counters(),
            #[cfg(feature = "provider-local-distributed")]
            Model::Chain(m) => m.engram_counters(),
        }
    }

    /// The call counters of the remote stages, in layer order with their
    /// names; empty unless the model is a chain.
    #[cfg(feature = "provider-local-distributed")]
    pub(crate) fn stage_counters(&self) -> Vec<(String, std::sync::Arc<chain::StageCounters>)> {
        match self {
            Model::Chain(m) => m.stage_counters(),
            _ => Vec::new(),
        }
    }

    /// Hint that the rows of `tokens` (the next ones of a sequence whose
    /// earlier tokens are `history`) will be looked up soon: a model with an
    /// Engram table starts reading their table rows in the background. A
    /// chain's workers are told with the forward call
    /// ([`Model::forward_batch_hinting`]), so this is the local stage's
    /// only. Changes no output.
    pub(crate) fn engram_prefetch(&self, history: &[u32], tokens: &[u32]) {
        match self {
            Model::Cpu(m) => m.engram_prefetch(history, tokens),
            #[cfg(feature = "provider-local-gpu")]
            Model::Gpu(m) => m.engram_prefetch(history, tokens),
            #[cfg(feature = "provider-local-gpu")]
            Model::Split(m) => m.engram_prefetch(history, tokens),
            #[cfg(feature = "provider-local-distributed")]
            Model::Chain(m) => m.local().engram_prefetch(history, tokens),
        }
    }

    /// Run the rows of several sequences through the model in one pass (a
    /// forward step): each sequence's `tokens` at positions `start_pos..`,
    /// their K/V stored in the blocks of its `tables` (one block table per
    /// K/V group of [`Model::kv_layout`], holding every block the rows
    /// write). Returns, per sequence, the logits `want` selects and the
    /// final-norm hidden rows `hidden` selects (one per logits row), plus a
    /// [`RecurrentSnapshot`] when asked. The dense layers read each weight
    /// once for all rows of the step; a sequence's rows do not depend on the
    /// other sequences in the step (bit for bit on the CPU with `exact`, up to
    /// float rounding on a GPU).
    ///
    /// Each sequence's `start_pos + tokens.len()` must not exceed the context
    /// length. With `exact`, every row equals what a single-token step
    /// computes bit for bit, which speculative verification needs:
    /// guaranteed on the CPU; on a GPU the rows agree only up to float
    /// rounding.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a rejected call or a failed forward pass.
    pub(crate) fn forward_batch(
        &mut self,
        batch: &Batch<'_>,
    ) -> Result<Vec<cpu::Forward>, CucaError> {
        on_model!(self, m => m.forward_batch(batch))
    }

    /// [`Model::forward_batch`] with what the scheduler knows of the step's
    /// sequences: once the pass has run, the model starts reading the Engram
    /// rows of each sequence's next chunk behind the reads the pass needed;
    /// and a chain sends them to its workers in the forward call itself
    /// (with the snapshots a hint asks for, and the restores made since the
    /// slot's last call), so a step costs one round trip per stage.
    ///
    /// # Errors
    ///
    /// As [`Model::forward_batch`].
    pub(crate) fn forward_batch_hinting(
        &mut self,
        batch: &Batch<'_>,
        hints: &[StepHint<'_>],
    ) -> Result<Vec<cpu::Forward>, CucaError> {
        #[cfg(feature = "provider-local-distributed")]
        if let Model::Chain(m) = self {
            return m.forward_batch_hinting(batch, hints);
        }
        let outs = self.forward_batch(batch)?;
        for h in hints.iter().filter(|h| !h.next.is_empty()) {
            self.engram_prefetch(h.history, h.next);
        }
        Ok(outs)
    }

    /// The architecture.
    #[cfg(feature = "provider-local-drafters")]
    pub(crate) fn arch(&self) -> arch::Arch {
        on_model!(self, m => m.arch())
    }

    /// Take the recurrent state of `slot` back to at most `len` positions and
    /// return the position it now sits at; the caller truncates its
    /// sequence's block tables to it. An attention-only model keeps no state
    /// besides the K/V blocks and returns `len`. A hybrid model (recurrent
    /// layers) retains only positions it holds a state for: the slot's current
    /// end and the rows of its last multi-row `Want::All` call; otherwise it
    /// falls back to `0` (the zero state: recompute from scratch, or
    /// [`Model::restore`] a snapshot). See [`cpu::Transformer::rewind`] and
    /// `Cache rollback` in the module docs.
    pub(crate) fn rewind(&mut self, slot: StateSlot, len: usize) -> usize {
        on_model!(self, m => m.rewind(slot.0, len))
    }

    /// A copy of the recurrent state of `slot` (after the rows of its last
    /// forward call): the engine's prefix store keeps it next to the K/V
    /// blocks of the same prefix. `None` for an attention-only model.
    pub(crate) fn snapshot(&self, slot: StateSlot) -> Option<RecurrentSnapshot> {
        match self {
            Model::Cpu(m) => m.snapshot(slot.0).map(RecurrentSnapshot::Cpu),
            #[cfg(feature = "provider-local-gpu")]
            Model::Gpu(m) => m.snapshot(slot.0).map(RecurrentSnapshot::Gpu),
            #[cfg(feature = "provider-local-gpu")]
            Model::Split(m) => m.snapshot(slot.0).map(RecurrentSnapshot::Split),
            #[cfg(feature = "provider-local-distributed")]
            Model::Chain(m) => m.snapshot(slot.0),
        }
    }

    /// Make `snapshot` (taken by [`Model::snapshot`] on a model of the same
    /// device) the recurrent state of `slot`, at position `len`; `None` is
    /// the zero state at position 0. A no-op for attention-only models.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] for a snapshot that does not belong to this
    /// model.
    pub(crate) fn restore(
        &mut self,
        slot: StateSlot,
        snapshot: Option<&RecurrentSnapshot>,
        len: usize,
    ) -> Result<(), CucaError> {
        if !self.is_hybrid() {
            return Ok(());
        }
        match (self, snapshot) {
            #[cfg(feature = "provider-local-distributed")]
            (Model::Chain(m), snapshot) => m.restore(slot.0, snapshot, len),
            (Model::Cpu(m), None) => {
                m.reset_slot(slot.0);
                Ok(())
            }
            (Model::Cpu(m), Some(RecurrentSnapshot::Cpu(layers))) => m.restore(slot.0, layers, len),
            #[cfg(feature = "provider-local-gpu")]
            (Model::Gpu(m), None) => {
                m.reset_slot(slot.0);
                Ok(())
            }
            #[cfg(feature = "provider-local-gpu")]
            (Model::Gpu(m), Some(RecurrentSnapshot::Gpu(snapshot))) => {
                m.restore(slot.0, snapshot, len)
            }
            #[cfg(feature = "provider-local-gpu")]
            (Model::Split(m), None) => {
                m.reset_slot(slot.0);
                Ok(())
            }
            #[cfg(feature = "provider-local-gpu")]
            (Model::Split(m), Some(RecurrentSnapshot::Split(snapshot))) => {
                m.restore(slot.0, snapshot, len)
            }
            #[cfg(any(feature = "provider-local-gpu", feature = "provider-local-distributed"))]
            _ => Err(err("the snapshot comes from another device")),
        }
    }

    /// Whether the model keeps a recurrent state next to its K/V cache (gated
    /// delta-net layers): its state can then return only to the positions
    /// [`Model::rewind`] lists.
    pub(crate) fn is_hybrid(&self) -> bool {
        on_model!(self, m => m.is_hybrid())
    }

    /// Whether this model's K/V rows can move between nodes
    /// ([`Model::export_rows`], [`Model::import_rows`]): not with layer
    /// stages, tensor parallelism or a GPU engine whose pools hold
    /// sparse-attention index rows (`qwen4exp`).
    #[cfg(feature = "provider-local-distributed")]
    pub(crate) fn transfers_kv(&self) -> bool {
        match self {
            Model::Cpu(_) => true,
            #[cfg(feature = "provider-local-gpu")]
            Model::Gpu(m) => m.transfers_kv(),
            #[cfg(feature = "provider-local-gpu")]
            Model::Split(m) => m.transfers_kv(),
            Model::Chain(_) => false,
        }
    }

    /// Most rows of one `Want::All` forward call after which every
    /// intermediate length can still be returned to with
    /// [`Model::rewind`]: unbounded unless the model is hybrid
    /// ([`cpu::MAX_VERIFY_ROWS`] then, on either device). A layer stage's
    /// answer follows its workers' (see `chain`).
    #[cfg(any(
        feature = "provider-local-drafters",
        feature = "provider-local-distributed"
    ))]
    pub(crate) fn rollback_rows(&self) -> usize {
        on_model!(self, m => m.rollback_rows())
    }

    /// The K/V block pools' layout: the groups, and the blocks each holds.
    pub(crate) fn kv_layout(&self) -> &paged::KvLayout {
        on_model!(self, m => m.kv_layout())
    }

    /// Bytes of K/V data the block pools hold.
    pub(crate) fn kv_pool_bytes(&self) -> u64 {
        on_model!(self, m => m.kv_pool_bytes())
    }

    /// The ids `tokenizer.ggml.suppress_tokens` names: what a model that
    /// returns greedy picks ([`SeqRows::greedy`]) excludes from them, as the
    /// engine masks them in the logits it reads. The models that only
    /// return logits ignore it.
    pub(crate) fn set_suppressed(&mut self, ids: &[u32]) {
        #[cfg(not(any(feature = "provider-local-gpu", feature = "provider-local-distributed")))]
        let _ = ids;
        match self {
            Model::Cpu(_) => {}
            #[cfg(feature = "provider-local-gpu")]
            Model::Gpu(m) => m.set_suppressed(ids),
            #[cfg(feature = "provider-local-gpu")]
            Model::Split(m) => m.set_suppressed(ids),
            #[cfg(feature = "provider-local-distributed")]
            Model::Chain(m) => m.set_suppressed(ids),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_mask_is_causal() {
        // Two queries at positions 2 and 3 over keys 0..4.
        let mask = attention_mask(2, 2, 0, 4, None);
        let ninf = f32::NEG_INFINITY;
        assert_eq!(mask, [0.0, 0.0, 0.0, ninf, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn attention_mask_window_boundary() {
        // Query 600, window 512: key 88 is 512 behind (masked), key 89 is 511
        // behind (visible); key 600 is the query itself.
        let mask = attention_mask(600, 1, 0, 601, Some(512));
        assert_eq!(mask[88], f32::NEG_INFINITY);
        assert_eq!(mask[89], 0.0);
        assert_eq!(mask[600], 0.0);
    }

    #[test]
    fn attention_mask_window_with_offset_slice() {
        // lo = start - (W - 1) as the layer computes it: the first query sees
        // exactly keys lo..=start, later queries drop the oldest keys.
        let (start, t, w) = (10, 3, 4);
        let lo = start - (w - 1);
        let hi = start + t;
        let l = hi - lo;
        let mask = attention_mask(start, t, lo, hi, Some(w));
        for i in 0..t {
            for j in 0..l {
                let (q, p) = (start + i, lo + j);
                let visible = p <= q && q - p < w;
                assert_eq!(mask[i * l + j] == 0.0, visible, "q {q} p {p}");
            }
        }
    }

    #[test]
    fn prefill_chunk_bounds() {
        assert_eq!(prefill_chunk(8192), 256);
        assert_eq!(prefill_chunk(32768), 64);
        assert_eq!(prefill_chunk(131_072), 16);
        assert_eq!(prefill_chunk(1), 256);
    }
}
