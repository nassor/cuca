//! In-process GGUF language-model inference (`provider-local`).
//!
//! The engine is pure Rust: candle 0.11 on the CPU (the default), or burn
//! 0.22 (CubeCL) on a GPU selected with [`LocalModelConfig::device`] and a
//! `provider-local-{vulkan,metal,cuda,rocm}` feature. No llama.cpp, no FFI
//! written by this crate, and no HTTP endpoint. (The CUDA and ROCm backends
//! link a prebuilt LLVM.) The model runs inside the
//! application and is consumed through the library API only.
//!
//! `LocalModel::load` resolves and loads the GGUF file and starts one engine
//! thread; `CucaClientBuilder::with_local_model` attaches it to a client for
//! `ProviderEndpoint::Local`. Usage, behavior and build notes live on
//! `LocalModel`.
//!
//! # Choosing a model
//!
//! Any GGUF whose `general.architecture` is one of `gemma4`, `gemma3`,
//! `llama` (Llama-style models), `qwen2`, `qwen3`, `phi3`
//! (Phi 4-mini and compatible), `smollm3`, `granite`, `qwen3moe`,
//! `olmoe`, `olmo2`, `ernie4_5`, `muse-glimmer`, `mistral3`, `mistral4`,
//! `qwen35` or `qwen35moe` runs, and so do `qwen4exp` (with the
//! `provider-local-qwen4` feature) and `deepseek41` (with
//! `provider-local-deepseek41`): the loader reads every
//! dimension (layers, widths, per-layer head counts and head dimensions,
//! FFN widths or experts, vocabulary, RoPE variants) from the file's
//! metadata and tensor shapes, handles biases, QK-norm, fused QKV and
//! gate/up tensors, tied or separate output heads, sliding windows, NoPE
//! layers, mixtures of experts, and rejects anything else (an
//! unknown architecture, a tensor dtype candle cannot read) with an error
//! naming the cause. [`ModelSource::PRESETS`] lists the verified models,
//! each pinned to a repository commit and SHA-256 (by name through
//! `str::parse`, e.g. `qwen3-0.6b-q8_0`), next to
//! [`ModelSource::hugging_face`] and [`ModelSource::File`] for any other
//! file. The default is Gemma 4 E2B Q4_0 (2.84 GB). Chat template, tool-call
//! syntax and reasoning markers come from the file ([`LocalModel::capabilities`]
//! reports what a model supports).
//!
//! # Checkpoints
//!
//! A Hugging Face safetensors checkpoint loads without a GGUF:
//! [`ModelSource::Checkpoint`] (`"repo:revision".parse()`, downloaded pinned to
//! `revision`) or [`ModelSource::Dir`] (a directory with `config.json`, the
//! `*.safetensors` shards and the tokenizer files) is converted once, in
//! process and in pure Rust, to a GGUF under `<cache>/converted/`, and that
//! file then loads exactly like any other. The conversion is a port of
//! llama.cpp's `convert_hf_to_gguf.py` for the architectures above
//! (`LlamaForCausalLM`, `MistralForCausalLM`, `SmolLM3ForCausalLM`, `GraniteForCausalLM`,
//! `Qwen2ForCausalLM`, `Qwen3ForCausalLM`,
//! `Qwen3MoeForCausalLM`, `Qwen3_5*`, `Qwen3_5Moe*`, `Phi3ForCausalLM`,
//! `Gemma3*`, `Gemma4*`, `Gemma4AssistantForCausalLM`,
//! `Olmo2ForCausalLM`, `Olmo3ForCausalLM` without sliding layers,
//! `OlmoeForCausalLM`, `Ernie4_5ForCausalLM`,
//! `MuseGlimmerForConditionalGeneration`, `MuseGlimmerAssistantModel`,
//! `DFlashDraftModel`, `DSpineDraftModel` (DFlash and DSpine block drafters,
//! below),
//! `Mistral3ForConditionalGeneration` with a `mistral4` text model (FP8
//! weights are dequantized); any other architecture fails
//! before a weight is downloaded) and writes the file llama.cpp would write
//! (compared with its output tensor by tensor, see the local-provider docs). [`WeightQuant`]
//! (`LocalModelConfig::convert`: `f16`, `q8_0` by default, `q4_0`, or the K-quant
//! mixes `q4_k_s`, `q4_k_m`, `q5_k_m` and `q6_k`, whose per-tensor types follow
//! llama.cpp's `llama-quantize`) sets the matrix precision; each precision is
//! converted once and cached.
//! Conversion streams tensor by tensor (peak memory is one whole tensor in
//! `f32` when it is rearranged, as the Q/K permutation is, otherwise two
//! 32 MiB blocks of one tensor), and reports its progress through
//! `LocalModelConfig::on_download_progress` as tensors converted out of the
//! tensor count.
//!
//! # Split GGUF files
//!
//! A model published as llama.cpp splits (`<base>-00001-of-0000N.gguf`) loads
//! as one set, part by part, without a merged copy: [`ModelSource::File`]
//! naming any part reads every part in place, looking for the others next to
//! it and in [`LocalModelConfig::shard_dirs`] (so the experts and a huge
//! Engram table can sit on different disks). A Hugging Face source whose file
//! is a split name downloads and verifies every part
//! ([`ModelSource::HuggingFace`]'s `parts`, [`ModelPreset::parts`]) into the
//! cache, where the parts stay, and loads the set from the first part: no
//! merged copy is written, so a split model needs its own size on disk and
//! no more. Each part's download is reported through
//! `LocalModelConfig::on_download_progress`.
//!
//! # Bounds
//!
//! - Continuous batching ([`BatchingConfig`]): up to `max_sequences` requests
//!   (`1..=64`, 4 by default; [`CucaError::Config`] outside that range) run at
//!   once, each decode step one forward pass over a row of every running
//!   sequence, prompts prefilled in chunks next to them; at most 16 more queue
//!   behind (further callers wait), 64 output blocks are buffered per
//!   request, and a consumer that does not keep up stalls only its own
//!   request.
//! - K/V cache memory: blocks of 16 positions, `2 * 4 * 16 * n_kv_head *
//!   head_dim` bytes per block and layer that owns K/V ([`LocalModel::kv_cache_bytes`]),
//!   in RAM or device memory. The pool is shared by every running sequence and
//!   the cached prefixes: a full-attention group holds [`BatchingConfig::kv_tokens`]
//!   positions (twice `context_length` by default on the CPU, one context plus at most 4096 positions on a GPU and in a layer-stage chain on any device, whatever `max_sequences`
//!   is), a sliding-window group `ceil((window - 1 + rows) / 16) + 2` blocks
//!   per running sequence plus cached prefixes. When the pool is full a
//!   running request that needs a block preempts the youngest one, which
//!   resumes later from the blocks it left in the prefix store. At 8192
//!   positions: 481 MB for Gemma 4 E2B, 1.47 GB for E4B and 3.76 GB for
//!   Qwen3-0.6B (a full-attention model with many KV heads needs a smaller
//!   `context_length`). A prefix store keeps the
//!   blocks of finished requests, named by their token ids, and a prompt
//!   reuses whole blocks of its cached prefix (a hybrid model also resumes
//!   from a recurrent-state snapshot of that position; about 20 MB each for
//!   Qwen3.5-0.8B, [`ServingStats::snapshot_bytes`]).
//! - Gemma 4's per-layer embedding rows are read from disk per input token
//!   instead of being held in RAM (5,040 bytes each and 1.32 GB saved in E2B
//!   Q4_0). A mixture-of-experts model keeps every expert resident by default
//!   (file size; a pass only computes the experts its tokens route to);
//!   [`ExpertPlacement::Tiered`] keeps the experts in the file instead and
//!   streams them through RAM (and, on a GPU, device-memory) caches of a
//!   configured byte size, with the same output.
//! - [`LocalModelConfig::gpu_layers`] runs only the last `n` layers (and the
//!   head) on the GPU and the first layers on the CPU (llama.cpp's `-ngl`),
//!   and [`ExpertPlacement::Host`] keeps the routed experts in RAM and
//!   computes them on the CPU while the GPU runs the rest (`--cpu-moe`); both
//!   are for models that do not fit the device and compose with batching.
//! - [`LocalModelConfig::shards`] splits a model over several GPUs (tensor
//!   parallelism): attention heads and FFN widths are split evenly, each
//!   device holds its slice of the weights and of the K/V pools, and the
//!   partial outputs are summed twice per layer, by NCCL on CUDA and in a
//!   fixed host-staged order elsewhere. See the GPU page of the docs.
//! - Prefill runs in chunks of at most 256 tokens (4,096 for tiered experts
//!   under compressed sparse attention), bounding the score matrix,
//!   and a step carries at most [`BatchingConfig::max_step_tokens`] rows in
//!   all. A drafter that observes every position of its sequence (the
//!   in-trunk head, EAGLE, DFlash, DSpark) keeps one cache per state slot,
//!   and every running sequence drafts in the shared step, except in a step
//!   where a sequence prefills.
//!
//! # Determinism
//!
//! On the CPU a token's logits do not depend on how the prompt was split:
//! prefill and speculative verification run in a row-exact mode (float
//! matmuls per row, paged attention per query row on candle's worker pool,
//! and a safe row-batched matmul kernel for every quantized weight dtype
//! (legacy, K-quant, I-quant, ternary, MXFP4 and NVFP4 blocks), whose rows
//! are independent of their batch) that equals
//! single-token decoding bit for bit, at no cost in
//! prefill throughput. A request that reuses a cached prefix therefore
//! generates what a cold request generates. (Quantized matmuls round
//! activations to Q8_0, which otherwise amplifies the batch-shape rounding of
//! a float matmul into visible logit jumps.) Attention is an online-softmax
//! kernel over the K/V blocks; its float rounding differs from a dense
//! matmul attention, so where two logits are within about 0.1 of each other
//! a greedy reply can differ from another runtime's.
//!
//! # Speculative decoding (opt-in)
//!
//! [`LocalModelConfig::drafter`] attaches Gemma 4's multi-token-prediction
//! assistant (preset `gemma4-e2b-mtp-f16`) to a Gemma 4 E2B target. The
//! drafter proposes up to [`LocalModelConfig::draft_tokens`] tokens from the
//! target's last hidden state, sharing the target's K/V cache; the target
//! verifies them in one batched pass and keeps the longest prefix it agrees
//! with. A speculative round always verifies its first draft and adds each
//! further one only while it pays: the engine predicts a draft's acceptance
//! from the drafter's own chained token probabilities (calibrated against
//! the acceptance it observes) and keeps it while it raises the round's
//! expected tokens per second under the measured verification cost per row
//! count, up to `draft_tokens`.
//! At temperature 0 the output equals plain greedy decoding; above 0 the
//! standard speculative-sampling acceptance rule (accept with
//! `min(1, p/q)`, resample the rejection from `max(0, p - q)`) preserves the
//! target's sampling distribution. An engine-side governor measures the
//! tokens per second of plain and speculative rounds and drafts only while
//! speculation is faster, re-probing with exponential back-off, so the worst
//! case stays near plain decoding (a seeded sampling run always drafts the
//! full `draft_tokens`, so equal prompts still reproduce equal tokens).
//! Measured on Gemma 4 E2B Q4_0 with the E2B assistant at the default
//! `draft_tokens` 5 (128-token replies, quiet development machine, speed
//! against plain decoding on the same device): CPU 1.32x on a code prompt,
//! 1.31x on a list, 1.01x on prose. On a Radeon AI PRO R9700 (Vulkan,
//! plain decoding 182-194 tok/s) the three prompts gave 1.05x at one draft
//! (68 % of drafts accepted), 0.98x at three and 1.00x at five: an assistant
//! step costs about 1 ms and a verification pass of two rows about 7 ms
//! against 5 ms for one, so the governor keeps drafting mostly off. On a GPU
//! the assistant's input and hidden rows stay on the device and its float
//! head is held as Q8_0, as on the CPU. A step ranks every token id (a
//! `draft_vocab` list narrows it on a GPU; Gemma's ids are not numbered by
//! frequency, so the default prefix does not apply). Drafting is off by
//! default; it pays on the CPU.
//!
//! `DrafterSource::InTrunk` drafts with the prediction head embedded in a Qwen
//! 3.5 `*-MTP` file (for example `unsloth/Qwen3.5-0.8B-MTP-GGUF`): no second
//! file, on the CPU or the model's GPU (a `qwen35moe` head, whose block has
//! experts, on a GPU only). The head is one gated-attention block with its own
//! K/V cache over every position (4 KB per position, 21.7 MB of weights for the
//! 0.8B model), fed the trunk's final-norm hidden row of the last position and
//! the next token; a chain of drafts feeds the head's own normed output back.
//! The target verifies and rolls back exactly as above (a hybrid model rolls
//! back at most 16 drafts, one verification call), so greedy output equals
//! plain decoding bit for bit. Measured on Qwen3.5-0.8B Q8_0 (128-token
//! replies, quiet CPU, plain decoding 55 tok/s): at the default five drafts per
//! round a code prompt 1.59x, a list 1.40x, creative prose 0.98x (its text is
//! hard to predict, so the governor keeps drafting mostly off), the three
//! together 1.26x (67 % of drafted tokens accepted); at three drafts 1.86x,
//! 1.37x, 0.99x and 1.32x. A draft step costs about 1 ms against a 19-22 ms
//! trunk step because it ranks only the first 65,536 of the 248,320 token ids:
//! 5x cheaper than the whole vocabulary for 4 % fewer accepted tokens per
//! round. On a Radeon AI PRO R9700 (Vulkan, plain decoding 324 tok/s) the head
//! steps cost 0.6 to 1.0 ms on the GPU and the three prompts gave 1.04x at
//! three drafts (code 1.28x, 76 % accepted).
//!
//! A Qwen 4 file (`qwen4exp`) carries an in-trunk head with experts and
//! gated sites; it drafts on the model's device, the CPU or a GPU, from the
//! residual stream entering the head site. [`LocalModelConfig::draft_vocab`]
//! chooses the token ids a draft step ranks ([`DraftVocab`]): by default the
//! 65,536-id prefix, or a list (the one shipped for Qwen 4 is Basalt's,
//! `github.com/jesdga95/basalt`, MIT License) plus the conversation's own
//! tokens the list lacks. Verification always uses the whole LM head, so the
//! choice changes the cost of a draft and how often one is accepted, never
//! the greedy output. Measured on Qwen4-35B-A3B UD-Q4_K_M on a Radeon AI PRO
//! R9700 (128-token replies, plain decoding 94-100 tok/s, three prompts
//! together): on Vulkan 1.05x-1.14x with the prefix and 1.08x-1.16x with the
//! Qwen 4 list over one to four drafts per round (code alone up to 1.44x),
//! on ROCm 1.08x-1.13x and 1.00x-1.16x (code up to 1.50x); 68 %-86 % of
//! drafted tokens accepted. Each extra row of a verification pass reads other experts, so
//! the mixture-of-experts target gains less than a dense one.
//!
//! A [`DrafterSource::File`] checkpoint source that names Mistral Small 4's
//! EAGLE drafter (`mistralai/Mistral-Small-4-119B-2603-eagle`, Mistral-format
//! `params.json` and FP8 `consolidated.safetensors`) is converted to a
//! `mistral4-eagle` GGUF and drafts for a `mistral4` target on the CPU or on a
//! GPU that holds the whole target: two
//! latent-attention layers over a dense FFN reading
//! `fc(cat(embed(t[j+1]), h[j]))` with the target's embedding and LM head, a
//! K/V cache of its own over every position (one per state slot, like the
//! in-trunk head), and a draft step that ranks the whole vocabulary.
//! Verification is unchanged, so greedy output equals plain decoding bit for
//! bit; no speedup is claimed here: it is measured by `provider_local_mtp`.
//!
//! A DFlash block drafter (`DrafterSource::File` on a GGUF of architecture
//! `dflash`, the file llama.cpp's converter writes
//! (`ggml-org/Muse-Glimmer-30B-GGUF`'s `dflash-*.gguf`), or a
//! `MuseGlimmerAssistantModel`, `DFlashDraftModel`, or `DSpineDraftModel`
//! checkpoint as a [`ModelSource::Checkpoint`], which the converter writes in
//! the same layout minus the target's vocabulary) proposes a whole block in one
//! pass instead of chaining one pass per token. It reads the residual stream of
//! chosen target layers (five layers on Muse Glimmer and Qwen 3 DSpine) at
//! every accepted position, keeps its own K/V of those features (a ring over
//! the sliding window or full context), runs transformer layers over a block of
//! `1 + draft_tokens` rows (the pending token and mask tokens, bidirectional
//! for plain DFlash and block-causal with `window_left = w - 1` when
//! `dflash.block_causal` is set), and ranks the block's rows with the target's
//! own LM head. For `DSpineDraftModel`, a learned code bridge runs after every
//! draft layer and an online 1-row `exact_sender` tail scores the top
//! `head_topk` target head candidates per step against the target's quantized
//! `lm_head`. Its cost is flat per round, not per draft: the engine's cost
//! model prices it that way (`take_block_draft`), and the governor measures
//! whole rounds as before. Greedy output equals plain decoding bit for bit and
//! sampling keeps the target's distribution, as for every drafter. DFlash and
//! DFlash 2 run on the CPU or on a GPU that holds the whole target, DSpine on
//! the CPU only; like the in-trunk head and EAGLE, each state slot keeps a
//! prefix-matched cache over the drafter's shared weights. Published numbers
//! for the method (not measured here): average accepted length 4.35 to 7.84
//! tokens on Qwen3-4B at blocks of 16 (the DFlash paper, arXiv 2602.06036,
//! Table 1), 2.4 to 5.0 for `RedHatAI/Mistral-Small-4-119B-2603.dflash` at
//! seven drafts, and for Muse Glimmer 30B a 3.1x speedup on an RTX 5090 with
//! llama.cpp and 1.5x/1.8x on Apple M4/M5 Max (the Muse Glimmer assistant's
//! model card).

mod cache;
mod chat;
mod config_de;
#[cfg(feature = "provider-local-convert")]
mod convert;
#[cfg(feature = "provider-local-download")]
mod download;
// The server's tests build ready models from its fixtures.
pub(crate) mod engine;
mod gguf;
#[cfg(feature = "provider-local-distributed")]
mod kv;
#[cfg(feature = "provider-local-distributed")]
pub(crate) mod kvframe;
mod lifecycle;
mod model;
mod output;
mod sampler;
mod sampling;
#[cfg(feature = "provider-local-distributed")]
pub(crate) mod stageframe;
#[cfg(feature = "provider-local-distributed")]
mod stagestream;
mod tokenizer;
#[cfg(feature = "provider-local-distributed")]
pub use kv::{KvExport, KvImport};
#[cfg(feature = "provider-local-distributed")]
pub use stagestream::{
    MAX_STAGE_FRAME_BYTES, MAX_STAGE_STREAMS, STAGE_STREAM_UPGRADE, StageStreamSlot,
};
#[cfg(feature = "provider-local-distributed")]
pub(crate) mod wire;

use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use futures_core::Stream;
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot};

use self::chat::{ChatFormat, ChatTemplate, chat_prompt};
use self::lifecycle::{EngineLife, EngineStop, LoadGuard, SignalOnDrop};
#[cfg(feature = "provider-local-distributed")]
pub use self::model::chain::StageStats;
pub use self::model::engram_io::EngramStats;
pub use self::model::tier::{ExpertHeat, ExpertTierStats};
use self::tokenizer::Tokenizer;
use crate::client::{CucaClient, ProviderDispatch, ResponseMetadataHandle};
use crate::error::CucaError;
use crate::request::{AgentResponseStream, PromptCacheUsage, TokenUsage, UnifiedRequest};
use crate::types::{MessageContentBlock, ProviderEndpoint};

/// Message shared by `CucaClientBuilder::build` and `dispatch_local` when the
/// selected provider is `Local` but no model was attached.
pub(crate) const MODEL_REQUIRED: &str =
    "ProviderEndpoint::Local requires CucaClientBuilder::with_local_model";

/// Jobs that may wait behind the running one.
const JOB_QUEUE: usize = 16;
/// Output blocks buffered between the engine thread and the stream.
const EVENT_BUFFER: usize = 64;
/// Context length a [`LocalModelConfig`] without an explicit one aims for.
const DEFAULT_CONTEXT_LENGTH: usize = 8192;

/// The context length to run with: the configured value, or the default
/// capped at the model's own maximum `model_max`.
pub(crate) fn resolve_context_length(configured: Option<usize>, model_max: usize) -> usize {
    configured.unwrap_or_else(|| DEFAULT_CONTEXT_LENGTH.min(model_max))
}

/// Default [`LocalModelConfig::draft_tokens`].
const DEFAULT_DRAFT_TOKENS: usize = 5;
/// Largest accepted [`BatchingConfig::max_step_tokens`].
const MAX_STEP_TOKENS: usize = 8192;
/// Largest accepted [`LocalModelConfig::draft_tokens`].
pub(crate) const MAX_DRAFT_TOKENS: usize = 16;
/// Connect timeout of the one-off download client.
#[cfg(feature = "provider-local-download")]
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// One entry of the verified preset table, see [`ModelSource::PRESETS`].
///
/// Every entry pins an exact repository commit and the SHA-256 of its file,
/// and was loaded and checked by this crate's live test suite
/// (`tests/provider_local.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelPreset {
    /// Name accepted by `str::parse::<ModelSource>` (ASCII case-insensitive):
    /// `family-size-quant`, for example `qwen3-0.6b-q8_0`.
    pub name: &'static str,
    /// Hugging Face repository id.
    pub repo: &'static str,
    /// Commit hash of the repository the download is pinned to.
    pub revision: &'static str,
    /// File name inside the repository.
    pub file: &'static str,
    /// Lowercase hex SHA-256 of the file (the `lfs.oid` of that revision).
    pub sha256: &'static str,
    /// Size of the file in bytes.
    pub size_bytes: u64,
    /// The file's `general.architecture`.
    pub architecture: &'static str,
    /// `true` for a multi-token-prediction drafter, which is used through
    /// [`LocalModelConfig::drafter`] next to its target model and cannot be
    /// loaded as the main model.
    pub drafter: bool,
    /// The parts of a model published as a split GGUF (`llama-gguf-split`):
    /// every `<base>-0000i-of-0000N.gguf` file with its digest and size, in
    /// part order. Empty for a single-file preset. For a split preset `file`
    /// and `sha256` are those of the first part and `size_bytes` is the sum of
    /// the parts; loading downloads and verifies every part into the cache
    /// and opens the set from the first part (nothing is merged).
    pub parts: &'static [PresetPart],
    /// A chat template that replaces the one embedded in the GGUF (a file of
    /// the model's original repository, pinned like a model part), for a
    /// model whose published GGUFs carry an older template than the
    /// repository. `None` keeps the GGUF's own template.
    pub template: Option<PresetTemplate>,
}

/// The pinned chat template file of a preset, see [`ModelPreset::template`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresetTemplate {
    /// Hugging Face repository id the template is read from (usually the
    /// model's original repository, not the GGUF one).
    pub repo: &'static str,
    /// Commit hash of that repository.
    pub revision: &'static str,
    /// File name inside the repository, a Jinja template
    /// (`chat_template.jinja`).
    pub file: &'static str,
    /// Lowercase hex SHA-256 of the file.
    pub sha256: &'static str,
}

/// One file of a split preset, see [`ModelPreset::parts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PresetPart {
    /// File name inside the repository.
    pub file: &'static str,
    /// Lowercase hex SHA-256 of the file (the `lfs.oid` of that revision).
    pub sha256: &'static str,
    /// Size of the file in bytes.
    pub size_bytes: u64,
}

impl ModelPreset {
    /// The pinned, checksummed [`ModelSource`] of this preset.
    pub fn source(&self) -> ModelSource {
        ModelSource::HuggingFace {
            repo: self.repo.to_string(),
            revision: self.revision.to_string(),
            file: self.file.to_string(),
            sha256: Some(self.sha256.to_string()),
            parts: self
                .parts
                .iter()
                .map(|p| ModelPart {
                    file: p.file.to_string(),
                    sha256: Some(p.sha256.to_string()),
                })
                .collect(),
            template: self.template.map(|t| {
                Box::new(ModelTemplate {
                    repo: t.repo.to_string(),
                    revision: t.revision.to_string(),
                    file: t.file.to_string(),
                    sha256: Some(t.sha256.to_string()),
                })
            }),
        }
    }
}

// Revisions are the repositories' commit hashes and the digests the `lfs.oid`
// of each file, both read from the Hugging Face API.
const fn preset(
    name: &'static str,
    repo: &'static str,
    revision: &'static str,
    file: &'static str,
    sha256: &'static str,
    size_bytes: u64,
    architecture: &'static str,
) -> ModelPreset {
    ModelPreset {
        name,
        repo,
        revision,
        file,
        sha256,
        size_bytes,
        architecture,
        drafter: false,
        parts: &[],
        template: None,
    }
}

/// Google's `chat_template.jinja` for Gemma 4 E2B, pinned by the presets of
/// GGUFs that embed a reworded copy of it.
const GEMMA4_E2B_TEMPLATE: PresetTemplate = PresetTemplate {
    repo: "google/gemma-4-E2B-it",
    revision: "4adf15748de9e1a0097b6274cee9c15836c41c37",
    file: "chat_template.jinja",
    sha256: "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
};

const PRESET_TABLE: &[ModelPreset] = &[
    preset(
        "gemma4-e2b-q4_0",
        "ggml-org/gemma-4-E2B-it-GGUF",
        "b4243c156154b6dca9324415f8c7ccc098b4aed1",
        "gemma-4-E2B-it-Q4_0.gguf",
        "8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52",
        2_841_481_184,
        "gemma4",
    ),
    preset(
        "gemma4-e2b-q8_0",
        "ggml-org/gemma-4-E2B-it-GGUF",
        "b4243c156154b6dca9324415f8c7ccc098b4aed1",
        "gemma-4-E2B-it-Q8_0.gguf",
        "996d08777aadc6bfd3c7375ef70ba25a0f55240075860754fdb18d6d860aa63a",
        4_967_497_152,
        "gemma4",
    ),
    preset(
        "gemma4-e4b-q4_0",
        "ggml-org/gemma-4-E4B-it-GGUF",
        "b8093469224f83f5c38f691eb906c380e9e63114",
        "gemma-4-E4B-it-Q4_0.gguf",
        "a555b900214b477d8880e7832e0b8925e139b0159640036b09fe472b6f2097f2",
        4_590_807_392,
        "gemma4",
    ),
    preset(
        "gemma4-e4b-q8_0",
        "ggml-org/gemma-4-E4B-it-GGUF",
        "b8093469224f83f5c38f691eb906c380e9e63114",
        "gemma-4-E4B-it-Q8_0.gguf",
        "34be82b17b4942d389b9b527170c4b058027abdd32531fda063d3d97dd8ce80a",
        8_031_242_688,
        "gemma4",
    ),
    // unsloth's K-quant and I-quant files embed a reworded template; the
    // presets pin the repository's `chat_template.jinja`.
    ModelPreset {
        template: Some(GEMMA4_E2B_TEMPLATE),
        ..preset(
            "gemma4-e2b-q4_k_m",
            "unsloth/gemma-4-E2B-it-GGUF",
            "0314792d7f1f7e229411f620751375812bb9faf2",
            "gemma-4-E2B-it-Q4_K_M.gguf",
            "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8",
            3_106_738_272,
            "gemma4",
        )
    },
    ModelPreset {
        template: Some(GEMMA4_E2B_TEMPLATE),
        ..preset(
            "gemma4-e2b-iq4_xs",
            "unsloth/gemma-4-E2B-it-GGUF",
            "0314792d7f1f7e229411f620751375812bb9faf2",
            "gemma-4-E2B-it-IQ4_XS.gguf",
            "c149620926221669c4941ae6dac259953cc729c48e4a4edb69e9807b782fd1e3",
            2_983_944_288,
            "gemma4",
        )
    },
    preset(
        "gemma4-26b-a4b-q4_0",
        "ggml-org/gemma-4-26B-A4B-it-GGUF",
        "1ca99aae748b4b01f609fa51eb23682ee5f00b85",
        "gemma-4-26B-A4B-it-Q4_0.gguf",
        "d208665ab1cd3a69f7a9a4bc59430e8448c8093d9b06334f566ac59d6d504a03",
        14_618_145_824,
        "gemma4",
    ),
    preset(
        "gemma3-270m-q8_0",
        "ggml-org/gemma-3-270m-it-GGUF",
        "e7647be17ae1108f2f605ed061ca0608b171afff",
        "gemma-3-270m-it-Q8_0.gguf",
        "0ef57d2c838458a1952664260dcba38e5bdda37494f3af732f06e4add24068e3",
        291_545_600,
        "gemma3",
    ),
    preset(
        "gemma3-1b-q4_0",
        "unsloth/gemma-3-1b-it-GGUF",
        "f0b45be0aac41bd6a100a4b5734cad5f67255bfb",
        "gemma-3-1b-it-Q4_0.gguf",
        "27ee88e03be02e9ba73def9a819d570d8ad73716e50769e87f374ae394b0276e",
        721_918_496,
        "gemma3",
    ),
    preset(
        "qwen3-0.6b-q8_0",
        "Qwen/Qwen3-0.6B-GGUF",
        "23749fefcc72300e3a2ad315e1317431b06b590a",
        "Qwen3-0.6B-Q8_0.gguf",
        "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
        639_446_688,
        "qwen3",
    ),
    // unsloth's Q4_K_M (Q4_K, Q6_K for `output` and half the `attn_v` and
    // `ffn_down` layers) and IQ4_XS.
    preset(
        "qwen3-0.6b-q4_k_m",
        "unsloth/Qwen3-0.6B-GGUF",
        "50968a4468ef4233ed78cd7c3de230dd1d61a56b",
        "Qwen3-0.6B-Q4_K_M.gguf",
        "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
        396_705_472,
        "qwen3",
    ),
    preset(
        "qwen3-0.6b-iq4_xs",
        "unsloth/Qwen3-0.6B-GGUF",
        "50968a4468ef4233ed78cd7c3de230dd1d61a56b",
        "Qwen3-0.6B-IQ4_XS.gguf",
        "dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d",
        367_804_096,
        "qwen3",
    ),
    preset(
        "qwen3-1.7b-q8_0",
        "Qwen/Qwen3-1.7B-GGUF",
        "90862c4b9d2787eaed51d12237eafdfe7c5f6077",
        "Qwen3-1.7B-Q8_0.gguf",
        "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
        1_834_426_016,
        "qwen3",
    ),
    preset(
        "qwen3-8b-q4_k_m",
        "unsloth/Qwen3-8B-GGUF",
        "a6adef130ffb23ddaf1a62fec9dced968c9bc482",
        "Qwen3-8B-Q4_K_M.gguf",
        "120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4",
        5_027_784_512,
        "qwen3",
    ),
    preset(
        "r1-distill-qwen-1.5b-q4_0",
        "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
        "9cc28b17e86fa2415fcb070f8ee5ec27c965aa61",
        "DeepSeek-R1-Distill-Qwen-1.5B-Q4_0.gguf",
        "b3af887d0a015b39fab2395e4faf682c1a81a6a3fd09a43f0d4292f7d94bf4d0",
        1_068_807_776,
        "qwen2",
    ),
    preset(
        "r1-distill-llama-8b-q4_0",
        "unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF",
        "615f8936e16dfde29dcc00be71145d4d5ce8ed53",
        "DeepSeek-R1-Distill-Llama-8B-Q4_0.gguf",
        "4b041b222221e8e37d6faffe7b8184392a239c18c2d9a22e89e485b9a5a321e0",
        4_675_894_720,
        "llama",
    ),
    preset(
        "smollm3-3b-q4_0",
        "bartowski/HuggingFaceTB_SmolLM3-3B-GGUF",
        "86b3536ed1ca0dcb4716745642db4e6804bf3d32",
        "HuggingFaceTB_SmolLM3-3B-Q4_0.gguf",
        "1e0e56d458e6b6d5ea18d0e5fe598cca252450308f1648afab49984fceae47da",
        1_811_455_808,
        "smollm3",
    ),
    preset(
        "phi4-mini-q4_0",
        "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        "7ff82c2aaa4dde30121698a973765f39be5288c0",
        "microsoft_Phi-4-mini-instruct-Q4_0.gguf",
        "2124412a2d3410dd05c5d01796457283812210633165a2a86c909f815971518e",
        2_331_442_560,
        "phi3",
    ),
    preset(
        "phi4-mini-q4_k_m",
        "unsloth/Phi-4-mini-instruct-GGUF",
        "78eb92a46fc37e6b524df991ed9aca9bc6aa7b80",
        "Phi-4-mini-instruct-Q4_K_M.gguf",
        "88c00229914083cd112853aab84ed51b87bdf6b9ce42f532d8c85c7c63b1730a",
        2_491_874_272,
        "phi3",
    ),
    preset(
        "granite3.3-2b-q4_0",
        "ibm-granite/granite-3.3-2b-instruct-GGUF",
        "7cdf86ccd1f1bb3491c9b7017b033f2e51367397",
        "granite-3.3-2b-instruct-Q4_0.gguf",
        "d5da3f5bb5a6ae442f830bdde0df4fcccb7e8bd395dc9ee5d28e704db4065592",
        1_453_389_088,
        "granite",
    ),
    preset(
        "olmo2-1b-q4_0",
        "allenai/OLMo-2-0425-1B-Instruct-GGUF",
        "62f8c199538474c3e33ed5d7e0580abd66686a27",
        "OLMo-2-0425-1B-Instruct-Q4_0.gguf",
        "c5efa891c82203620b4ad12f2676340b330641bc9790a5eda4f6586e855e222c",
        892_261_536,
        "olmo2",
    ),
    preset(
        "qwen3-30b-a3b-q4_0",
        "unsloth/Qwen3-30B-A3B-GGUF",
        "d5b1d57bd0b504ac62ae6c725904e96ef228dc74",
        "Qwen3-30B-A3B-Q4_0.gguf",
        "8b8e9febb6ed326d91a016f5d465cf5b55a0b328d157a43e2242fda71fde9c40",
        17_379_988_032,
        "qwen3moe",
    ),
    preset(
        "qwen3-30b-a3b-q4_k_m",
        "unsloth/Qwen3-30B-A3B-GGUF",
        "d5b1d57bd0b504ac62ae6c725904e96ef228dc74",
        "Qwen3-30B-A3B-Q4_K_M.gguf",
        "9f1a24700a339b09c06009b729b5c809e0b64c213b8af5b711b3dbdfd0c5ba48",
        18_556_686_912,
        "qwen3moe",
    ),
    // imatrix 2-bit: 10.4 GB, fits a 16 GB GPU or modest RAM.
    preset(
        "qwen3-30b-a3b-iq2_xxs",
        "unsloth/Qwen3-30B-A3B-GGUF",
        "d5b1d57bd0b504ac62ae6c725904e96ef228dc74",
        "Qwen3-30B-A3B-UD-IQ2_XXS.gguf",
        "40e7b72332c89fae04e4088422000bae4b0763f0ff28a31adf75e4f441e78442",
        10_362_262_080,
        "qwen3moe",
    ),
    preset(
        "olmoe-1b-7b-q4_0",
        "allenai/OLMoE-1B-7B-0125-Instruct-GGUF",
        "2ac1d27317927518c9ef7bd99f91f3f1e4ee288d",
        "OLMoE-1B-7B-0125-Instruct-Q4_0.gguf",
        "df43bd738dfdcbe889c5f854120c271e9e53e2c624f212ac2523f8bc11ae9bf3",
        3_928_038_048,
        "olmoe",
    ),
    preset(
        "qwen3.5-0.8b-q8_0",
        "unsloth/Qwen3.5-0.8B-MTP-GGUF",
        "cf8a611f6ed2c2060046219a19f12cd3d5ecd67c",
        "Qwen3.5-0.8B-Q8_0.gguf",
        "c54f8b67069c70085b98440de696b44da8250250ac69a961b41133def876e262",
        833_592_736,
        "qwen35",
    ),
    preset(
        "qwen3.6-35b-a3b-q4_0",
        "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF",
        "5c2410d71524f4f72b023ce8daf7a80528226d5f",
        "Qwen_Qwen3.6-35B-A3B-Q4_0.gguf",
        "52312daa5b2190c1f5723d33c3315c01c55af4206f6c6e6eb63f3d8dd52bb85e",
        20_836_243_072,
        "qwen35moe",
    ),
    // Unsloth's dynamic quants of Qwen4 35B-A3B, two parts of
    // `llama-gguf-split` each: part 1 holds the model, part 2 only the n-gram
    // embedding table (`per_layer_token_embd`, IQ4_NL), the same file in
    // every quant.
    ModelPreset {
        parts: &[
            PresetPart {
                file: "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
                sha256: "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
                size_bytes: 23_664_328_800,
            },
            PresetPart {
                file: "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
                sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                size_bytes: 11_520_258_240,
            },
        ],
        ..preset(
            "qwen4-35b-a3b-q4_k_m",
            "unsloth/Qwen4-35B-A3B-GGUF",
            "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433",
            35_184_587_040,
            "qwen4exp",
        )
    },
    ModelPreset {
        parts: &[
            PresetPart {
                file: "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                sha256: "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
                size_bytes: 20_516_282_464,
            },
            PresetPart {
                file: "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
                sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                size_bytes: 11_520_258_240,
            },
        ],
        ..preset(
            "qwen4-35b-a3b-iq4_xs",
            "unsloth/Qwen4-35B-A3B-GGUF",
            "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832",
            32_036_540_704,
            "qwen4exp",
        )
    },
    ModelPreset {
        parts: &[
            PresetPart {
                file: "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
                sha256: "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b",
                size_bytes: 11_876_524_128,
            },
            PresetPart {
                file: "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
                sha256: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
                size_bytes: 11_520_258_240,
            },
        ],
        ..preset(
            "qwen4-35b-a3b-iq2_xxs",
            "unsloth/Qwen4-35B-A3B-GGUF",
            "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c",
            "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
            "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b",
            23_396_782_368,
            "qwen4exp",
        )
    },
    // imatrix Q4_0 with a Q6_K `output` and `attn_q` in 26 layers (row-batched
    // like every quantized dtype) and a Q4_1
    // `ffn_down` in 6 (row-batched). Its embedded Muse chat template renders
    // the same bytes as the repository's current one except when the caller's
    // system prompt itself mentions "Reasoning effort": the current template
    // rewrites that to "Reasoning strength", the embedded one appends a second
    // directive. The preset pins the repository's `chat_template.jinja`
    // (meta-models at cec94fcf) and uses it instead. The only published
    // Q4_0/Q8_0 whose embedded template equals it is ggml-org's Q8_0, twice
    // the memory and half the CPU speed.
    ModelPreset {
        template: Some(PresetTemplate {
            repo: "meta-models/Muse-Glimmer-30B",
            revision: "cec94fcfd6512f2cfe708138c32533b346ea4f69",
            file: "chat_template.jinja",
            sha256: "cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678",
        }),
        ..preset(
            "muse-glimmer-30b-q4_0",
            "bartowski/Muse-Glimmer-30B-GGUF",
            "01e1b7c30e19e1823ee9a73dec51d12f59ec4857",
            "Muse-Glimmer-30B-Q4_0.gguf",
            "95fd818c08f2030a51805548269690e1915fc84088e4322273c5f317e2696999",
            16_265_565_216,
            "muse-glimmer",
        )
    },
    // imatrix Q4_0 (Q4_1 and Q6_K in places; mistralai publishes no Q4_0 of
    // this model). Every published GGUF of Ministral 3 Reasoning (mistralai,
    // ggml-org, lmstudio-community, unsloth, bartowski) embeds the December
    // 2025 chat template, which is shorter than the repository's
    // `chat_template.jinja` at the pinned revision: that one merges
    // consecutive messages, writes `reasoning` back as `[THINK]` blocks and
    // accepts system content lists. The preset pins that file and uses it
    // instead of the embedded one.
    ModelPreset {
        template: Some(PresetTemplate {
            repo: "mistralai/Ministral-3-3B-Reasoning-2512",
            revision: "4a36357c811bf511a7b625d132e12f22408aac91",
            file: "chat_template.jinja",
            sha256: "6b5044075f09f4daa57beebe2d989d9fbe67dea351f220e1a84e19ddc893f2c2",
        }),
        ..preset(
            "ministral3-3b-reasoning-q4_0",
            "bartowski/mistralai_Ministral-3-3B-Reasoning-2512-GGUF",
            "36cf98fc920c42a4c89c78880723a8ec4aabe931",
            "mistralai_Ministral-3-3B-Reasoning-2512-Q4_0.gguf",
            "72ba5a30221864a7355c92336e639214e122dad4d11345139d2669d7c8bf7c3c",
            2_046_374_368,
            "mistral3",
        )
    },
    // imatrix Q4_0 of Ministral 3 Instruct. Every published GGUF of this
    // model embeds the December 2025 chat template (a different default
    // system prompt, without the tool-calling paragraph); the preset pins the
    // repository's `chat_template.jinja` at the revision below and uses it
    // instead.
    ModelPreset {
        template: Some(PresetTemplate {
            repo: "mistralai/Ministral-3-3B-Instruct-2512",
            revision: "b35d4dfe56c142746f54dbd64f579faab2744308",
            file: "chat_template.jinja",
            sha256: "0701cfbdc2b7d44fdbad104dff604faee4b0543e8247624568777fe465746f9b",
        }),
        ..preset(
            "ministral3-3b-instruct-q4_0",
            "bartowski/mistralai_Ministral-3-3B-Instruct-2512-GGUF",
            "0a9035302dea19872c96076896304552890a73c2",
            "mistralai_Ministral-3-3B-Instruct-2512-Q4_0.gguf",
            "c2993f4b86ddcae94031b2e384169889ceecd51b148ceda30c0f826fcce721c8",
            2_046_375_904,
            "mistral3",
        )
    },
    // Two parts of `llama-gguf-split`: loaded as one set, unmerged.
    // imatrix Q4_0 (Q4_1 in the layers' `ffn_down_exps`, Q5_0 in places, Q8_0
    // for the shared experts and the latent projection, Q6_K `output`).
    ModelPreset {
        parts: &[
            PresetPart {
                file: "mistralai_Mistral-Small-4-119B-2603-Q4_0/mistralai_Mistral-Small-4-119B-2603-Q4_0-00001-of-00002.gguf",
                sha256: "db43a5e13e55b0b75de52e66cc4e2ccfa2863a940742df880e15c4b99f9199c8",
                size_bytes: 39_924_112_032,
            },
            PresetPart {
                file: "mistralai_Mistral-Small-4-119B-2603-Q4_0/mistralai_Mistral-Small-4-119B-2603-Q4_0-00002-of-00002.gguf",
                sha256: "3e325c6e7c0bddbbd536955983672717edbe25413cde0e317b61531ca6887112",
                size_bytes: 27_785_630_592,
            },
        ],
        ..preset(
            "mistral-small-4-119b-q4_0",
            "bartowski/mistralai_Mistral-Small-4-119B-2603-GGUF",
            "f569d04efea9546de10ec040819908fa4e8f1c92",
            "mistralai_Mistral-Small-4-119B-2603-Q4_0/mistralai_Mistral-Small-4-119B-2603-Q4_0-00001-of-00002.gguf",
            "db43a5e13e55b0b75de52e66cc4e2ccfa2863a940742df880e15c4b99f9199c8",
            67_709_742_624,
            "mistral4",
        )
    },
    ModelPreset {
        drafter: true,
        ..preset(
            "gemma4-e2b-mtp-f16",
            "unsloth/gemma-4-E2B-it-GGUF",
            "0314792d7f1f7e229411f620751375812bb9faf2",
            "MTP/mtp-gemma-4-E2B-it-F16.gguf",
            "cf045574920f9889cebd21db2e5019535d01155947ae00f9e498714954c0fd74",
            170_193_984,
            "gemma4-assistant",
        )
    },
    ModelPreset {
        drafter: true,
        ..preset(
            "muse-glimmer-30b-dflash-q4_0",
            "ggml-org/Muse-Glimmer-30B-GGUF",
            "5da9c17514ceb04baf73445648d215272275b114",
            "dflash-Muse-Glimmer-30B-Q4_0.gguf",
            "048242c69254627fc11226c9f68dc34fbc82eac1c026ef148c9dbd2f90686db2",
            1_451_096_896,
            "dflash",
        )
    },
];

/// Where [`LocalModel::load`] gets the model from.
///
/// Any GGUF whose architecture the engine supports works (see the module
/// docs): the loader derives every dimension from the file. The verified
/// presets are in [`ModelSource::PRESETS`]; other files are described with
/// [`ModelSource::hugging_face`] or [`ModelSource::File`]. A Hugging Face
/// safetensors checkpoint ([`ModelSource::Checkpoint`], or a local checkpoint
/// directory, [`ModelSource::Dir`]) is converted once to a cached GGUF at the
/// weight precision of [`LocalModelConfig::convert`], then loaded like any
/// other file. A source also parses from a string (`str::parse`): a preset
/// name (ASCII case-insensitive), `repo:revision:file` (a GGUF) or
/// `repo:revision` (a checkpoint).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelSource {
    /// A file hosted on Hugging Face, downloaded once into the cache and
    /// pinned to an exact `revision`.
    HuggingFace {
        /// Repository id, e.g. `ggml-org/gemma-4-E2B-it-GGUF`.
        repo: String,
        /// Commit hash the download is pinned to.
        revision: String,
        /// File name inside the repository.
        file: String,
        /// Expected lowercase hex SHA-256 of the file; `None` skips the check.
        sha256: Option<String>,
        /// The parts of a split GGUF with their digests, in part order; empty
        /// for a single file. When `file` is a split name
        /// (`<base>-00001-of-0000N.gguf`), loading downloads every part
        /// (named by `parts`, or derived from `file` and unverified when
        /// `parts` is empty) into the cache and opens the set from the first
        /// part; nothing is merged. `parts[0]` must be `file`.
        #[serde(
            default,
            rename = "part",
            deserialize_with = "crate::config::one_or_many"
        )]
        parts: Vec<ModelPart>,
        /// A chat template file that replaces the GGUF's embedded one (see
        /// [`LocalModelConfig::chat_template`], which wins over it);
        /// downloaded and verified like a model file, and a failed digest or
        /// a template that does not compile fails the load. `None` keeps the
        /// GGUF's own template.
        template: Option<Box<ModelTemplate>>,
    },
    /// A GGUF file already on disk; nothing is downloaded. A file named like a
    /// split part (`<base>-00001-of-0000N.gguf`; any part names the set) loads
    /// as the whole set, with no merging or copying: the parts are looked for
    /// next to the named file and in [`LocalModelConfig::shard_dirs`], so they
    /// may sit on different volumes.
    File(PathBuf),
    /// A Hugging Face safetensors checkpoint (`config.json`, the weight
    /// shards, the tokenizer files), downloaded into the cache pinned to
    /// `revision` and converted once to a GGUF there.
    Checkpoint {
        /// Repository id, e.g. `Qwen/Qwen3-0.6B`.
        repo: String,
        /// Commit hash the download is pinned to.
        revision: String,
    },
    /// A checkpoint directory already on disk (the same files as
    /// [`ModelSource::Checkpoint`]); converted once to a GGUF in the cache.
    /// The conversion is keyed by the directory's path and the size and
    /// modification time of its `config.json` and weight shards.
    Dir(PathBuf),
}

/// One file of a split GGUF set on Hugging Face, see
/// [`ModelSource::HuggingFace::parts`](ModelSource).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPart {
    /// File name inside the repository.
    pub file: String,
    /// Expected lowercase hex SHA-256 of the file; `None` skips the check.
    pub sha256: Option<String>,
}

/// A chat template file on Hugging Face, see
/// [`ModelSource::HuggingFace::template`](ModelSource).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelTemplate {
    /// Repository id the file is read from.
    pub repo: String,
    /// Commit hash the download is pinned to.
    pub revision: String,
    /// File name inside the repository (`chat_template.jinja`).
    pub file: String,
    /// Expected lowercase hex SHA-256 of the file; `None` skips the check.
    pub sha256: Option<String>,
}

impl ModelSource {
    /// Every verified preset: the models this crate's live suite runs, each
    /// pinned to a repository commit and a SHA-256, plus the multi-token
    /// prediction drafters. Sorted by family; the first entry is the default
    /// ([`ModelSource::default_model`]).
    pub const PRESETS: &'static [ModelPreset] = PRESET_TABLE;

    /// The preset called `name` (ASCII case-insensitive), if any.
    pub fn preset(name: &str) -> Option<&'static ModelPreset> {
        let name = name.trim();
        Self::PRESETS
            .iter()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }

    /// The default model: preset `gemma4-e2b-q4_0`, Gemma 4 E2B
    /// instruction-tuned at Q4_0 from `ggml-org/gemma-4-E2B-it-GGUF` at a
    /// pinned revision with its SHA-256 (2.84 GB). The default source of
    /// [`LocalModelConfig`].
    pub fn default_model() -> Self {
        Self::PRESETS[0].source()
    }

    /// An arbitrary GGUF file on Hugging Face, without a checksum.
    ///
    /// `revision` should be a commit hash: the cache is keyed by it, so a
    /// moving ref such as `main` would pin a stale file forever. The download
    /// is not verified (`sha256` is `None`); build
    /// [`ModelSource::HuggingFace`] directly to pin a digest.
    pub fn hugging_face(
        repo: impl Into<String>,
        revision: impl Into<String>,
        file: impl Into<String>,
    ) -> Self {
        ModelSource::HuggingFace {
            repo: repo.into(),
            revision: revision.into(),
            file: file.into(),
            sha256: None,
            parts: Vec::new(),
            template: None,
        }
    }
}

/// Parses a preset name from [`ModelSource::PRESETS`] (ASCII
/// case-insensitive) or `repo:revision:file` (an unverified
/// [`ModelSource::hugging_face`] source; none of the three parts contains
/// `:`).
impl std::str::FromStr for ModelSource {
    type Err = CucaError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        if let Some(preset) = Self::preset(s) {
            return Ok(preset.source());
        }
        let parts: Vec<&str> = s.split(':').collect();
        match parts.as_slice() {
            [repo, revision, file]
                if !repo.is_empty() && !revision.is_empty() && !file.is_empty() =>
            {
                Ok(Self::hugging_face(*repo, *revision, *file))
            }
            [repo, revision]
                if !revision.is_empty()
                    && repo.split_once('/').is_some_and(|(owner, name)| {
                        !owner.is_empty() && !name.is_empty() && !name.contains('/')
                    }) =>
            {
                Ok(Self::Checkpoint {
                    repo: (*repo).to_string(),
                    revision: (*revision).to_string(),
                })
            }
            _ => Err(CucaError::Config(format!(
                "unknown model `{s}`: expected a preset ({}), `repo:revision:file` (a GGUF), or `repo:revision` (a checkpoint)",
                Self::PRESETS
                    .iter()
                    .map(|p| p.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))),
        }
    }
}

/// Default sampling parameters of a [`LocalModel`], the values you set
/// yourself.
///
/// A field left `None` is not set: the model file's own default applies (the
/// GGUF keys `general.sampling.temp`, `general.sampling.top_k` and
/// `general.sampling.top_p`, which llama.cpp reads the same way and which
/// the checkpoint converter writes from `generation_config.json`), and
/// failing that the built-in default ([`SamplingConfig::DEFAULT_TEMPERATURE`],
/// [`DEFAULT_TOP_K`](SamplingConfig::DEFAULT_TOP_K),
/// [`DEFAULT_TOP_P`](SamplingConfig::DEFAULT_TOP_P)). Precedence, highest
/// first: the request's own `temperature`/`top_k`/`top_p`/`seed`
/// ([`UnifiedRequest::set_temperature`], `set_top_k`, `set_top_p`,
/// `set_seed`), then a field set here, then the file's default, then the
/// built-in one; each of the three values resolves on its own.
/// [`LocalModel::sampling`] reports what the load resolved to. A request
/// `seed` restarts the generator for that request only; the load-time `seed`
/// restarts it for every request.
#[derive(Debug, Clone, Copy, PartialEq, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingConfig {
    /// Softmax temperature; `Some(0.0)` selects the greedy argmax.
    pub temperature: Option<f32>,
    /// Keep only the `top_k` most likely tokens; `Some(0)` disables the
    /// filter.
    pub top_k: Option<usize>,
    /// Nucleus threshold in `(0, 1]`; `Some(1.0)` disables the filter.
    pub top_p: Option<f32>,
    /// Fixed RNG seed: with `Some`, every request restarts the generator from
    /// the seed, so equal prompts sample equal tokens. `None` seeds the
    /// generator from the system once at load. The file carries no seed.
    pub seed: Option<u64>,
}

impl SamplingConfig {
    /// Temperature when neither the config nor the file sets one.
    pub const DEFAULT_TEMPERATURE: f32 = 1.0;
    /// `top_k` when neither the config nor the file sets one.
    pub const DEFAULT_TOP_K: usize = 64;
    /// `top_p` when neither the config nor the file sets one.
    pub const DEFAULT_TOP_P: f32 = 0.95;
}

/// Which GPU adapter a wgpu-backed device ([`LocalDevice::Vulkan`],
/// [`LocalDevice::Metal`]) uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuAdapter {
    /// The adapter wgpu prefers for high performance (a discrete GPU where
    /// the machine has one). The backend does not report its type: see
    /// [`GpuInfo`] for the name it resolved to. CubeCL also reads the
    /// environment variable `CUBECL_WGPU_DEFAULT_DEVICE` (`DiscreteGpu(1)`,
    /// `IntegratedGpu(0)`, `Cpu`), which replaces this choice; the crate
    /// itself reads no environment variable.
    #[default]
    Default,
    /// The `n`-th discrete GPU, counting from 0.
    Discrete(usize),
    /// The `n`-th integrated GPU, counting from 0.
    Integrated(usize),
}

/// Where a [`LocalModel`] runs its forward pass.
///
/// Every variant exists in every build; selecting a GPU backend whose cargo
/// feature is off fails [`LocalModel::load`] with [`CucaError::Config`]
/// naming the feature ([`LocalDevice::required_feature`]). The CPU runs on
/// candle; the GPU backends run on burn (CubeCL). A device also parses from a
/// string (`str::parse`, ASCII case-insensitive): `cpu`; `vulkan`,
/// `vulkan:<n>` (the `n`-th discrete GPU) or `vulkan:integrated:<n>`;
/// `metal` in the same three forms; `cuda` or `cuda:<n>`; `rocm` or
/// `rocm:<n>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LocalDevice {
    /// candle on the CPU (always available).
    #[default]
    Cpu,
    /// burn's wgpu backend on Vulkan (`provider-local-vulkan`).
    Vulkan(GpuAdapter),
    /// burn's wgpu backend on Metal, Apple only at runtime
    /// (`provider-local-metal`).
    Metal(GpuAdapter),
    /// burn's CUDA backend on the GPU with this index (`provider-local-cuda`).
    Cuda(usize),
    /// burn's ROCm (HIP) backend on the GPU with this index, on Linux and
    /// Windows (`provider-local-rocm`).
    Rocm(usize),
}

impl LocalDevice {
    /// The cargo feature this device needs, `None` for [`LocalDevice::Cpu`].
    pub fn required_feature(self) -> Option<&'static str> {
        self.backend().map(|(feature, _)| feature)
    }

    /// The cargo feature of the device's backend and whether this build
    /// includes it; `None` for the CPU.
    fn backend(self) -> Option<(&'static str, bool)> {
        match self {
            LocalDevice::Cpu => None,
            LocalDevice::Vulkan(_) => Some((
                "provider-local-vulkan",
                cfg!(feature = "provider-local-vulkan"),
            )),
            LocalDevice::Metal(_) => Some((
                "provider-local-metal",
                cfg!(feature = "provider-local-metal"),
            )),
            LocalDevice::Cuda(_) => {
                Some(("provider-local-cuda", cfg!(feature = "provider-local-cuda")))
            }
            LocalDevice::Rocm(_) => {
                Some(("provider-local-rocm", cfg!(feature = "provider-local-rocm")))
            }
        }
    }
}

/// A GPU a loaded model runs on, as its backend names it
/// ([`LocalModel::gpus`]): which adapter a configured [`LocalDevice`]
/// resolved to, so that on a machine with several the load says which one it
/// took.
///
/// How the index of a device selects: [`GpuAdapter::Discrete`] and
/// [`GpuAdapter::Integrated`] count the adapters of that type in the order
/// the graphics API lists them (`vulkan:0` is discrete #0, `vulkan:1` the
/// next discrete one); [`GpuAdapter::Default`] is the adapter wgpu prefers
/// (high performance), whose type the backend does not report; `cuda:<n>`
/// and `rocm:<n>` are the driver's device ordinals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    /// The configured device: [`LocalModelConfig::device`], or one of its
    /// [`shards`](LocalModelConfig::shards).
    pub device: LocalDevice,
    /// The adapter's name as its driver reports it (`AMD Radeon AI PRO
    /// R9700`); empty when the backend reports none.
    pub name: String,
    /// The backend reports no card behind the adapter: a CPU adapter or a
    /// software rasterizer (llvmpipe on Vulkan).
    pub software: bool,
}

impl GpuInfo {
    /// The backend of the device: `vulkan`, `metal`, `cuda` or `rocm`
    /// (`cpu` for [`LocalDevice::Cpu`], which has no adapter).
    pub fn backend(&self) -> &'static str {
        match self.device {
            LocalDevice::Cpu => "cpu",
            LocalDevice::Vulkan(_) => "vulkan",
            LocalDevice::Metal(_) => "metal",
            LocalDevice::Cuda(_) => "cuda",
            LocalDevice::Rocm(_) => "rocm",
        }
    }

    /// What the device's index counts: `discrete #0`, `integrated #1`,
    /// `default adapter` (`default adapter, CPU` when it is a software
    /// adapter), `CUDA device 0` or `HIP device 0`.
    pub fn selection(&self) -> String {
        match self.device {
            LocalDevice::Cpu => "the CPU".to_string(),
            LocalDevice::Vulkan(adapter) | LocalDevice::Metal(adapter) => match adapter {
                GpuAdapter::Default if self.software => "default adapter, CPU".to_string(),
                GpuAdapter::Default => "default adapter".to_string(),
                GpuAdapter::Discrete(n) => format!("discrete #{n}"),
                GpuAdapter::Integrated(n) => format!("integrated #{n}"),
            },
            LocalDevice::Cuda(n) => format!("CUDA device {n}"),
            LocalDevice::Rocm(n) => format!("HIP device {n}"),
        }
    }
}

/// `vulkan:0 = discrete #0: AMD Radeon AI PRO R9700`.
impl fmt::Display for GpuInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = if self.name.is_empty() {
            "(the backend reports no name)"
        } else {
            &self.name
        };
        write!(f, "{} = {}: {name}", self.device, self.selection())
    }
}

/// The [`CucaError::Config`] for a device whose backend is compiled out, or
/// `None` when the device is available in this build.
pub(crate) fn device_unavailable(device: LocalDevice) -> Option<CucaError> {
    let (feature, compiled) = device.backend()?;
    (!compiled).then(|| {
        CucaError::Config(format!(
            "device {device:?} requires the `{feature}` cargo feature"
        ))
    })
}

/// The [`CucaError::Config`] for a part of the engine whose cargo feature is off.
#[cfg(not(all(
    feature = "provider-local-download",
    feature = "provider-local-convert",
    feature = "provider-local-drafters",
    feature = "provider-local-distributed",
    feature = "provider-local-deepseek41",
    feature = "provider-local-qwen4",
)))]
pub(crate) fn feature_off(what: &str, feature: &str) -> CucaError {
    CucaError::Config(format!("{what} requires the `{feature}` cargo feature"))
}

/// Parses `cpu`, `vulkan[:<n>|:integrated:<n>]`, `metal[:<n>|:integrated:<n>]`,
/// `cuda[:<n>]` or `rocm[:<n>]`, ASCII case-insensitive; see [`LocalDevice`].
impl std::str::FromStr for LocalDevice {
    type Err = CucaError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        let lower = s.to_ascii_lowercase();
        let parts: Vec<&str> = lower.split(':').collect();
        let index = |n: &str| n.parse::<usize>().ok();
        let adapter = |rest: &[&str]| match rest {
            [] => Some(GpuAdapter::Default),
            [n] => index(n).map(GpuAdapter::Discrete),
            ["integrated", n] => index(n).map(GpuAdapter::Integrated),
            _ => None,
        };
        let ordinal = |rest: &[&str]| match rest {
            [] => Some(0),
            [n] => index(n),
            _ => None,
        };
        let device = match parts.split_first() {
            Some((&"cpu", [])) => Some(LocalDevice::Cpu),
            Some((&"vulkan", rest)) => adapter(rest).map(LocalDevice::Vulkan),
            Some((&"metal", rest)) => adapter(rest).map(LocalDevice::Metal),
            Some((&"cuda", rest)) => ordinal(rest).map(LocalDevice::Cuda),
            Some((&"rocm", rest)) => ordinal(rest).map(LocalDevice::Rocm),
            _ => None,
        };
        device.ok_or_else(|| {
            CucaError::Config(format!(
                "unknown local device `{s}`; expected cpu, vulkan[:<n>|:integrated:<n>], metal[...], cuda[:<n>] or rocm[:<n>]"
            ))
        })
    }
}

/// Model download progress, reported to a [`DownloadProgressCallback`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    /// Bytes of the file present on disk so far, resumed bytes included.
    pub downloaded_bytes: u64,
    /// Total file size when the server reported it.
    pub total_bytes: Option<u64>,
}

/// Shared callback invoked with [`DownloadProgress`] while a model downloads.
///
/// It runs on the engine thread during [`LocalModel::load`]; keep it cheap.
#[derive(Clone)]
pub struct DownloadProgressCallback(
    #[cfg_attr(
        not(any(
            feature = "provider-local-download",
            feature = "provider-local-convert"
        )),
        expect(dead_code, reason = "only downloads and conversions report progress")
    )]
    Arc<dyn Fn(DownloadProgress) + Send + Sync>,
);

impl DownloadProgressCallback {
    /// Wrap `f` as a progress callback.
    pub fn new(f: impl Fn(DownloadProgress) + Send + Sync + 'static) -> Self {
        Self(Arc::new(f))
    }
}

impl fmt::Debug for DownloadProgressCallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DownloadProgressCallback(..)")
    }
}

/// Where the multi-token-prediction head of [`LocalModelConfig::drafter`]
/// comes from.
///
/// A [`ModelSource`] converts with `.into()` (it becomes
/// [`DrafterSource::File`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DrafterSource {
    /// A separate drafter file, resolved and downloaded like any
    /// [`ModelSource`]: Gemma 4's assistant (preset `gemma4-e2b-mtp-f16`),
    /// which pairs with a Gemma 4 E2B target, shares the target's K/V cache
    /// and runs on the target's device; or Mistral Small 4's EAGLE drafter
    /// (`mistralai/Mistral-Small-4-119B-2603-eagle`), a checkpoint source
    /// (`"mistralai/Mistral-Small-4-119B-2603-eagle:<revision>"`) that is
    /// converted once to a GGUF at [`LocalModelConfig::convert`]'s precision,
    /// pairs with a `mistral4` target on the CPU or on a GPU that holds the
    /// whole target, and keeps a K/V cache of its own (2.5 KB per context
    /// position); or a DFlash or DFlash 2 block drafter (DSpark and DSpine
    /// too), which runs on the CPU or, except DSpark and DSpine, on a GPU
    /// that holds the whole target.
    File(ModelSource),
    /// The prediction head embedded in the main model's own GGUF file:
    /// Qwen 3.5 `*-MTP` files (for example `unsloth/Qwen3.5-0.8B-MTP-GGUF`)
    /// carry one extra block after their trunk that predicts the token after
    /// the next. It loads from the same file (nothing more to download),
    /// keeps a K/V cache of its own per running sequence (4 KB per context
    /// position for the 0.8B model) and runs on the model's device, the CPU
    /// or a GPU that holds the whole model (a `qwen35moe` head, whose block
    /// has experts, on a GPU only). A Qwen 4 file (`qwen4exp`) carries such
    /// a head too, with experts and gated sites, on the same devices. A
    /// model whose file has no such block fails to load with an error that
    /// says so.
    InTrunk,
}

/// The token ids the draft steps of an in-trunk prediction head, a DFlash 2
/// drafter or (as a list) the Gemma 4 assistant on a GPU rank
/// ([`LocalModelConfig::draft_vocab`]). A draft is only a proposal: the
/// target verifies every one with its whole LM head, so greedy output is the
/// same whatever the head ranks, and sampling keeps the target's
/// distribution (a rejected draft is resampled from the difference of the
/// two distributions, whatever subset the draft was drawn from). What the
/// choice changes is the cost of a draft step against the share of drafts
/// the target accepts.
///
/// In KDL: `draft_vocab "prefix"`, `draft_vocab "full"`, `draft_vocab
/// "qwen4"` or `draft_vocab file="ids.txt"`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum DraftVocab {
    /// The first 65,536 token ids (byte-level BPE vocabularies number their
    /// pieces in merge order, which puts the frequent ones first); special
    /// tokens beyond are never proposed. The default.
    #[default]
    Prefix,
    /// Every token id: one row of the LM head per id per draft step.
    Full,
    /// The list shipped for Qwen 4 (`qwen4exp`, 248,320 ids): 40,282 frequent
    /// ids, 65,774 more ranked for a while after the conversation used one
    /// of them, and up to 512 rows for the conversation's own tokens that the
    /// list lacks. The list is Basalt's (`github.com/jesdga95/basalt`, MIT
    /// License).
    Qwen4,
    /// A list file in the shipped list's format, ranked the same way:
    /// decimal token ids separated by whitespace, `#` comment lines (one may
    /// say `n_vocab=<n>`), a first tier in ascending order, then a second
    /// tier in ascending order.
    File(PathBuf),
}

impl From<ModelSource> for DrafterSource {
    fn from(source: ModelSource) -> Self {
        Self::File(source)
    }
}

/// Weight precision of a checkpoint converted to GGUF
/// ([`ConvertConfig::quant`]).
///
/// Every 2-D matrix whose row length is a multiple of 32 (attention and FFN
/// projections, expert stacks, the embeddings and the output head) is stored at
/// this precision (at `Q4_0` the token embedding and the output head stay at
/// Q8_0 and Gemma 4's `per_layer_model_proj` at F16, as in llama.cpp's Q4_0
/// files); norms, biases, scales, RoPE factors, the router and the
/// recurrent-layer parameters stay `f32`. The four K-quant mixes
/// ([`WeightQuant::Q4KS`], [`WeightQuant::Q4KM`], [`WeightQuant::Q5KM`],
/// [`WeightQuant::Q6K`]) are llama.cpp's file types of the same names: each
/// tensor's type follows `llama_tensor_get_type` and the bytes are those of
/// `llama-quantize` without an importance matrix. Parses from a string
/// (`str::parse`, ASCII case-insensitive): `f16`, `q8_0`, `q4_0`, `q4_k_s`,
/// `q4_k_m`, `q5_k_m` or `q6_k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightQuant {
    /// IEEE half precision: 2 bytes per weight, the closest to the checkpoint.
    F16,
    /// 8-bit blocks of 32 (8.5 bits per weight): the default, indistinguishable
    /// from `f16` in practice at half its size.
    #[default]
    Q8_0,
    /// 4-bit blocks of 32 (4.5 bits per weight): smallest and fastest, with
    /// visible quantization noise on small models.
    Q4_0,
    /// llama.cpp's `Q4_K_S`: Q4_K (4.5 bits per weight) everywhere, with Q5_K
    /// for the first four attention value projections and the first eighth of
    /// the FFN down projections, and Q6_K for the output head.
    Q4KS,
    /// llama.cpp's `Q4_K_M`: Q4_K with Q6_K for every attention value and FFN
    /// down projection of the first and last eighth of the layers and of every
    /// third layer in between, and for the output head.
    Q4KM,
    /// llama.cpp's `Q5_K_M`: Q5_K (5.5 bits per weight) with Q6_K for the same
    /// tensors as [`WeightQuant::Q4KM`].
    Q5KM,
    /// llama.cpp's `Q6_K`: Q6_K (6.56 bits per weight) everywhere.
    Q6K,
}

impl WeightQuant {
    /// Every precision, in the order of the docs.
    const ALL: [Self; 7] = [
        Self::F16,
        Self::Q8_0,
        Self::Q4_0,
        Self::Q4KS,
        Self::Q4KM,
        Self::Q5KM,
        Self::Q6K,
    ];

    /// The lowercase name: `f16`, `q8_0`, `q4_0`, `q4_k_s`, `q4_k_m`, `q5_k_m`
    /// or `q6_k`; also the stem suffix of the converted file
    /// (`model-q8_0.gguf`).
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4KS => "q4_k_s",
            Self::Q4KM => "q4_k_m",
            Self::Q5KM => "q5_k_m",
            Self::Q6K => "q6_k",
        }
    }

    /// Whether each tensor's type is chosen by llama.cpp's mixing rules (the
    /// K-quant file types) rather than being one type for every matrix.
    #[cfg(feature = "provider-local-convert")]
    pub(crate) fn is_mixed(self) -> bool {
        matches!(self, Self::Q4KS | Self::Q4KM | Self::Q5KM | Self::Q6K)
    }
}

impl std::str::FromStr for WeightQuant {
    type Err = CucaError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        Self::ALL
            .into_iter()
            .find(|q| q.name().eq_ignore_ascii_case(s))
            .ok_or_else(|| {
                CucaError::Config(format!(
                    "unknown weight quantization `{s}`; expected f16, q8_0, q4_0, q4_k_s, q4_k_m, q5_k_m or q6_k"
                ))
            })
    }
}

/// Storage type of DeepSeek-V4.1's Engram tables (`per_layer_token_embd`, 196.6
/// billion values read one row at a time) and of Qwen 4's n-gram embedding
/// table, [`ConvertConfig::engram_quant`]. The sizes below are DeepSeek-V4.1's.
/// Parses from a string (`str::parse`, ASCII case-insensitive): `q8_0`, `q4_0`
/// or `bf16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngramQuant {
    /// 8-bit blocks of 32: 208.9 GB, the default.
    #[default]
    Q8_0,
    /// 4-bit blocks of 32: 110.6 GB, visible rounding noise.
    Q4_0,
    /// bfloat16: 393.2 GB, the checkpoint's FP8 values times their scales,
    /// exactly.
    Bf16,
}

impl EngramQuant {
    /// The lowercase name: `q8_0`, `q4_0` or `bf16`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Bf16 => "bf16",
        }
    }
}

impl std::str::FromStr for EngramQuant {
    type Err = CucaError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        [Self::Q8_0, Self::Q4_0, Self::Bf16]
            .into_iter()
            .find(|q| q.name().eq_ignore_ascii_case(s))
            .ok_or_else(|| {
                CucaError::Config(format!(
                    "unknown Engram quantization `{s}`; expected q8_0, q4_0 or bf16"
                ))
            })
    }
}

/// How a safetensors checkpoint ([`ModelSource::Checkpoint`],
/// [`ModelSource::Dir`]) is converted to GGUF; ignored for GGUF sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ConvertConfig {
    /// Precision of the weight matrices; [`WeightQuant::Q8_0`] by default.
    /// Each precision is converted once and cached next to the others.
    /// DeepSeek-V4.1's routed experts stay in their native MXFP4 at every
    /// precision but `f16`, which stores them (and everything else) exactly as
    /// half floats.
    pub quant: WeightQuant,
    /// Storage type of DeepSeek-V4.1's Engram tables and Qwen 4's n-gram
    /// table; ignored by every other architecture. A conversion with another
    /// value than the default is
    /// cached next to the default one.
    pub engram_quant: EngramQuant,
}

/// Where a mixture-of-experts model's routed experts live
/// ([`LocalModelConfig::experts`]); see [`ExpertTiers`].
///
/// In KDL: `experts "resident"`, `experts { tiered ram_bytes="4g"
/// device_bytes="6g" loader_threads=8 }`, `experts { host layers=4 }` or
/// `experts { host }`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ExpertPlacement {
    /// Every expert is loaded at startup and stays in RAM (CPU) or device
    /// memory (GPU): memory is the file size.
    #[default]
    Resident,
    /// The experts stay in the GGUF file and are loaded on demand through
    /// bounded caches; mixture-of-experts models only.
    Tiered(ExpertTiers),
    /// llama.cpp's `--cpu-moe` / `--n-cpu-moe` for a GPU device: the routed
    /// experts of the MoE layers stay in host RAM and the CPU computes them,
    /// while attention, the router, the shared expert, the norms and the head
    /// run on the GPU. Per MoE layer the GPU computes the router and the
    /// layer's normed rows are read back once; the CPU runs the routed
    /// experts of every token and sums them, and the sum is uploaded once and
    /// added. `layers: None` hosts every MoE layer, `Some(n)` the first `n`
    /// (the other MoE layers keep their experts resident on the device).
    /// Every hosted expert is read into RAM at load (the file's size, as
    /// [`ExpertPlacement::Resident`] on the CPU). GPU devices and
    /// mixture-of-experts models only; it cannot be combined with
    /// [`ExpertTiers`] or with `shards`. It composes with
    /// [`LocalModelConfig::gpu_layers`]: the CPU layers then use their
    /// experts as a CPU model does, the GPU layers host theirs.
    Host {
        /// The first this many MoE layers, `None` for all of them.
        layers: Option<usize>,
    },
}

/// The caches of [`ExpertPlacement::Tiered`].
///
/// The dense weights (attention, norms, routers, embeddings, head) stay
/// where [`ExpertPlacement::Resident`] puts them. Each routed expert (the
/// gate, up and down matrices of one expert of one layer) is read from the
/// GGUF file the first time a token routes to it, by a pool of
/// `loader_threads` reader threads, and kept in a cache:
///
/// - on [`LocalDevice::Cpu`], one RAM tier of `ram_bytes`, holding the
///   quantized matmul weights (an expert costs its file bytes);
/// - on a GPU device, a device tier of `device_bytes` holding the uploaded
///   weights, in front of an optional RAM tier of `ram_bytes` holding
///   upload-ready host copies (`0` reads every device miss from the file);
/// - on a GPU device with `device_bytes = 0` and a `ram_bytes` budget, no
///   device tier: the experts are *host-tiered*, the RAM tier holds them as
///   on the CPU and the CPU computes them while attention, the router, the
///   shared expert and the head run on the GPU (for a model whose experts
///   dwarf the device memory).
///
/// A budget becomes the same number of slots in every MoE layer: `budget /
/// (bytes of one expert summed over the MoE layers)`, at most the expert
/// count. A tier must hold the model's experts-per-token (`n_used`) in
/// every layer; a smaller budget fails [`LocalModel::load`] with
/// [`CucaError::Config`] naming the minimum. A full tier evicts the expert
/// with the lowest learned heat (decaying pick counts) that the running layer
/// pass no longer needs, then the least recently used. The tiers never hold
/// more than their budget; an expert a layer pass is computing may outlive
/// its eviction for that pass (one on the CPU; on a GPU up to `n_used` in a
/// single-token pass, whose experts are all uploaded before it computes).
///
/// Placement only decides speed: an expert is built from the same file
/// bytes and computed in the same order as in the resident mode, so the
/// output is the resident mode's on the same device (bit for bit on the
/// CPU, to float rounding on a GPU). [`LocalModel::expert_tier_stats`] reports hits, reads and resident
/// bytes; [`LocalModel::expert_heat`] exports the learned heat, which
/// `warm_from` feeds back in a later session.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ExpertTiers {
    /// Bytes of RAM for cached experts. Required on [`LocalDevice::Cpu`]
    /// (at least `n_used` experts per layer); on a GPU device `0` disables
    /// the RAM tier, any other value must hold `n_used` experts per layer.
    #[serde(deserialize_with = "crate::config::size")]
    pub ram_bytes: u64,
    /// Bytes of device memory for cached experts on a GPU device (required
    /// there, at least `n_used` experts per layer); must be `0` on
    /// [`LocalDevice::Cpu`].
    #[serde(deserialize_with = "crate::config::size")]
    pub device_bytes: u64,
    /// Disk reader threads, `1..=64` (default 4).
    pub loader_threads: usize,
    /// Heat from an earlier session of the same model
    /// ([`LocalModel::expert_heat`]): it seeds the learned heat, and the
    /// hottest experts of every layer are loaded at startup (device tier
    /// first, then RAM). `None` (the default) starts cold.
    pub warm_from: Option<ExpertHeat>,
}

/// Default [`ExpertTiers::loader_threads`].
const DEFAULT_LOADER_THREADS: usize = 4;
/// Largest accepted [`ExpertTiers::loader_threads`].
const MAX_LOADER_THREADS: usize = 64;

impl Default for ExpertTiers {
    fn default() -> Self {
        Self {
            ram_bytes: 0,
            device_bytes: 0,
            loader_threads: DEFAULT_LOADER_THREADS,
            warm_from: None,
        }
    }
}

/// The row cache and the readers of an Engram table
/// ([`LocalModelConfig::engram`]).
///
/// DeepSeek-V4.1's Engram table is one tensor of 768 M rows (209 GB at the
/// default Q8_0), too large for RAM, from which every token position reads 24
/// random rows per engram layer (272 bytes each at Q8_0). The table stays in
/// the GGUF file: a pool of `reader_threads` threads reads the distinct rows a
/// forward pass needs, sorted by file offset and in parallel (a disk serves
/// many outstanding random reads much faster than one at a time), and the
/// most recently used rows stay in an LRU cache of `ram_bytes`, so a repeated
/// phrase, prompt or conversation prefix reads fewer rows the second time.
/// The cache holds the rows as the file stores them and counts a per-row
/// overhead of 48 bytes against the budget; at the bound it evicts the least
/// recently used row. Qwen 4's n-gram embedding table (11.52 GB in the
/// `qwen4-35b-a3b-*` presets) is read through the same cache. Its memory is
/// allocated as it fills, so a short session
/// does not pay for the bound. A cache smaller than the distinct rows of one
/// forward pass still gives correct output: rows evicted before use are read
/// again.
///
/// The values do not change the model's output, only how fast it runs.
/// [`LocalModel::engram_stats`] reports the lookups, hits and reads. A model
/// without an Engram or n-gram table ignores the setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EngramCache {
    /// Bytes of RAM for cached rows, `1 MiB..=1 TiB` (default 4 GiB: about 15
    /// million Q8_0 rows).
    #[serde(deserialize_with = "crate::config::size")]
    pub ram_bytes: u64,
    /// Disk reader threads, `1..=64` (default 16).
    pub reader_threads: usize,
}

/// Default [`EngramCache::ram_bytes`].
const DEFAULT_ENGRAM_RAM_BYTES: u64 = 4 << 30;
/// Smallest accepted [`EngramCache::ram_bytes`].
const MIN_ENGRAM_RAM_BYTES: u64 = 1 << 20;
/// Largest accepted [`EngramCache::ram_bytes`].
const MAX_ENGRAM_RAM_BYTES: u64 = 1 << 40;
/// Default [`EngramCache::reader_threads`].
const DEFAULT_ENGRAM_READER_THREADS: usize = 16;
/// Largest accepted [`EngramCache::reader_threads`].
const MAX_ENGRAM_READER_THREADS: usize = 64;

impl Default for EngramCache {
    fn default() -> Self {
        Self {
            ram_bytes: DEFAULT_ENGRAM_RAM_BYTES,
            reader_threads: DEFAULT_ENGRAM_READER_THREADS,
        }
    }
}

impl EngramCache {
    /// Check both values against their bounds.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] naming the value and its bounds.
    pub fn validate(&self) -> Result<(), CucaError> {
        if !(MIN_ENGRAM_RAM_BYTES..=MAX_ENGRAM_RAM_BYTES).contains(&self.ram_bytes) {
            return Err(invalid(format!(
                "engram.ram_bytes must be in {MIN_ENGRAM_RAM_BYTES}..={MAX_ENGRAM_RAM_BYTES} (1 MiB to 1 TiB), got {}",
                self.ram_bytes
            )));
        }
        if !(1..=MAX_ENGRAM_READER_THREADS).contains(&self.reader_threads) {
            return Err(invalid(format!(
                "engram.reader_threads must be in 1..={MAX_ENGRAM_READER_THREADS}, got {}",
                self.reader_threads
            )));
        }
        Ok(())
    }
}

/// Limits of K/V export, the serving of a prompt's K/V rows to a decode node
/// (`kv_export` in KDL, bare or with `max_exports=2`).
///
/// A model without this setting refuses exports. The rows of an export stay
/// leased (never evicted) until the peer has read them, so the setting bounds
/// the pool the exports can hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct KvExportConfig {
    /// Exports served at once, `1..=16` (default 2); a further one is
    /// refused as busy.
    pub max_exports: usize,
}

impl Default for KvExportConfig {
    fn default() -> Self {
        Self { max_exports: 2 }
    }
}

/// The number type a layer stage's hidden states travel in, the `carry` of a
/// `remote_stage`: the residual stream, the per-layer and pre inputs and the
/// mirrored K/V rows that cross the network between stages, in both
/// directions.
///
/// `F32` is bit-exact: a chain answers what the whole model does. `Bf16` and
/// `F16` halve the bytes of every call and round every value that crosses
/// to 8 or 11 significant bits, so a chain's logits differ a little from the
/// whole model's (and from an `F32` chain's), and a greedy reply can differ
/// where two logits are close. `F16` has a smaller range than `F32` and
/// `Bf16` (largest finite value 65504): a value beyond it fails the call
/// instead of travelling as infinity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CarryDtype {
    /// 32-bit floats, as the engine computes: bit-exact.
    #[default]
    F32,
    /// bfloat16: the range of `f32`, 8 significant bits.
    Bf16,
    /// IEEE half precision: 11 significant bits, largest value 65504.
    F16,
}

/// One layer stage held by another machine, a `remote_stage` node of the
/// coordinator: `remote_stage url="http://box-a:8000" layers=14`. The stages
/// of a model are written in layer order from layer 0. `Debug` redacts
/// `api_key`.
#[derive(Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RemoteStage {
    /// Base URL of the worker's model server, `http://` or `https://`.
    pub url: String,
    /// Layers the worker holds, at least 1.
    pub layers: usize,
    /// The worker's model name when its server serves several; `None` posts
    /// to the server's only model.
    pub model: Option<String>,
    /// Sent to the worker as `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// How long one call may take, 1 s to 1 h (default `"600s"`).
    #[serde(deserialize_with = "crate::config::duration")]
    pub timeout: Duration,
    /// The number type of the hidden states sent to and received from this
    /// worker (default `"f32"`, bit-exact; `"bf16"` and `"f16"` are not).
    pub carry: CarryDtype,
}

impl Default for RemoteStage {
    fn default() -> Self {
        Self {
            url: String::new(),
            layers: 0,
            model: None,
            api_key: None,
            timeout: Duration::from_secs(600),
            carry: CarryDtype::F32,
        }
    }
}

impl fmt::Debug for RemoteStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteStage")
            .field("url", &self.url)
            .field("layers", &self.layers)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("timeout", &self.timeout)
            .field("carry", &self.carry)
            .finish()
    }
}

/// The layers a stage worker holds, the `stage` node:
/// `stage first=0 layers=14` is layers `0..14`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StageRange {
    /// The first layer held.
    pub first: usize,
    /// How many layers, from `first`.
    pub layers: usize,
}

/// The response header in which a stage worker's server reports, in
/// nanoseconds, how long its engine thread took to answer a frame (see
/// [`StageReply::compute`]); the coordinator subtracts it from the call's
/// wall time to get the network share ([`StageStats`]). Optional: a worker
/// that omits it counts as zero compute.
#[cfg(feature = "provider-local-distributed")]
pub const STAGE_COMPUTE_HEADER: &str = "x-cuca-stage-compute-ns";

/// A layer-stage worker's answer to one frame, see [`LocalModel::stage_call`].
#[cfg(feature = "provider-local-distributed")]
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct StageReply {
    /// The reply frame, the body of the HTTP answer.
    pub frame: bytes::Bytes,
    /// How long the engine thread took to answer, from taking the frame off
    /// its queue: the worker's own compute, without the queue wait and the
    /// network.
    pub compute: Duration,
}

/// Configuration for [`LocalModel::load`].
///
/// With the `config-kdl` feature (on with `provider-local`) the whole struct
/// reads from a KDL document through [`crate::config::load_kdl_file`]: each
/// field is a node of its own name, a nested struct a node with properties or
/// children, a device, quantization or source a string (`source
/// "qwen3-0.6b-q8_0"`, `device "vulkan:0"`), a byte count an integer or a
/// string with a `k`, `m` or `g` suffix. `on_download_progress` has no KDL
/// form. `Debug` redacts `hf_token`.
#[derive(Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LocalModelConfig {
    /// Where the GGUF file comes from. In KDL a string is a preset name,
    /// `repo:revision:file` or `repo:revision`; a path is written `source
    /// file="..."` or `source dir="..."`.
    #[serde(deserialize_with = "config_de::source")]
    pub source: ModelSource,
    /// Cache directory for downloads and conversions; `None` uses the
    /// platform cache directory (`%LOCALAPPDATA%\cuca` on Windows,
    /// `~/Library/Caches/cuca` on macOS, `$XDG_CACHE_HOME/cuca` or
    /// `~/.cache/cuca` elsewhere).
    pub cache_dir: Option<PathBuf>,
    /// Hugging Face access token for gated or private repositories; `None`
    /// or an empty string downloads anonymously.
    pub hf_token: Option<String>,
    /// Maximum tokens of prompt plus completion per request. The K/V block
    /// pools hold twice this many positions (on a GPU one context plus at most 4096) per full-attention layer group
    /// (shared by every running request; [`BatchingConfig::kv_tokens`] sets
    /// the pool), so a layer costs `2 * context_length * 2 * 4 * n_kv_head * head_dim` bytes
    /// of RAM (Gemma 4 E2B 481 MB at 8192, Qwen3-0.6B 458,752 bytes per
    /// context position, i.e. 3.76 GB at 8192: size it
    /// for the model; [`LocalModel::kv_cache_bytes`] reports the result; see
    /// [`LocalModel`]).
    /// `None` (the default)
    /// resolves to the smaller of 8192 and the model's own maximum, so a
    /// model trained for 2048 or 4096 positions loads without configuration.
    /// An explicit value must be at least 1 and at most the model's maximum,
    /// or [`LocalModel::load`] fails with [`CucaError::Config`]. On a GPU
    /// device the cache lives in device memory with the same size.
    pub context_length: Option<usize>,
    /// Default sampling parameters.
    pub sampling: SamplingConfig,
    /// The Jinja chat template to use instead of the one in the GGUF (what
    /// llama.cpp's `--chat-template-file` and vLLM's `--chat-template`
    /// do), for example a newer template than the one a published GGUF
    /// embeds. Everything derived from the template follows the override:
    /// the reasoning markers, the tool-call syntax, the end-of-turn tokens
    /// and the `enable_thinking`/`reasoning_effort` variables. It wins over
    /// [`chat_template_file`](Self::chat_template_file) and over the template
    /// a preset pins ([`ModelPreset::template`]). A template
    /// that does not compile, or fails to render a one-message
    /// conversation, makes [`LocalModel::load`] fail with
    /// [`CucaError::Config`]. `None` (the default) uses
    /// `chat_template_file`, else the preset's pinned template, else the
    /// GGUF's.
    pub chat_template: Option<String>,
    /// A file holding the Jinja chat template, read at load: the same
    /// override as [`chat_template`](Self::chat_template), which wins over it.
    /// A file that cannot be read fails [`LocalModel::load`] with
    /// [`CucaError::Io`] naming it.
    pub chat_template_file: Option<PathBuf>,
    /// Where the forward pass runs; [`LocalDevice::Cpu`] by default.
    pub device: LocalDevice,
    /// Optional multi-token-prediction drafter for self-speculative decoding:
    /// a separate file (the `gemma4-e2b-mtp-f16` preset pairs with the Gemma 4
    /// E2B presets, Mistral Small 4's EAGLE checkpoint with the
    /// `mistral-small-4-119b-q4_0` preset; [`DrafterSource::File`]) or the head inside the main
    /// model's own file ([`DrafterSource::InTrunk`], Qwen 3.5 `*-MTP` and
    /// Qwen 4). It
    /// needs a matching target; see the module docs for the exactness
    /// guarantee and measured speedups. `None` (the default) keeps plain
    /// decoding.
    pub drafter: Option<DrafterSource>,
    /// Most tokens the drafter proposes per verification round, `1..=16`
    /// (default 5); ignored without a drafter. The engine drafts fewer when
    /// the drafter's confidence makes another draft not worth its
    /// verification cost, measured on the running device; a run with a fixed
    /// `seed` and a temperature above 0 always drafts exactly `draft_tokens`.
    pub draft_tokens: usize,
    /// The token ids a drafter's draft steps rank ([`DraftVocab`]);
    /// [`DraftVocab::Prefix`] by default. Anything else needs a drafter that
    /// ranks a vocabulary ([`DrafterSource::InTrunk`], a DFlash 2 drafter or,
    /// as a list, the Gemma 4 assistant on a GPU), or [`LocalModel::load`]
    /// fails with [`CucaError::Config`]; so does a list made for another
    /// vocabulary.
    pub draft_vocab: DraftVocab,
    /// Optional download progress observer; no KDL form.
    #[serde(skip)]
    pub on_download_progress: Option<DownloadProgressCallback>,
    /// Where a mixture-of-experts model's experts live:
    /// [`ExpertPlacement::Resident`] (the default) keeps every expert in
    /// memory; [`ExpertPlacement::Tiered`] streams them from the file
    /// through bounded caches ([`ExpertTiers`]). Tiered placement on a model
    /// without experts fails [`LocalModel::load`] with [`CucaError::Config`].
    pub experts: ExpertPlacement,
    /// How a checkpoint source is converted to GGUF; unused for GGUF sources.
    pub convert: ConvertConfig,
    /// How concurrent requests share the engine: see [`BatchingConfig`].
    pub batching: BatchingConfig,
    /// More devices to split the model over (tensor parallelism); empty (the
    /// default) runs it on [`device`](Self::device) alone. The model runs on
    /// `1 + shards.len()` devices, `device` being the first: every layer's
    /// attention heads and FFN width are split evenly, each device holds its
    /// slice of the weights and of the K/V pools, and the partial outputs are
    /// summed twice per layer (device collectives on CUDA, a host-staged sum
    /// in fixed order elsewhere, so a run is deterministic). One device may
    /// appear several times (`vulkan:0` as `device` and as the only shard
    /// splits the model in two on one GPU: no speedup, but the same code
    /// path). [`LocalModel::load`] fails with [`CucaError::Config`] unless
    /// `device` and every shard are GPU devices of the same backend and
    /// there is no `drafter` and `experts` is [`ExpertPlacement::Resident`];
    /// at load it also rejects a model that cannot be split: the head count
    /// and the FFN widths must divide by the device count (a model with
    /// fewer K/V heads than devices, such as Gemma 4 E2B with one, keeps a
    /// copy of each K/V head on every device), a delta-net (hybrid) layer or
    /// a full-width Q/K norm cannot be split. In KDL: `device "vulkan:0"` and
    /// `shards "vulkan:1"` (several shards as several arguments).
    #[serde(deserialize_with = "crate::config::one_or_many")]
    pub shards: Vec<LocalDevice>,
    /// Layer offload (llama.cpp's `-ngl`): run only this many transformer
    /// layers on [`device`](Self::device) and the rest on the CPU, for a
    /// model that does not fit the device. `None` (the default) runs the
    /// whole model on `device`.
    ///
    /// The *last* `n` layers go to the GPU together with the final norm and
    /// the LM head; the first layers, the token embeddings (and Gemma 4's
    /// per-layer embeddings) stay on the CPU, so the residual stream crosses
    /// to the device once per forward pass. `Some(0)` loads the model on the
    /// CPU (no device opens), `Some(n_layer)` is the same as `None`. Each
    /// layer's K/V pool lives on its layer's device under the same block
    /// tables, a hybrid model's recurrent state likewise, and with
    /// [`ExpertPlacement::Tiered`] the experts of the CPU layers use the RAM
    /// tier and those of the GPU layers the device tier (the `ram` budget is
    /// shared out in proportion to the MoE layers on each side). See the GPU
    /// page of the documentation for the memory and speed trade-off.
    ///
    /// [`LocalModel::load`] fails with [`CucaError::Config`] when `device`
    /// is [`LocalDevice::Cpu`], when there are `shards` or a `drafter`
    /// (neither combines with offload), or, once the file is read, when the
    /// count exceeds the model's layer count.
    pub gpu_layers: Option<usize>,
    /// The row cache and reader threads of an Engram table (DeepSeek-V4.1)
    /// or n-gram table (Qwen 4);
    /// ignored by a model without one. See [`EngramCache`].
    pub engram: EngramCache,
    /// Directories searched, after the one next to the model file, for the
    /// missing parts of a split GGUF set (`<base>-00001-of-0000N.gguf`): the
    /// parts of one model may live on different volumes, for example the
    /// experts on a fast disk and DeepSeek-V4.1's 209 GB Engram table on a
    /// large one. Empty (the default) looks next to the model file only. A
    /// converted checkpoint's parts are written next to its model file
    /// (`<cache>/converted/`), so this is for GGUF sets you place yourself
    /// (`ModelSource::File` naming the first part).
    #[serde(deserialize_with = "crate::config::one_or_many")]
    pub shard_dirs: Vec<PathBuf>,
    /// Serve K/V exports to decode nodes (see [`KvExportConfig`]); `None`
    /// (the default) refuses them. In KDL `kv_export max_exports=2` or a bare
    /// `kv_export`. Not with `shards` or layer stages.
    pub kv_export: Option<KvExportConfig>,
    /// Layer stages run on other machines, in layer order from layer 0: this
    /// model runs the layers left over and the head on its
    /// [`device`](Self::device), and calls each stage once per forward pass.
    /// In KDL one `remote_stage url="http://box-a:8000" layers=14` node per
    /// stage. See [`RemoteStage`].
    #[serde(
        rename = "remote_stage",
        deserialize_with = "crate::config::one_or_many"
    )]
    pub remote_stages: Vec<RemoteStage>,
    /// Makes this model a stage worker holding only these layers; it serves
    /// stage calls and no chat requests. In KDL `stage first=0 layers=14`.
    /// See [`StageRange`].
    pub stage: Option<StageRange>,
}

impl Default for LocalModelConfig {
    fn default() -> Self {
        Self {
            source: ModelSource::default_model(),
            cache_dir: None,
            hf_token: None,
            context_length: None,
            sampling: SamplingConfig::default(),
            chat_template: None,
            chat_template_file: None,
            device: LocalDevice::Cpu,
            drafter: None,
            draft_tokens: DEFAULT_DRAFT_TOKENS,
            draft_vocab: DraftVocab::Prefix,
            on_download_progress: None,
            experts: ExpertPlacement::Resident,
            convert: ConvertConfig::default(),
            batching: BatchingConfig::default(),
            shards: Vec::new(),
            gpu_layers: None,
            engram: EngramCache::default(),
            shard_dirs: Vec::new(),
            kv_export: None,
            remote_stages: Vec::new(),
            stage: None,
        }
    }
}

impl fmt::Debug for LocalModelConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalModelConfig")
            .field("source", &self.source)
            .field("cache_dir", &self.cache_dir)
            .field("hf_token", &self.hf_token.as_ref().map(|_| "<redacted>"))
            .field("context_length", &self.context_length)
            .field("sampling", &self.sampling)
            .field(
                "chat_template",
                &self
                    .chat_template
                    .as_ref()
                    .map(|t| format!("<{} bytes>", t.len())),
            )
            .field("chat_template_file", &self.chat_template_file)
            .field("device", &self.device)
            .field("drafter", &self.drafter)
            .field("draft_tokens", &self.draft_tokens)
            .field("draft_vocab", &self.draft_vocab)
            .field("on_download_progress", &self.on_download_progress)
            .field("experts", &self.experts)
            .field("convert", &self.convert)
            .field("batching", &self.batching)
            .field("shards", &self.shards)
            .field("gpu_layers", &self.gpu_layers)
            .field("engram", &self.engram)
            .field("shard_dirs", &self.shard_dirs)
            .field("kv_export", &self.kv_export)
            .field("remote_stages", &self.remote_stages)
            .field("stage", &self.stage)
            .finish()
    }
}

/// State shared by every clone of a [`LocalModel`].
struct LocalModelInner {
    /// Queue into the engine thread; dropping the last sender ends it.
    jobs: mpsc::Sender<engine::Msg>,
    tokenizer: Arc<Tokenizer>,
    template: ChatTemplate,
    format: ChatFormat,
    context_length: usize,
    kv_cache_bytes: u64,
    /// The load-time sampling parameters after the precedence of
    /// [`SamplingConfig`].
    sampling: SamplingConfig,
    draft_stats: Arc<engine::DraftCounters>,
    serving: Arc<engine::ServingCounters>,
    /// Counters and heat of the expert tiers; `None` unless
    /// [`ExpertPlacement::Tiered`].
    tiers: Option<Arc<model::tier::TierShared>>,
    /// Counters of the Engram table's row cache; `None` for a model without
    /// an Engram table.
    engram: Option<Arc<model::engram_io::EngramCounters>>,
    /// The remote stages' call counters with their names (empty unless the
    /// model coordinates layer stages), see [`LocalModel::stage_stats`].
    #[cfg(feature = "provider-local-distributed")]
    stages: Vec<(String, Arc<model::chain::StageCounters>)>,
    /// Layers on the GPU and in all when the model runs split over the CPU
    /// and the GPU ([`LocalModelConfig::gpu_layers`]).
    layer_split: Option<(usize, usize)>,
    /// The adapters the model runs on, see [`LocalModel::gpus`].
    gpus: Vec<GpuInfo>,
    /// Size of the GGUF file, see [`LocalModel::weights_file_bytes`].
    file_bytes: u64,
    /// See [`LocalModel::fingerprint`].
    #[cfg(feature = "provider-local-distributed")]
    fingerprint: u64,
    /// See [`LocalModel::imports_kv`].
    #[cfg(feature = "provider-local-distributed")]
    imports_kv: bool,
    /// See [`LocalModel::is_stage`].
    #[cfg(feature = "provider-local-distributed")]
    is_stage: bool,
    /// Frame streams the worker serves now, see
    /// [`LocalModel::reserve_stage_stream`].
    #[cfg(feature = "provider-local-distributed")]
    stage_streams: Arc<std::sync::atomic::AtomicUsize>,
    /// Waits for the engine thread when the last clone drops. Keep it the last
    /// field: fields drop in declaration order, so `jobs` (declared first) has
    /// closed the queue by the time this waits; moved up, every drop would
    /// wait its full bound.
    _stop: EngineStop,
}

/// A loaded in-process model, cheap to clone and share.
///
/// Load it with [`LocalModel::load`], attach it with
/// `CucaClientBuilder::with_local_model`, and select
/// `ProviderEndpoint::Local`. The model runs in this process, on the CPU or
/// on the GPU [`LocalModelConfig::device`] selects: no HTTP endpoint is
/// involved. The engine thread ends once the last clone is dropped, and
/// dropping the last clone waits for it (at most ten seconds) so that a GPU
/// device is released before the caller goes on, for example before the
/// process exits; a clone dropped on the engine thread itself does not wait.
///
/// # Concurrency and memory
///
/// - The engine is a step scheduler ([`BatchingConfig`]): requests are
///   admitted in FIFO order while fewer than `max_sequences` (4 by default)
///   run and the pool can hold their prompts, and every step runs the decode
///   row of each running sequence (and a chunk of each prompt still being
///   prefilled) in one forward pass: the weights are read once per step, not
///   once per request, so aggregate throughput rises with the number of
///   running requests. At most 16 requests queue behind the running ones.
///   Past that, `generate_stream` waits for a free queue slot (backpressure,
///   not an error). A running request streams through a bounded 64-block
///   channel; a consumer that does not keep up stalls its own request only,
///   and dropping the stream stops it and keeps its work in the prefix store.
///   [`LocalModel::serving_stats`] reports the running and waiting counts,
///   free and cached blocks, prefix hits, preemptions and the rows per step.
/// - The K/V cache is paged and preallocated: blocks of 16 positions in
///   pools, `2 * 4 * 16 * n_kv_head * head_dim` bytes per block and layer that
///   owns K/V (each layer's head count and head dimension come from the file;
///   [`LocalModel::kv_cache_bytes`] reports the total). The pool is shared by
///   all running sequences: a full-attention group holds
///   [`BatchingConfig::kv_tokens`] positions (twice `context_length` on the CPU, one context plus at most 4096 on a GPU and in a layer-stage chain on any device, by
///   default, however many sequences run), a sliding-window group its
///   window plus about 270 positions per running sequence plus cached
///   prefixes. At the default 8192 that is 481 MB for Gemma 4 E2B, 1.47 GB for
///   E4B and 3.76 GB for Qwen3-0.6B (28 full-attention layers, 8 KV heads of
///   128). Blocks are named by the token ids they hold, so a finished
///   request's blocks stay cached (least recently used evicted first) and a
///   prompt that starts with the same ids only prefills what follows its
///   last whole cached block, reported as the response's `prompt_cache_usage`
///   (`read_tokens` is a multiple of 16: the trailing partial block, at most
///   15 tokens, and the last prompt token are always recomputed).
/// - Weights stay quantized (a mixture-of-experts model keeps every expert,
///   split per expert, so memory is the file size; a pass computes only the
///   routed experts; [`ExpertPlacement::Tiered`] bounds the expert memory to
///   configured RAM and device budgets instead). Gemma 4's per-layer embedding table
///   (`per_layer_token_embd`: 1.32 GB in the E2B Q4_0 file, 1.59 GB in E4B
///   Q4_0) is not loaded: one row
///   per input token (5,040 bytes in E2B Q4_0) is read from the GGUF file,
///   usually from the OS page cache. Resident weights are therefore about
///   the file size minus that table (E2B Q4_0: 1.5 GB of 2.84 GB).
/// - On a GPU device the weights and the K/V cache live in device memory.
///   Q4_0, Q4_1 and Q8_0 weights stay quantized there; F32, F16 and BF16
///   weights (including `per_layer_model_proj`, 92 MB as f32 for E2B) are
///   f32; every other quantized dtype (Q5_0, Q5_1, Q8_1, the K-quants) is
///   requantized to Q8_0 at load (its error is far below the K-quant error),
///   and a weight over 256 MiB is split into row chunks. Embedding rows are
///   still read from the file on the host.
///
/// # Behavior
///
/// - Thinking is on or off for most templates (`enable_thinking`/`thinking`,
///   and a two-mode `reasoning_effort` of `none` or `high`): the request's
///   effort level is ignored. A template that reads `reasoning_strength`
///   (Muse Glimmer) gets the effort level as `low`, `medium`, `high` or
///   `xhigh`; a request without an effort leaves the template's default. A
///   template that reads `reasoning_budget` (DeepSeek V4.1) thinks unless the
///   request disables thinking, as DeepSeek's reference stack does, and maps
///   the effort to its budget: `minimal` and `low` to `low` (50), `medium`,
///   `high` and `xhigh` to `high` (75, also the default); its `max` (100) has
///   no unified effort.
/// - The engine is text-only: image blocks are rejected.
/// - `UnifiedRequest::model` is not used for routing, since one client holds
///   one model. `temperature`, `max_tokens`, `top_p`, `top_k`, `seed` and
///   `stop` apply per request and override the load-time [`SamplingConfig`]
///   (a request `seed` restarts the generator for that request only);
///   without one the [`SamplingConfig`] value holds. Generation ends at the
///   first occurrence of a stop string (the stop text is not emitted), at
///   `max_tokens`, at the end-of-generation token, or at the context limit.
/// - Token usage in the response is exact, not estimated.
///
/// # Build
///
/// candle selects its quantized SIMD kernels (Q4_0, Q8_0, ...) at compile
/// time, so build for the host CPU, e.g. `RUSTFLAGS="-C target-cpu=native"
/// cargo build --release --features provider-local`; generic builds are
/// several times slower. A GPU device needs its backend feature.
/// `provider-local-vulkan` and `provider-local-metal` compile no native code
/// beyond `provider-local`'s; `provider-local-cuda` and `provider-local-rocm`
/// also download and link a prebuilt LLVM on the first build (ROCm on Linux
/// and Windows) and compile C++ against it, so they need a C++ compiler. The first forward
/// pass of each new input shape on a GPU is slow while CubeCL autotunes and
/// compiles its kernels.
#[derive(Clone)]
pub struct LocalModel {
    inner: Arc<LocalModelInner>,
}

impl fmt::Debug for LocalModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalModel")
            .field("context_length", &self.inner.context_length)
            .finish_non_exhaustive()
    }
}

/// What a loaded model supports, derived from its chat template and its
/// output conventions; see [`LocalModel::capabilities`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct LocalCapabilities {
    /// The model writes a reasoning channel (`<think>…</think>`, Gemma 4's
    /// `<|channel>thought`), which the stream reports as `Thinking` blocks.
    pub reasoning: bool,
    /// A request can switch the reasoning off: the chat template reads
    /// `enable_thinking`. `false` for a model that always reasons (or never
    /// does).
    pub can_disable_thinking: bool,
    /// The model has a tool-call syntax the output parser understands, so
    /// tool calls come back as `ToolUse` blocks; `false` for plain-text
    /// models.
    pub tools: bool,
}

/// Speculative-decoding counters of a [`LocalModel`] with a drafter, summed
/// over every request so far; see [`LocalModel::draft_stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DraftStats {
    /// Verification rounds that carried drafted tokens.
    pub rounds: u64,
    /// Tokens the drafter proposed.
    pub drafted: u64,
    /// Drafted tokens the target model accepted.
    pub accepted: u64,
}

impl DraftStats {
    /// Fraction of drafted tokens that were accepted, `None` before the
    /// first round.
    pub fn acceptance_rate(&self) -> Option<f64> {
        (self.drafted > 0).then(|| self.accepted as f64 / self.drafted as f64)
    }
}

/// A snapshot of the engine's scheduler and K/V pools, see
/// [`LocalModel::serving_stats`]. Fields named `*_ns`, `*_rows`, `*_tokens` and
/// the counts of steps, admissions and preemptions are totals since load:
/// subtract two snapshots to get a rate over the time between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ServingStats {
    /// Requests running now (prefilling or decoding).
    pub running: usize,
    /// Requests admitted to the engine but waiting for a slot or for K/V
    /// blocks (including a request preempted and put back in the queue).
    pub waiting: usize,
    /// [`BatchingConfig::max_sequences`] of this model: the most requests
    /// that run at once. `waiting > 0` with `running == max_sequences` means
    /// requests queue for a slot.
    pub max_sequences: usize,
    /// Free blocks in the full-attention pool (or the first pool of a model
    /// without one).
    pub free_blocks: usize,
    /// Unreferenced blocks the prefix store keeps in that pool.
    pub cached_blocks: usize,
    /// Blocks in that pool some running sequence references.
    pub used_blocks: usize,
    /// All blocks of that pool (`free + cached + used`), fixed at load. A
    /// cached block is evictable, so the pool's pressure is
    /// `used_blocks / total_blocks`.
    pub total_blocks: usize,
    /// Bytes of recurrent-state snapshots the prefix store keeps (hybrid
    /// models; zero for the others).
    pub snapshot_bytes: u64,
    /// Prompt tokens served from the prefix store since load.
    pub prefix_hit_tokens: u64,
    /// Sequences preempted (their blocks released, the request put back in
    /// the queue) since load.
    pub preemptions: u64,
    /// Forward steps the scheduler ran since load.
    pub steps: u64,
    /// Rows (tokens) those steps processed since load; `batched_rows > steps`
    /// means steps carried several rows.
    pub batched_rows: u64,
    /// The part of `batched_rows` that were prompt rows (prefill chunks); the
    /// rest are decode and speculative-verification rows.
    pub prefill_rows: u64,
    /// Tokens generated since load (reasoning tokens included), one per
    /// emitted token whatever the number of rows that computed them.
    pub generated_tokens: u64,
    /// Requests admitted to the engine for the first time since load.
    pub admissions: u64,
    /// Total nanoseconds those requests waited between dispatch and their
    /// first admission; divide by `admissions` for the mean wait.
    pub queue_wait_ns: u64,
    /// Total nanoseconds the forward passes of all steps took.
    pub step_ns: u64,
    /// Nanoseconds the last forward pass took (`0` before the first).
    pub last_step_ns: u64,
    /// Rows of the last forward pass.
    pub last_step_rows: usize,
}

/// How the engine serves concurrent requests: a step scheduler that runs the
/// decode rows of several sequences, and chunks of prompts being prefilled,
/// in one forward pass over one shared K/V block pool (see the local-provider
/// module docs).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BatchingConfig {
    /// Most sequences running at once, `1..=64` (default 4). Each running
    /// sequence of a hybrid model (Qwen 3.5) also holds its own recurrent
    /// state (20 MB for the 0.8B model).
    pub max_sequences: usize,
    /// Positions in the shared K/V block pool: the pool of every
    /// full-attention layer group holds this many positions for all running
    /// sequences and the cached prefixes together (a sliding-window group
    /// `max_sequences` windows plus cached prefixes). `None` (the default)
    /// is twice `context_length` on the CPU, and on a GPU `context_length`
    /// plus at most 4096 positions of cached prefixes (12288 at the default
    /// 8192; device memory is scarcer). A node of a layer-stage chain
    /// (`stage` or `remote_stage`) takes the GPU size on every device, so
    /// nodes that set nothing agree whatever their devices; an explicit
    /// value is at least `context_length + 16` and rounds up to whole blocks
    /// of 16, and a worker's must be at least its coordinator's. It is the
    /// K/V memory knob: [`LocalModel::kv_cache_bytes`] reports the result, and
    /// raising `max_sequences` does not raise it.
    pub kv_tokens: Option<usize>,
    /// Most rows (tokens) of one forward step across all sequences, at least
    /// `max_sequences` and at most 8192. `None` (the default) is the prefill
    /// chunk of the context length (256 at 8192 positions); with
    /// [`ExpertPlacement::Tiered`] experts and compressed sparse attention
    /// (DeepSeek-V4.1) it is 4096, because a step then costs the experts its
    /// rows route to, which nearly every row of a large step shares: the
    /// bigger the step the fewer expert bytes are read per prompt token.
    pub max_step_tokens: Option<usize>,
    /// Keep the K/V of finished requests, and of prefix blocks leaving a
    /// sliding window, in the prefix store for later prompts (the default).
    /// With `false` nothing is registered, so every prompt is prefilled in
    /// full.
    pub prefix_cache: bool,
}

impl Default for BatchingConfig {
    fn default() -> Self {
        Self {
            max_sequences: 4,
            kv_tokens: None,
            max_step_tokens: None,
            prefix_cache: true,
        }
    }
}

impl LocalModel {
    /// Bytes the K/V block pools occupy, in RAM or device memory: blocks of 16
    /// positions, `2 * 4 * 16 * n_kv_head * head_dim` bytes per block and layer
    /// that owns K/V. A full-attention group of layers holds
    /// [`BatchingConfig::kv_tokens`] positions, shared by every running
    /// sequence (twice `context_length` by default on the CPU, one context plus at most 4096 positions on a GPU and in a layer-stage chain on any device, whatever `max_sequences`
    /// is); a sliding-window group `ceil((window - 1 + rows) / 16) + 2` blocks
    /// per running sequence (rows: one call's, at most 256) plus up to
    /// `kv_tokens - context_length` positions of cached prefixes (see the
    /// local-provider module docs).
    ///
    /// A hybrid model (Qwen 3.5) owns K/V only in its attention layers, and
    /// besides keeps a recurrent state of fixed size per running sequence
    /// (about 20 MB for the 0.8B model, two copies while speculating) plus
    /// one per cached snapshot, none of it counted here.
    pub fn kv_cache_bytes(&self) -> u64 {
        self.inner.kv_cache_bytes
    }

    /// Size in bytes of the GGUF file the model was loaded from (every part of
    /// a split set; the converted one for a checkpoint source): the
    /// footprint of the weights, up to what the engine leaves out (Gemma 4's
    /// per-layer embeddings stay on disk) and what a GPU re-encodes
    /// (requantized dtypes, `f32` upload of 16-bit weights). `0` when the
    /// file could not be sized.
    pub fn weights_file_bytes(&self) -> u64 {
        self.inner.file_bytes
    }

    /// The context length the model runs with: the most tokens of prompt plus
    /// completion one request may use ([`LocalModelConfig::context_length`],
    /// resolved against the model's own maximum).
    pub fn context_length(&self) -> usize {
        self.inner.context_length
    }

    /// The sampling parameters a request that sets none runs with, every field
    /// resolved: the [`LocalModelConfig::sampling`] value where set, else the
    /// model file's default (`general.sampling.*`), else the built-in one (see
    /// [`SamplingConfig`]). `seed` is the configured one.
    pub fn sampling(&self) -> SamplingConfig {
        self.inner.sampling
    }

    /// How the layers are placed when [`LocalModelConfig::gpu_layers`] split
    /// the model over the CPU and the GPU: `(layers on the GPU, layers in
    /// all)`; `None` when the whole model runs on one device.
    pub fn layer_split(&self) -> Option<(usize, usize)> {
        self.inner.layer_split
    }

    /// The GPU adapters the model's weights sit on, as the backend reports
    /// them: the configured device, then each of its
    /// [`shards`](LocalModelConfig::shards), each with the name its driver
    /// gives the adapter. Empty for a model on the CPU, and for a
    /// [`gpu_layers`](LocalModelConfig::gpu_layers) of 0 (which loads on the
    /// CPU); a coordinator reports its own last stage's. Loading a model also
    /// logs each adapter at info level (`tracing`, target
    /// `cuca::provider::local::model::gpu`), so a failed load names it too.
    pub fn gpus(&self) -> &[GpuInfo] {
        &self.inner.gpus
    }

    /// What this model supports: reasoning, switching it off, tool calls.
    pub fn capabilities(&self) -> LocalCapabilities {
        let reasoning = self.inner.format.writes_reasoning();
        LocalCapabilities {
            reasoning,
            can_disable_thinking: reasoning && self.inner.template.reads_enable_thinking(),
            tools: !matches!(
                self.inner.format.tool_syntax(),
                self::chat::ToolSyntax::Plain
            ),
        }
    }

    /// Speculative-decoding counters (all zero without a drafter).
    pub fn draft_stats(&self) -> DraftStats {
        self.inner.draft_stats.snapshot()
    }

    /// The scheduler and K/V pool counters: requests running and waiting,
    /// free and cached blocks, prefix-store hits, preemptions, and how many
    /// rows the forward steps carried (see [`ServingStats`]).
    pub fn serving_stats(&self) -> ServingStats {
        self.inner.serving.snapshot()
    }

    /// Expert tier counters (hits per tier, file reads, resident bytes);
    /// `None` unless the model loaded with [`ExpertPlacement::Tiered`].
    pub fn expert_tier_stats(&self) -> Option<ExpertTierStats> {
        self.inner.tiers.as_ref().map(|t| t.stats())
    }

    /// The expert heat learned so far, for [`ExpertTiers::warm_from`] in a
    /// later session (it serializes with serde); `None` unless the model
    /// loaded with [`ExpertPlacement::Tiered`].
    pub fn expert_heat(&self) -> Option<ExpertHeat> {
        self.inner.tiers.as_ref().map(|t| t.heat())
    }

    /// The counters of the Engram table's row cache (lookups, hits, rows and
    /// bytes read, resident rows), cumulative since load; `None` unless the
    /// model has an Engram table (DeepSeek-V4.1) or n-gram table (Qwen 4).
    /// See [`EngramCache`].
    pub fn engram_stats(&self) -> Option<EngramStats> {
        self.inner.engram.as_ref().map(|c| c.snapshot())
    }

    /// What this coordinator measured of each remote layer stage
    /// ([`LocalModelConfig::remote_stages`]), in layer order: calls, wall
    /// time, the compute time the worker reported, and bytes, cumulative
    /// since load (see [`StageStats`]). Empty unless the model coordinates
    /// layer stages.
    #[cfg(feature = "provider-local-distributed")]
    pub fn stage_stats(&self) -> Vec<StageStats> {
        self.inner
            .stages
            .iter()
            .map(|(name, counters)| counters.snapshot(name.clone()))
            .collect()
    }

    /// Load the model described by `config`: resolve or download the file,
    /// read the weights, tokenizer and chat template, and start the engine
    /// thread.
    ///
    /// The heavy work (download, hashing, parsing gigabytes of weights) runs on
    /// the engine thread; this future only awaits its result, so it never
    /// blocks the async runtime.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for an invalid configuration (zero or oversized
    /// `context_length`, non-finite `temperature`, `top_p` outside `(0, 1]`,
    /// a [`LocalDevice`] whose cargo feature is not enabled, an
    /// [`ExpertPlacement::Tiered`] whose budgets do not fit the device or the
    /// model, or that is set on a model without experts; a download, a
    /// checkpoint source, a drafter, a layer stage, `kv_export`, or a preset
    /// or architecture whose cargo feature is not enabled);
    /// [`CucaError::Io`] when the file is missing or unreadable or the thread
    /// cannot start; [`CucaError::Transport`] and [`CucaError::Http`] for
    /// download failures; [`CucaError::Provider`] for an unsupported or
    /// malformed GGUF file (an architecture outside the supported list, a
    /// tensor dtype candle cannot read, a missing tensor or metadata key, or
    /// a drafter that does not match its target, or `DrafterSource::InTrunk`
    /// on a model whose file has no prediction head), a failed checksum, or a
    /// GPU device that fails to initialize (no such adapter, missing driver).
    pub async fn load(config: LocalModelConfig) -> Result<Self, CucaError> {
        validate(&config)?;
        let stats = Arc::new(engine::DraftCounters::default());
        let shared = Arc::clone(&stats);
        let uses_device = config.device != LocalDevice::Cpu || !config.shards.is_empty();
        Self::start(stats, move |life| {
            let path = resolve_model_path(&config, &config.source)?;
            #[cfg(feature = "provider-local-drafters")]
            let drafter = match &config.drafter {
                None => None,
                Some(DrafterSource::File(source)) => Some(engine::ResolvedDrafter::File(
                    resolve_drafter_path(&config, source)?,
                )),
                Some(DrafterSource::InTrunk) => Some(engine::ResolvedDrafter::InTrunk),
            };
            // `validate` refused a drafter.
            #[cfg(not(feature = "provider-local-drafters"))]
            let drafter: Option<engine::ResolvedDrafter> = None;
            let chat_template = resolve_chat_template(&config)?;
            // A caller that went away during the download or the conversion
            // (a shutdown) is not worth a device: stop before it is touched.
            if !life.proceed(uses_device) {
                return Err(CucaError::provider(
                    ProviderEndpoint::Local,
                    "the model load was cancelled",
                ));
            }
            engine::Engine::open(
                &path,
                drafter.as_ref(),
                shared,
                &config,
                chat_template.as_deref(),
            )
        })
        .await
    }

    /// Start the engine thread, build its engine with `open` there, and wait
    /// for it to report ready.
    ///
    /// `open` asks [`EngineLife::proceed`] before it touches a device. Dropping
    /// this future before the engine is ready (a shutdown that cancels the
    /// load) stops the thread at that check, or, when it is past it, waits for
    /// it to drop what it built (see [`lifecycle`]).
    async fn start<F>(draft_stats: Arc<engine::DraftCounters>, open: F) -> Result<Self, CucaError>
    where
        F: FnOnce(
                &EngineLife,
            )
                -> Result<(engine::Engine, Arc<Tokenizer>, ChatTemplate, ChatFormat), CucaError>
            + Send
            + 'static,
    {
        let life = EngineLife::new();
        let guard = LoadGuard::new(Arc::clone(&life));
        let (jobs_tx, mut jobs_rx) = mpsc::channel::<engine::Msg>(JOB_QUEUE);
        let (ready_tx, ready_rx) = oneshot::channel::<Result<Self, CucaError>>();
        let thread_life = Arc::clone(&life);
        std::thread::Builder::new()
            .name("cuca-local-engine".to_string())
            .spawn(move || {
                thread_life.enter();
                // Declared first, so it fires last: after the engine, and
                // with it the GPU device, is dropped, on every path out.
                let _ended = SignalOnDrop(Arc::clone(&thread_life));
                // GPU backends report a missing adapter or driver by
                // panicking during device setup: catch it so the caller gets
                // the message instead of a dead thread.
                let opened = match catch_unwind(AssertUnwindSafe(|| open(&thread_life))) {
                    Ok(opened) => opened,
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("panic");
                        Err(CucaError::provider(
                            ProviderEndpoint::Local,
                            format!("local engine failed to initialize: {msg}"),
                        ))
                    }
                };
                let mut engine = match opened {
                    Ok((engine, tokenizer, template, format)) => {
                        let model = LocalModel {
                            inner: Arc::new(LocalModelInner {
                                jobs: jobs_tx,
                                context_length: engine.context_length(),
                                kv_cache_bytes: engine.kv_cache_bytes(),
                                file_bytes: engine.file_bytes(),
                                #[cfg(feature = "provider-local-distributed")]
                                fingerprint: engine.fingerprint(),
                                #[cfg(feature = "provider-local-distributed")]
                                imports_kv: engine.imports_kv(),
                                #[cfg(feature = "provider-local-distributed")]
                                is_stage: engine.is_stage(),
                                #[cfg(feature = "provider-local-distributed")]
                                stage_streams: Arc::default(),
                                _stop: EngineStop(Arc::clone(&thread_life)),
                                sampling: engine.sampling().config(),
                                draft_stats,
                                serving: engine.serving_counters(),
                                tiers: engine.expert_tiers(),
                                engram: engine.engram_counters(),
                                #[cfg(feature = "provider-local-distributed")]
                                stages: engine.stage_counters(),
                                layer_split: engine.layer_split(),
                                gpus: engine.gpus().to_vec(),
                                tokenizer,
                                template,
                                format,
                            }),
                        };
                        if ready_tx.send(Ok(model)).is_err() {
                            return;
                        }
                        engine
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                engine.run_loop(&mut jobs_rx);
            })
            .map_err(|e| CucaError::Io {
                message: format!("failed to start the local engine thread: {e}"),
            })?;

        let outcome = ready_rx.await.unwrap_or_else(|_| {
            Err(CucaError::provider(
                ProviderEndpoint::Local,
                "local engine thread exited during load",
            ))
        });
        // On a failed load the guard still waits for the thread (a device
        // part-built then is dropped before the error returns, so it is quick).
        if outcome.is_ok() {
            guard.ready();
        }
        outcome
    }
}

/// A [`CucaError::Config`] with `message`.
fn invalid(message: impl Into<String>) -> CucaError {
    CucaError::Config(message.into())
}

/// Reject a temperature that is not a finite value >= 0; `name` is the
/// setting it came from.
fn check_temperature(name: &str, temperature: f32) -> Result<(), CucaError> {
    if temperature.is_finite() && temperature >= 0.0 {
        return Ok(());
    }
    Err(invalid(format!(
        "{name} must be a finite value >= 0, got {temperature}"
    )))
}

/// Reject a `top_p` outside `(0, 1]` (NaN included); `name` is the setting it
/// came from.
fn check_top_p(name: &str, top_p: f32) -> Result<(), CucaError> {
    if top_p > 0.0 && top_p <= 1.0 {
        return Ok(());
    }
    Err(invalid(format!(
        "{name} must be a finite value in (0, 1], got {top_p}"
    )))
}

/// Reject configurations the engine cannot honor, before any thread starts.
fn validate(config: &LocalModelConfig) -> Result<(), CucaError> {
    #[cfg(not(all(
        feature = "provider-local-distributed",
        feature = "provider-local-drafters",
        feature = "provider-local-deepseek41",
        feature = "provider-local-qwen4"
    )))]
    validate_features(config)?;
    if config.context_length == Some(0) {
        return Err(invalid("context_length must be at least 1"));
    }
    #[cfg(feature = "provider-local-distributed")]
    validate_kv_export(config)?;
    validate_shards(config)?;
    validate_gpu_layers(config)?;
    #[cfg(feature = "provider-local-distributed")]
    validate_stages(config)?;
    validate_batching(&config.batching)?;
    if let Some(temperature) = config.sampling.temperature {
        check_temperature("sampling.temperature", temperature)?;
    }
    if let Some(top_p) = config.sampling.top_p {
        check_top_p("sampling.top_p", top_p)?;
    }
    if let Some(e) = device_unavailable(config.device) {
        return Err(e);
    }
    validate_drafter(config)?;
    validate_experts(config)?;
    config.engram.validate()
}

/// Refuses configuration that selects a part this build lacks.
#[cfg(not(all(
    feature = "provider-local-distributed",
    feature = "provider-local-drafters",
    feature = "provider-local-deepseek41",
    feature = "provider-local-qwen4"
)))]
fn validate_features(config: &LocalModelConfig) -> Result<(), CucaError> {
    #[cfg(not(feature = "provider-local-distributed"))]
    {
        if config.kv_export.is_some() {
            return Err(feature_off("`kv_export`", "provider-local-distributed"));
        }
        if config.stage.is_some() || !config.remote_stages.is_empty() {
            return Err(feature_off(
                "a layer stage (`stage`, `remote_stage`)",
                "provider-local-distributed",
            ));
        }
    }
    #[cfg(not(feature = "provider-local-drafters"))]
    {
        if config.drafter.is_some() {
            return Err(feature_off("`drafter`", "provider-local-drafters"));
        }
    }
    // A preset of a compiled-out architecture, refused before any download.
    #[cfg(not(all(
        feature = "provider-local-deepseek41",
        feature = "provider-local-qwen4"
    )))]
    {
        if let ModelSource::HuggingFace {
            repo,
            revision,
            file,
            ..
        } = &config.source
            && let Some(preset) = ModelSource::PRESETS
                .iter()
                .find(|p| p.repo == repo && p.revision == revision && p.file == file)
            && let Some(feature) = model::arch::missing_feature(preset.architecture)
        {
            return Err(feature_off(
                &format!("architecture `{}`", preset.architecture),
                feature,
            ));
        }
    }
    Ok(())
}

/// Tensor parallelism: every device a GPU of one backend, no drafter, resident
/// experts.
fn validate_shards(config: &LocalModelConfig) -> Result<(), CucaError> {
    if config.shards.is_empty() {
        return Ok(());
    }
    let devices = std::iter::once(config.device).chain(config.shards.iter().copied());
    if devices.clone().any(|d| d == LocalDevice::Cpu) {
        return Err(invalid(
            "tensor parallelism: `device` and every shard must be a GPU device, got cpu",
        ));
    }
    for device in devices {
        if let Some(e) = device_unavailable(device) {
            return Err(e);
        }
        if std::mem::discriminant(&device) != std::mem::discriminant(&config.device) {
            return Err(invalid(format!(
                "tensor parallelism: every shard must use the same GPU backend as `device` ({:?}), got {device:?}",
                config.device
            )));
        }
    }
    if config.drafter.is_some() {
        return Err(invalid(
            "tensor parallelism: a drafter is not supported with `shards`",
        ));
    }
    if config.experts != ExpertPlacement::Resident {
        return Err(invalid(
            "tensor parallelism: tiered experts and host experts are not supported with `shards`",
        ));
    }
    Ok(())
}

/// Layer offload: a GPU `device`, no shards, no drafter.
fn validate_gpu_layers(config: &LocalModelConfig) -> Result<(), CucaError> {
    if config.gpu_layers.is_none() {
        return Ok(());
    }
    if config.device == LocalDevice::Cpu {
        return Err(invalid("gpu_layers needs a GPU `device`, got cpu"));
    }
    if !config.shards.is_empty() {
        return Err(invalid(
            "gpu_layers cannot be combined with tensor parallelism (`shards`)",
        ));
    }
    if config.drafter.is_some() {
        return Err(invalid("gpu_layers cannot be combined with a `drafter`"));
    }
    Ok(())
}

/// The most remote stages one coordinator chains.
#[cfg(feature = "provider-local-distributed")]
const MAX_REMOTE_STAGES: usize = 16;
/// The most K/V exports a model serves at once.
#[cfg(feature = "provider-local-distributed")]
const MAX_KV_EXPORTS: usize = 16;

/// K/V export: a bounded number of leases, not with tensor parallelism.
#[cfg(feature = "provider-local-distributed")]
fn validate_kv_export(config: &LocalModelConfig) -> Result<(), CucaError> {
    let Some(export) = &config.kv_export else {
        return Ok(());
    };
    if !(1..=MAX_KV_EXPORTS).contains(&export.max_exports) {
        return Err(invalid(format!(
            "kv_export.max_exports must be in 1..={MAX_KV_EXPORTS}, got {}",
            export.max_exports
        )));
    }
    if !config.shards.is_empty() {
        return Err(invalid(
            "K/V transfer cannot be combined with tensor parallelism (`shards`)",
        ));
    }
    Ok(())
}

/// Layer stages: a worker (`stage`) or a coordinator (`remote_stage`), with
/// none of tensor parallelism, layer offload, K/V export or a drafter that
/// would need the layers on one machine. What depends on the model's
/// hyperparameters is checked when the file is read.
#[cfg(feature = "provider-local-distributed")]
fn validate_stages(config: &LocalModelConfig) -> Result<(), CucaError> {
    if config.stage.is_none() && config.remote_stages.is_empty() {
        return Ok(());
    }
    if config.stage.is_some() && !config.remote_stages.is_empty() {
        return Err(invalid(
            "a model is either a stage worker (`stage`) or the last stage (`remote_stage`), not both",
        ));
    }
    if !config.shards.is_empty() {
        return Err(invalid(
            "layer stages cannot be combined with tensor parallelism (`shards`)",
        ));
    }
    if config.gpu_layers.is_some() {
        return Err(invalid("layer stages cannot be combined with `gpu_layers`"));
    }
    if config.kv_export.is_some() {
        return Err(invalid("layer stages cannot be combined with `kv_export`"));
    }
    if config.stage.is_some() && config.drafter.is_some() {
        return Err(invalid("a stage worker takes no `drafter`"));
    }
    if config.remote_stages.len() > MAX_REMOTE_STAGES {
        return Err(invalid(format!(
            "at most {MAX_REMOTE_STAGES} remote stages"
        )));
    }
    for stage in &config.remote_stages {
        if stage.layers == 0 {
            return Err(invalid("remote_stage.layers must be at least 1"));
        }
        if !(stage.url.starts_with("http://") || stage.url.starts_with("https://")) {
            return Err(invalid(format!(
                "remote_stage `{}`: expected http://host:port or https://host:port",
                stage.url
            )));
        }
        if !(Duration::from_secs(1)..=Duration::from_secs(3600)).contains(&stage.timeout) {
            return Err(invalid(format!(
                "remote_stage `{}`: timeout must be between 1s and 1h",
                stage.url
            )));
        }
    }
    Ok(())
}

fn validate_batching(batching: &BatchingConfig) -> Result<(), CucaError> {
    if !(1..=64).contains(&batching.max_sequences) {
        return Err(invalid(format!(
            "batching.max_sequences must be in 1..=64, got {}",
            batching.max_sequences
        )));
    }
    if let Some(step) = batching.max_step_tokens
        && !(batching.max_sequences..=MAX_STEP_TOKENS).contains(&step)
    {
        return Err(invalid(format!(
            "batching.max_step_tokens must be in max_sequences..={MAX_STEP_TOKENS} ({}..={MAX_STEP_TOKENS}), got {step}",
            batching.max_sequences
        )));
    }
    Ok(())
}

/// A drafter proposes `1..=MAX_DRAFT_TOKENS`; a draft vocabulary needs a
/// drafter (the load refuses one that ranks none).
fn validate_drafter(config: &LocalModelConfig) -> Result<(), CucaError> {
    if config.draft_vocab != DraftVocab::Prefix && config.drafter.is_none() {
        return Err(invalid(format!(
            "draft_vocab {:?} needs a drafter that ranks a vocabulary (`drafter \"in-trunk\"`, a DFlash 2 drafter or the Gemma 4 assistant on a GPU)",
            config.draft_vocab
        )));
    }
    if config.drafter.is_some() && !(1..=MAX_DRAFT_TOKENS).contains(&config.draft_tokens) {
        return Err(invalid(format!(
            "draft_tokens must be in 1..={MAX_DRAFT_TOKENS}, got {}",
            config.draft_tokens
        )));
    }
    Ok(())
}

/// Host experts need a GPU device; tiered budgets follow the device: a GPU
/// takes a device tier, a RAM tier, or only a RAM tier, which makes the experts
/// host-tiered.
fn validate_experts(config: &LocalModelConfig) -> Result<(), CucaError> {
    let cpu = config.device == LocalDevice::Cpu;
    match &config.experts {
        ExpertPlacement::Resident => Ok(()),
        ExpertPlacement::Host { .. } if cpu => Err(invalid(
            "ExpertPlacement::Host keeps the experts on the CPU for a GPU device; the CPU device already does",
        )),
        ExpertPlacement::Host { .. } => Ok(()),
        ExpertPlacement::Tiered(t) => {
            if !(1..=MAX_LOADER_THREADS).contains(&t.loader_threads) {
                return Err(invalid(format!(
                    "experts.loader_threads must be in 1..={MAX_LOADER_THREADS}, got {}",
                    t.loader_threads
                )));
            }
            // A GPU without a device tier computes on the CPU from the RAM
            // tier (host-tiered experts).
            if !cpu && t.device_bytes == 0 && t.ram_bytes == 0 {
                return Err(invalid(format!(
                    "experts: on {:?} set device_bytes (a device tier) or ram_bytes (host-tiered: the CPU computes the experts from the RAM tier)",
                    config.device
                )));
            }
            if cpu && t.device_bytes != 0 {
                return Err(invalid(
                    "experts.device_bytes is for GPU devices; set it to 0 on LocalDevice::Cpu",
                ));
            }
            if cpu && t.ram_bytes == 0 {
                return Err(invalid(
                    "experts.ram_bytes must be greater than 0 on LocalDevice::Cpu",
                ));
            }
            Ok(())
        }
    }
}

/// The cache directory: [`LocalModelConfig::cache_dir`], else the platform's.
fn cache_root(config: &LocalModelConfig) -> Result<PathBuf, CucaError> {
    cache::resolve_cache_dir(config.cache_dir.as_deref())
}

/// A private current-thread runtime and HTTP client for one download. Drop
/// both before returning to the engine loop, which blocks on a channel and
/// must not do so inside a runtime.
#[cfg(feature = "provider-local-download")]
fn download_runtime() -> Result<(tokio::runtime::Runtime, reqwest::Client), CucaError> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let client = crate::tls::http_client_builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .build()?;
    Ok((runtime, client))
}

/// Make sure `path` holds the verified `file` of `repo` at `revision`,
/// downloading it when absent (a download needs `provider-local-download`).
fn ensure_file(
    config: &LocalModelConfig,
    repo: &str,
    revision: &str,
    file: &str,
    sha256: Option<&str>,
    path: &Path,
) -> Result<(), CucaError> {
    if path.exists() {
        return Ok(());
    }
    #[cfg(feature = "provider-local-download")]
    {
        let (runtime, client) = download_runtime()?;
        runtime.block_on(download::ensure_downloaded(
            &client,
            download::HF_ENDPOINT,
            repo,
            revision,
            file,
            sha256,
            path,
            hf_token(config),
            config.on_download_progress.as_ref(),
        ))
    }
    #[cfg(not(feature = "provider-local-download"))]
    {
        let _ = (config, repo, revision, file, sha256);
        Err(feature_off(
            "a Hugging Face download",
            "provider-local-download",
        ))
    }
}

/// The GGUF path for `source`, downloading (and, for a checkpoint,
/// converting) it first when needed.
///
/// Runs on the engine thread. A download uses a private current-thread
/// runtime and HTTP client (never the `CucaClient` one), both dropped before
/// returning: the engine loop later blocks on a channel, which must not happen
/// inside a runtime. A checkpoint ([`ModelSource::Checkpoint`],
/// [`ModelSource::Dir`]) is converted to
/// `<cache>/converted/.../model-<quant>.gguf` once; an existing result is
/// reused without touching the network or the shards. A checkpoint needs
/// `provider-local-convert`, a download `provider-local-download`.
fn resolve_model_path(
    config: &LocalModelConfig,
    source: &ModelSource,
) -> Result<PathBuf, CucaError> {
    resolve_role_path(config, source, false)
}

/// [`resolve_model_path`] for a drafter: a checkpoint source that is also the
/// target's (DeepSeek-V4.1's DSpark stages live in the target's checkpoint)
/// converts to the drafter's own file.
#[cfg(feature = "provider-local-drafters")]
fn resolve_drafter_path(
    config: &LocalModelConfig,
    source: &ModelSource,
) -> Result<PathBuf, CucaError> {
    resolve_role_path(config, source, true)
}

/// [`resolve_model_path`] for the main model, or a `drafter`.
fn resolve_role_path(
    config: &LocalModelConfig,
    source: &ModelSource,
    drafter: bool,
) -> Result<PathBuf, CucaError> {
    #[cfg(feature = "provider-local-convert")]
    let role = if drafter {
        convert::Role::Drafter
    } else {
        convert::Role::Main
    };
    #[cfg(not(feature = "provider-local-convert"))]
    let _ = drafter;
    match source {
        ModelSource::File(path) => resolve_file(path),
        ModelSource::HuggingFace {
            repo,
            revision,
            file,
            sha256,
            parts,
            ..
        } => resolve_hugging_face(config, repo, revision, file, sha256.as_deref(), parts),
        #[cfg(feature = "provider-local-convert")]
        ModelSource::Checkpoint { repo, revision } => {
            let cache_dir = cache_root(config)?;
            #[cfg(feature = "provider-local-download")]
            let fetch = || {
                let (runtime, client) = download_runtime()?;
                runtime.block_on(convert::hf::fetch(
                    &client,
                    download::HF_ENDPOINT,
                    repo,
                    revision,
                    &cache_dir,
                    hf_token(config),
                    config.on_download_progress.as_ref(),
                ))
            };
            #[cfg(not(feature = "provider-local-download"))]
            let fetch = || {
                let _ = (repo, revision);
                Err(feature_off(
                    "downloading a checkpoint",
                    "provider-local-download",
                ))
            };
            convert_cached(config, source, &cache_dir, role, fetch)
        }
        #[cfg(feature = "provider-local-convert")]
        ModelSource::Dir(dir) => {
            if !dir.is_dir() {
                return Err(CucaError::Io {
                    message: format!("checkpoint directory `{}` does not exist", dir.display()),
                });
            }
            let cache_dir = cache_root(config)?;
            convert_cached(config, source, &cache_dir, role, || {
                convert::hf::CheckpointDir::open(dir)
            })
        }
        #[cfg(not(feature = "provider-local-convert"))]
        ModelSource::Checkpoint { .. } | ModelSource::Dir(_) => {
            Err(feature_off("a checkpoint source", "provider-local-convert"))
        }
    }
}

/// A GGUF on disk. A split part (`<base>-00001-of-0000N.gguf`) is returned as
/// it is: the reader opens the whole set from any of its parts
/// ([`LocalModelConfig::shard_dirs`] says where to look for the others), so
/// nothing is merged or copied.
fn resolve_file(path: &Path) -> Result<PathBuf, CucaError> {
    if !path.is_file() {
        return Err(CucaError::Io {
            message: format!("model file `{}` does not exist", path.display()),
        });
    }
    Ok(path.to_path_buf())
}

/// A file of a Hugging Face repository, downloaded and verified into the
/// cache; a split GGUF downloads every part and the first part names the set.
/// Without `provider-local-download` only files already in the cache resolve.
fn resolve_hugging_face(
    config: &LocalModelConfig,
    repo: &str,
    revision: &str,
    file: &str,
    sha256: Option<&str>,
    parts: &[ModelPart],
) -> Result<PathBuf, CucaError> {
    let cache_dir = cache_root(config)?;
    let Some(names) = repo_part_files(file) else {
        if !parts.is_empty() {
            return Err(invalid(format!(
                "`{file}` is not named like a split GGUF part (`<base>-00001-of-0000N.gguf`) but the source lists {} parts",
                parts.len()
            )));
        }
        let path = cache::cached_path(&cache_dir, repo, revision, file)?;
        ensure_file(config, repo, revision, file, sha256, &path)?;
        return Ok(path);
    };
    let wanted = split_parts(file, &names, sha256, parts)?;
    #[cfg(feature = "provider-local-download")]
    {
        let (runtime, client) = download_runtime()?;
        runtime.block_on(download::ensure_parts_downloaded(
            &client,
            download::HF_ENDPOINT,
            &cache_dir,
            repo,
            revision,
            &wanted,
            hf_token(config),
            config.on_download_progress.as_ref(),
        ))
    }
    #[cfg(not(feature = "provider-local-download"))]
    {
        let mut first = None;
        for (part, _) in &wanted {
            let path = cache::cached_path(&cache_dir, repo, revision, part)?;
            if !path.exists() {
                return Err(feature_off(
                    "a Hugging Face download",
                    "provider-local-download",
                ));
            }
            first.get_or_insert(path);
        }
        first.ok_or_else(|| CucaError::Config("a split GGUF set with no parts".into()))
    }
}

/// The repository paths of every part of the split GGUF `file` (a repository
/// path such as `dir/<base>-00001-of-0000N.gguf`), in part order; `None` for a
/// file that is not named like a split part.
fn repo_part_files(file: &str) -> Option<Vec<String>> {
    let (dir, name) = match file.rsplit_once('/') {
        Some((dir, name)) => (format!("{dir}/"), name),
        None => (String::new(), file),
    };
    let split = gguf::SplitName::parse(name)?;
    Some(
        split
            .part_names()
            .into_iter()
            .map(|n| format!("{dir}{n}"))
            .collect(),
    )
}

/// The `(file, sha256)` of every part of the split GGUF `file` (`names`, in
/// order): the listed `parts`, which must be exactly `names`, or `names` with
/// only the first part verified (by `first_sha256`) when none are listed.
fn split_parts(
    file: &str,
    names: &[String],
    first_sha256: Option<&str>,
    parts: &[ModelPart],
) -> Result<Vec<(String, Option<String>)>, CucaError> {
    if parts.is_empty() {
        return Ok(names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                (
                    name.clone(),
                    first_sha256.filter(|_| i == 0).map(String::from),
                )
            })
            .collect());
    }
    let listed = || parts.iter().map(|p| p.file.as_str());
    if !listed().eq(names.iter().map(String::as_str)) {
        return Err(invalid(format!(
            "the parts of `{file}` must be {names:?} in order, got {:?}",
            listed().collect::<Vec<_>>()
        )));
    }
    Ok(parts
        .iter()
        .map(|p| (p.file.clone(), p.sha256.clone()))
        .collect())
}

/// The converted GGUF of a checkpoint `source` under `cache_dir`, for a model
/// in `role`; `open` supplies the checkpoint, only when it is not converted yet.
#[cfg(feature = "provider-local-convert")]
fn convert_cached(
    config: &LocalModelConfig,
    source: &ModelSource,
    cache_dir: &Path,
    role: convert::Role,
    open: impl FnOnce() -> Result<convert::hf::CheckpointDir, CucaError>,
) -> Result<PathBuf, CucaError> {
    let out = convert::output_path(cache_dir, source, config.convert)?;
    if let Some(done) = convert::converted(&out, role) {
        return Ok(done);
    }
    let checkpoint = open()?;
    convert::convert_set(
        &checkpoint,
        &out,
        config.convert,
        role,
        config.on_download_progress.as_ref(),
    )
}

/// The chat template that replaces the GGUF's, if any:
/// [`LocalModelConfig::chat_template`], else the text of
/// [`LocalModelConfig::chat_template_file`], else the file the source pins
/// ([`ModelSource::HuggingFace::template`](ModelSource), downloaded and
/// checked against its digest once, like a model file).
///
/// Runs on the engine thread, like [`resolve_model_path`].
fn resolve_chat_template(config: &LocalModelConfig) -> Result<Option<String>, CucaError> {
    if let Some(text) = &config.chat_template {
        return Ok(Some(text.clone()));
    }
    if let Some(path) = &config.chat_template_file {
        return std::fs::read_to_string(path)
            .map(Some)
            .map_err(|e| CucaError::Io {
                message: format!("reading chat template `{}`: {e}", path.display()),
            });
    }
    let ModelSource::HuggingFace {
        template: Some(t), ..
    } = &config.source
    else {
        return Ok(None);
    };
    let path = cache::cached_path(&cache_root(config)?, &t.repo, &t.revision, &t.file)?;
    ensure_file(
        config,
        &t.repo,
        &t.revision,
        &t.file,
        t.sha256.as_deref(),
        &path,
    )?;
    let bytes = std::fs::read(&path).map_err(|e| CucaError::Io {
        message: format!("reading chat template `{}`: {e}", path.display()),
    })?;
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_| invalid(format!("chat template `{}` is not UTF-8", path.display())))
}

/// The Hugging Face token; an empty one (what `"${HF_TOKEN:-}"` yields when the
/// variable is unset) means anonymous access.
#[cfg(feature = "provider-local-download")]
fn hf_token(config: &LocalModelConfig) -> Option<&str> {
    config.hf_token.as_deref().filter(|t| !t.is_empty())
}

/// The block stream of one local request: the receiving end of the channel the
/// engine thread writes to. Dropping it tells the engine to stop generating.
struct LocalStream {
    rx: mpsc::Receiver<Result<MessageContentBlock, CucaError>>,
}

impl Stream for LocalStream {
    type Item = Result<MessageContentBlock, CucaError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

/// One request running on a [`LocalModel`], from [`LocalModel::generate`]: a
/// stream of content blocks. Dropping it stops the request.
pub struct LocalGeneration {
    stream: AgentResponseStream,
    metadata: ResponseMetadataHandle,
}

impl Stream for LocalGeneration {
    type Item = Result<MessageContentBlock, CucaError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.stream.as_mut().poll_next(cx)
    }
}

impl LocalGeneration {
    /// What the engine reported for this request: token usage, prefix reuse,
    /// the finish reason and the wait for admission. The usage and the finish
    /// reason are set when the stream ends, so read it after the stream
    /// yielded `None`; the call takes the values, a second call reports
    /// nothing.
    pub fn report(&self) -> GenerationReport {
        let metadata = self.metadata.take();
        GenerationReport {
            usage: metadata.token_usage,
            prompt_cache: metadata.prompt_cache_usage,
            finish_reason: metadata.finish_reason,
            queue_secs: metadata.queue_secs,
        }
    }
}

/// What the engine reported about one finished request, see
/// [`LocalGeneration::report`]. A field is `None` when the request never got
/// that far (it failed or was dropped while queued).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[non_exhaustive]
pub struct GenerationReport {
    /// Exact prompt and completion token counts.
    pub usage: Option<TokenUsage>,
    /// `read_tokens` prompt tokens came from the prefix store (a multiple of
    /// 16), `write_tokens` were prefilled.
    pub prompt_cache: Option<PromptCacheUsage>,
    /// `"stop"` (end-of-generation token or a stop string) or `"length"` (the
    /// token budget, `max_tokens` or the context, ran out).
    pub finish_reason: Option<&'static str>,
    /// Seconds from dispatch to the first admission to the engine: the wait
    /// for a free sequence slot and for K/V blocks, plus the engine thread's
    /// own queue. Time spent preempted afterwards is not included.
    pub queue_secs: Option<f64>,
}

impl CucaClient {
    /// Dispatch a unified request to the in-process engine.
    ///
    /// Renders the chat template, tokenizes the prompt, and queues one job for
    /// the engine thread; the returned stream yields the job's blocks. The
    /// response metadata carries the prefix-reuse counters (as prompt-cache
    /// usage) and the exact token usage once generation ends.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] when no model is attached or the request's
    /// `temperature` or `top_p` is invalid; [`CucaError::Provider`] when the
    /// request cannot be rendered (for example an image block), the prompt
    /// has `context_length` or more tokens, or the engine has shut down.
    pub(crate) async fn dispatch_local(
        &self,
        req: UnifiedRequest,
    ) -> Result<ProviderDispatch, CucaError> {
        let model = self
            .local_model()
            .ok_or_else(|| CucaError::Config(MODEL_REQUIRED.into()))?;
        model.dispatch(req).await
    }
}

impl LocalModel {
    /// Run one request on the engine without a [`CucaClient`]: the stream of
    /// content blocks, plus a [`GenerationReport`] once it ends. This is the
    /// path for a caller that serves many requests and needs per-request
    /// timings and the finish reason (`CucaClient` reports neither); it runs
    /// no plugin hooks and keeps no copy of the blocks.
    ///
    /// Dropping the returned [`LocalGeneration`] stops the request: the
    /// engine ends it at its next step and keeps its work in the prefix
    /// store.
    ///
    /// # Errors
    ///
    /// The errors of `CucaClient::generate_stream` for the local provider:
    /// [`CucaError::Config`] for an invalid `temperature` or `top_p`,
    /// [`CucaError::Provider`] when the request cannot be rendered (an image
    /// block), the prompt has `context_length` or more tokens, or the engine
    /// has shut down. `req.model` is not used.
    pub async fn generate(&self, req: UnifiedRequest) -> Result<LocalGeneration, CucaError> {
        let ProviderDispatch { stream, metadata } = self.dispatch(req).await?;
        Ok(LocalGeneration { stream, metadata })
    }

    /// The shared body of [`LocalModel::generate`] and
    /// `CucaClient::dispatch_local`.
    async fn dispatch(&self, req: UnifiedRequest) -> Result<ProviderDispatch, CucaError> {
        let prompt = self.tokenize(&req)?;
        self.dispatch_tokens(req, prompt).await
    }

    /// The prompt tokens `req` renders to: the first half of
    /// [`LocalModel::generate`], for a caller that needs the tokens before
    /// the request runs (K/V transfer: `LocalModel::kv_hit` and the peer's
    /// export take them).
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for an invalid `temperature` or `top_p`,
    /// [`CucaError::Provider`] when the request cannot be rendered (an image
    /// block) or the prompt has `context_length` or more tokens.
    pub fn tokenize(&self, req: &UnifiedRequest) -> Result<PromptTokens, CucaError> {
        let inner = &self.inner;
        #[cfg(feature = "provider-local-distributed")]
        if inner.is_stage {
            return Err(CucaError::Config(
                "this model is a layer stage: it serves stage calls only".into(),
            ));
        }
        if let Some(temperature) = req.temperature {
            check_temperature("temperature", temperature)?;
        }
        if let Some(top_p) = req.top_p {
            check_top_p("top_p", top_p)?;
        }

        let prompt = chat_prompt(req)?;
        let rendered = inner.template.render(&prompt)?;
        let ids = inner.tokenizer.encode_prompt(&rendered);
        if ids.len() >= inner.context_length {
            return Err(CucaError::provider(
                ProviderEndpoint::Local,
                format!(
                    "prompt has {} tokens; context_length is {}",
                    ids.len(),
                    inner.context_length
                ),
            ));
        }
        Ok(PromptTokens {
            ids,
            start_in_thinking: inner.format.starts_in_thinking(&rendered),
            enable_thinking: inner.template.thinking_enabled(&prompt),
        })
    }

    /// Run `req` with the prompt [`LocalModel::tokenize`] made of it: the
    /// second half of [`LocalModel::generate`]. `prompt` must come from
    /// this request.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when the engine has shut down.
    pub async fn generate_tokens(
        &self,
        req: UnifiedRequest,
        prompt: PromptTokens,
    ) -> Result<LocalGeneration, CucaError> {
        let ProviderDispatch { stream, metadata } = self.dispatch_tokens(req, prompt).await?;
        Ok(LocalGeneration { stream, metadata })
    }

    /// Queue the job of `req` over its tokenized `prompt`.
    async fn dispatch_tokens(
        &self,
        req: UnifiedRequest,
        prompt: PromptTokens,
    ) -> Result<ProviderDispatch, CucaError> {
        let (events, rx) = mpsc::channel(EVENT_BUFFER);
        let metadata = ResponseMetadataHandle::empty();
        let job = engine::Job {
            prompt_ids: prompt.ids,
            start_in_thinking: prompt.start_in_thinking,
            enable_thinking: prompt.enable_thinking,
            temperature: req.temperature,
            max_tokens: req.max_tokens,
            top_p: req.top_p,
            top_k: req.top_k,
            seed: req.seed,
            stop: req.stop,
            events,
            metadata: metadata.clone(),
            queued_at: std::time::Instant::now(),
        };
        self.inner
            .jobs
            .send(engine::Msg::Job(job))
            .await
            .map_err(|_| shutdown())?;
        Ok(ProviderDispatch {
            stream: Box::pin(LocalStream { rx }),
            metadata,
        })
    }

    /// Whether this model is a layer-stage worker ([`LocalModelConfig::stage`]):
    /// it serves [`LocalModel::stage_call`] only, no requests.
    #[cfg(feature = "provider-local-distributed")]
    pub fn is_stage(&self) -> bool {
        self.inner.is_stage
    }

    /// Answer one frame of a layer-stage coordinator (the body of `POST
    /// /cuca/v1/stage`): an `open` that starts a session, or a forward pass
    /// of this worker's layers (which also restores, snapshots and reads
    /// Engram rows ahead as the frame asks). The
    /// frame is opaque to the caller. The reply carries how long the engine
    /// thread took to answer, which the server sends back in
    /// [`STAGE_COMPUTE_HEADER`].
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for a coordinator that does not match this
    /// worker (another file, layers, sizing or session) or a model that is
    /// not a stage; [`CucaError::Provider`] for a malformed frame, a failed
    /// pass or an engine that has shut down.
    #[cfg(feature = "provider-local-distributed")]
    pub async fn stage_call(&self, frame: Vec<u8>) -> Result<StageReply, CucaError> {
        self.call(move |engine| {
            let started = std::time::Instant::now();
            engine.stage_call(&frame).map(|reply| StageReply {
                frame: reply,
                compute: started.elapsed(),
            })
        })
        .await?
    }

    /// Stop the engine thread now, whatever clones of this model are left, and
    /// wait (at most [`lifecycle::ENGINE_STOP_WAIT`]) until it has dropped its engine and
    /// with it the device: the shutdown of a server, whose connection tasks and
    /// stage-stream threads can hold handles, and whose clients can still read
    /// replies, past the point where the process exits. The requests that run
    /// end with an error, and every later call fails as on an engine that has
    /// shut down. Returns whether the thread had ended in time.
    #[cfg(any(feature = "server", all(test, feature = "provider-local-distributed")))]
    pub(crate) async fn shutdown(&self) -> bool {
        let stop = engine::Msg::Call(Box::new(engine::Engine::stop));
        // A full queue (every slot a waiting request) is given a moment.
        let _ = tokio::time::timeout(Duration::from_secs(5), self.inner.jobs.send(stop)).await;
        let life = Arc::clone(&self.inner._stop.0);
        tokio::task::spawn_blocking(move || life.wait(lifecycle::ENGINE_STOP_WAIT))
            .await
            .unwrap_or(false)
    }

    /// Run `f` on the engine thread and return its result. The call waits in
    /// the same queue as the requests, so behind a full queue of requests it
    /// waits like one.
    ///
    /// # Errors
    ///
    /// [`CucaError::Provider`] when the engine has shut down.
    #[cfg(feature = "provider-local-distributed")]
    async fn call<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut engine::Engine) -> T + Send + 'static,
    ) -> Result<T, CucaError> {
        let (tx, rx) = oneshot::channel();
        let call = engine::Msg::Call(Box::new(move |engine| {
            let _ = tx.send(f(engine));
        }));
        self.inner.jobs.send(call).await.map_err(|_| shutdown())?;
        rx.await.map_err(|_| shutdown())
    }
}

/// The error of a call to an engine thread that has ended.
fn shutdown() -> CucaError {
    CucaError::provider(ProviderEndpoint::Local, "local engine has shut down")
}

/// The tokens of a request's prompt, from [`LocalModel::tokenize`]: what
/// [`LocalModel::generate_tokens`] runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptTokens {
    ids: Vec<u32>,
    /// The prompt ends inside an open reasoning channel.
    start_in_thinking: bool,
    /// The request enabled thinking.
    enable_thinking: bool,
}

impl PromptTokens {
    /// The prompt's token ids.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
}

#[cfg(test)]
mod tests {
    use tokio_stream::StreamExt;

    use super::*;
    use crate::provider::local::engine::testing::{engine_at, tiny_local_model};
    use crate::provider::local::model::tiny::{TinyModel, TinySpec, write_spec, write_tiny_model};

    async fn tiny_model(model: &TinyModel, context_length: usize) -> LocalModel {
        tiny_local_model(model.path.clone(), context_length, move |path| {
            engine_at(path, context_length)
        })
        .await
    }

    fn local_client(model: LocalModel) -> CucaClient {
        CucaClient::builder()
            .with_provider(ProviderEndpoint::Local)
            .with_local_model(model)
            .build()
            .expect("client builds")
    }

    /// The default configuration with `edit` applied.
    fn config_with(edit: impl FnOnce(&mut LocalModelConfig)) -> LocalModelConfig {
        let mut config = LocalModelConfig::default();
        edit(&mut config);
        config
    }

    /// `ExpertPlacement::Tiered` with these budgets and no warm start.
    fn tiers(ram_bytes: u64, device_bytes: u64, loader_threads: usize) -> ExpertPlacement {
        ExpertPlacement::Tiered(ExpertTiers {
            ram_bytes,
            device_bytes,
            loader_threads,
            warm_from: None,
        })
    }

    /// `validate` rejects `config` with a configuration error naming `needle`.
    fn assert_rejected(config: &LocalModelConfig, needle: &str) {
        let err = validate(config).unwrap_err();
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains(needle)),
            "{needle}: {err}"
        );
    }

    #[test]
    fn defaults_match_the_documented_values() {
        let config = LocalModelConfig::default();
        assert_eq!(config.context_length, None);
        assert_eq!(
            resolve_context_length(None, 131_072),
            DEFAULT_CONTEXT_LENGTH
        );
        assert_eq!(resolve_context_length(None, 4096), 4096);
        assert_eq!(resolve_context_length(None, 2048), 2048);
        assert_eq!(resolve_context_length(Some(100_000), 4096), 100_000);
        assert_eq!(config.sampling, SamplingConfig::default());
        assert_eq!(config.sampling.top_k, None);
        assert_eq!(SamplingConfig::DEFAULT_TOP_K, 64);
        assert_eq!(config.source, ModelSource::default_model());
        let ModelSource::HuggingFace {
            repo,
            revision,
            file,
            sha256,
            ..
        } = ModelSource::default_model()
        else {
            panic!("default source is a Hugging Face file");
        };
        assert_eq!(repo, "ggml-org/gemma-4-E2B-it-GGUF");
        assert_eq!(revision.len(), 40);
        assert_eq!(file, "gemma-4-E2B-it-Q4_0.gguf");
        assert_eq!(sha256.map(|s| s.len()), Some(64));
        assert_eq!(config.experts, ExpertPlacement::Resident);
        assert_eq!(ExpertTiers::default().loader_threads, 4);
    }

    #[test]
    fn presets_are_pinned_named_and_parseable() {
        use std::str::FromStr;
        let mut names = std::collections::HashSet::new();
        for p in ModelSource::PRESETS {
            assert!(names.insert(p.name), "duplicate preset {}", p.name);
            assert_eq!(p.name, p.name.to_ascii_lowercase());
            assert_eq!(p.revision.len(), 40, "{}", p.name);
            assert_eq!(p.sha256.len(), 64, "{}", p.name);
            assert!(
                p.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "{}",
                p.name
            );
            assert!(p.size_bytes > 100_000_000, "{}", p.name);
            assert!(p.file.ends_with(".gguf"), "{}", p.name);
            assert!(!p.architecture.is_empty(), "{}", p.name);
            let source = p.source();
            assert_eq!(ModelSource::from_str(p.name).unwrap(), source);
            assert_eq!(
                ModelSource::from_str(&p.name.to_ascii_uppercase()).unwrap(),
                source
            );
            assert_eq!(ModelSource::preset(p.name), Some(p));
            let ModelSource::HuggingFace { sha256, .. } = source else {
                panic!("presets are Hugging Face files");
            };
            assert_eq!(sha256.as_deref(), Some(p.sha256));
            if let Some(t) = p.template {
                assert_eq!(t.revision.len(), 40, "{}", p.name);
                assert_eq!(t.sha256.len(), 64, "{}", p.name);
                assert!(
                    t.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                    "{}",
                    p.name
                );
                assert!(t.file.ends_with(".jinja"), "{}", p.name);
            }
        }
        // The default stays Gemma 4 E2B Q4_0 and sits first in the table.
        assert_eq!(ModelSource::PRESETS[0].name, "gemma4-e2b-q4_0");
        assert_eq!(ModelSource::PRESETS[0].size_bytes, 2_841_481_184);
        // Two drafter presets (Gemma 4's MTP assistant, Muse's DFlash); every other preset is a main model.
        assert_eq!(ModelSource::PRESETS.len(), 36);
        let drafters: Vec<_> = ModelSource::PRESETS.iter().filter(|p| p.drafter).collect();
        assert_eq!(drafters.len(), 2);
        assert_eq!(drafters[0].architecture, "gemma4-assistant");
        assert_eq!(drafters[1].architecture, "dflash");
        for name in [
            "qwen3-0.6b-q8_0",
            "qwen3-8b-q4_k_m",
            "phi4-mini-q4_0",
            "olmoe-1b-7b-q4_0",
        ] {
            assert!(ModelSource::preset(name).is_some(), "{name}");
        }
    }

    #[test]
    fn a_file_naming_a_split_part_is_opened_as_a_set_without_merging() {
        use super::gguf::fixtures::{load, split, temp_dir};

        let model = super::model::tiny::write_tiny_model();
        let dir = temp_dir("source");
        let parts = split(&model, &dir, 3, 3, |i| i % 3);
        let cache = dir.join("cache");
        let resolve = |path: &std::path::Path| {
            let config = LocalModelConfig {
                source: ModelSource::File(path.to_path_buf()),
                cache_dir: Some(cache.clone()),
                ..LocalModelConfig::default()
            };
            resolve_model_path(&config, &config.source)
        };
        // Any part names the set, and nothing is copied into the cache.
        for part in &parts {
            assert_eq!(&resolve(part).unwrap(), part);
        }
        assert!(!cache.exists(), "no merged file");
        let set = gguf::Content::open(&parts[1]).unwrap();
        assert_eq!(set.files().len(), 3);
        assert_eq!(set.tensor_infos.len(), load(&model.path).1.len());
        // A file that is not a split part loads as it is.
        assert_eq!(resolve(&model.path).unwrap(), model.path);
        // A missing sibling names the file; `shard_dirs` finds it elsewhere.
        let elsewhere = temp_dir("elsewhere");
        std::fs::rename(&parts[2], elsewhere.join(parts[2].file_name().unwrap())).unwrap();
        let err = gguf::Content::open(&parts[0]).unwrap_err().to_string();
        assert!(err.contains("tiny-00003-of-00003.gguf"), "{err}");
        let found = gguf::Content::open_with(&parts[0], std::slice::from_ref(&elsewhere)).unwrap();
        assert_eq!(found.tensor_infos.len(), set.tensor_infos.len());
        let _ = std::fs::remove_dir_all(dir);
        let _ = std::fs::remove_dir_all(elsewhere);
    }

    /// A source's pinned template is read from its cache location (no network
    /// when it is there), and `LocalModelConfig::chat_template` wins over it.
    #[test]
    fn a_chat_template_override_wins_over_the_pinned_template() {
        let preset = ModelSource::preset("ministral3-3b-reasoning-q4_0").unwrap();
        let t = preset.template.expect("the preset pins a template");
        let cache = std::env::temp_dir().join(format!("cuca-tpl-cache-{}", std::process::id()));
        let path = cache::cached_path(&cache, t.repo, t.revision, t.file).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "pinned {{ messages | length }}").unwrap();
        let mut config = LocalModelConfig {
            source: preset.source(),
            cache_dir: Some(cache.clone()),
            ..LocalModelConfig::default()
        };
        assert_eq!(
            resolve_chat_template(&config).unwrap().as_deref(),
            Some("pinned {{ messages | length }}")
        );
        config.chat_template = Some("override".into());
        assert_eq!(
            resolve_chat_template(&config).unwrap().as_deref(),
            Some("override")
        );
        // A source without a pinned template keeps the GGUF's own.
        config.chat_template = None;
        config.source = ModelSource::preset("qwen3-0.6b-q8_0").unwrap().source();
        assert_eq!(resolve_chat_template(&config).unwrap(), None);
        let _ = std::fs::remove_dir_all(cache);
    }

    #[test]
    fn a_split_preset_pins_every_part() {
        const PARTS: &[PresetPart] = &[
            PresetPart {
                file: "m-Q4_0-00001-of-00002.gguf",
                sha256: "a",
                size_bytes: 10,
            },
            PresetPart {
                file: "m-Q4_0-00002-of-00002.gguf",
                sha256: "b",
                size_bytes: 20,
            },
        ];
        let preset = ModelPreset {
            file: PARTS[0].file,
            sha256: PARTS[0].sha256,
            size_bytes: 30,
            parts: PARTS,
            ..ModelSource::PRESETS[0]
        };
        let ModelSource::HuggingFace {
            file,
            sha256,
            parts,
            ..
        } = preset.source()
        else {
            panic!("presets are Hugging Face files");
        };
        assert_eq!(file, "m-Q4_0-00001-of-00002.gguf");
        assert_eq!(sha256.as_deref(), Some("a"));
        assert_eq!(
            parts,
            [
                ModelPart {
                    file: "m-Q4_0-00001-of-00002.gguf".into(),
                    sha256: Some("a".into())
                },
                ModelPart {
                    file: "m-Q4_0-00002-of-00002.gguf".into(),
                    sha256: Some("b".into())
                }
            ]
        );
        // Only the split presets list parts, and every part is pinned: the
        // first is the preset's file and the sizes add up.
        for p in ModelSource::PRESETS.iter().filter(|p| !p.parts.is_empty()) {
            assert!(
                [
                    "mistral-small-4-119b-q4_0",
                    "qwen4-35b-a3b-q4_k_m",
                    "qwen4-35b-a3b-iq4_xs",
                    "qwen4-35b-a3b-iq2_xxs",
                ]
                .contains(&p.name),
                "{}",
                p.name
            );
            assert_eq!((p.parts[0].file, p.parts[0].sha256), (p.file, p.sha256));
            assert_eq!(
                p.parts.iter().map(|q| q.size_bytes).sum::<u64>(),
                p.size_bytes
            );
            assert!(p.parts.iter().all(|q| q.sha256.len() == 64));
            // `<base>-0000i-of-0000N.gguf`, in part order.
            let n = p.parts.len();
            for (i, part) in p.parts.iter().enumerate() {
                let tag = format!("-{:05}-of-{n:05}.gguf", i + 1);
                assert!(part.file.ends_with(&tag), "{}: {tag}", part.file);
            }
        }
        assert_eq!(
            ModelSource::PRESETS
                .iter()
                .filter(|p| !p.parts.is_empty())
                .count(),
            4
        );
    }

    #[test]
    fn split_sources_validate_their_parts_before_any_download() {
        let source = |file: &str, parts: &[&str]| ModelSource::HuggingFace {
            repo: "org/model".into(),
            revision: "rev".into(),
            file: file.into(),
            sha256: None,
            parts: parts
                .iter()
                .map(|f| ModelPart {
                    file: (*f).into(),
                    sha256: None,
                })
                .collect(),
            template: None,
        };
        let config = |source| LocalModelConfig {
            source,
            cache_dir: Some(std::env::temp_dir().join("cuca-unused-cache")),
            ..LocalModelConfig::default()
        };
        // Parts listed for a file that is not a split part.
        let c = config(source("model.gguf", &["model.gguf"]));
        let err = resolve_model_path(&c, &c.source).unwrap_err();
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains("model.gguf")),
            "{err:?}"
        );
        // Parts that are not the set `file` names.
        let c = config(source(
            "m-00001-of-00002.gguf",
            &["m-00001-of-00002.gguf", "m-00002-of-00003.gguf"],
        ));
        let err = resolve_model_path(&c, &c.source).unwrap_err();
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains("m-00002-of-00002.gguf")),
            "{err:?}"
        );
    }

    #[test]
    fn sources_parse_from_repo_revision_file() {
        let source: ModelSource = "unsloth/gemma-4-E2B-it-GGUF:0314792d:gemma-4-E2B-it-Q4_1.gguf"
            .parse()
            .unwrap();
        assert_eq!(
            source,
            ModelSource::hugging_face(
                "unsloth/gemma-4-E2B-it-GGUF",
                "0314792d",
                "gemma-4-E2B-it-Q4_1.gguf"
            )
        );
        for bad in ["", "gemma4-e9b-q4_0", "a:b", "a:b:c:d", "a::c", ":b:c"] {
            let err = bad.parse::<ModelSource>().unwrap_err();
            assert!(
                matches!(&err, CucaError::Config(m) if m.contains("gemma4-e4b-q8_0")),
                "{bad:?}: {err:?}"
            );
        }
    }

    #[test]
    fn debug_output_hides_the_token_and_names_the_callback() {
        let config = LocalModelConfig {
            hf_token: Some("hf_secret".into()),
            on_download_progress: Some(DownloadProgressCallback::new(|_| {})),
            ..Default::default()
        };
        let text = format!("{config:?}");
        assert!(!text.contains("hf_secret"), "{text}");
        assert!(text.contains("<redacted>"), "{text}");
        assert!(text.contains("DownloadProgressCallback(..)"), "{text}");
    }

    #[test]
    fn validate_rejects_invalid_values() {
        let vulkan = LocalDevice::Vulkan(GpuAdapter::Default);
        let cases = [
            (
                config_with(|c| c.context_length = Some(0)),
                "context_length must be at least 1",
            ),
            (
                config_with(|c| c.sampling.temperature = Some(f32::NAN)),
                "sampling.temperature",
            ),
            (
                config_with(|c| c.sampling.temperature = Some(-0.5)),
                "sampling.temperature",
            ),
            (
                config_with(|c| c.sampling.top_p = Some(0.0)),
                "sampling.top_p",
            ),
            (
                config_with(|c| c.sampling.top_p = Some(1.5)),
                "sampling.top_p",
            ),
            (
                config_with(|c| c.sampling.top_p = Some(f32::NAN)),
                "sampling.top_p",
            ),
            (
                config_with(|c| c.batching.max_sequences = 0),
                "batching.max_sequences",
            ),
            (
                config_with(|c| c.batching.max_sequences = 65),
                "batching.max_sequences",
            ),
            (
                config_with(|c| c.batching.max_step_tokens = Some(3)),
                "batching.max_step_tokens",
            ),
            (
                config_with(|c| c.batching.max_step_tokens = Some(8193)),
                "batching.max_step_tokens",
            ),
            (
                config_with(|c| c.draft_vocab = DraftVocab::Qwen4),
                "needs a drafter that ranks a vocabulary",
            ),
            (
                config_with(|c| c.experts = tiers(1 << 30, 0, 0)),
                "experts.loader_threads must be in 1..=64, got 0",
            ),
            (
                config_with(|c| c.experts = tiers(1 << 30, 1 << 30, 4)),
                "experts.device_bytes is for GPU devices",
            ),
            (
                config_with(|c| c.experts = tiers(0, 0, 4)),
                "experts.ram_bytes must be greater than 0",
            ),
            (
                config_with(|c| c.experts = ExpertPlacement::Host { layers: None }),
                "ExpertPlacement::Host",
            ),
            (
                config_with(|c| c.gpu_layers = Some(4)),
                "gpu_layers needs a GPU `device`",
            ),
            // The CPU cannot be a shard or the first device of a split model.
            (
                config_with(|c| c.shards = vec![vulkan]),
                "tensor parallelism",
            ),
            (
                config_with(|c| {
                    c.device = vulkan;
                    c.shards = vec![LocalDevice::Cpu];
                }),
                "tensor parallelism",
            ),
        ];
        for (config, needle) in &cases {
            assert_rejected(config, needle);
        }
        #[cfg(feature = "provider-local-drafters")]
        for draft_tokens in [0, MAX_DRAFT_TOKENS + 1] {
            assert_rejected(
                &config_with(|c| {
                    c.drafter = Some(DrafterSource::InTrunk);
                    c.draft_tokens = draft_tokens;
                }),
                "draft_tokens must be in 1..=16",
            );
        }
    }

    #[test]
    fn validate_accepts_the_boundaries() {
        assert!(validate(&LocalModelConfig::default()).is_ok());
        for props in [
            "max_sequences=1",
            "max_sequences=64 max_step_tokens=64",
            "max_step_tokens=2048",
            "max_step_tokens=8192",
            "kv_tokens=1",
        ] {
            let config =
                crate::config::load_kdl_str::<LocalModelConfig>(&format!("batching {props}"))
                    .unwrap();
            assert!(validate(&config).is_ok(), "{props}");
        }
        // The in-trunk head, with any draft vocabulary.
        #[cfg(feature = "provider-local-drafters")]
        for draft_tokens in [1, MAX_DRAFT_TOKENS] {
            for draft_vocab in [DraftVocab::Prefix, DraftVocab::Full, DraftVocab::Qwen4] {
                let config = config_with(|c| {
                    c.drafter = Some(DrafterSource::InTrunk);
                    c.draft_tokens = draft_tokens;
                    c.draft_vocab = draft_vocab.clone();
                });
                assert!(validate(&config).is_ok(), "{draft_tokens} {draft_vocab:?}");
            }
        }
        // Without a drafter `draft_tokens` is ignored.
        assert!(validate(&config_with(|c| c.draft_tokens = 0)).is_ok());
        assert!(validate(&config_with(|c| c.experts = tiers(1 << 20, 0, 64))).is_ok());
    }

    #[tokio::test]
    async fn load_rejects_an_invalid_configuration_before_starting_the_engine() {
        let config = config_with(|c| c.context_length = Some(0));
        let err = LocalModel::load(config).await.unwrap_err();
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains("context_length")),
            "{err}"
        );
    }

    #[test]
    fn local_device_parses_every_form() {
        use GpuAdapter::{Default as Dflt, Discrete, Integrated};
        for (text, device) in [
            ("cpu", LocalDevice::Cpu),
            (" CPU ", LocalDevice::Cpu),
            ("vulkan", LocalDevice::Vulkan(Dflt)),
            ("Vulkan:1", LocalDevice::Vulkan(Discrete(1))),
            ("vulkan:integrated:0", LocalDevice::Vulkan(Integrated(0))),
            ("metal", LocalDevice::Metal(Dflt)),
            ("metal:2", LocalDevice::Metal(Discrete(2))),
            ("METAL:Integrated:3", LocalDevice::Metal(Integrated(3))),
            ("cuda", LocalDevice::Cuda(0)),
            ("cuda:1", LocalDevice::Cuda(1)),
            ("rocm", LocalDevice::Rocm(0)),
            ("rocm:4", LocalDevice::Rocm(4)),
        ] {
            assert_eq!(text.parse::<LocalDevice>().unwrap(), device, "{text}");
            assert_eq!(device.to_string().parse::<LocalDevice>().unwrap(), device);
        }
        for bad in [
            "",
            "gpu",
            "cpu:0",
            "vulkan:x",
            "vulkan:integrated",
            "vulkan:discrete:0",
            "cuda:integrated:0",
            "rocm:-1",
            "metal:1:2",
        ] {
            let err = bad.parse::<LocalDevice>().unwrap_err();
            assert!(
                matches!(&err, CucaError::Config(m) if m.contains("unknown local device")),
                "{bad}: {err}"
            );
        }
    }

    /// The description of a GPU names the backend, what the index counted
    /// and the adapter, for every way a device selects one.
    #[test]
    fn a_gpu_is_described_by_backend_selection_and_name() {
        use GpuAdapter::{Default as Dflt, Discrete, Integrated};
        let gpu = |device, name: &str, software| GpuInfo {
            device,
            name: name.to_string(),
            software,
        };
        for (info, backend, selection, line) in [
            (
                gpu(
                    LocalDevice::Vulkan(Discrete(0)),
                    "AMD Radeon AI PRO R9700",
                    false,
                ),
                "vulkan",
                "discrete #0",
                "vulkan:0 = discrete #0: AMD Radeon AI PRO R9700",
            ),
            (
                gpu(
                    LocalDevice::Vulkan(Integrated(1)),
                    "AMD Radeon Graphics",
                    false,
                ),
                "vulkan",
                "integrated #1",
                "vulkan:integrated:1 = integrated #1: AMD Radeon Graphics",
            ),
            (
                gpu(LocalDevice::Vulkan(Dflt), "NVIDIA GeForce RTX 4090", false),
                "vulkan",
                "default adapter",
                "vulkan = default adapter: NVIDIA GeForce RTX 4090",
            ),
            (
                gpu(LocalDevice::Vulkan(Dflt), "llvmpipe (LLVM 19.1.0)", true),
                "vulkan",
                "default adapter, CPU",
                "vulkan = default adapter, CPU: llvmpipe (LLVM 19.1.0)",
            ),
            (
                gpu(LocalDevice::Metal(Dflt), "Apple M3 Pro", false),
                "metal",
                "default adapter",
                "metal = default adapter: Apple M3 Pro",
            ),
            (
                gpu(LocalDevice::Cuda(1), "NVIDIA A100", false),
                "cuda",
                "CUDA device 1",
                "cuda:1 = CUDA device 1: NVIDIA A100",
            ),
            (
                gpu(LocalDevice::Rocm(0), "AMD Instinct MI300X", false),
                "rocm",
                "HIP device 0",
                "rocm:0 = HIP device 0: AMD Instinct MI300X",
            ),
            (
                gpu(LocalDevice::Vulkan(Discrete(0)), "", false),
                "vulkan",
                "discrete #0",
                "vulkan:0 = discrete #0: (the backend reports no name)",
            ),
        ] {
            assert_eq!(info.backend(), backend, "{info:?}");
            assert_eq!(info.selection(), selection, "{info:?}");
            assert_eq!(info.to_string(), line);
        }
    }

    /// `text` as a whole [`LocalModelConfig`], through the KDL reader.
    fn kdl(text: &str) -> Result<LocalModelConfig, String> {
        crate::config::load_kdl_str::<LocalModelConfig>(text).map_err(|e| e.to_string())
    }

    /// `Debug` redacts the token and the template text, so they are compared
    /// on their own.
    fn assert_same(actual: &LocalModelConfig, expected: &LocalModelConfig) {
        assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
        assert_eq!(actual.hf_token, expected.hf_token);
        assert_eq!(actual.chat_template, expected.chat_template);
    }

    #[test]
    fn a_kdl_document_fills_every_field() {
        let config = kdl(r#"
variables {
    HF_TOKEN "hf_test"
}
source "qwen3-0.6b-q8_0"
device "vulkan:0"
shards "vulkan:1" "vulkan:integrated:0"
gpu_layers 20
context_length 8192
cache_dir "D:/cuca-cache"
hf_token "${HF_TOKEN:-}"
chat_template "{{ messages }}"
chat_template_file "templates/x.jinja"
sampling temperature=0.7 top_k=40 top_p=0.9 seed=7
batching max_sequences=8 kv_tokens=16384 max_step_tokens=256 prefix_cache=#false
experts {
    tiered ram_bytes="4g" device_bytes="6g" loader_threads=8
}
engram ram_bytes="2g" reader_threads=8
convert quant="q4_0" engram_quant="bf16"
drafter "in-trunk"
draft_tokens 3
draft_vocab "qwen4"
shard_dirs "E:/parts" "F:/parts"
kv_export max_exports=3
remote_stage url="http://box-a:8000" layers=14
stage first=2 layers=5
"#)
        .unwrap();
        let expected = LocalModelConfig {
            source: "qwen3-0.6b-q8_0".parse().unwrap(),
            device: LocalDevice::Vulkan(GpuAdapter::Discrete(0)),
            shards: vec![
                LocalDevice::Vulkan(GpuAdapter::Discrete(1)),
                LocalDevice::Vulkan(GpuAdapter::Integrated(0)),
            ],
            gpu_layers: Some(20),
            context_length: Some(8192),
            cache_dir: Some(PathBuf::from("D:/cuca-cache")),
            hf_token: Some("hf_test".into()),
            chat_template: Some("{{ messages }}".into()),
            chat_template_file: Some(PathBuf::from("templates/x.jinja")),
            sampling: SamplingConfig {
                temperature: Some(0.7),
                top_k: Some(40),
                top_p: Some(0.9),
                seed: Some(7),
            },
            batching: BatchingConfig {
                max_sequences: 8,
                kv_tokens: Some(16384),
                max_step_tokens: Some(256),
                prefix_cache: false,
            },
            experts: tiers(4 << 30, 6 << 30, 8),
            engram: EngramCache {
                ram_bytes: 2 << 30,
                reader_threads: 8,
            },
            convert: ConvertConfig {
                quant: WeightQuant::Q4_0,
                engram_quant: EngramQuant::Bf16,
            },
            drafter: Some(DrafterSource::InTrunk),
            draft_tokens: 3,
            draft_vocab: DraftVocab::Qwen4,
            shard_dirs: vec![PathBuf::from("E:/parts"), PathBuf::from("F:/parts")],
            kv_export: Some(KvExportConfig { max_exports: 3 }),
            remote_stages: vec![RemoteStage {
                url: "http://box-a:8000".into(),
                layers: 14,
                ..RemoteStage::default()
            }],
            stage: Some(StageRange {
                first: 2,
                layers: 5,
            }),
            on_download_progress: None,
        };
        assert_same(&config, &expected);

        // An empty document is the default configuration.
        assert_same(&kdl("").unwrap(), &LocalModelConfig::default());
        assert_eq!(
            kdl(r#"draft_vocab file="ids.txt""#).unwrap().draft_vocab,
            DraftVocab::File(PathBuf::from("ids.txt"))
        );
    }

    #[test]
    fn every_weight_quant_deserializes_from_kdl() {
        for (text, want) in [
            ("f16", WeightQuant::F16),
            ("q8_0", WeightQuant::Q8_0),
            ("q4_0", WeightQuant::Q4_0),
            ("q4_k_s", WeightQuant::Q4KS),
            ("q4_k_m", WeightQuant::Q4KM),
            ("Q5_K_M", WeightQuant::Q5KM),
            ("q6_k", WeightQuant::Q6K),
        ] {
            let config = kdl(&format!(r#"convert quant="{text}""#)).unwrap();
            assert_eq!(config.convert.quant, want, "{text}");
            assert_eq!(want.name(), text.to_ascii_lowercase());
            assert_eq!(want.name().parse::<WeightQuant>().unwrap(), want);
        }
        let e = kdl(r#"convert quant="q3_k_m""#).unwrap_err().to_string();
        assert!(e.contains("q3_k_m") && e.contains("q6_k"), "{e}");
    }

    #[test]
    fn every_source_and_expert_form_deserializes() {
        let source = |text: &str| kdl(text).unwrap().source;
        assert_eq!(
            source(r#"source "QWEN3-0.6B-Q8_0""#),
            ModelSource::preset("qwen3-0.6b-q8_0").unwrap().source()
        );
        assert_eq!(
            source(r#"source "org/r:abc:m.gguf""#),
            ModelSource::hugging_face("org/r", "abc", "m.gguf")
        );
        let checkpoint = ModelSource::Checkpoint {
            repo: "Qwen/Qwen3-0.6B".into(),
            revision: "c1899de".into(),
        };
        assert_eq!(source(r#"source "Qwen/Qwen3-0.6B:c1899de""#), checkpoint);
        assert_eq!(
            source(r#"source { checkpoint repo="Qwen/Qwen3-0.6B" revision="c1899de"; }"#),
            checkpoint
        );
        assert_eq!(
            source(r#"source file="/models/x.gguf""#),
            ModelSource::File("/models/x.gguf".into())
        );
        assert_eq!(
            source(r#"source dir="/ckpt""#),
            ModelSource::Dir("/ckpt".into())
        );
        let split = r#"
source {
    hugging_face repo="org/r" revision="abc" file="m-00001-of-00002.gguf" sha256="aa" {
        part file="m-00001-of-00002.gguf" sha256="aa"
        part file="m-00002-of-00002.gguf"
        template repo="org/t" revision="def" file="chat_template.jinja"
    }
}
"#;
        assert_eq!(
            source(split),
            ModelSource::HuggingFace {
                repo: "org/r".into(),
                revision: "abc".into(),
                file: "m-00001-of-00002.gguf".into(),
                sha256: Some("aa".into()),
                parts: vec![
                    ModelPart {
                        file: "m-00001-of-00002.gguf".into(),
                        sha256: Some("aa".into()),
                    },
                    ModelPart {
                        file: "m-00002-of-00002.gguf".into(),
                        sha256: None,
                    },
                ],
                template: Some(Box::new(ModelTemplate {
                    repo: "org/t".into(),
                    revision: "def".into(),
                    file: "chat_template.jinja".into(),
                    sha256: None,
                })),
            }
        );
        let err = kdl(r#"source "no-such-preset""#).unwrap_err();
        assert!(err.contains("unknown model `no-such-preset`"), "{err}");

        let experts = |text: &str| kdl(text).unwrap().experts;
        assert_eq!(experts(r#"experts "resident""#), ExpertPlacement::Resident);
        assert_eq!(
            experts(r#"experts { tiered ram_bytes=123; }"#),
            tiers(123, 0, 4)
        );
        assert_eq!(
            experts(r#"experts { host layers=4; }"#),
            ExpertPlacement::Host { layers: Some(4) }
        );
        assert_eq!(
            experts("experts {\n    host\n}"),
            ExpertPlacement::Host { layers: None }
        );

        let drafter = |text: &str| kdl(text).unwrap().drafter;
        assert_eq!(
            drafter(r#"drafter "In-Trunk""#),
            Some(DrafterSource::InTrunk)
        );
        assert_eq!(
            drafter(r#"drafter "gemma4-e2b-mtp-f16""#),
            Some(DrafterSource::File(
                ModelSource::preset("gemma4-e2b-mtp-f16").unwrap().source()
            ))
        );
        assert_eq!(
            drafter(r#"drafter file="/d.gguf""#),
            Some(DrafterSource::File(ModelSource::File("/d.gguf".into())))
        );
    }

    #[test]
    fn an_unknown_key_is_named() {
        for (text, key) in [
            (r#"sourc "qwen3-0.6b-q8_0""#, "sourc"),
            ("batching max_seqs=8", "max_seqs"),
            (r#"experts { tiered ram="4g"; }"#, "ram"),
            (r#"source { checkpoint repo="a/b" rev="c"; }"#, "rev"),
            ("on_download_progress #true", "on_download_progress"),
        ] {
            let err = kdl(text).unwrap_err();
            assert!(
                err.contains(&format!("unknown field `{key}`")),
                "{text}: {err}"
            );
        }
        let err = kdl(r#"device "gpu""#).unwrap_err();
        assert!(err.contains("unknown local device `gpu`"), "{err}");
    }

    #[test]
    fn a_size_takes_an_integer_or_a_suffix() {
        let ram = |text: &str| kdl(text).map(|c| c.engram.ram_bytes);
        assert_eq!(ram("engram ram_bytes=1048576"), Ok(1 << 20));
        assert_eq!(ram(r#"engram ram_bytes="1m""#), Ok(1 << 20));
        assert_eq!(ram(r#"engram ram_bytes="3G""#), Ok(3 << 30));
        let err = ram(r#"engram ram_bytes="1t""#).unwrap_err();
        assert!(err.contains("expected a byte count"), "{err}");
    }

    #[test]
    fn the_example_test_config_parses() {
        let config: crate::test_config::TestConfig =
            crate::config::load_kdl_str(include_str!("../../../cuca-test.example.kdl")).unwrap();
        assert_eq!(
            config.local_model().source,
            ModelSource::preset("qwen3-0.6b-q8_0").unwrap().source()
        );
        assert!(config.local_has("source"));
        assert_eq!(config.local_devices(), None);

        let example: LocalModelConfig =
            crate::config::load_kdl_str(include_str!("../../../examples/configs/local_model.kdl"))
                .unwrap();
        assert_eq!(
            example.source,
            ModelSource::preset("qwen3-0.6b-q8_0").unwrap().source()
        );
    }

    /// The rules that need a GPU device. With the Vulkan backend compiled
    /// out, every one of them reports the missing feature instead.
    #[test]
    fn validate_enforces_the_gpu_rules() {
        let vulkan = LocalDevice::Vulkan(GpuAdapter::Default);
        #[cfg(not(feature = "provider-local-vulkan"))]
        {
            let feature = "`provider-local-vulkan`";
            assert_rejected(&config_with(|c| c.device = vulkan), feature);
            #[cfg(feature = "provider-local-drafters")]
            assert_rejected(
                &config_with(|c| {
                    c.device = vulkan;
                    c.drafter = Some(DrafterSource::InTrunk);
                }),
                feature,
            );
            assert_rejected(
                &config_with(|c| {
                    c.device = vulkan;
                    c.shards = vec![vulkan];
                }),
                feature,
            );
            assert_rejected(
                &config_with(|c| {
                    c.device = vulkan;
                    c.gpu_layers = Some(4);
                }),
                feature,
            );
        }
        #[cfg(feature = "provider-local-vulkan")]
        {
            // Tensor parallelism: a device may repeat.
            fn split(edit: impl FnOnce(&mut LocalModelConfig)) -> LocalModelConfig {
                let vulkan = LocalDevice::Vulkan(GpuAdapter::Default);
                config_with(|c| {
                    c.device = vulkan;
                    c.shards = vec![vulkan];
                    edit(c);
                })
            }
            assert!(validate(&split(|_| {})).is_ok());
            let two = config_with(|c| {
                c.device = vulkan;
                c.shards = vec![vulkan, LocalDevice::Vulkan(GpuAdapter::Discrete(1))];
            });
            assert!(validate(&two).is_ok());
            #[cfg(feature = "provider-local-drafters")]
            assert_rejected(
                &split(|c| c.drafter = Some(DrafterSource::InTrunk)),
                "drafter",
            );
            assert_rejected(
                &split(|c| c.experts = tiers(0, 1 << 30, 4)),
                "tiered experts",
            );
            assert_rejected(
                &split(|c| c.experts = ExpertPlacement::Host { layers: None }),
                "host experts",
            );
            // The in-trunk head runs on a GPU too (the model decides).
            #[cfg(feature = "provider-local-drafters")]
            assert!(
                validate(&config_with(|c| {
                    c.device = vulkan;
                    c.drafter = Some(DrafterSource::InTrunk);
                }))
                .is_ok()
            );
            // Layer offload.
            fn offload(edit: impl FnOnce(&mut LocalModelConfig)) -> LocalModelConfig {
                config_with(|c| {
                    c.device = LocalDevice::Vulkan(GpuAdapter::Default);
                    c.gpu_layers = Some(4);
                    edit(c);
                })
            }
            assert!(validate(&offload(|_| {})).is_ok());
            assert!(validate(&offload(|c| c.gpu_layers = Some(0))).is_ok());
            assert_rejected(
                &offload(|c| c.shards = vec![vulkan]),
                "gpu_layers cannot be combined with tensor parallelism",
            );
            #[cfg(feature = "provider-local-drafters")]
            assert_rejected(
                &offload(|c| {
                    c.drafter = Some(DrafterSource::File(ModelSource::File("d.gguf".into())));
                }),
                "gpu_layers cannot be combined with a `drafter`",
            );
            // Host experts need a GPU; tiered ones a device budget.
            let experts = |experts| {
                config_with(|c| {
                    c.device = vulkan;
                    c.experts = experts;
                })
            };
            assert!(validate(&experts(ExpertPlacement::Host { layers: None })).is_ok());
            assert!(validate(&experts(tiers(0, 1 << 30, 4))).is_ok());
            // A RAM tier alone is host-tiered: the CPU computes the experts.
            assert!(validate(&experts(tiers(1 << 30, 0, 4))).is_ok());
            assert_rejected(
                &experts(tiers(0, 0, 4)),
                "set device_bytes (a device tier) or ram_bytes (host-tiered",
            );
        }
        // Different backends do not mix (when both are compiled in).
        #[cfg(all(feature = "provider-local-vulkan", feature = "provider-local-metal"))]
        assert_rejected(
            &config_with(|c| {
                c.device = vulkan;
                c.shards = vec![LocalDevice::Metal(GpuAdapter::Default)];
            }),
            "same GPU backend",
        );
    }

    #[test]
    fn a_model_source_converts_to_a_file_drafter() {
        let source = ModelSource::File("drafter.gguf".into());
        assert_eq!(
            DrafterSource::from(source.clone()),
            DrafterSource::File(source)
        );
    }

    /// A GPU backend that cannot find its adapter panics during setup; the
    /// caller must get that message, not an opaque "thread exited".
    #[tokio::test]
    async fn start_reports_a_panic_during_load() {
        let err = LocalModel::start(Arc::default(), |_| panic!("no Vulkan adapter found"))
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("local engine failed to initialize: no Vulkan adapter found"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn load_reports_a_missing_model_file() {
        let config = LocalModelConfig {
            source: ModelSource::File(PathBuf::from("definitely/not/here.gguf")),
            ..Default::default()
        };
        let err = LocalModel::load(config).await.unwrap_err();
        assert!(matches!(&err, CucaError::Io { message } if message.contains("does not exist")));
    }

    #[tokio::test]
    async fn load_reports_a_file_that_is_not_gguf() {
        let path = std::env::temp_dir().join(format!("cuca-not-gguf-{}.gguf", std::process::id()));
        std::fs::write(&path, b"this is not a GGUF file").unwrap();
        let config = LocalModelConfig {
            source: ModelSource::File(path.clone()),
            ..Default::default()
        };
        let err = LocalModel::load(config).await.unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(
            matches!(&err, CucaError::Provider { message, .. } if message.contains("not a supported GGUF file")),
            "{err}"
        );
    }

    #[test]
    fn a_local_client_without_a_model_does_not_build() {
        // `build` refuses `Local` without a model; `dispatch_local` repeats
        // the check with the same message.
        let err = CucaClient::builder()
            .with_provider(ProviderEndpoint::Local)
            .build()
            .err()
            .expect("Local without a model must not build");
        assert!(matches!(&err, CucaError::Config(m) if m == MODEL_REQUIRED));
    }

    /// The tiny vocabulary has a reasoning channel and the Gemma 4 tool
    /// syntax; its template never reads `enable_thinking`, so reasoning cannot
    /// be switched off.
    #[tokio::test]
    async fn capabilities_follow_the_format_and_the_template() {
        let file = write_tiny_model();
        let model = tiny_model(&file, 32).await;
        let caps = model.capabilities();
        assert!(caps.reasoning && caps.tools);
        assert!(!caps.can_disable_thinking);
        assert!(
            ChatTemplate::new(
                "{% if enable_thinking %}x{% endif %}".to_string(),
                String::new(),
                String::new()
            )
            .unwrap()
            .reads_enable_thinking()
        );
    }

    #[tokio::test]
    async fn local_requests_stream_blocks_and_report_usage() {
        // A model of 96 positions: the prompt spans two full K/V blocks.
        let file = write_spec(&TinySpec {
            context: 96,
            ..TinySpec::llama()
        });
        let client = local_client(tiny_model(&file, 96).await);
        let message = "abcdefg".repeat(6);

        let request = UnifiedRequest::new("ignored")
            .add_user_message(message.clone())
            .set_temperature(0.0)
            .set_max_tokens(5);
        let (mut stream, response) = client.generate_stream_with_response(request).await.unwrap();
        while let Some(item) = stream.next().await {
            // Random weights may emit a malformed tool call, a parse error
            // item that does not end the stream.
            let _ = item;
        }
        let response = response.take().expect("terminal response");
        let usage = response.usage.expect("local engine reports usage");
        // `<bos>` + 42 letters.
        assert_eq!(usage.prompt_tokens, 43);
        assert!(usage.completion_tokens <= 5);
        assert_eq!(usage.reasoning_tokens, None);
        assert_eq!(response.provider, ProviderEndpoint::Local);
        let cache = response.prompt_cache_usage.expect("prefix reuse reported");
        assert_eq!((cache.read_tokens, cache.write_tokens), (0, 43));

        // The same prompt again reuses its full blocks below the last token:
        // 32 of 43 positions (the trailing 11 are recomputed).
        let request = UnifiedRequest::new("ignored")
            .add_user_message(message)
            .set_temperature(0.0)
            .set_max_tokens(2);
        let (mut stream, response) = client.generate_stream_with_response(request).await.unwrap();
        while stream.next().await.is_some() {}
        let cache = response.take().unwrap().prompt_cache_usage.unwrap();
        assert_eq!((cache.read_tokens, cache.write_tokens), (32, 11));
    }

    #[tokio::test]
    async fn queued_requests_all_complete_in_order() {
        let file = write_tiny_model();
        let client = Arc::new(local_client(tiny_model(&file, 32).await));
        let mut streams = Vec::new();
        for i in 0..4u32 {
            let request = UnifiedRequest::new("ignored")
                .add_user_message("abcdef")
                .set_temperature(0.0)
                .set_max_tokens(i + 1);
            streams.push(client.generate_stream_with_response(request).await.unwrap());
        }
        for (i, (mut stream, response)) in streams.into_iter().enumerate() {
            while stream.next().await.is_some() {}
            let usage = response.take().unwrap().usage.unwrap();
            assert!(usage.completion_tokens as usize <= i + 1);
        }
    }

    #[tokio::test]
    async fn invalid_requests_fail_before_queueing() {
        let file = write_tiny_model();
        let client = local_client(tiny_model(&file, 8).await);

        let err = client
            .generate_stream(
                UnifiedRequest::new("m")
                    .add_user_message("abc")
                    .set_temperature(f32::INFINITY),
            )
            .await
            .err()
            .expect("non-finite temperature");
        assert!(matches!(&err, CucaError::Config(m) if m.contains("temperature")));

        for p in [0.0, -0.5, 1.5, f32::NAN] {
            let err = client
                .generate_stream(
                    UnifiedRequest::new("m")
                        .add_user_message("abc")
                        .set_top_p(p),
                )
                .await
                .err()
                .expect("invalid top_p");
            assert!(
                matches!(&err, CucaError::Config(m) if m.contains("top_p")),
                "{err:?}"
            );
        }

        // `<bos>` + 7 letters fills the 8-position context.
        let err = client
            .generate_stream(UnifiedRequest::new("m").add_user_message("abcdefg"))
            .await
            .err()
            .expect("prompt fills the context");
        assert!(
            matches!(&err, CucaError::Provider { message, .. } if message.contains("context_length is 8")),
            "{err}"
        );
    }

    #[tokio::test]
    async fn dropping_the_stream_leaves_the_engine_usable() {
        let file = write_tiny_model();
        let client = local_client(tiny_model(&file, 32).await);
        for _ in 0..3 {
            let request = UnifiedRequest::new("m")
                .add_user_message("abcd")
                .set_temperature(0.0)
                .set_max_tokens(20);
            drop(client.generate_stream(request).await.unwrap());
        }
        let request = UnifiedRequest::new("m")
            .add_user_message("abcd")
            .set_temperature(0.0)
            .set_max_tokens(2);
        let mut stream = client.generate_stream(request).await.unwrap();
        while let Some(item) = stream.next().await {
            let _ = item;
        }
    }

    /// The reply text of a generation, and what the engine reported, once it
    /// ended.
    #[cfg(feature = "provider-local-distributed")]
    async fn reply_of(mut generation: LocalGeneration) -> (String, GenerationReport) {
        let mut text = String::new();
        while let Some(item) = generation.next().await {
            if let MessageContentBlock::Text(t) = item.unwrap() {
                text.push_str(&t);
            }
        }
        let report = generation.report();
        (text, report)
    }

    /// A stage worker answers the frames of a coordinator and no requests:
    /// it refuses to tokenize and generate, opens only for a caller that
    /// matches it, and a model that is not a stage answers no frame.
    #[tokio::test]
    #[cfg(feature = "provider-local-distributed")]
    async fn a_stage_worker_serves_frames_and_no_requests() {
        use crate::provider::local::engine::testing::{stage_worker_at, tiny_sizing};
        use crate::provider::local::model::split::LayerRange;
        use crate::provider::local::stageframe::{Open, open_frame};

        let file = write_spec(&TinySpec {
            context: 96,
            ..TinySpec::llama()
        });
        let range = LayerRange { first: 0, end: 1 };
        let worker = tiny_local_model(file.path.clone(), 96, move |path| {
            stage_worker_at(path, 96, range, 1)
        })
        .await;
        assert!(worker.is_stage());

        let request = UnifiedRequest::new("m").add_user_message("abcd");
        let err = worker.tokenize(&request).unwrap_err();
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains("this model is a layer stage")),
            "{err}"
        );
        let err = worker
            .generate(request)
            .await
            .err()
            .expect("generate fails");
        assert!(matches!(err, CucaError::Config(_)), "{err}");

        let (sizing, _) = tiny_sizing(96, 1, None, None);
        let open = Open {
            fingerprint: worker.fingerprint(),
            first: 0,
            end: 1,
            context_length: 96,
            max_sequences: 1,
            kv_tokens: sizing.kv_tokens as u64,
            max_rows: sizing.max_rows as u64,
            session: 7,
            carry: CarryDtype::F32,
        };
        // The answer names the rollback the worker offers: an attention-only
        // model has no state that cannot be undone.
        let reply = worker.stage_call(open_frame(&open)).await.unwrap();
        assert_eq!(
            crate::provider::local::stageframe::decode_open_reply(&reply.frame).unwrap(),
            usize::MAX
        );
        let err = worker
            .stage_call(open_frame(&Open { end: 2, ..open }))
            .await
            .unwrap_err();
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains("this stage holds layers 0..1")),
            "{err}"
        );

        let plain = tiny_model(&file, 96).await;
        assert!(!plain.is_stage());
        let err = plain.stage_call(open_frame(&open)).await.unwrap_err();
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains("not a layer stage")),
            "{err}"
        );
    }

    /// A prefix one local model exports and another imports is read from the
    /// second one's store, and the reply is what a model that prefilled the
    /// prompt itself gives.
    #[tokio::test]
    #[cfg(feature = "provider-local-distributed")]
    async fn a_prefix_moves_between_two_local_models() {
        let file = write_spec(&TinySpec {
            context: 128,
            ..TinySpec::llama()
        });
        let request = || {
            UnifiedRequest::new("m")
                .add_user_message("abcdefg".repeat(15))
                .set_temperature(0.0)
                .set_max_tokens(6)
        };
        let p = tiny_local_model(file.path.clone(), 128, |path| {
            engine_at(path, 128).with_exports(2)
        })
        .await;
        let d = tiny_model(&file, 128).await;
        let fresh = tiny_model(&file, 128).await;
        let (want, _) = reply_of(fresh.generate(request()).await.unwrap()).await;

        let prompt = d.tokenize(&request()).unwrap();
        let ids = prompt.ids().to_vec();
        assert!(d.imports_kv());
        let have = d.kv_hit(ids.clone()).await.unwrap();
        assert_eq!(have, 0);

        // A model that does not export refuses; so does a stale range.
        let err = d.kv_export(ids.clone(), 0).await.unwrap_err();
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains("kv_export")),
            "{err}"
        );
        let err = p.kv_export(ids.clone(), 8).await.unwrap_err();
        assert!(err.to_string().contains("nothing to export"), "{err}");

        let mut export = p.kv_export(ids.clone(), have).await.unwrap();
        let (from, to) = export.range();
        assert_eq!((from, to), (0, 96));
        let mut import = d.kv_import(ids.clone(), from, to).await.unwrap();
        let (mut frames, mut filed) = (0, false);
        while let Some(frame) = export.next_frame().await {
            filed = import.write_frame(&frame.unwrap()).await.unwrap();
            frames += 1;
        }
        assert!(filed, "the end frame filed the prefix");
        assert_eq!(frames, 3, "a header, one rows frame, the end");
        assert!(export.next_frame().await.is_none());
        assert!(import.write_frame(&kvframe::end_frame()).await.is_err());
        assert_eq!(d.kv_hit(ids.clone()).await.unwrap(), to);

        let generation = d.generate_tokens(request(), prompt).await.unwrap();
        let (got, report) = reply_of(generation).await;
        assert_eq!(
            report.prompt_cache.map(|c| c.read_tokens),
            Some(to as u32),
            "the imported prefix was read"
        );
        assert_eq!(got, want);

        // A header of another model or range, and a frame before the header,
        // are refused; a refused import is over.
        let d2 = tiny_model(&file, 128).await;
        let header = |fingerprint: u64, to: usize| {
            kvframe::header_frame(&kvframe::Header {
                version: wire::WIRE_VERSION,
                fingerprint,
                from: 0,
                to,
                chunk: 256,
                snapshot: false,
            })
        };
        let mut import = d2.kv_import(ids.clone(), 0, 96).await.unwrap();
        let err = import
            .write_frame(&header(d2.fingerprint() ^ 1, 96))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("not the same file"), "{err}");
        assert!(
            import
                .write_frame(&header(d2.fingerprint(), 96))
                .await
                .is_err()
        );
        let mut import = d2.kv_import(ids.clone(), 0, 96).await.unwrap();
        let err = import
            .write_frame(&header(d2.fingerprint(), 64))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("exports 0..64"), "{err}");
        let mut import = d2.kv_import(ids.clone(), 0, 96).await.unwrap();
        let err = import.write_frame(&kvframe::end_frame()).await.unwrap_err();
        assert!(err.to_string().contains("before the header"), "{err}");
        // A refused or finished import gives its blocks back at once; so
        // does a dropped one.
        let import = d2.kv_import(ids, 0, 96).await.unwrap();
        drop(import);
        let mut used = u64::MAX;
        for _ in 0..200 {
            // A call takes the engine through a turn, which collects what
            // was dropped and publishes the gauges.
            d2.kv_hit(vec![9, 9]).await.unwrap();
            used = d2.serving_stats().used_blocks as u64;
            if used == 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(used, 0, "the imports gave their blocks back");
    }
}

/// What a build without a part does when a configuration selects it.
#[cfg(all(
    test,
    not(all(
        feature = "provider-local-download",
        feature = "provider-local-convert",
        feature = "provider-local-drafters",
        feature = "provider-local-distributed",
        feature = "provider-local-qwen4"
    ))
))]
mod feature_tests {
    use super::*;

    /// A fresh directory path under the temp directory (not created).
    #[cfg(not(all(
        feature = "provider-local-download",
        feature = "provider-local-convert",
        feature = "provider-local-qwen4"
    )))]
    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cuca-feature-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// `LocalModel::load(config)` fails with the configuration error that
    /// names `feature`.
    async fn refused(config: LocalModelConfig, feature: &str) {
        let err = LocalModel::load(config).await.unwrap_err();
        let needle = format!("requires the `{feature}` cargo feature");
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains(&needle)),
            "{needle}: {err}"
        );
    }

    #[cfg(not(feature = "provider-local-download"))]
    #[tokio::test]
    async fn a_download_is_refused_by_name() {
        let cache = temp_dir("download");
        let config = LocalModelConfig {
            source: ModelSource::hugging_face("o/r", "rev", "m.gguf"),
            cache_dir: Some(cache.clone()),
            ..LocalModelConfig::default()
        };
        refused(config, "provider-local-download").await;
        let _ = std::fs::remove_dir_all(cache);
    }

    /// A Hugging Face file already in the cache is served as it is: only a
    /// fetch needs the network.
    #[cfg(not(feature = "provider-local-download"))]
    #[tokio::test]
    async fn a_cached_hub_file_loads_without_downloads() {
        use tokio_stream::StreamExt;

        use crate::provider::local::gguf::Value;
        use crate::provider::local::model::tiny::{TinyOptions, write_tiny_model_with_meta};

        let pieces = [
            "<pad>",
            "<eos>",
            "<bos>",
            "<turn|>",
            "<|tool_response>",
            "<|channel>",
            "<channel|>",
            "<|tool_call>",
            "<tool_call|>",
            "a",
            "b",
            "c",
            "d",
            "e",
            "f",
            "g",
        ];
        let types = (0..pieces.len())
            .map(|i| Value::I32(if i < 9 { 3 } else { 1 }))
            .collect();
        let pieces = pieces
            .into_iter()
            .map(|s| Value::String(s.to_string()))
            .collect();
        let meta = [
            ("tokenizer.ggml.model", Value::String("gemma4".into())),
            ("tokenizer.ggml.tokens", Value::Array(pieces)),
            ("tokenizer.ggml.token_type", Value::Array(types)),
            ("tokenizer.ggml.merges", Value::Array(Vec::new())),
            ("tokenizer.ggml.bos_token_id", Value::U32(2)),
            ("tokenizer.ggml.eos_token_id", Value::U32(1)),
            (
                "tokenizer.chat_template",
                Value::String("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
            ),
        ]
        .map(|(key, value)| (key.to_string(), value));
        let tiny = write_tiny_model_with_meta(TinyOptions::default(), &meta);
        let cache = temp_dir("cached");
        let path = cache::cached_path(&cache, "o/r", "rev", "m.gguf").unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::copy(&tiny.path, &path).unwrap();

        let config = LocalModelConfig {
            source: ModelSource::hugging_face("o/r", "rev", "m.gguf"),
            cache_dir: Some(cache.clone()),
            context_length: Some(32),
            ..LocalModelConfig::default()
        };
        let model = LocalModel::load(config).await.unwrap();
        let client = CucaClient::builder()
            .with_provider(ProviderEndpoint::Local)
            .with_local_model(model)
            .build()
            .unwrap();
        let request = UnifiedRequest::new("m")
            .add_user_message("abc")
            .set_temperature(0.0)
            .set_max_tokens(3);
        let (mut stream, response) = client.generate_stream_with_response(request).await.unwrap();
        while stream.next().await.is_some() {}
        let usage = response.take().unwrap().usage.unwrap();
        assert!(usage.completion_tokens >= 1, "{usage:?}");
        let _ = std::fs::remove_dir_all(cache);
    }

    #[cfg(not(feature = "provider-local-convert"))]
    #[tokio::test]
    async fn a_checkpoint_source_is_refused_by_name() {
        let dir = temp_dir("checkpoint");
        std::fs::create_dir_all(&dir).unwrap();
        let config = LocalModelConfig {
            source: ModelSource::Dir(dir.clone()),
            cache_dir: Some(dir.join("cache")),
            ..LocalModelConfig::default()
        };
        refused(config, "provider-local-convert").await;
        assert!(!dir.join("cache").exists(), "nothing was cached");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[cfg(not(feature = "provider-local-drafters"))]
    #[tokio::test]
    async fn a_drafter_is_refused_by_name() {
        let config = LocalModelConfig {
            drafter: Some(DrafterSource::InTrunk),
            ..LocalModelConfig::default()
        };
        refused(config, "provider-local-drafters").await;
    }

    #[cfg(not(feature = "provider-local-distributed"))]
    #[tokio::test]
    async fn stages_and_kv_export_are_refused_by_name() {
        let configs = [
            LocalModelConfig {
                kv_export: Some(KvExportConfig::default()),
                ..LocalModelConfig::default()
            },
            LocalModelConfig {
                stage: Some(StageRange {
                    first: 0,
                    layers: 1,
                }),
                ..LocalModelConfig::default()
            },
            LocalModelConfig {
                remote_stages: vec![RemoteStage {
                    url: "http://127.0.0.1:1".into(),
                    layers: 1,
                    ..RemoteStage::default()
                }],
                ..LocalModelConfig::default()
            },
        ];
        for config in configs {
            refused(config, "provider-local-distributed").await;
        }
    }

    #[cfg(not(feature = "provider-local-qwen4"))]
    #[tokio::test]
    async fn a_preset_of_a_compiled_out_family_is_refused_before_any_download() {
        let cache = temp_dir("preset");
        let config = LocalModelConfig {
            source: ModelSource::preset("qwen4-35b-a3b-q4_k_m")
                .unwrap()
                .source(),
            cache_dir: Some(cache.clone()),
            ..LocalModelConfig::default()
        };
        refused(config, "provider-local-qwen4").await;
        assert!(!cache.exists(), "nothing was written");
    }
}

#[cfg(test)]
mod distributed_config_tests {
    use super::*;

    fn parse(text: &str) -> LocalModelConfig {
        crate::config::load_kdl_str(text).unwrap()
    }

    #[cfg(feature = "provider-local-distributed")]
    fn rejected(config: &LocalModelConfig, needle: &str) {
        let err = validate_kv_export(config)
            .and_then(|()| validate_stages(config))
            .unwrap_err();
        assert!(
            matches!(&err, CucaError::Config(m) if m.contains(needle)),
            "{needle}: {err}"
        );
    }

    fn stage(url: &str, layers: usize) -> RemoteStage {
        RemoteStage {
            url: url.into(),
            layers,
            ..RemoteStage::default()
        }
    }

    #[test]
    fn kv_export_parses_with_properties_and_bare() {
        assert!(parse("source \"qwen3-0.6b-q8_0\"\n").kv_export.is_none());
        let bare = parse("source \"qwen3-0.6b-q8_0\"\nkv_export\n");
        assert_eq!(bare.kv_export.unwrap().max_exports, 2);
        let set = parse("source \"qwen3-0.6b-q8_0\"\nkv_export max_exports=5\n");
        assert_eq!(set.kv_export.unwrap().max_exports, 5);
        #[cfg(feature = "provider-local-distributed")]
        assert!(validate(&set).is_ok());
    }

    #[test]
    #[cfg(feature = "provider-local-distributed")]
    fn kv_export_bounds_and_tensor_parallelism_are_rejected() {
        for n in [0, 17] {
            let c = LocalModelConfig {
                kv_export: Some(KvExportConfig { max_exports: n }),
                ..LocalModelConfig::default()
            };
            rejected(
                &c,
                &format!("kv_export.max_exports must be in 1..=16, got {n}"),
            );
        }
        let c = LocalModelConfig {
            kv_export: Some(KvExportConfig::default()),
            shards: vec![LocalDevice::Cpu],
            ..LocalModelConfig::default()
        };
        rejected(
            &c,
            "K/V transfer cannot be combined with tensor parallelism (`shards`)",
        );
        // Reported ahead of the device rules of `shards`.
        assert!(matches!(
            validate(&c),
            Err(CucaError::Config(m)) if m.contains("K/V transfer")
        ));
    }

    #[test]
    fn stage_keys_parse_and_repeated_remote_stages_keep_their_order() {
        let c = parse(
            "source \"qwen3-0.6b-q8_0\"\n\
             remote_stage url=\"http://box-a:8000\" layers=14\n\
             remote_stage url=\"https://box-b:8000\" layers=7 model=\"m\" api_key=\"k\" timeout=\"30s\" carry=\"bf16\"\n\
             remote_stage url=\"http://box-c:8000\" layers=2 carry=\"f16\"\n\
             remote_stage url=\"http://box-d:8000\" layers=2 carry=\"f32\"\n",
        );
        assert_eq!(c.remote_stages.len(), 4);
        assert_eq!(c.remote_stages[0].url, "http://box-a:8000");
        assert_eq!(c.remote_stages[0].layers, 14);
        assert_eq!(c.remote_stages[0].timeout, Duration::from_secs(600));
        assert_eq!(c.remote_stages[0].model, None);
        assert_eq!(c.remote_stages[1].url, "https://box-b:8000");
        assert_eq!(c.remote_stages[1].model.as_deref(), Some("m"));
        assert_eq!(c.remote_stages[1].api_key.as_deref(), Some("k"));
        assert_eq!(c.remote_stages[1].timeout, Duration::from_secs(30));
        // The default is the bit-exact type, and each stage has its own.
        let carries: Vec<_> = c.remote_stages.iter().map(|s| s.carry).collect();
        assert_eq!(
            carries,
            [
                CarryDtype::F32,
                CarryDtype::Bf16,
                CarryDtype::F16,
                CarryDtype::F32
            ]
        );
        assert_eq!(RemoteStage::default().carry, CarryDtype::F32);
        for bad in ["f64", "BF16", "int8", ""] {
            let text = format!(
                "source \"qwen3-0.6b-q8_0\"\nremote_stage url=\"http://a:1\" layers=3 carry=\"{bad}\"\n"
            );
            let e = crate::config::load_kdl_str::<LocalModelConfig>(&text).unwrap_err();
            assert!(
                e.to_string().contains("carry") || e.to_string().contains("variant"),
                "{bad}: {e}"
            );
        }
        // The key belongs to `remote_stage` alone; the stage keys stay strict.
        let e = crate::config::load_kdl_str::<LocalModelConfig>(
            "source \"qwen3-0.6b-q8_0\"\nstage first=0 layers=3 carry=\"bf16\"\n",
        )
        .unwrap_err();
        assert!(e.to_string().contains("carry"), "{e}");
        #[cfg(feature = "provider-local-distributed")]
        validate_stages(&c).unwrap();

        let one = parse("source \"qwen3-0.6b-q8_0\"\nremote_stage url=\"http://a:1\" layers=3\n");
        assert_eq!(one.remote_stages.len(), 1);

        let worker = parse("source \"qwen3-0.6b-q8_0\"\nstage first=0 layers=14\n");
        assert_eq!(
            worker.stage,
            Some(StageRange {
                first: 0,
                layers: 14
            })
        );
        #[cfg(feature = "provider-local-distributed")]
        validate_stages(&worker).unwrap();
        assert!(parse("source \"qwen3-0.6b-q8_0\"\n").stage.is_none());
    }

    #[test]
    fn the_remote_stage_debug_output_hides_the_api_key() {
        let c = LocalModelConfig {
            remote_stages: vec![RemoteStage {
                api_key: Some("secret-key".into()),
                ..stage("http://a:1", 2)
            }],
            ..LocalModelConfig::default()
        };
        let text = format!("{c:?}");
        assert!(!text.contains("secret-key"), "{text}");
        assert!(text.contains("<redacted>"), "{text}");
    }

    #[test]
    #[cfg(feature = "provider-local-distributed")]
    fn invalid_stage_combinations_are_rejected_with_their_messages() {
        let worker = || StageRange {
            first: 0,
            layers: 4,
        };
        let remote = || vec![stage("http://a:1", 4)];
        let base = LocalModelConfig::default;

        rejected(
            &LocalModelConfig {
                stage: Some(worker()),
                remote_stages: remote(),
                ..base()
            },
            "a model is either a stage worker (`stage`) or the last stage (`remote_stage`), not both",
        );
        rejected(
            &LocalModelConfig {
                stage: Some(worker()),
                shards: vec![LocalDevice::Cpu],
                ..base()
            },
            "layer stages cannot be combined with tensor parallelism (`shards`)",
        );
        rejected(
            &LocalModelConfig {
                remote_stages: remote(),
                gpu_layers: Some(3),
                ..base()
            },
            "layer stages cannot be combined with `gpu_layers`",
        );
        rejected(
            &LocalModelConfig {
                stage: Some(worker()),
                kv_export: Some(KvExportConfig::default()),
                ..base()
            },
            "layer stages cannot be combined with `kv_export`",
        );
        rejected(
            &LocalModelConfig {
                stage: Some(worker()),
                drafter: Some(DrafterSource::InTrunk),
                ..base()
            },
            "a stage worker takes no `drafter`",
        );
        rejected(
            &LocalModelConfig {
                remote_stages: (0..17)
                    .map(|i| stage(&format!("http://h{i}:1"), 1))
                    .collect(),
                ..base()
            },
            "at most 16 remote stages",
        );
        rejected(
            &LocalModelConfig {
                remote_stages: vec![stage("http://a:1", 0)],
                ..base()
            },
            "remote_stage.layers must be at least 1",
        );
        rejected(
            &LocalModelConfig {
                remote_stages: vec![stage("box-a:8000", 2)],
                ..base()
            },
            "remote_stage `box-a:8000`: expected http://host:port or https://host:port",
        );
        for timeout in [Duration::from_millis(500), Duration::from_secs(3601)] {
            rejected(
                &LocalModelConfig {
                    remote_stages: vec![RemoteStage {
                        timeout,
                        ..stage("http://a:1", 2)
                    }],
                    ..base()
                },
                "remote_stage `http://a:1`: timeout must be between 1s and 1h",
            );
        }
        // A drafter file is fine for a coordinator here: that check needs
        // the model's architecture.
        let file = LocalModelConfig {
            remote_stages: remote(),
            drafter: Some(DrafterSource::File(ModelSource::default_model())),
            ..base()
        };
        assert!(validate_stages(&file).is_ok());
    }
}

/// The end of a model's engine thread: what dropping the last clone, or a
/// load that is cancelled, waits for (see [`lifecycle`]).
#[cfg(test)]
mod shutdown_tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    use tokio_stream::StreamExt;

    use super::*;
    use crate::provider::local::engine::testing::tiny_local_model;
    #[cfg(feature = "provider-local-distributed")]
    use crate::provider::local::engine::testing::{Loopback, chain_engine, stage_worker};
    #[cfg(feature = "provider-local-distributed")]
    use crate::provider::local::model::chain::{StageCounters, StageTransport};
    #[cfg(feature = "provider-local-distributed")]
    use crate::provider::local::model::split::LayerRange;
    use crate::provider::local::model::tiny::{TinyModel, TinySpec, write_spec};

    /// Sets a flag, `after` a pause, when dropped: the teardown of a device.
    struct SlowDrop {
        freed: Arc<AtomicBool>,
        after: Duration,
    }

    impl Drop for SlowDrop {
        fn drop(&mut self) {
            std::thread::sleep(self.after);
            self.freed.store(true, Ordering::SeqCst);
        }
    }

    /// A stage transport that owns a [`SlowDrop`]: a chain engine holds it, so
    /// it is dropped with the engine, standing in for the GPU memory a real
    /// engine gives back then.
    #[cfg(feature = "provider-local-distributed")]
    struct DeviceLike {
        link: Box<dyn StageTransport>,
        _device: SlowDrop,
    }

    #[cfg(feature = "provider-local-distributed")]
    impl StageTransport for DeviceLike {
        fn call(&self, frame: Vec<u8>) -> Result<Vec<u8>, CucaError> {
            self.link.call(frame)
        }

        fn name(&self) -> String {
            self.link.name()
        }

        fn counters(&self) -> Arc<StageCounters> {
            self.link.counters()
        }

        fn carry(&self) -> CarryDtype {
            self.link.carry()
        }
    }

    fn llama_file() -> TinyModel {
        write_spec(&TinySpec {
            context: 32,
            ..TinySpec::llama()
        })
    }

    /// A ready model whose engine takes 300 ms to drop (`freed` is set when it
    /// has).
    #[cfg(feature = "provider-local-distributed")]
    async fn model_with_slow_teardown(file: &TinyModel, freed: &Arc<AtomicBool>) -> LocalModel {
        let freed = Arc::clone(freed);
        tiny_local_model(file.path.clone(), 32, move |path| {
            let tiny = TinyModel {
                path: path.to_path_buf(),
            };
            let range = LayerRange { first: 0, end: 2 };
            let link = DeviceLike {
                link: Box::new(Loopback::new(stage_worker(&tiny, 32, range, 1))),
                _device: SlowDrop {
                    freed,
                    after: Duration::from_millis(300),
                },
            };
            let engine = chain_engine(&tiny, 32, vec![(range, Box::new(link))], 0.0, None, 1);
            // `tiny` would delete the file on drop; the caller still owns it.
            std::mem::forget(tiny);
            engine
        })
        .await
    }

    #[tokio::test]
    #[cfg(feature = "provider-local-distributed")]
    async fn dropping_the_last_clone_waits_for_the_engine_to_drop() {
        let file = llama_file();
        let freed = Arc::new(AtomicBool::new(false));
        let model = model_with_slow_teardown(&file, &freed).await;
        let clone = model.clone();
        drop(model);
        assert!(!freed.load(Ordering::SeqCst), "a clone is left: it runs");
        let started = Instant::now();
        drop(clone);
        assert!(
            freed.load(Ordering::SeqCst),
            "the last clone returned before the engine was dropped"
        );
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// The last clone can be dropped on the engine thread (inside a call that
    /// runs there): it must not wait for itself.
    #[tokio::test]
    #[cfg(feature = "provider-local-distributed")]
    async fn the_last_clone_dropped_on_the_engine_thread_does_not_wait_for_itself() {
        let file = llama_file();
        let freed = Arc::new(AtomicBool::new(false));
        let model = model_with_slow_teardown(&file, &freed).await;
        let (took_tx, took_rx) = std::sync::mpsc::channel();
        let clone = model.clone();
        model
            .inner
            .jobs
            .send(engine::Msg::Call(Box::new(move |_| {
                let started = Instant::now();
                drop(clone);
                let _ = took_tx.send(started.elapsed());
            })))
            .await
            .unwrap();
        drop(model);
        let took = took_rx
            .recv_timeout(Duration::from_secs(30))
            .expect("the call ran");
        assert!(
            took < Duration::from_secs(2),
            "the engine thread waited for itself: {took:?}"
        );
    }

    /// The reply of a request the model was dropped on is still delivered (the
    /// engine finishes what it was given before it ends).
    #[tokio::test]
    async fn dropping_the_model_before_the_reply_is_read_keeps_the_reply() {
        let file = llama_file();
        let model = tiny_local_model(file.path.clone(), 32, move |path| {
            crate::provider::local::engine::testing::engine_at(path, 32)
        })
        .await;
        let request = UnifiedRequest::new("m")
            .add_user_message("abcd")
            .set_temperature(0.0)
            .set_max_tokens(8);
        let mut generation = model.generate(request).await.unwrap();
        let started = Instant::now();
        drop(model);
        assert!(started.elapsed() < Duration::from_secs(5));
        let mut blocks = 0;
        while let Some(item) = generation.next().await {
            item.unwrap();
            blocks += 1;
        }
        assert!(blocks > 0, "the reply arrived");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// `shutdown` ends the engine with handles left and a reply nobody reads,
    /// and the device is dropped by the time it returns.
    #[tokio::test]
    #[cfg(feature = "provider-local-distributed")]
    async fn shutdown_stops_the_engine_while_clones_and_streams_are_alive() {
        let file = llama_file();
        let freed = Arc::new(AtomicBool::new(false));
        let model = model_with_slow_teardown(&file, &freed).await;
        let held = model.clone();
        let request = UnifiedRequest::new("m")
            .add_user_message("abcd")
            .set_temperature(0.0)
            .set_max_tokens(2000);
        let generation = model.generate(request).await.unwrap();
        let started = Instant::now();
        assert!(model.shutdown().await, "the engine did not stop in time");
        assert!(
            freed.load(Ordering::SeqCst),
            "shutdown returned before the engine was dropped"
        );
        assert!(started.elapsed() < Duration::from_secs(5));
        // later calls fail as on an engine that has shut down
        let err = held
            .generate(UnifiedRequest::new("m").add_user_message("abcd"))
            .await
            .map(|_| ())
            .unwrap_err();
        assert!(err.to_string().contains("shut down"), "{err}");
        drop(generation);
        // and dropping the clones afterwards does not wait
        let started = Instant::now();
        drop(model);
        drop(held);
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    /// A load whose caller goes away after the device was opened waits for the
    /// engine thread to drop what it built.
    #[tokio::test]
    async fn a_load_cancelled_while_the_device_opens_waits_for_the_thread() {
        let freed = Arc::new(AtomicBool::new(false));
        let device = Arc::clone(&freed);
        let (began_tx, began_rx) = oneshot::channel::<()>();
        let mut start = Box::pin(LocalModel::start(Arc::default(), move |life| {
            assert!(life.proceed(true));
            let _ = began_tx.send(());
            let _device = SlowDrop {
                freed: device,
                after: Duration::from_millis(300),
            };
            std::thread::sleep(Duration::from_millis(150)); // opening the device
            Err(CucaError::provider(ProviderEndpoint::Local, "unused"))
        }));
        tokio::select! {
            loaded = &mut start => panic!("the load ended first: {loaded:?}"),
            began = began_rx => began.unwrap(),
        }
        let started = Instant::now();
        drop(start);
        assert!(
            freed.load(Ordering::SeqCst),
            "the cancelled load returned while the device was still being dropped"
        );
        assert!(started.elapsed() >= Duration::from_millis(200));
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// A load cancelled before the device is touched (a download) is not waited
    /// for, and the thread then leaves the device alone.
    #[tokio::test]
    async fn a_load_cancelled_before_the_device_is_not_waited_for_and_stops() {
        let touched = Arc::new(AtomicBool::new(false));
        let ended = Arc::new(AtomicBool::new(false));
        let (t, e) = (Arc::clone(&touched), Arc::clone(&ended));
        let (began_tx, began_rx) = oneshot::channel::<()>();
        let mut start = Box::pin(LocalModel::start(Arc::default(), move |life| {
            let _ended = scopeguard_flag(e);
            let _ = began_tx.send(());
            std::thread::sleep(Duration::from_millis(500)); // downloading
            if life.proceed(true) {
                t.store(true, Ordering::SeqCst);
            }
            Err(CucaError::provider(ProviderEndpoint::Local, "cancelled"))
        }));
        tokio::select! {
            loaded = &mut start => panic!("the load ended first: {loaded:?}"),
            began = began_rx => began.unwrap(),
        }
        let started = Instant::now();
        drop(start);
        assert!(
            started.elapsed() < Duration::from_millis(300),
            "waited for a thread that had not touched the device: {:?}",
            started.elapsed()
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while !ended.load(Ordering::SeqCst) {
            assert!(Instant::now() < deadline, "the load thread never ended");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            !touched.load(Ordering::SeqCst),
            "the cancelled load went on to open the device"
        );
    }

    /// Sets `flag` when dropped.
    fn scopeguard_flag(flag: Arc<AtomicBool>) -> impl Drop {
        struct Set(Arc<AtomicBool>);
        impl Drop for Set {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        Set(flag)
    }

    /// A failed load is reported as before, and a ready one is not cancelled by
    /// its own guard.
    #[cfg(feature = "provider-local-distributed")]
    #[tokio::test]
    async fn a_load_that_completes_or_fails_is_not_affected() {
        let err = LocalModel::start(Arc::default(), |life| {
            assert!(life.proceed(true));
            Err(CucaError::provider(ProviderEndpoint::Local, "no such file"))
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("no such file"), "{err}");
        let file = llama_file();
        let freed = Arc::new(AtomicBool::new(false));
        let model = model_with_slow_teardown(&file, &freed).await;
        let request = UnifiedRequest::new("m")
            .add_user_message("abcd")
            .set_temperature(0.0)
            .set_max_tokens(4);
        let mut generation = model.generate(request).await.unwrap();
        while let Some(item) = generation.next().await {
            item.unwrap();
        }
        drop(model);
        assert!(freed.load(Ordering::SeqCst));
    }
}
