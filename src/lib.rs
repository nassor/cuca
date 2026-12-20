//! CUCA: Compact Universal Client for Agents.
//!
//! A zero-default async LLM client: no provider, plugin or service is
//! compiled in until its cargo feature is enabled, and a build without any
//! `provider-*` feature fails with a `compile_error!`. Requests are built as a
//! [`UnifiedRequest`], sent through [`CucaClient`], and answered as a stream of
//! content blocks.
//!
//! Two tiers sit on top of the provider layer. Plugins (`plugin-*`, module
//! [`plugins`]) run as pipeline hooks on every request. Services (`service-*`,
//! module [`services`]) are driven by direct method calls and never implement
//! [`CucaPlugin`](plugin::CucaPlugin).
//!
//! With the `server` feature, the `server` module and the `cuca` binary
//! (`cuca run`) serve the in-process local engine over an OpenAI-compatible
//! HTTP API, balance several such servers, or both, as the configuration
//! file says, and, with `server-tui`, show either live in a terminal
//! (`cuca tui`).

#![forbid(unsafe_code)]
#[cfg(not(any(
    feature = "provider-openai",
    feature = "provider-anthropic",
    feature = "provider-deepseek",
    feature = "provider-gemini",
    feature = "provider-llamacpp",
    feature = "provider-vllm",
    feature = "provider-lmstudio",
    feature = "provider-local",
)))]
compile_error!("CUCA requires one provider-* feature; enable the adapter for the backend you use.");

pub mod types;

/// Client-facing and plugin-facing error types.
pub mod error;

pub mod config;

// The unit tests of the local engine read `cuca-test.kdl` through the module
// the integration tests share; it names library items as `cuca::...`.
#[cfg(all(test, feature = "provider-local"))]
extern crate self as cuca;
#[cfg(all(test, feature = "provider-local"))]
#[path = "../tests/test_config/mod.rs"]
pub(crate) mod test_config;

pub mod request;

pub mod session;

pub mod sse;

pub mod plugin;

/// Feature-gated plugin implementations; one submodule per `plugin-*` feature.
pub mod plugins;

/// Feature-gated explicit-call capabilities; one submodule per `service-*`
/// feature. Services are driven by direct method calls and never implement
/// `CucaPlugin`.
pub mod services;

pub mod client;

/// Provider adapter layer: per-provider dispatch implementations.
pub(crate) mod provider;

#[cfg(any(
    feature = "provider-openai",
    feature = "provider-anthropic",
    feature = "provider-gemini",
    feature = "provider-deepseek",
    feature = "provider-llamacpp",
    feature = "provider-vllm",
    feature = "provider-lmstudio",
    feature = "provider-local-download",
    feature = "provider-local-distributed",
    feature = "plugin-web-search",
    feature = "plugin-mcp",
))]
pub mod tls;

#[cfg(feature = "sysmon")]
pub mod sysmon;

#[cfg(feature = "server")]
pub mod server;

/// Canonical JSON encoding for `serde_json::Value` leaves carried inside
/// postcard-encoded storage records, digest input, and the `cuca-export`
/// envelope.
#[cfg(any(
    feature = "plugin-memory",
    feature = "plugin-session-log",
    feature = "service-prompt-cache"
))]
pub(crate) mod canonical;

/// tiktoken-rs encoder resolution shared by the token-counting plugins.
#[cfg(any(feature = "plugin-memory", feature = "plugin-cost"))]
pub(crate) mod tokenize;

/// Versioned canonical `cuca-export` envelope for memory-graph and
/// local-response-cache state.
#[cfg(any(feature = "plugin-memory", feature = "service-prompt-cache"))]
pub mod export;

/// The cost ledger to OpenTelemetry bridge: a ready-made `CostObserver` that
/// records each reading to the caller's meter provider.
#[cfg(all(feature = "plugin-cost", feature = "plugin-telemetry"))]
pub mod cost_otel;

pub use crate::client::{CucaClient, CucaClientBuilder, ResponseHandle};
#[cfg(all(feature = "plugin-cost", feature = "plugin-telemetry"))]
pub use crate::cost_otel::OtelCostObserver;
pub use crate::error::{CucaError, PluginError};
#[cfg(any(feature = "plugin-memory", feature = "service-prompt-cache"))]
pub use crate::export::{
    CUCA_EXPORT_FORMAT, CUCA_EXPORT_VERSION, CucaExport, CucaExportError, CucaImportReport,
    GraphExportSection, PromptCacheExportSection,
};
#[cfg(feature = "plugin-cost")]
pub use crate::plugins::cost::{
    CostConfig, CostEntry, CostObserver, CostPlugin, CostUsage, ModelRates, PricingResolver,
    PricingTable, UnpricedModelPolicy,
};
#[cfg(feature = "plugin-guardrails")]
pub use crate::plugins::guardrails::JsonGuardrailPlugin;
#[cfg(feature = "plugin-hitl")]
pub use crate::plugins::hitl::{
    ApprovalChannel, ApprovalDecision, ApprovalRequest, HitlPlugin, OneshotApprovalChannel, Risk,
};
#[cfg(feature = "plugin-mcp")]
pub use crate::plugins::mcp::{McpPlugin, McpTransport};
#[cfg(feature = "plugin-memory")]
pub use crate::plugins::memory::{
    Budget, CompactionStrategy, CompressionAction, CompressionReport, ContextUsage,
    ContextUsageObserver, ContextWindowResolver, GRAPH_RENDER_MARKER, GraphContextConfig,
    GraphDirection, GraphImportReport, GraphNode, GraphRelationship, GraphSnapshot, MemoryConfig,
    MemoryGraph, MemoryPlugin, MergePolicy, MergeReport, Summarizer, VectorStore,
};
#[cfg(feature = "plugin-redaction")]
pub use crate::plugins::redaction::{Redacted, RedactionConfig, RedactionPlugin, RedactionRule};
#[cfg(feature = "plugin-sandbox")]
pub use crate::plugins::sandbox::{SandboxConfig, SandboxPlugin, SandboxResult};
#[cfg(feature = "plugin-session-log")]
pub use crate::plugins::session_log::{
    FileBackend, InMemoryBackend, SessionBackend, SessionLogPlugin,
};
#[cfg(feature = "plugin-skills")]
pub use crate::plugins::skills::{Skill, SkillsConfig, SkillsPlugin};
#[cfg(feature = "plugin-subagent")]
pub use crate::plugins::subagent::{
    SubagentPlugin, SubagentResult, SubagentRunner, SubagentSpec, WorktreeConfig,
};
#[cfg(feature = "plugin-telemetry")]
pub use crate::plugins::telemetry::OpenTelemetryPlugin;
#[cfg(feature = "plugin-web-search")]
pub use crate::plugins::web_search::{
    SearchResult, WebSearchConfig, WebSearchPlugin, WebSearchProvider,
};
#[cfg(feature = "provider-local")]
pub use crate::provider::local::{
    BatchingConfig, CarryDtype, ConvertConfig, DownloadProgress, DownloadProgressCallback,
    DraftStats, DraftVocab, DrafterSource, EngramCache, EngramQuant, EngramStats, ExpertHeat,
    ExpertPlacement, ExpertTierStats, ExpertTiers, GenerationReport, GpuAdapter, GpuInfo,
    KvExportConfig, LocalCapabilities, LocalDevice, LocalGeneration, LocalModel, LocalModelConfig,
    ModelPart, ModelPreset, ModelSource, ModelTemplate, PresetPart, PresetTemplate, PromptTokens,
    RemoteStage, SamplingConfig, ServingStats, StageRange, WeightQuant,
};
#[cfg(feature = "provider-local-distributed")]
pub use crate::provider::local::{
    KvExport, KvImport, MAX_STAGE_FRAME_BYTES, MAX_STAGE_STREAMS, STAGE_COMPUTE_HEADER,
    STAGE_STREAM_UPGRADE, StageReply, StageStats, StageStreamSlot,
};
pub use crate::request::{
    AgentResponseStream, PromptCacheBreakpoint, PromptCacheDirective, PromptCacheUsage,
    ThinkingConfig, ThinkingEffort, ThinkingParams, TokenUsage, UnifiedRequest, UnifiedResponse,
};
#[cfg(feature = "service-entity-extraction")]
pub use crate::services::entity_extraction::{
    CandidateEntity, CandidateRelationship, EntityExtractionCandidate, EntityExtractionModel,
    EntityExtractionReport, EntityExtractionSchema, EntityExtractor, EntityReference, EntityTable,
    PropertyColumn, PropertyType, RelationshipTable,
};
#[cfg(feature = "service-evals")]
pub use crate::services::evals::{
    Agreement, BuiltinCheck, Check, CheckKind, CheckResult, CheckSet, CheckSpec, CheckSummary,
    ClientJudge, ClientTarget, EvalCase, EvalConfig, EvalLimits, EvalReport, EvalResults,
    EvalTarget, EvalTrace, Expected, Finding, Floor, FnCheck, GateReport, Gates, Groundedness,
    GroundednessReport, Judge, JudgeModel, JudgeRates, JudgeReport, JudgeRubric, JudgeSpec,
    JudgeValidation, Label, LabelSheet, Matchup, McNemar, ModelTargetConfig, OrderReport,
    OrderTrial, Outcome, PairwiseJudge, Preference, RetrievalScores, Shot, Span, SpanKind,
    Statement, TrueRateEstimate, Verdict, check_fn,
};
#[cfg(feature = "service-speculative")]
pub use crate::services::orchestrator::{
    ClientPool, Complexity, ComplexityEvaluator, DraftValidator, JsonToolDraftValidator,
    ModelOrchestrator, SwappableModelPair, TurnExecutor,
};
#[cfg(feature = "service-prompt-cache")]
pub use crate::services::prompt_cache::{
    PromptCache, PromptCacheConfig, PromptCacheEntry, PromptCacheError, PromptCacheImportReport,
    PromptCacheSnapshot,
};
#[cfg(feature = "service-rate-limit")]
pub use crate::services::rate_limit::{
    RateLimitConfig, RateLimitError, RateLimitObserver, RateLimitPermit, RateLimitUsage,
    RateLimiter,
};
#[cfg(feature = "service-replay")]
pub use crate::services::replay::{
    ReplayCompletion, ReplayConfig, ReplayNote, ReplayTrajectory, ReplayTurn, ReplayUsage,
    SessionReplay,
};
#[cfg(feature = "service-scheduler")]
pub use crate::services::scheduler::{
    Backend, BackendClient, BackendId, BackendRegistry, BackendSpec, BucketSnapshot, CallMeta,
    CallOutcome, CallReport, CallSlot, ChangeReason, ClientFactory, Clock, CompletedCall,
    Completion, Direction, DispatchError, DispatchGate, Dispatcher, DispatcherConfig, KindTotals,
    KindTotalsEntry, Lane, LevelChange, Load, Metric, OpenGate, Priority, RunningCall, Scheduler,
    SchedulerConfig, SchedulerError, SchedulerPool, SchedulerSnapshot, SystemClock, TunerPhase,
    TunerSnapshot, WaitingCall,
};
#[cfg(feature = "service-vector-store")]
pub use crate::services::vector_store::{
    Embedder, InMemoryVectorStore, RECALL_RENDER_MARKER, RecallInjection, RetrievalReport,
    RetrievedTurn, VectorStoreConfig, VectorStoreError, VectorStoreUsage,
};
pub use crate::session::{SessionEvent, SessionRecord};
