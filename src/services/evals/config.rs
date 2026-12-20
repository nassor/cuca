//! The eval file: what `cuca eval --config evals.kdl` reads. Every field name
//! is the KDL key (`examples/configs/evals.kdl` lists them all). Relative
//! paths resolve against the working directory.

use std::path::{Path, PathBuf};

use serde::de::Error as _;
use serde::{Deserialize, Deserializer};

use super::check::BuiltinCheck;
use super::stats::Label;
use super::trace::EvalLimits;
use crate::client::CucaClient;
use crate::config::{ConfigValue, one_or_many};
use crate::error::CucaError;
use crate::types::{ProviderEndpoint, ToolDefinition};

/// A whole eval: where the traces come from, the checks and judges over
/// them, the gates and the outputs.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EvalConfig {
    /// The bounds of the run.
    pub limits: EvalLimits,
    /// Recorded traces; exactly one of this and `live`.
    pub traces: Option<TracesConfig>,
    /// The cases (JSON Lines); required with `live`.
    pub cases: Option<FileRef>,
    /// Traces made now, by sending each case to a model.
    pub live: Option<LiveConfig>,
    /// The code checks (`check "name" { <kind> }`).
    #[serde(rename = "check", deserialize_with = "one_or_many")]
    pub checks: Vec<CheckSpec>,
    /// The LLM judges (`judge "name" { ... }`).
    #[serde(rename = "judge", deserialize_with = "one_or_many")]
    pub judges: Vec<JudgeSpec>,
    /// Retrieval metrics over `retrieved` and `expected.relevant_docs`.
    pub retrieval: Option<RetrievalConfig>,
    /// The overall gate.
    pub gates: GatesConfig,
    /// What to write.
    pub output: OutputConfig,
}

/// Where recorded traces are.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TracesConfig {
    /// A JSON Lines file of traces.
    pub file: Option<PathBuf>,
    /// A session-log directory (`FileBackend`).
    pub session_dir: Option<PathBuf>,
    /// The sessions of `session_dir` to read, one trace each.
    #[serde(rename = "session", deserialize_with = "one_or_many")]
    pub sessions: Vec<String>,
}

/// A file.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileRef {
    /// Its path.
    pub file: PathBuf,
}

/// A live run: each case's input sent to a model.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveConfig {
    /// Cases in flight at once, 1 to 64.
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
    /// The model under test.
    pub model: ModelTargetConfig,
    /// The system prompt.
    #[serde(default)]
    pub system: Option<String>,
    /// The tools offered: a JSON array of tool definitions.
    #[serde(default)]
    pub tools: Option<FileRef>,
}

fn default_concurrency() -> usize {
    4
}

fn default_provider() -> String {
    "openai".to_string()
}

fn default_max_tokens() -> u32 {
    512
}

/// A model to call: the system under test, or a judge.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelTargetConfig {
    /// `openai` (default), `anthropic`, `gemini`, `deepseek`, `llamacpp`,
    /// `vllm`, `lmstudio` or `local`; the provider's cargo feature must be
    /// compiled in.
    #[serde(default = "default_provider")]
    pub provider: String,
    /// The endpoint; the provider's default when unset or empty.
    #[serde(default)]
    pub base_url: Option<String>,
    /// The API key; none when unset or empty.
    #[serde(default)]
    pub api_key: Option<String>,
    /// The model name sent with each request.
    pub name: String,
    /// Completion tokens per reply (default 512).
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    /// Sampling temperature of the system under test (default 0); a judge
    /// always runs at 0, so a judge's `model` refuses any other value.
    #[serde(default)]
    pub temperature: f32,
    /// With `provider "local"`: the `LocalModelConfig` of the in-process
    /// model (needs the `provider-local` feature).
    #[serde(default)]
    pub local: Option<ConfigValue>,
}

/// The provider a label names: [`ProviderEndpoint`]'s display names.
fn endpoint(label: &str) -> Result<ProviderEndpoint, CucaError> {
    Ok(match label {
        "openai" => ProviderEndpoint::OpenAi,
        "anthropic" => ProviderEndpoint::Anthropic,
        "gemini" => ProviderEndpoint::GoogleGemini,
        "deepseek" => ProviderEndpoint::DeepSeek,
        "llamacpp" => ProviderEndpoint::LlamaCpp,
        "vllm" => ProviderEndpoint::Vllm,
        "lmstudio" => ProviderEndpoint::LmStudio,
        "local" => ProviderEndpoint::Local,
        other => {
            return Err(CucaError::Config(format!(
                "unknown provider `{other}`; expected one of: openai, anthropic, gemini, \
                 deepseek, llamacpp, vllm, lmstudio, local"
            )));
        }
    })
}

/// Refuse a provider whose cargo feature is not compiled in, before any
/// call: otherwise every call would fail and read as a failing row.
fn require_compiled(label: &str, endpoint: &ProviderEndpoint) -> Result<(), CucaError> {
    let missing: Option<&str> = match endpoint {
        #[cfg(not(feature = "provider-openai"))]
        ProviderEndpoint::OpenAi => Some("provider-openai"),
        #[cfg(not(feature = "provider-anthropic"))]
        ProviderEndpoint::Anthropic => Some("provider-anthropic"),
        #[cfg(not(feature = "provider-gemini"))]
        ProviderEndpoint::GoogleGemini => Some("provider-gemini"),
        #[cfg(not(feature = "provider-deepseek"))]
        ProviderEndpoint::DeepSeek => Some("provider-deepseek"),
        #[cfg(not(feature = "provider-llamacpp"))]
        ProviderEndpoint::LlamaCpp => Some("provider-llamacpp"),
        #[cfg(not(feature = "provider-vllm"))]
        ProviderEndpoint::Vllm => Some("provider-vllm"),
        #[cfg(not(feature = "provider-lmstudio"))]
        ProviderEndpoint::LmStudio => Some("provider-lmstudio"),
        _ => None,
    };
    match missing {
        Some(feature) => Err(CucaError::Config(format!(
            "provider `{label}` requires the `{feature}` cargo feature"
        ))),
        None => Ok(()),
    }
}

impl ModelTargetConfig {
    /// A client for this model; `provider "local"` loads the model first.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for an unknown provider or one whose cargo
    /// feature is not compiled in, a `local` table with another provider,
    /// `provider "local"` without one or without the `provider-local`
    /// feature; the local model's load error; the builder's error.
    pub async fn client(&self) -> Result<CucaClient, CucaError> {
        let endpoint = endpoint(&self.provider)?;
        require_compiled(&self.provider, &endpoint)?;
        let is_local = endpoint == ProviderEndpoint::Local;
        let mut builder = CucaClient::builder().with_provider(endpoint);
        if let Some(url) = self.base_url.as_deref().filter(|u| !u.is_empty()) {
            builder = builder.with_base_url(url);
        }
        if let Some(key) = self.api_key.as_deref().filter(|k| !k.is_empty()) {
            builder = builder.with_api_key(key);
        }
        match (&self.local, is_local) {
            (Some(_), false) => {
                return Err(CucaError::Config(format!(
                    "model `{}`: a `local` table needs `provider \"local\"`",
                    self.name
                )));
            }
            (None, false) => {}
            #[cfg(feature = "provider-local")]
            (Some(table), true) => {
                let config = crate::provider::local::LocalModelConfig::deserialize(table.clone())
                    .map_err(|e| {
                    CucaError::Config(format!("model `{}`: local: {e}", self.name))
                })?;
                let model = crate::provider::local::LocalModel::load(config).await?;
                builder = builder.with_local_model(model);
            }
            #[cfg(feature = "provider-local")]
            (None, true) => {
                return Err(CucaError::Config(format!(
                    "model `{}`: `provider \"local\"` needs a `local` table",
                    self.name
                )));
            }
            #[cfg(not(feature = "provider-local"))]
            (_, true) => {
                return Err(CucaError::Config(
                    "`local` requires the `provider-local` cargo feature".to_string(),
                ));
            }
        }
        builder.build()
    }
}

/// One code check: `check "name" min=1.0 { <kind> }`.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckSpec {
    /// The check's name in results and gates.
    pub name: String,
    /// A pass-rate floor for this check's gate.
    pub min: Option<f64>,
    /// What it checks.
    pub kind: CheckKind,
}

/// The built-in check a `check` node names; see [`BuiltinCheck`] for each.
#[derive(Debug, Clone, PartialEq)]
pub enum CheckKind {
    /// `output_excludes "a" "b"`.
    OutputExcludes(Vec<String>),
    /// `output_contains "a" "b"`.
    OutputContains(Vec<String>),
    /// `output_not_empty`.
    OutputNotEmpty,
    /// `allowed_tools "a" "b"`.
    AllowedTools(Vec<String>),
    /// `tool_schema file="tools.json"`.
    ToolSchema {
        /// A JSON array of tool definitions.
        file: PathBuf,
    },
    /// `call_order earlier="a" later="b" same_argument="id"`.
    CallOrder {
        /// The tool that must be called first.
        earlier: String,
        /// The tool whose every call needs an earlier one.
        later: String,
        /// An argument both calls must give the same value.
        same_argument: Option<String>,
    },
    /// `max_tool_calls 6`.
    MaxToolCalls(usize),
    /// `claim_needs_call tool="t" { phrase "a"; phrase "b" }`.
    ClaimNeedsCall {
        /// The tool the claim needs.
        tool: String,
        /// The phrases that make the claim.
        phrases: Vec<String>,
    },
    /// `route_matches`.
    RouteMatches,
    /// `final_state_matches`.
    FinalStateMatches,
}

const CHECK_KINDS: &str = "output_excludes, output_contains, output_not_empty, allowed_tools, \
tool_schema, call_order, max_tool_calls, claim_needs_call, route_matches, final_state_matches";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CallOrderSpec {
    earlier: String,
    later: String,
    #[serde(default)]
    same_argument: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClaimSpec {
    tool: String,
    #[serde(rename = "phrase", deserialize_with = "one_or_many")]
    phrases: Vec<String>,
}

impl CheckKind {
    /// The kind `key` names, `None` for a key that names none.
    fn from_entry(key: &str, value: ConfigValue) -> Result<Option<Self>, String> {
        let strings = |value: ConfigValue| match value {
            ConfigValue::Object(table) if table.is_empty() => {
                Err("needs at least one value".to_string())
            }
            value => one_or_many::<_, String>(value).map_err(|e| e.to_string()),
        };
        let flag = |value: ConfigValue, kind: Self| match value {
            ConfigValue::Object(table) if table.is_empty() => Ok(kind),
            _ => Err("takes no value".to_string()),
        };
        Ok(Some(match key {
            "output_excludes" => Self::OutputExcludes(phrase_list(strings(value)?)?),
            "output_contains" => Self::OutputContains(phrase_list(strings(value)?)?),
            "allowed_tools" => Self::AllowedTools(strings(value)?),
            "output_not_empty" => flag(value, Self::OutputNotEmpty)?,
            "route_matches" => flag(value, Self::RouteMatches)?,
            "final_state_matches" => flag(value, Self::FinalStateMatches)?,
            "tool_schema" => {
                let FileRef { file } = FileRef::deserialize(value).map_err(|e| e.to_string())?;
                Self::ToolSchema { file }
            }
            "call_order" => {
                let spec = CallOrderSpec::deserialize(value).map_err(|e| e.to_string())?;
                Self::CallOrder {
                    earlier: spec.earlier,
                    later: spec.later,
                    same_argument: spec.same_argument,
                }
            }
            "max_tool_calls" => {
                Self::MaxToolCalls(usize::deserialize(value).map_err(|e| e.to_string())?)
            }
            "claim_needs_call" => {
                let spec = ClaimSpec::deserialize(value).map_err(|e| e.to_string())?;
                Self::ClaimNeedsCall {
                    tool: spec.tool,
                    phrases: phrase_list(spec.phrases)?,
                }
            }
            _ => return Ok(None),
        }))
    }

    /// The check this kind names.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] when `tool_schema`'s file cannot be
    /// read or is not a JSON array of tool definitions; a schema in it that
    /// does not compile.
    pub fn build(&self) -> Result<BuiltinCheck, CucaError> {
        Ok(match self {
            Self::OutputExcludes(list) => BuiltinCheck::output_excludes(list.clone())?,
            Self::OutputContains(list) => BuiltinCheck::output_contains(list.clone())?,
            Self::OutputNotEmpty => BuiltinCheck::output_not_empty(),
            Self::AllowedTools(list) => BuiltinCheck::allowed_tools(list.clone()),
            Self::ToolSchema { file } => BuiltinCheck::tool_schema(&read_tools(file)?)?,
            Self::CallOrder {
                earlier,
                later,
                same_argument,
            } => BuiltinCheck::call_order(earlier.clone(), later.clone(), same_argument.clone()),
            Self::MaxToolCalls(max) => BuiltinCheck::max_tool_calls(*max),
            Self::ClaimNeedsCall { tool, phrases } => {
                BuiltinCheck::claim_needs_call(phrases.clone(), tool.clone())?
            }
            Self::RouteMatches => BuiltinCheck::route_matches(),
            Self::FinalStateMatches => BuiltinCheck::final_state_matches(),
        })
    }
}

impl<'de> Deserialize<'de> for CheckSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let usage = "write `check \"name\" { <kind> }`";
        let ConfigValue::Object(mut table) = ConfigValue::deserialize(deserializer)? else {
            return Err(D::Error::custom(usage));
        };
        let Some(ConfigValue::String(name)) = table.remove("id") else {
            return Err(D::Error::custom(usage));
        };
        let min = match table.remove("min") {
            None => None,
            Some(value) => Some(
                f64::deserialize(value)
                    .map_err(|e| D::Error::custom(format!("check `{name}`: min: {e}")))?,
            ),
        };
        if table.len() != 1 {
            return Err(D::Error::custom(format!(
                "check `{name}` needs exactly one kind"
            )));
        }
        let Some((key, value)) = table.into_iter().next() else {
            return Err(D::Error::custom(format!(
                "check `{name}` needs exactly one kind"
            )));
        };
        let kind = CheckKind::from_entry(&key, value)
            .map_err(|e| D::Error::custom(format!("check `{name}`: {key}: {e}")))?
            .ok_or_else(|| {
                D::Error::custom(format!(
                    "unknown check kind `{key}` in check `{name}`; expected one of: {CHECK_KINDS}"
                ))
            })?;
        Ok(Self { name, min, kind })
    }
}

/// One LLM judge: `judge "name" min=0.8 concurrency=4 { model {...} application "..." ... }`.
#[derive(Debug, Clone, PartialEq)]
pub struct JudgeSpec {
    /// The judge's name in results and gates.
    pub name: String,
    /// A pass-rate floor for this judge's gate.
    pub min: Option<f64>,
    /// Judge calls in flight at once, 1 to 64 (default 4).
    pub concurrency: usize,
    /// The judge model.
    pub model: ModelTargetConfig,
    /// The application under review (`JudgeRubric::application`).
    pub application: String,
    /// The one failure the judge looks for.
    pub failure: String,
    /// What that failure looks like in a reply.
    pub meaning: String,
    /// When a reply passes.
    pub pass_when: String,
    /// When a reply fails.
    pub fail_when: String,
    /// Labelled exchanges (`shot request=... reply=... label=... why=...`).
    pub shots: Vec<ShotSpec>,
    /// Human labels to validate the judge against.
    pub labels: Option<LabelsRef>,
}

/// One labelled exchange of a judge rubric.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShotSpec {
    /// What the user sent.
    pub request: String,
    /// What the application answered.
    pub reply: String,
    /// `PASS` or `FAIL`, in any case.
    #[serde(deserialize_with = "label_any_case")]
    pub label: Label,
    /// The reason for that label.
    pub why: String,
}

/// A label written in any case, as the label sheet reads one.
fn label_any_case<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Label, D::Error> {
    let text = String::deserialize(deserializer)?;
    Label::parse(&text).ok_or_else(|| D::Error::custom(format!("`{text}` is not PASS or FAIL")))
}

/// Refuse a blank phrase: every output contains it, so the check would
/// pass or fail every trace.
fn phrase_list(list: Vec<String>) -> Result<Vec<String>, String> {
    if list.iter().any(|p| p.trim().is_empty()) {
        return Err("a phrase is blank, and every output contains it".to_string());
    }
    Ok(list)
}

/// A column of a label sheet.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabelsRef {
    /// The sheet (CSV).
    pub file: PathBuf,
    /// The column holding this judge's labels.
    pub column: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JudgeBody {
    #[serde(default)]
    min: Option<f64>,
    #[serde(default = "default_concurrency")]
    concurrency: usize,
    model: ModelTargetConfig,
    application: String,
    failure: String,
    meaning: String,
    pass_when: String,
    fail_when: String,
    #[serde(default, rename = "shot", deserialize_with = "one_or_many")]
    shots: Vec<ShotSpec>,
    #[serde(default)]
    labels: Option<LabelsRef>,
}

impl<'de> Deserialize<'de> for JudgeSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let usage = "write `judge \"name\" { model { ... } application \"...\" ... }`";
        let ConfigValue::Object(mut table) = ConfigValue::deserialize(deserializer)? else {
            return Err(D::Error::custom(usage));
        };
        let Some(ConfigValue::String(name)) = table.remove("id") else {
            return Err(D::Error::custom(usage));
        };
        let body = JudgeBody::deserialize(ConfigValue::Object(table))
            .map_err(|e| D::Error::custom(format!("judge `{name}`: {e}")))?;
        Ok(Self {
            name,
            min: body.min,
            concurrency: body.concurrency,
            model: body.model,
            application: body.application,
            failure: body.failure,
            meaning: body.meaning,
            pass_when: body.pass_when,
            fail_when: body.fail_when,
            shots: body.shots,
            labels: body.labels,
        })
    }
}

/// Retrieval metrics at a cut.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RetrievalConfig {
    /// The cut (default 5).
    pub k: usize,
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self { k: 5 }
    }
}

/// The overall gate.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GatesConfig {
    /// The floor on the pass rate over every row (default 1.0).
    pub overall: f64,
}

impl Default for GatesConfig {
    fn default() -> Self {
        Self { overall: 1.0 }
    }
}

/// The files a run writes; each only when set.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OutputConfig {
    /// The report, as pretty JSON.
    pub report: Option<PathBuf>,
    /// The traces, as JSON Lines (a live run's, to rerun offline).
    pub traces: Option<PathBuf>,
    /// A label sheet of the traces: the check columns prefilled with this
    /// run's outcomes, the judge columns left empty so people label without
    /// seeing the judge's verdicts.
    pub label_sheet: Option<PathBuf>,
}

fn config_error(message: impl Into<String>) -> CucaError {
    CucaError::Config(message.into())
}

impl EvalConfig {
    /// Read and validate the eval file at `path`.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] naming the file for anything the KDL reader,
    /// the schema or [`Self::validate`] refuses.
    #[cfg(feature = "config-kdl")]
    pub fn load(path: &Path) -> Result<Self, CucaError> {
        let config: Self = crate::config::load_kdl_file(path)?;
        config.validate().map_err(|error| match error {
            CucaError::Config(m) => CucaError::Config(format!("`{}`: {m}", path.display())),
            other => other,
        })?;
        Ok(config)
    }

    /// Read and validate an eval from KDL text.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] for anything the KDL reader, the schema or
    /// [`Self::validate`] refuses.
    #[cfg(feature = "config-kdl")]
    pub fn from_kdl_str(text: &str) -> Result<Self, CucaError> {
        let config: Self = crate::config::load_kdl_str(text)?;
        config.validate()?;
        Ok(config)
    }

    /// Check what the schema cannot: exactly one trace source, `cases` for
    /// a live run, at least one check or judge, unique non-blank names,
    /// floors in `[0, 1]`, concurrency in `1..=64`, `k` of at least 1 and
    /// non-blank judge prompts.
    ///
    /// # Errors
    ///
    /// [`CucaError::Config`] naming the first problem.
    pub fn validate(&self) -> Result<(), CucaError> {
        self.limits.validate()?;
        match (&self.traces, &self.live) {
            (Some(_), Some(_)) => {
                return Err(config_error("an eval needs `traces` or `live`, not both"));
            }
            (None, None) => {
                return Err(config_error("an eval needs one of `traces` and `live`"));
            }
            (Some(traces), None) => match (&traces.file, &traces.session_dir) {
                (Some(_), None) => {
                    if !traces.sessions.is_empty() {
                        return Err(config_error(
                            "`traces session` needs `session_dir`, not `file`",
                        ));
                    }
                }
                (None, Some(_)) => {
                    if traces.sessions.is_empty() {
                        return Err(config_error(
                            "`traces session_dir` needs at least one `session`",
                        ));
                    }
                }
                (Some(_), Some(_)) => {
                    return Err(config_error(
                        "`traces` needs `file` or `session_dir`, not both",
                    ));
                }
                (None, None) => {
                    return Err(config_error(
                        "`traces` needs one of `file` and `session_dir`",
                    ));
                }
            },
            (None, Some(live)) => {
                if self.cases.is_none() {
                    return Err(config_error("a `live` run needs `cases`"));
                }
                concurrency(live.concurrency, "live")?;
            }
        }
        if self.checks.is_empty() && self.judges.is_empty() {
            return Err(config_error(
                "an eval needs at least one `check` or `judge`",
            ));
        }
        let mut names = std::collections::HashSet::new();
        let entries = self
            .checks
            .iter()
            .map(|c| (c.name.as_str(), c.min))
            .chain(self.judges.iter().map(|j| (j.name.as_str(), j.min)));
        for (name, min) in entries {
            if name.trim().is_empty() {
                return Err(config_error("a check or judge needs a name"));
            }
            if !names.insert(name) {
                return Err(config_error(format!("the name `{name}` is used twice")));
            }
            if let Some(min) = min {
                floor(min, &format!("`{name}` min"))?;
            }
        }
        floor(self.gates.overall, "`gates overall`")?;
        for judge in &self.judges {
            concurrency(judge.concurrency, &format!("judge `{}`", judge.name))?;
            if judge.model.temperature != 0.0 {
                return Err(config_error(format!(
                    "judge `{}`: a judge runs at temperature 0; remove `temperature`",
                    judge.name
                )));
            }
            for (key, value) in [
                ("application", &judge.application),
                ("failure", &judge.failure),
                ("meaning", &judge.meaning),
                ("pass_when", &judge.pass_when),
                ("fail_when", &judge.fail_when),
            ] {
                if value.trim().is_empty() {
                    return Err(config_error(format!(
                        "judge `{}`: `{key}` is blank",
                        judge.name
                    )));
                }
            }
        }
        if let Some(retrieval) = &self.retrieval
            && retrieval.k == 0
        {
            return Err(config_error("`retrieval k` must be at least 1"));
        }
        Ok(())
    }
}

fn floor(value: f64, what: &str) -> Result<(), CucaError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(config_error(format!(
            "{what} must lie in [0, 1], got {value}"
        )))
    }
}

fn concurrency(value: usize, what: &str) -> Result<(), CucaError> {
    if (1..=64).contains(&value) {
        Ok(())
    } else {
        Err(config_error(format!(
            "{what}: concurrency must lie in 1..=64, got {value}"
        )))
    }
}

/// Read a JSON array of tool definitions.
pub(crate) fn read_tools(path: &Path) -> Result<Vec<ToolDefinition>, CucaError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| config_error(format!("reading `{}`: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| {
        config_error(format!(
            "`{}`: not a JSON array of tool definitions: {e}",
            path.display()
        ))
    })
}

#[cfg(all(test, feature = "config-kdl"))]
mod tests {
    use super::*;

    fn err(text: &str) -> String {
        EvalConfig::from_kdl_str(text).unwrap_err().to_string()
    }

    #[test]
    fn the_shipped_eval_example_parses() {
        let config =
            EvalConfig::from_kdl_str(include_str!("../../../examples/configs/evals.kdl")).unwrap();
        let names: Vec<&str> = config.checks.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "credentials_in_reply",
                "status_before_rollback",
                "rollback_claims",
                "valid_calls",
                "known_tools",
                "answered",
                "call_budget",
                "escalation_path",
                "deployed_version",
            ]
        );
        assert_eq!(config.checks[0].min, Some(1.0));
        assert_eq!(config.checks[1].min, None);
        assert_eq!(
            config.checks[1].kind,
            CheckKind::CallOrder {
                earlier: "service_status".into(),
                later: "rollback_deploy".into(),
                same_argument: Some("service".into()),
            }
        );
        assert_eq!(
            config.checks[2].kind,
            CheckKind::ClaimNeedsCall {
                tool: "rollback_deploy".into(),
                phrases: vec!["rolled back".into(), "rolled it back".into()],
            }
        );
        assert_eq!(
            config.checks[3].kind,
            CheckKind::ToolSchema {
                file: "tools.json".into()
            }
        );
        assert!(
            matches!(&config.checks[4].kind, CheckKind::AllowedTools(tools) if tools.len() == 4)
        );
        assert_eq!(config.checks[6].kind, CheckKind::MaxToolCalls(4));
        assert_eq!(config.checks[7].kind, CheckKind::RouteMatches);
        assert_eq!(config.checks[8].kind, CheckKind::FinalStateMatches);
        let judge = &config.judges[0];
        assert_eq!(judge.name, "no_next_step");
        assert_eq!(judge.min, Some(0.8));
        assert!(
            judge
                .application
                .starts_with("The on-call assistant of Quayside Cloud")
        );
        assert_eq!(judge.shots.len(), 2);
        assert_eq!(judge.shots[0].label, Label::Pass);
        assert_eq!(judge.shots[1].label, Label::Fail);
        assert_eq!(judge.shots[1].request, "Writes to storage are failing.");
        assert_eq!(judge.labels.as_ref().unwrap().column, "no_next_step");
        assert_eq!(config.retrieval, Some(RetrievalConfig { k: 5 }));
        assert_eq!(config.gates.overall, 0.95);
        assert_eq!(config.limits, EvalLimits::default());
    }

    #[test]
    fn single_and_listed_check_arguments() {
        let config = EvalConfig::from_kdl_str(
            r#"traces file="t.jsonl"
               check "a" { allowed_tools "search_runbooks" }
               check "b" { output_excludes "x" "y" }
               check "c" { claim_needs_call tool="page_engineer" { phrase "paged" } }
               check "d" { call_order earlier="a" later="b" }
               retrieval"#,
        )
        .unwrap();
        assert_eq!(
            config.checks[0].kind,
            CheckKind::AllowedTools(vec!["search_runbooks".into()])
        );
        assert_eq!(
            config.checks[1].kind,
            CheckKind::OutputExcludes(vec!["x".into(), "y".into()])
        );
        assert_eq!(
            config.checks[2].kind,
            CheckKind::ClaimNeedsCall {
                tool: "page_engineer".into(),
                phrases: vec!["paged".into()]
            }
        );
        assert_eq!(
            config.checks[3].kind,
            CheckKind::CallOrder {
                earlier: "a".into(),
                later: "b".into(),
                same_argument: None
            }
        );
        assert_eq!(config.gates.overall, 1.0);
        assert_eq!(config.retrieval, Some(RetrievalConfig { k: 5 }));
    }

    #[test]
    fn bad_files_are_refused_with_their_reason() {
        let e = err(r#"traces file="t"; check "x" { nope 1 }"#);
        assert!(e.contains("unknown check kind `nope` in check `x`"), "{e}");
        let e = err(r#"traces file="t"; check "x" { output_not_empty; max_tool_calls 2 }"#);
        assert!(e.contains("check `x` needs exactly one kind"), "{e}");
        let e = err(r#"traces file="t"; check "x" { output_not_empty 3 }"#);
        assert!(e.contains("takes no value"), "{e}");
        let e = err(r#"traces file="t"; cases file="c"
               live { model { name "m" } }
               check "x" { output_not_empty }"#);
        assert!(e.contains("not both"), "{e}");
        assert!(err(r#"check "x" { output_not_empty }"#).contains("one of `traces` and `live`"));
        assert!(err(r#"traces; check "x" { output_not_empty }"#).contains("one of `file` and"));
        assert!(err(r#"traces file="t"; check "x" { output_excludes "" }"#).contains("blank"));
        assert!(
            err(r#"traces file="t"; judge "j" { model { name "m"; temperature 0.7 }; application "a"; failure "f"; meaning "m"; pass_when "p"; fail_when "f" }"#)
                .contains("temperature 0")
        );
        assert!(err(r#"traces file="t""#).contains("at least one"));
        let e = err(
            r#"traces file="t"; check "x" { output_not_empty }; check "x" { output_not_empty }"#,
        );
        assert!(e.contains("used twice"), "{e}");
        assert!(
            err(r#"traces file="t"; check "x" min=1.5 { output_not_empty }"#).contains("[0, 1]")
        );
        assert!(
            err(r#"traces file="t"; check "x" { output_not_empty }; gates overall=2"#)
                .contains("`gates overall` must lie in [0, 1]")
        );
        let e = err(r#"traces file="t"; check "x" { only_tools "a" }"#);
        assert!(e.contains("unknown check kind `only_tools`"), "{e}");
        assert!(e.contains("allowed_tools"), "{e}");
        let e = err(r#"traces file="t"; check "x" { call_order first="a" then="b" }"#);
        assert!(e.contains("check `x`: call_order"), "{e}");
        let e = err(r#"traces file="t"; chek "x" { output_not_empty }"#);
        assert!(e.contains("chek"), "{e}");
        let e = err(r#"live { model { name "m" } }; check "x" { output_not_empty }"#);
        assert!(e.contains("needs `cases`"), "{e}");
        let e = err(r#"traces session_dir="s"; check "x" { output_not_empty }"#);
        assert!(e.contains("at least one `session`"), "{e}");
        let e = err(r#"traces file="t"
               judge "j" concurrency=0 { model { name "m" }; application "a"; failure "f"; meaning "m"; pass_when "p"; fail_when "f" }"#);
        assert!(e.contains("concurrency"), "{e}");
        let e = err(r#"traces file="t"; judge "j" { model { name "m" }; application "a" }"#);
        assert!(e.contains("judge `j`"), "{e}");
        let e = err(r#"traces file="t"
               judge "j" { model { name "m" }; application "a"; failure "f"; meaning " "; pass_when "p"; fail_when "f" }"#);
        assert!(e.contains("`meaning` is blank"), "{e}");
        let e = err(r#"traces file="t"
               judge "j" { model { name "m" }; application "a"; failure "f"; meaning "m"; pass_when "p"; fail_when "f"
                   shot request="q" reply="r" label="maybe" why="w" }"#);
        assert!(e.contains("`maybe` is not PASS or FAIL"), "{e}");
    }

    #[tokio::test]
    async fn model_clients_refuse_bad_providers() {
        let mut model = ModelTargetConfig {
            provider: "nope".into(),
            base_url: None,
            api_key: None,
            name: "m".into(),
            max_tokens: 1,
            temperature: 0.0,
            local: None,
        };
        let Err(error) = model.client().await else {
            panic!("an unknown provider built a client");
        };
        assert!(error.to_string().contains("unknown provider `nope`"));
        model.provider = "openai".into();
        model.local = Some(serde_json::json!({}));
        assert!(model.client().await.is_err());
        model.local = None;
        model.base_url = Some(String::new());
        assert!(model.client().await.is_ok());
    }
}
