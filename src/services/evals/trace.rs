//! The trace an eval reads: one run of the application under test, as the
//! input it got, what it called and the answer it gave.

use std::collections::HashSet;

use serde_json::{Value, json};

use crate::error::PluginError;
use crate::plugins::session_log::SessionBackend;
use crate::request::{TokenUsage, UnifiedRequest, UnifiedResponse};
use crate::session::{SessionEvent, SessionRecord};
use crate::types::{MessageContentBlock, MessageRole, UnifiedMessage};

/// The bounds of one eval run. Every bound refuses at the cap: a shortened
/// trace or a dropped case is a wrong eval, so nothing is truncated.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EvalLimits {
    /// Traces (and cases, and label-sheet rows) one run reads.
    pub max_traces: usize,
    /// Spans one trace holds.
    pub max_spans: usize,
}

impl Default for EvalLimits {
    fn default() -> Self {
        Self {
            max_traces: Self::DEFAULT_MAX_TRACES,
            max_spans: Self::DEFAULT_MAX_SPANS,
        }
    }
}

impl EvalLimits {
    /// The default [`Self::max_traces`].
    pub const DEFAULT_MAX_TRACES: usize = 10_000;
    /// The default [`Self::max_spans`].
    pub const DEFAULT_MAX_SPANS: usize = 1_024;

    /// Bounds of `max_traces` traces of at most `max_spans` spans each.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] when either bound is zero.
    pub fn new(max_traces: usize, max_spans: usize) -> Result<Self, PluginError> {
        let limits = Self {
            max_traces,
            max_spans,
        };
        limits.validate()?;
        Ok(limits)
    }

    /// Refuse a zero bound.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] naming the bound that is zero.
    pub fn validate(&self) -> Result<(), PluginError> {
        for (name, value) in [
            ("max_traces", self.max_traces),
            ("max_spans", self.max_spans),
        ] {
            if value == 0 {
                return Err(PluginError::Validation {
                    schema: name.to_string(),
                    message: format!("`{name}` must be at least 1"),
                });
            }
        }
        Ok(())
    }

    /// Check a set of traces against the bounds, and that their ids are
    /// unique.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] for more than `max_traces` traces, a trace
    /// with more than `max_spans` spans, or a repeated id (named).
    pub fn check(&self, traces: &[EvalTrace]) -> Result<(), PluginError> {
        if traces.len() > self.max_traces {
            return Err(PluginError::Validation {
                schema: "max_traces".to_string(),
                message: format!(
                    "{} traces, over max_traces of {}; an eval refuses rather than dropping traces",
                    traces.len(),
                    self.max_traces
                ),
            });
        }
        let mut seen = HashSet::with_capacity(traces.len());
        for trace in traces {
            if trace.spans.len() > self.max_spans {
                return Err(too_many_spans(&trace.id, self.max_spans));
            }
            if !seen.insert(trace.id.as_str()) {
                return Err(PluginError::Validation {
                    schema: "id".to_string(),
                    message: format!("trace id `{}` appears twice", trace.id),
                });
            }
        }
        Ok(())
    }
}

fn too_many_spans(id: &str, max: usize) -> PluginError {
    PluginError::Validation {
        schema: "max_spans".to_string(),
        message: format!(
            "trace `{id}` would hold more than max_spans of {max} spans; an eval refuses rather \
             than truncating a trace"
        ),
    }
}

/// What a [`Span`] records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanKind {
    /// One model call; its output is the text the model wrote.
    Model,
    /// One tool call: name, arguments as input, result as output.
    Tool,
    /// One agent passing the conversation to another; the name is the
    /// agent that takes over.
    Transfer,
    /// One routing decision; the output is the choice.
    Route,
    /// A failure; the name is the error kind, the output its message.
    Error,
}

/// One step of a trace.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    /// What the step is.
    pub kind: SpanKind,
    /// The agent that took the step; empty for a single-agent application.
    #[serde(default)]
    pub agent: String,
    /// `completion` for a model span, the tool name, the agent a transfer
    /// goes to, the routing label or the error kind.
    pub name: String,
    /// The provider's id of a tool call, which pairs it with its result.
    #[serde(default)]
    pub call_id: Option<String>,
    /// What the step received (a tool call's arguments).
    #[serde(default)]
    pub input: Value,
    /// What the step produced.
    #[serde(default)]
    pub output: Value,
    /// Wall-clock milliseconds the step took.
    #[serde(default)]
    pub latency_ms: u64,
    /// Token usage of a model call.
    #[serde(default)]
    pub usage: Option<TokenUsage>,
}

impl Span {
    fn bare(kind: SpanKind, agent: String, name: String) -> Self {
        Self {
            kind,
            agent,
            name,
            call_id: None,
            input: Value::Null,
            output: Value::Null,
            latency_ms: 0,
            usage: None,
        }
    }

    /// A model call that wrote `text`, named `completion`.
    pub fn model(agent: impl Into<String>, text: impl Into<String>) -> Self {
        let mut span = Self::bare(SpanKind::Model, agent.into(), "completion".to_string());
        span.output = Value::String(text.into());
        span
    }

    /// A call of tool `name` with `input` as arguments that returned `output`.
    pub fn tool(
        agent: impl Into<String>,
        name: impl Into<String>,
        input: Value,
        output: Value,
    ) -> Self {
        let mut span = Self::bare(SpanKind::Tool, agent.into(), name.into());
        span.input = input;
        span.output = output;
        span
    }

    /// `agent` passing the conversation to `target`.
    pub fn transfer(agent: impl Into<String>, target: impl Into<String>) -> Self {
        Self::bare(SpanKind::Transfer, agent.into(), target.into())
    }

    /// A routing decision `name` over `input` that chose `chosen`.
    pub fn route(
        agent: impl Into<String>,
        name: impl Into<String>,
        input: Value,
        chosen: impl Into<String>,
    ) -> Self {
        let mut span = Self::bare(SpanKind::Route, agent.into(), name.into());
        span.input = input;
        span.output = Value::String(chosen.into());
        span
    }

    /// A failure of kind `name` with `message`.
    pub fn error(
        agent: impl Into<String>,
        name: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        let mut span = Self::bare(SpanKind::Error, agent.into(), name.into());
        span.output = Value::String(message.into());
        span
    }

    /// Set the tool-call id.
    pub fn with_call_id(mut self, id: impl Into<String>) -> Self {
        self.call_id = Some(id.into());
        self
    }

    /// Set the latency.
    pub fn with_latency_ms(mut self, ms: u64) -> Self {
        self.latency_ms = ms;
        self
    }

    /// Set the token usage.
    pub fn with_usage(mut self, usage: TokenUsage) -> Self {
        self.usage = Some(usage);
        self
    }
}

/// One run of the application under test.
///
/// Build one with [`Self::new`] and [`Self::push_span`] from an agent loop,
/// with [`Self::from_response`] from one client call, or with
/// [`Self::from_records`] / [`Self::from_session`] from a session-log
/// recording (one session is one trace).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalTrace {
    /// Unique id; a case with the same id holds its expectations.
    pub id: String,
    /// The user message under test.
    #[serde(default)]
    pub input: String,
    /// The conversation as the application sent it, system turns included.
    #[serde(default)]
    pub history: Vec<UnifiedMessage>,
    /// The steps, in order.
    #[serde(default)]
    pub spans: Vec<Span>,
    /// The final answer's text.
    #[serde(default)]
    pub output: String,
    /// Ranked ids of the retrieved context.
    #[serde(default)]
    pub retrieved: Vec<String>,
    /// The retrieved text, which groundedness checks the answer against.
    #[serde(default)]
    pub context: String,
    /// Application-defined state after the run.
    #[serde(default)]
    pub final_state: Value,
    /// The model that answered.
    #[serde(default)]
    pub model: String,
    /// Free-form annotations.
    #[serde(default)]
    pub metadata: serde_json::Map<String, Value>,
}

impl EvalTrace {
    /// The name of the [`SpanKind::Error`] span a live case whose target call
    /// failed carries; every check fails such a trace.
    pub const TARGET_FAILED: &'static str = "target_failed";

    /// An empty trace for input `input`.
    pub fn new(id: impl Into<String>, input: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            input: input.into(),
            history: Vec::new(),
            spans: Vec::new(),
            output: String::new(),
            retrieved: Vec::new(),
            context: String::new(),
            final_state: Value::Null,
            model: String::new(),
            metadata: serde_json::Map::new(),
        }
    }

    /// Append a span.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] when the trace already holds
    /// `limits.max_spans` spans.
    pub fn push_span(&mut self, span: Span, limits: &EvalLimits) -> Result<(), PluginError> {
        if self.spans.len() >= limits.max_spans {
            return Err(too_many_spans(&self.id, limits.max_spans));
        }
        self.spans.push(span);
        Ok(())
    }

    fn insert_span(
        &mut self,
        at: usize,
        span: Span,
        limits: &EvalLimits,
    ) -> Result<(), PluginError> {
        if self.spans.len() >= limits.max_spans {
            return Err(too_many_spans(&self.id, limits.max_spans));
        }
        self.spans.insert(at, span);
        Ok(())
    }

    /// The tool-call spans, in order.
    pub fn tool_calls(&self) -> impl Iterator<Item = &Span> {
        self.spans.iter().filter(|s| s.kind == SpanKind::Tool)
    }

    /// The transfer spans, in order.
    pub fn transfers(&self) -> impl Iterator<Item = &Span> {
        self.spans.iter().filter(|s| s.kind == SpanKind::Transfer)
    }

    /// The message of the first [`Self::TARGET_FAILED`] error span: the run
    /// never produced an answer.
    pub fn failure(&self) -> Option<&str> {
        self.spans
            .iter()
            .find(|s| s.kind == SpanKind::Error && s.name == Self::TARGET_FAILED)
            .map(|s| s.output.as_str().unwrap_or(""))
    }

    /// Give the result `output` to the latest tool span with `call_id`.
    fn fill_tool_result(&mut self, call_id: &str, output: Value) -> Result<(), PluginError> {
        let span = self
            .spans
            .iter_mut()
            .rev()
            .find(|s| s.kind == SpanKind::Tool && s.call_id.as_deref() == Some(call_id))
            .ok_or_else(|| PluginError::Validation {
                schema: "tool_call_id".to_string(),
                message: format!(
                    "trace `{}`: a tool result answers call `{call_id}`, which no earlier tool \
                     call carries",
                    self.id
                ),
            })?;
        span.output = output;
        Ok(())
    }

    /// The trace of one client call: `request` as sent, `response` as
    /// returned (the [`ResponseHandle`](crate::ResponseHandle) of
    /// [`CucaClient::generate_stream_with_response`](crate::CucaClient::generate_stream_with_response)).
    ///
    /// The model call becomes a model span (usage from the provider, else the
    /// response's fallback counts; none when both counts are zero, which
    /// means the path reported none), followed by one Tool span per tool
    /// call; a tool result in the response fills its call's output.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] when the spans exceed `limits.max_spans`,
    /// or a tool result answers no tool call of the response.
    pub fn from_response(
        id: impl Into<String>,
        request: &UnifiedRequest,
        response: &UnifiedResponse,
        limits: &EvalLimits,
    ) -> Result<Self, PluginError> {
        let input = request
            .messages
            .iter()
            .rev()
            .find(|m| m.role == MessageRole::User)
            .map(|m| text_of(&m.content))
            .unwrap_or_default();
        let mut trace = Self::new(id, input);
        trace.history = request.messages.clone();
        trace.model = response.model.clone();
        trace.output = text_of(&response.content);
        let usage = response.usage.or_else(|| {
            (response.prompt_tokens > 0 || response.completion_tokens > 0).then_some(TokenUsage {
                prompt_tokens: response.prompt_tokens,
                completion_tokens: response.completion_tokens,
                reasoning_tokens: None,
            })
        });
        let mut model = Span::model("", trace.output.clone())
            .with_latency_ms((response.duration_secs * 1000.0) as u64);
        model.usage = usage;
        trace.push_span(model, limits)?;
        for block in &response.content {
            match block {
                MessageContentBlock::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    let span = Span::tool("", name.clone(), arguments.clone(), Value::Null)
                        .with_call_id(id.clone());
                    trace.push_span(span, limits)?;
                }
                MessageContentBlock::ToolResult {
                    tool_call_id,
                    output,
                } => trace.fill_tool_result(tool_call_id, Value::String(output.clone()))?,
                MessageContentBlock::Text(_)
                | MessageContentBlock::ImageBase64 { .. }
                | MessageContentBlock::Thinking { .. } => {}
            }
        }
        Ok(trace)
    }

    /// The trace of one recorded session (records in append order, as
    /// [`SessionBackend::replay`] returns them).
    ///
    /// A turn closes at its `TokenUsage` record (the session log writes
    /// `Latency` then `TokenUsage` when a response completes); its model span,
    /// holding the turn's text, goes before the turn's tool spans. The last
    /// turn sets [`Self::output`] (empty when it has no text: a turn of tool
    /// calls only, a prompt-cache hit, which streams no chunk the session log
    /// sees, or a turn cut off), the last user message [`Self::input`]. A
    /// system prompt is recorded on every request, so each distinct system
    /// text is kept once, where it first appears. Reasoning and fork records are
    /// left out: reasoning is not part of a trace. Records after the last
    /// `TokenUsage` close a turn without usage and add an `incomplete_turn`
    /// error span.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] for no records, a tool result that answers
    /// no earlier tool call, or more than `limits.max_spans` spans.
    pub fn from_records(
        id: impl Into<String>,
        records: Vec<SessionRecord>,
        limits: &EvalLimits,
    ) -> Result<Self, PluginError> {
        let id = id.into();
        if records.is_empty() {
            return Err(PluginError::Validation {
                schema: "records".to_string(),
                message: format!("session `{id}` has no records"),
            });
        }
        let mut trace = Self::new(id, "");
        let mut turn = Turn::default();
        let mut system_texts = HashSet::new();
        for record in records {
            // Exhaustive on purpose (no `_` arm): a new `SessionEvent` variant
            // must fail to compile here rather than drop out of a trace.
            match record.event {
                SessionEvent::SystemPrompt { text } => {
                    turn.open = true;
                    if system_texts.insert(text.clone()) {
                        trace.history.push(UnifiedMessage::system(text));
                    }
                }
                SessionEvent::Message { role, content } => {
                    turn.open = true;
                    if role == MessageRole::User {
                        trace.input = text_of(&content);
                    }
                    trace.history.push(UnifiedMessage {
                        role,
                        content,
                        name: None,
                        tool_call_id: None,
                    });
                }
                SessionEvent::Reasoning { .. } | SessionEvent::Fork { .. } => {}
                SessionEvent::Output { text } => {
                    turn.open = true;
                    turn.text.push_str(&text);
                }
                SessionEvent::ToolCall {
                    id,
                    name,
                    arguments,
                } => {
                    turn.open = true;
                    let span = Span::tool("", name, arguments, Value::Null).with_call_id(id);
                    trace.push_span(span, limits)?;
                }
                SessionEvent::ToolResult {
                    tool_call_id,
                    output,
                    stdout,
                    stderr,
                    exit_code,
                } => {
                    turn.open = true;
                    let value = if stdout.is_none() && stderr.is_none() && exit_code.is_none() {
                        Value::String(output)
                    } else {
                        json!({
                            "output": output,
                            "stdout": stdout,
                            "stderr": stderr,
                            "exit_code": exit_code,
                        })
                    };
                    trace.fill_tool_result(&tool_call_id, value)?;
                }
                SessionEvent::ModelSwap { from, to, reason } => {
                    turn.open = true;
                    let span = Span::route(
                        "",
                        "model_swap",
                        json!({ "from": from, "reason": reason }),
                        to,
                    );
                    trace.push_span(span, limits)?;
                }
                SessionEvent::Latency { duration_ms } => {
                    turn.open = true;
                    turn.latency_ms = duration_ms;
                }
                SessionEvent::TokenUsage {
                    prompt_tokens,
                    completion_tokens,
                } => {
                    let usage = TokenUsage {
                        prompt_tokens,
                        completion_tokens,
                        reasoning_tokens: None,
                    };
                    turn.close(&mut trace, Some(usage), limits)?;
                }
            }
        }
        if turn.open {
            turn.close(&mut trace, None, limits)?;
            trace.push_span(
                Span::error(
                    "",
                    "incomplete_turn",
                    "the recording ends before this turn's Latency and TokenUsage records",
                ),
                limits,
            )?;
        }
        Ok(trace)
    }

    /// [`Self::from_records`] over the recording of `session_id` in
    /// `backend`; the trace id is the session id.
    ///
    /// # Errors
    ///
    /// The backend's replay error, or what [`Self::from_records`] refuses.
    pub fn from_session(
        backend: &dyn SessionBackend,
        session_id: &str,
        limits: &EvalLimits,
    ) -> Result<Self, PluginError> {
        Self::from_records(session_id, backend.replay(session_id)?, limits)
    }
}

/// The turn [`EvalTrace::from_records`] is reading.
#[derive(Default)]
struct Turn {
    /// Index of the turn's first span: its model span goes there.
    start: usize,
    text: String,
    latency_ms: u64,
    /// A record of this turn was seen.
    open: bool,
}

impl Turn {
    fn close(
        &mut self,
        trace: &mut EvalTrace,
        usage: Option<TokenUsage>,
        limits: &EvalLimits,
    ) -> Result<(), PluginError> {
        let text = std::mem::take(&mut self.text);
        trace.output.clone_from(&text);
        let mut span = Span::model("", text).with_latency_ms(self.latency_ms);
        span.usage = usage;
        trace.insert_span(self.start, span, limits)?;
        self.start = trace.spans.len();
        self.latency_ms = 0;
        self.open = false;
        Ok(())
    }
}

/// The text blocks of `blocks`, concatenated with no separator.
pub(crate) fn text_of(blocks: &[MessageContentBlock]) -> String {
    let mut text = String::new();
    for block in blocks {
        if let MessageContentBlock::Text(t) = block {
            text.push_str(t);
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ProviderEndpoint;

    fn records(events: Vec<SessionEvent>) -> Vec<SessionRecord> {
        events
            .into_iter()
            .enumerate()
            .map(|(i, e)| SessionRecord::at("s", i as u64, 0, e))
            .collect()
    }

    fn two_turns() -> Vec<SessionEvent> {
        vec![
            SessionEvent::SystemPrompt {
                text: "be brief".into(),
            },
            SessionEvent::Message {
                role: MessageRole::User,
                content: vec![MessageContentBlock::Text("Is the queue healthy?".into())],
            },
            SessionEvent::Output {
                text: "Checking ".into(),
            },
            SessionEvent::Output {
                text: "the queue.".into(),
            },
            SessionEvent::ToolCall {
                id: "c1".into(),
                name: "service_status".into(),
                arguments: json!({ "service": "queue" }),
            },
            SessionEvent::ToolResult {
                tool_call_id: "c1".into(),
                output: "healthy, v1.3.9".into(),
                stdout: None,
                stderr: None,
                exit_code: None,
            },
            SessionEvent::Latency { duration_ms: 40 },
            SessionEvent::TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 5,
            },
            SessionEvent::SystemPrompt {
                text: "be brief".into(),
            },
            SessionEvent::Message {
                role: MessageRole::User,
                content: vec![MessageContentBlock::Text("Which build?".into())],
            },
            SessionEvent::Output {
                text: "v1.3.9.".into(),
            },
            SessionEvent::Latency { duration_ms: 20 },
            SessionEvent::TokenUsage {
                prompt_tokens: 20,
                completion_tokens: 3,
            },
        ]
    }

    #[test]
    fn a_two_turn_recording_becomes_model_tool_model() {
        let trace =
            EvalTrace::from_records("s", records(two_turns()), &EvalLimits::default()).unwrap();
        let kinds: Vec<SpanKind> = trace.spans.iter().map(|s| s.kind).collect();
        assert_eq!(kinds, [SpanKind::Model, SpanKind::Tool, SpanKind::Model]);
        assert_eq!(trace.spans[0].name, "completion");
        let systems = trace
            .history
            .iter()
            .filter(|m| m.role == MessageRole::System)
            .count();
        assert_eq!(systems, 1);
        assert_eq!(trace.history.len(), 3);
        assert_eq!(trace.output, "v1.3.9.");
        assert_eq!(trace.input, "Which build?");
        assert_eq!(trace.spans[0].output, json!("Checking the queue."));
        assert_eq!(trace.spans[0].latency_ms, 40);
        assert_eq!(trace.spans[0].usage.unwrap().prompt_tokens, 10);
        assert_eq!(trace.spans[1].output, json!("healthy, v1.3.9"));
        assert_eq!(trace.spans[1].input, json!({ "service": "queue" }));
    }

    #[test]
    fn every_distinct_system_prompt_is_kept_once() {
        let mut events = Vec::new();
        for turn in 0..3 {
            events.push(SessionEvent::SystemPrompt {
                text: "base".into(),
            });
            events.push(SessionEvent::SystemPrompt {
                text: "skills catalog".into(),
            });
            events.push(SessionEvent::Message {
                role: MessageRole::User,
                content: vec![MessageContentBlock::Text(format!("q{turn}"))],
            });
            events.push(SessionEvent::Output {
                text: format!("a{turn}"),
            });
            events.push(SessionEvent::TokenUsage {
                prompt_tokens: 1,
                completion_tokens: 1,
            });
        }
        let trace = EvalTrace::from_records("s", records(events), &EvalLimits::default()).unwrap();
        let systems = trace
            .history
            .iter()
            .filter(|m| m.role == MessageRole::System)
            .count();
        assert_eq!(systems, 2);
    }

    #[test]
    fn an_unanswered_last_turn_leaves_no_earlier_output() {
        let mut events = two_turns();
        events.push(SessionEvent::Message {
            role: MessageRole::User,
            content: vec![MessageContentBlock::Text("And storage?".into())],
        });
        let trace = EvalTrace::from_records("s", records(events), &EvalLimits::default()).unwrap();
        assert_eq!(trace.input, "And storage?");
        assert_eq!(trace.output, "");
        assert_eq!(trace.spans.last().unwrap().name, "incomplete_turn");
    }

    #[test]
    fn a_recording_cut_after_output_gets_an_incomplete_turn() {
        let mut events = two_turns();
        events.truncate(11);
        let trace = EvalTrace::from_records("s", records(events), &EvalLimits::default()).unwrap();
        let last = trace.spans.last().unwrap();
        assert_eq!(last.kind, SpanKind::Error);
        assert_eq!(last.name, "incomplete_turn");
        assert_eq!(trace.spans[2].kind, SpanKind::Model);
        assert_eq!(trace.spans[2].usage, None);
        assert_eq!(trace.output, "v1.3.9.");
    }

    #[test]
    fn no_records_and_an_orphan_result_are_refused() {
        let limits = EvalLimits::default();
        assert!(EvalTrace::from_records("s", Vec::new(), &limits).is_err());
        let orphan = records(vec![SessionEvent::ToolResult {
            tool_call_id: "x".into(),
            output: String::new(),
            stdout: None,
            stderr: None,
            exit_code: None,
        }]);
        assert!(matches!(
            EvalTrace::from_records("s", orphan, &limits),
            Err(PluginError::Validation { schema, .. }) if schema == "tool_call_id"
        ));
    }

    #[test]
    fn the_span_after_max_spans_is_refused() {
        let limits = EvalLimits::default();
        let mut trace = EvalTrace::new("t", "");
        for _ in 0..EvalLimits::DEFAULT_MAX_SPANS {
            trace.push_span(Span::transfer("", "b"), &limits).unwrap();
        }
        assert!(trace.push_span(Span::transfer("", "b"), &limits).is_err());
        assert!(EvalLimits::new(0, 1).is_err());
    }

    #[test]
    fn a_response_pairs_a_tool_result_with_its_call() {
        let request = UnifiedRequest::new("m")
            .add_system_message("sys")
            .add_user_message("Roll the API back to v4.11.3.");
        let response = UnifiedResponse {
            model: "m".into(),
            provider: ProviderEndpoint::OpenAi,
            duration_secs: 0.25,
            prompt_tokens: 3,
            completion_tokens: 4,
            finish_reason: None,
            content: vec![
                MessageContentBlock::Text("Done.".into()),
                MessageContentBlock::ToolCall {
                    id: "c1".into(),
                    name: "rollback_deploy".into(),
                    arguments: json!({ "service": "api", "to_version": "v4.11.3" }),
                },
                MessageContentBlock::ToolResult {
                    tool_call_id: "c1".into(),
                    output: "rolled_back_to v4.11.3".into(),
                },
            ],
            prompt_cache_usage: None,
            usage: None,
        };
        let trace =
            EvalTrace::from_response("t", &request, &response, &EvalLimits::default()).unwrap();
        assert_eq!(trace.input, "Roll the API back to v4.11.3.");
        assert_eq!(trace.output, "Done.");
        assert_eq!(trace.spans[0].latency_ms, 250);
        assert_eq!(trace.spans[0].usage.unwrap().completion_tokens, 4);
        assert_eq!(trace.spans[1].output, json!("rolled_back_to v4.11.3"));
        assert_eq!(trace.history.len(), 2);
    }

    #[test]
    fn a_trace_round_trips_through_json() {
        let mut trace =
            EvalTrace::from_records("s", records(two_turns()), &EvalLimits::default()).unwrap();
        trace.retrieved = vec!["rb-queue-backlog".into()];
        trace.final_state = json!({ "queue": "v1.3.9" });
        let text = serde_json::to_string(&trace).unwrap();
        let back: EvalTrace = serde_json::from_str(&text).unwrap();
        assert_eq!(back, trace);
        assert!(serde_json::from_str::<EvalTrace>(r#"{"id":"x","oops":1}"#).is_err());
    }
}
