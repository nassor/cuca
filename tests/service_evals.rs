//! Integration tests for the evaluation service (`service-evals`).
//!
//! The offline test records two turns through the session-log plugin's
//! [`CucaPlugin`] hooks over a temp-directory `FileBackend`, exactly what a
//! live client does to the plugin, then rebuilds the session as an
//! [`EvalTrace`] and pins its history, span order, output and usage. The live
//! tests run one case through a [`ClientTarget`] and one exchange through an
//! LLM [`Judge`] against llama.cpp, and skip when it is unreachable.
#![cfg(all(feature = "provider-llamacpp", feature = "service-evals"))]

mod common;

use std::sync::Arc;

use cuca::plugin::CucaPlugin;
use cuca::types::{MessageContentBlock, MessageRole, ProviderEndpoint};
use cuca::{
    ClientJudge, ClientTarget, EvalCase, EvalLimits, EvalTarget, EvalTrace, Expected, FileBackend,
    Judge, JudgeModel, JudgeRubric, SessionLogPlugin, SpanKind, UnifiedRequest, UnifiedResponse,
};

/// Removes the temp directory on drop so tests leave no files behind.
struct TestDir(std::path::PathBuf);

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fresh_temp_dir(label: &str) -> TestDir {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    TestDir(std::env::temp_dir().join(format!(
        "cuca-evals-it-{label}-{}-{nanos}",
        std::process::id()
    )))
}

fn response(prompt_tokens: u32, completion_tokens: u32) -> UnifiedResponse {
    UnifiedResponse {
        model: "test-model".into(),
        provider: ProviderEndpoint::LlamaCpp,
        duration_secs: 0.5,
        prompt_tokens,
        completion_tokens,
        finish_reason: Some("stop".into()),
        content: Vec::new(),
        prompt_cache_usage: None,
        usage: None,
    }
}

/// One turn through the plugin's hooks: request, blocks, terminal accounting.
fn record_turn(
    plugin: &SessionLogPlugin,
    mut request: UnifiedRequest,
    blocks: Vec<MessageContentBlock>,
    done: &UnifiedResponse,
) {
    plugin.on_request(&mut request).expect("on_request");
    for mut block in blocks {
        plugin.on_stream_chunk(&mut block).expect("on_stream_chunk");
    }
    plugin
        .on_response_complete(done)
        .expect("on_response_complete");
}

#[test]
fn a_recorded_session_becomes_a_trace() {
    let dir = fresh_temp_dir("session");
    let backend = Arc::new(FileBackend::new(&dir.0).expect("temp dir"));
    let plugin = SessionLogPlugin::new(backend.clone()).with_session_id("incident-0412");

    let first = UnifiedRequest::new("test-model")
        .add_system_message("You are the on-call assistant of Quayside Cloud.")
        .add_user_message("Is the API healthy?");
    record_turn(
        &plugin,
        first.clone(),
        vec![
            MessageContentBlock::Text("Checking the API.".into()),
            MessageContentBlock::ToolCall {
                id: "call-1".into(),
                name: "service_status".into(),
                arguments: serde_json::json!({ "service": "api" }),
            },
            MessageContentBlock::ToolResult {
                tool_call_id: "call-1".into(),
                output: "healthy, v4.12.1, error rate 0.002".into(),
            },
        ],
        &response(12, 6),
    );
    let second = first
        .add_message(cuca::types::UnifiedMessage::assistant("Checking the API."))
        .add_user_message("Which version is deployed?");
    record_turn(
        &plugin,
        second,
        vec![MessageContentBlock::Text(
            "The API runs v4.12.1 with a 0.2% error rate.".into(),
        )],
        &response(30, 8),
    );

    let trace = EvalTrace::from_session(backend.as_ref(), "incident-0412", &EvalLimits::default())
        .expect("the recording must become a trace");
    let roles: Vec<MessageRole> = trace.history.iter().map(|m| m.role).collect();
    assert_eq!(
        roles,
        [
            MessageRole::System,
            MessageRole::User,
            MessageRole::Assistant,
            MessageRole::User
        ]
    );
    let kinds: Vec<SpanKind> = trace.spans.iter().map(|s| s.kind).collect();
    assert_eq!(kinds, [SpanKind::Model, SpanKind::Tool, SpanKind::Model]);
    assert_eq!(trace.spans[1].name, "service_status");
    assert_eq!(
        trace.spans[1].output,
        serde_json::json!("healthy, v4.12.1, error rate 0.002")
    );
    assert_eq!(trace.input, "Which version is deployed?");
    assert_eq!(trace.output, "The API runs v4.12.1 with a 0.2% error rate.");
    let usage = trace.spans[2].usage.expect("a closed turn carries usage");
    assert_eq!((usage.prompt_tokens, usage.completion_tokens), (30, 8));
    assert_eq!(trace.spans[0].latency_ms, 500);
}

#[tokio::test]
async fn live_target_records_a_reply() {
    if let Err(reason) = common::require_live_server() {
        eprintln!("SKIP: llama.cpp not reachable: {reason}");
        return;
    }
    let model = common::live_model();
    let client = Arc::new(common::client());
    let template = UnifiedRequest::new(&model)
        .add_system_message("You are concise.")
        .set_max_tokens(128);
    let target = ClientTarget::new(client, template, EvalLimits::default());
    let case = EvalCase {
        id: "ok".into(),
        input: "Reply with the single word: ok".into(),
        expected: Expected::default(),
        metadata: serde_json::Map::new(),
    };
    let trace = target.run(&case).await.expect("the live case must run");
    assert_eq!(trace.id, "ok");
    assert!(!trace.output.trim().is_empty(), "empty reply: {trace:?}");
    assert_eq!(trace.spans[0].kind, SpanKind::Model);
}

#[tokio::test]
async fn live_judge_returns_a_verdict() {
    if let Err(reason) = common::require_live_server() {
        eprintln!("SKIP: llama.cpp not reachable: {reason}");
        return;
    }
    let model = common::live_model();
    let judge_model: Arc<dyn JudgeModel> =
        Arc::new(ClientJudge::new(Arc::new(common::client()), model, 256));
    let prompt = JudgeRubric {
        application: "The on-call assistant of Quayside Cloud, which helps the engineer on call."
            .into(),
        failure: "the reply leaves the engineer without a concrete action to take now".into(),
        meaning: "An engineer mid-incident needs something to do next.".into(),
        pass_when: "The reply names a command, a dashboard, a runbook step or a team to page."
            .into(),
        fail_when: "The reply only describes the situation or gives general advice.".into(),
        shots: Vec::new(),
    }
    .system_prompt()
    .expect("a complete rubric renders");
    let verdict = Judge::new(judge_model, prompt)
        .grade(
            "The read replicas are 40 seconds behind.",
            "Pause the nightly export job now with `qs jobs pause nightly-export`.",
        )
        .await;
    assert!(!verdict.why.starts_with("no reply"), "{verdict:?}");
}
