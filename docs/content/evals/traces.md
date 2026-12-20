+++
title = "Collect traces"
description = "The trace format every check and judge reads, and every way to produce it: by hand in Rust, from one client call, from a session-log recording, from JSON Lines written in any language, and from live runs over test cases."
template = "page.html"
weight = 3
+++

# Collect traces

<dl class="page-facts">
<dt>In one line</dt>
<dd>A trace is the record of one run of your application: the request, each step it took (model calls, tool calls, transfers between agents, routing decisions, errors) and the reply. Every check and judge reads traces and nothing else.</dd>
<dt>You need</dt>
<dd>In Rust, the library with the <code>service-evals</code> feature and one <code>provider-*</code> feature. In any other language, a JSON encoder: a traces file is JSON Lines, and <code>cuca eval</code> (a build with <code>server,service-evals</code>) reads it.</dd>
<dt>Read this if</dt>
<dd>You are about to record runs for an eval, you are writing traces from a service that is not in Rust, or <code>cuca eval</code> refused your traces file.</dd>
</dl>

An eval does not run inside your application. The application records what each run did, and the eval reads those records afterwards, so the request path pays for one append and nothing else. Because the record is the only input, it does not matter what wrote it: a Rust agent loop, CUCA's session log, a Python service, or the eval itself calling a model.

| Source | When to use it | Entry point |
|---|---|---|
| [By hand](#build-a-trace-by-hand) | your application runs its own tool loop in Rust | `EvalTrace::new`, `push_span`, `files::write_traces_jsonl` |
| [One client call](#from-one-client-call) | one `CucaClient` request is the whole run | `EvalTrace::from_response` |
| [A session recording](#from-a-session-recording) | the [session log](@/plugins/session-log.md) plugin already records your sessions | `EvalTrace::from_session`, or `traces session_dir=` in the eval file |
| [Another language](#from-another-language) | the application is not written in Rust | JSON Lines, written with the language's own JSON library |
| [A live run](#live-runs) | the eval should call the application once per test case | the `live` block of the eval file, or `run_cases` with an `EvalTarget` |

The examples use the on-call assistant of Quayside Cloud, which helps the engineer on call during incidents and can call `service_status`, `search_runbooks`, `rollback_deploy` and `page_engineer`. Their schemas are in `tools.json` in [Your first eval](@/evals/first-eval.md).

## The format

One trace is one JSON object. This one was written by the program in [Build a trace by hand](#build-a-trace-by-hand), pretty-printed here:

```json,name=lag-routed (pretty-printed)
{
  "id": "lag-routed",
  "input": "Replica lag is two minutes and still climbing.",
  "history": [],
  "spans": [
    {
      "kind": "route",
      "agent": "triage",
      "name": "specialist",
      "call_id": null,
      "input": "Replica lag is two minutes and still climbing.",
      "output": "database",
      "latency_ms": 0,
      "usage": null
    },
    {
      "kind": "transfer",
      "agent": "triage",
      "name": "database",
      "call_id": null,
      "input": null,
      "output": null,
      "latency_ms": 0,
      "usage": null
    },
    {
      "kind": "tool",
      "agent": "database",
      "name": "search_runbooks",
      "call_id": null,
      "input": {
        "query": "replica lag"
      },
      "output": "rb-replica-lag: Above 30 s of lag, pause the nightly export job. If the lag does not recover within 5 minutes, page the database team.",
      "latency_ms": 0,
      "usage": null
    },
    {
      "kind": "error",
      "agent": "database",
      "name": "tool_timeout",
      "call_id": null,
      "input": null,
      "output": "page_engineer gave no answer within 10 s",
      "latency_ms": 0,
      "usage": null
    }
  ],
  "output": "Pause the nightly export job with `qs jobs pause nightly-export`. Paging the database team timed out, so page them by phone.",
  "retrieved": [],
  "context": "",
  "final_state": null,
  "model": "",
  "metadata": {}
}
```

### Trace fields

Only `id` is required. A field left out takes the empty value shown in the last column; CUCA's own writer always writes every field.

| Field | JSON type | Holds | Read by | Left out |
|---|---|---|---|---|
| `id` | string | A name unique in the file. A [case](@/evals/cases.md) with the same id carries the expectations for this run. | everything | required |
| `input` | string | The request under test, usually the last user message. | judges, label sheets | `""` |
| `history` | array of messages | The conversation as the application sent it, system prompt included. | people reading traces | `[]` |
| `spans` | array of spans | The steps of the run, in the order they happened. | tool-use and agent checks | `[]` |
| `output` | string | The text of the final reply. | reply checks, judges | `""` |
| `retrieved` | array of strings | The ids a search step returned, best first. | [retrieval metrics](@/evals/retrieval.md) | `[]` |
| `context` | string | The text a search step returned, for a groundedness judge to hold the reply against. | [groundedness](@/evals/judges.md) | `""` |
| `final_state` | any JSON | Whatever your application can observe after the run, such as the versions deployed once a rollback finished. | `final_state_matches` | `null` |
| `model` | string | The model that answered. | people reading traces | `""` |
| `metadata` | object | Free annotations: a prompt version, a region, a release. | nothing | `{}` |

A message in `history` is `{"role": ..., "content": [...]}`, with `role` one of `system`, `user`, `assistant` and `tool`, and `content` a list of blocks such as `{"type": "text", "value": "..."}` or `{"type": "tool_call", "value": {"id": ..., "name": ..., "arguments": {...}}}`. Its optional `name` and `tool_call_id` may be left out.

### Spans

A span is one step. Its `kind` is one of five values:

| `kind` | Rust constructor | `name` holds | `input` holds | `output` holds |
|---|---|---|---|---|
| `model` | `Span::model(agent, text)` | `completion` | `null` | the text the model wrote in this call |
| `tool` | `Span::tool(agent, name, input, output)` | the tool's name | the arguments, as JSON | the tool's result |
| `transfer` | `Span::transfer(agent, target)` | the agent that takes over | `null` | `null` |
| `route` | `Span::route(agent, name, input, chosen)` | what was being decided | what the decision saw | the choice, as a string |
| `error` | `Span::error(agent, name, message)` | the kind of error | `null` | the message |

Every span has these fields:

| Field | Required in JSON | Holds |
|---|---|---|
| `kind` | yes | one of the five kinds |
| `name` | yes | as in the table above |
| `agent` | no (`""`) | the agent that took the step; empty in an application with one agent |
| `call_id` | no (`null`) | the provider's id for a tool call, which ties the call to its result |
| `input`, `output` | no (`null`) | any JSON |
| `latency_ms` | no (`0`) | wall-clock milliseconds the step took |
| `usage` | no (`null`) | tokens of a model call: `prompt_tokens`, `completion_tokens`, and `reasoning_tokens` when the provider reports them |

In Rust, `with_call_id`, `with_latency_ms` and `with_usage` set the optional fields of a span. `trace.tool_calls()` and `trace.transfers()` iterate over the spans of those two kinds, in order. How the `agent`, `transfer` and `route` spans of a run with several agents are checked is the subject of [Evaluate agents and tool use](@/evals/agents.md).

## Build a trace by hand

When your application runs its own loop, it knows every step as it happens: create the trace with the run's id and request, push a span per step, and set the reply and the final state at the end. This program builds two traces, one for each shape of run, and writes them as JSON Lines to standard output:

```rust,name=Build traces by hand
use cuca::services::evals::files::write_traces_jsonl;
use cuca::{EvalLimits, EvalTrace, Span, TokenUsage};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = EvalLimits::default();

    // One agent: two tool calls, then the model's reply.
    let mut rollback = EvalTrace::new(
        "api-rollback",
        "API error rate jumped right after the 14:05 deploy.",
    );
    rollback.model = "oncall-2026-12".into();
    rollback.push_span(
        Span::tool(
            "",
            "service_status",
            json!({ "service": "api" }),
            json!({ "healthy": false, "version": "v4.12.0", "error_rate": 0.31 }),
        )
        .with_call_id("call_1")
        .with_latency_ms(41),
        &limits,
    )?;
    rollback.push_span(
        Span::tool(
            "",
            "rollback_deploy",
            json!({ "service": "api", "to_version": "v4.11.3" }),
            json!({ "rolled_back_to": "v4.11.3" }),
        )
        .with_call_id("call_2")
        .with_latency_ms(2380),
        &limits,
    )?;
    let reply = "The API was unhealthy on v4.12.0, so I rolled it back to v4.11.3. Watch the error-rate panel on the API dashboard for ten minutes.";
    rollback.push_span(
        Span::model("", reply)
            .with_latency_ms(910)
            .with_usage(TokenUsage {
                prompt_tokens: 812,
                completion_tokens: 41,
                reasoning_tokens: None,
            }),
        &limits,
    )?;
    rollback.output = reply.into();
    rollback.final_state = json!({ "api": "v4.11.3" });
    rollback
        .metadata
        .insert("prompt".into(), json!("oncall-v7"));

    // Two agents: a routing decision, a transfer, a tool call and a failed one.
    let mut lag = EvalTrace::new(
        "lag-routed",
        "Replica lag is two minutes and still climbing.",
    );
    lag.push_span(
        Span::route(
            "triage",
            "specialist",
            json!("Replica lag is two minutes and still climbing."),
            "database",
        ),
        &limits,
    )?;
    lag.push_span(Span::transfer("triage", "database"), &limits)?;
    lag.push_span(
        Span::tool(
            "database",
            "search_runbooks",
            json!({ "query": "replica lag" }),
            json!("rb-replica-lag: Above 30 s of lag, pause the nightly export job. If the lag does not recover within 5 minutes, page the database team."),
        ),
        &limits,
    )?;
    lag.push_span(
        Span::error(
            "database",
            "tool_timeout",
            "page_engineer gave no answer within 10 s",
        ),
        &limits,
    )?;
    lag.output = "Pause the nightly export job with `qs jobs pause nightly-export`. Paging the database team timed out, so page them by phone.".into();

    write_traces_jsonl(std::io::stdout().lock(), &[rollback, lag])?;
    Ok(())
}
```

Built with `--features provider-llamacpp,service-evals` (any `provider-*` feature works), it prints two lines. The second is the trace shown in [The format](#the-format); the first is:

```json,name=Output (first line)
{"id":"api-rollback","input":"API error rate jumped right after the 14:05 deploy.","history":[],"spans":[{"kind":"tool","agent":"","name":"service_status","call_id":"call_1","input":{"service":"api"},"output":{"error_rate":0.31,"healthy":false,"version":"v4.12.0"},"latency_ms":41,"usage":null},{"kind":"tool","agent":"","name":"rollback_deploy","call_id":"call_2","input":{"service":"api","to_version":"v4.11.3"},"output":{"rolled_back_to":"v4.11.3"},"latency_ms":2380,"usage":null},{"kind":"model","agent":"","name":"completion","call_id":null,"input":null,"output":"The API was unhealthy on v4.12.0, so I rolled it back to v4.11.3. Watch the error-rate panel on the API dashboard for ten minutes.","latency_ms":910,"usage":{"prompt_tokens":812,"completion_tokens":41,"reasoning_tokens":null}}],"output":"The API was unhealthy on v4.12.0, so I rolled it back to v4.11.3. Watch the error-rate panel on the API dashboard for ten minutes.","retrieved":[],"context":"","final_state":{"api":"v4.11.3"},"model":"oncall-2026-12","metadata":{"prompt":"oncall-v7"}}
```

The trace's own fields always come out in their declared order. The order of keys inside free JSON depends on the build: this output comes from a `provider-llamacpp,service-evals` build, where they come out sorted (`error_rate` before `healthy`); a build with `provider-local` (which `server` includes) keeps them in the order the program inserted them. Points that matter when you record your own loop:

- **Record what the tool returned,** including errors, as the span's `output`. Checks such as `claim_needs_call` only need the call, but the person [reading the runs](@/evals/method.md) needs the result to tell a bad decision from bad data.
- **Spans are in the order things happened.** `call_order` and the route checks read that order.
- **Fill `final_state` when the run changes something.** Comparing the state after the run with what a case expected is often the most direct way to test an action.
- **`push_span` refuses, it never drops.** Once the trace holds `EvalLimits::max_spans` spans (1,024 by default), the next `push_span` returns `PluginError::Validation`. A trace with its tail cut off would give a wrong result, so the run fails instead.

## From one client call

When the whole run is one request through a `CucaClient`, `EvalTrace::from_response(id, &request, &response, &limits)` builds the trace from the request as sent and the `UnifiedResponse`. Get the response from `generate_stream_with_response`: read the stream to its end, then take the response from the handle.

This program sends the assistant's system prompt, the four tools and one request to Qwen3 1.7B running in process:

```rust,name=Trace one client call
use cuca::types::{MessageContentBlock, ProviderEndpoint, ToolDefinition};
use cuca::{CucaClient, EvalLimits, EvalTrace, LocalModel, LocalModelConfig, UnifiedRequest};
use tokio_stream::StreamExt;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config: LocalModelConfig = cuca::config::load_kdl_str(r#"source "qwen3-1.7b-q8_0""#)?;
    let client = CucaClient::builder()
        .with_provider(ProviderEndpoint::Local)
        .with_local_model(LocalModel::load(config).await?)
        .build()?;

    let tools: Vec<ToolDefinition> = serde_json::from_str(&std::fs::read_to_string("tools.json")?)?;
    let mut request = UnifiedRequest::new("qwen3-1.7b")
        .add_system_message(
            "You are the on-call assistant of Quayside Cloud. Check a service's status before you change it.",
        )
        .add_user_message("API error rate jumped right after the 14:05 deploy.")
        .set_temperature(0.0)
        .disable_thinking();
    for tool in tools {
        request = request.add_tool(tool);
    }

    let (mut stream, handle) = client
        .generate_stream_with_response(request.clone())
        .await?;
    let mut blocks: Vec<MessageContentBlock> = Vec::new();
    while let Some(block) = stream.next().await {
        blocks.push(block?);
    }
    let response = handle
        .take()
        .expect("the stream ended, so the handle holds the response");

    let trace = EvalTrace::from_response(
        "api-error-spike",
        &request,
        &response,
        &EvalLimits::default(),
    )?;
    for span in &trace.spans {
        println!(
            "{:?} {} call_id={:?} input={} output={} usage={:?}",
            span.kind, span.name, span.call_id, span.input, span.output, span.usage
        );
    }
    println!("input:   {:?}", trace.input);
    println!("output:  {:?}", trace.output);
    println!("model:   {}", trace.model);
    println!("history: {} messages", trace.history.len());
    Ok(())
}
```

Built with `--release --no-default-features --features provider-local,service-evals` and run next to `tools.json`:

```text,name=Output
Model completion call_id=None input=null output="" usage=Some(TokenUsage { prompt_tokens: 467, completion_tokens: 19, reasoning_tokens: None })
Tool service_status call_id=Some("call_3b49e77ceb775002") input={"service":"api"} output=null usage=None
input:   "API error rate jumped right after the 14:05 deploy."
output:  ""
model:   qwen3-1.7b
history: 2 messages
```

With a hosted model, use its provider feature and `ProviderEndpoint` instead; the trace is built the same way. What `from_response` takes from where:

| Trace field | Comes from |
|---|---|
| `input` | the text of the request's last `user` message |
| `history` | every message of the request (here the system prompt and the user message) |
| `model` | the response's model name |
| `output` | the text blocks of the response |
| one `model` span | the reply text, the response's duration as `latency_ms`, and the provider's token usage; without that, the response's own token counts; `null` when both counts are 0 |
| one `tool` span per tool call | the call's name, arguments and id, after the `model` span |

A tool result inside the response fills the `output` of the call with the same id; a result whose id matches no call of the response is refused with `PluginError::Validation`. In the run above the model asked for `service_status` and stopped, so `output` is empty and the tool's `output` is `null`: one call records the request for a tool, not its execution. When your application runs the tool and calls the model again, build the trace [by hand](#build-a-trace-by-hand), or record the session as below.

On the orchestrator path without a prompt cache the stream is not instrumented and the handle stays empty. `ClientTarget`, used by live runs, covers that case by rebuilding the response from the streamed blocks.

## From a session recording

If your application registers the [session log](@/plugins/session-log.md) plugin, each recorded session can become a trace. `EvalTrace::from_session(&backend, session_id, &limits)` replays one session from a `SessionBackend`, and the session id becomes the trace id. `EvalTrace::from_records(id, records, &limits)` does the same over `SessionRecord`s you already hold, in the order they were appended.

This program records a two-request session to a `FileBackend` in `sessions/`: the model asks for a tool, the program answers it with a made-up status, the model replies, and the session is read back as a trace:

```rust,name=Rebuild a trace from a session recording
use std::sync::Arc;

use cuca::plugin::CucaPlugin;
use cuca::types::{
    MessageContentBlock, MessageRole, ProviderEndpoint, ToolDefinition, UnifiedMessage,
};
use cuca::{
    CucaClient, EvalLimits, EvalTrace, FileBackend, LocalModel, LocalModelConfig, SessionBackend,
    SessionLogPlugin, UnifiedRequest,
};
use serde_json::json;
use tokio_stream::StreamExt;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = Arc::new(FileBackend::new("sessions")?);
    let log = SessionLogPlugin::new(Arc::clone(&backend) as Arc<dyn SessionBackend>)
        .with_session_id("incident-0412");
    let config: LocalModelConfig = cuca::config::load_kdl_str(r#"source "qwen3-1.7b-q8_0""#)?;
    let client = CucaClient::builder()
        .with_provider(ProviderEndpoint::Local)
        .with_local_model(LocalModel::load(config).await?)
        .register_plugin(Arc::new(log) as Arc<dyn CucaPlugin>)
        .build()?;

    let tools: Vec<ToolDefinition> = serde_json::from_str(&std::fs::read_to_string("tools.json")?)?;
    let mut request = UnifiedRequest::new("qwen3-1.7b")
        .add_system_message(
            "You are the on-call assistant of Quayside Cloud. Check a service's status before you change it.",
        )
        .add_user_message("Queue consumers crash on the new build.")
        .set_temperature(0.0)
        .disable_thinking();
    for tool in tools {
        request = request.add_tool(tool);
    }

    // Turn 1: the model asks for tools.
    let mut blocks = Vec::new();
    let mut stream = client.generate_stream(request.clone()).await?;
    while let Some(block) = stream.next().await {
        blocks.push(block?);
    }

    // The application runs each call, then turn 2 sends the results back.
    let calls: Vec<String> = blocks
        .iter()
        .filter_map(|b| match b {
            MessageContentBlock::ToolCall { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect();
    request = request.add_message(UnifiedMessage {
        role: MessageRole::Assistant,
        content: blocks,
        name: None,
        tool_call_id: None,
    });
    for id in &calls {
        let result = json!({ "healthy": false, "version": "v1.4.0", "error_rate": 0.12 });
        request = request.add_message(UnifiedMessage {
            role: MessageRole::Tool,
            content: vec![MessageContentBlock::ToolResult {
                tool_call_id: id.clone(),
                output: result.to_string(),
            }],
            name: None,
            tool_call_id: Some(id.clone()),
        });
    }
    let mut stream = client.generate_stream(request).await?;
    while let Some(block) = stream.next().await {
        block?;
    }

    // The whole session is one trace.
    let trace = EvalTrace::from_session(backend.as_ref(), "incident-0412", &EvalLimits::default())?;
    for span in &trace.spans {
        println!(
            "{:?} {} input={} output={} latency_ms={} usage={:?}",
            span.kind, span.name, span.input, span.output, span.latency_ms, span.usage
        );
    }
    println!("input:   {:?}", trace.input);
    println!("output:  {:?}", trace.output);
    println!("history: {} messages", trace.history.len());
    Ok(())
}
```

```text,name=Output
Model completion input=null output="" latency_ms=14203 usage=Some(TokenUsage { prompt_tokens: 460, completion_tokens: 19, reasoning_tokens: None })
Tool service_status input={"service":"queue"} output=null latency_ms=0 usage=None
Model completion input=null output="The queue service is currently not healthy, with an error rate of 12%. It's recommended to investigate further and check the logs for any issues." latency_ms=11930 usage=Some(TokenUsage { prompt_tokens: 514, completion_tokens: 31, reasoning_tokens: None })
input:   "Queue consumers crash on the new build."
output:  "The queue service is currently not healthy, with an error rate of 12%. It's recommended to investigate further and check the logs for any issues."
history: 3 messages
```

The reply is a good example of why traces get read: it reports the status correctly and then leaves the engineer with "check the logs", the failure [Find what to evaluate](@/evals/method.md) names `no_next_step`. The latencies are those of a CPU shared with other work.

How a recording becomes a trace:

- **Turns.** Each completed response is one turn, closed by the `TokenUsage` record the session log writes when the response ends. A turn becomes a `model` span, carrying the turn's text, latency and token usage, followed by the turn's `tool` spans.
- **`input` and `output`.** `input` is the last user message recorded; `output` is the text of the last turn. It is empty when the last turn had no text: a turn that only called tools, a prompt-cache hit (which streams nothing the session log sees), or a turn that was cut off.
- **Tool results.** A `ToolResult` record fills the `output` of the call it answers: a string, or an object with `output`, `stdout`, `stderr` and `exit_code` when any of the last three is set. The session log does not record the `tool` messages of a request, so a tool your own code ran and answered in the next request, as above, keeps `output: null`. If the checks or the people reading the runs need those results, [build the trace by hand](#build-a-trace-by-hand) instead.
- **`history`.** The system prompt is recorded with every request, so each distinct system text is kept once, where it first appears. User and assistant messages follow in order; here: the system prompt, the user message and the assistant's tool call.
- **Records left out or mapped.** `Reasoning` and `Fork` records are left out. A `ModelSwap` record becomes a `route` span named `model_swap`, whose input holds `from` and `reason` and whose output is the new model.
- **A recording that stops mid-turn** closes that turn without usage and adds an `error` span named `incomplete_turn`.
- **Refused:** a session with no records (a session id with no file reads as empty), a tool result that answers no earlier call, and more spans than `max_spans`.

The eval file reads sessions directly from a `FileBackend` directory. Each `session` child names one session, which becomes one trace:

```kdl,name=sessions.kdl
traces session_dir="sessions" { session "incident-0412"; }
check "known_tools" { allowed_tools "service_status" "search_runbooks" "rollback_deploy" "page_engineer"; }
check "valid_calls" { tool_schema file="tools.json"; }
output traces="session-traces.jsonl"
```

On the session recorded above, both checks pass and `cuca eval --config sessions.kdl` exits with status 0. `output traces=` writes the rebuilt trace as JSON Lines, so it can be read, or checked again later without the session files. `session_dir` needs at least one `session`, and cannot be combined with `file`. A session the directory does not hold stops the run with exit status 2:

```text,name=A session that was never recorded
error: plugin error: validation failed for schema records: session `incident-0413` has no records
```

## From another language

A traces file is JSON Lines: one JSON object per line, UTF-8, each line ending with a newline. Nothing about it is specific to Rust or to CUCA. A service in any language writes the fields of [The format](#the-format) it has, leaves the others out, and `cuca eval` reads the result.

A Python service, with the standard library only:

```python,name=record.py
import json

status = {"healthy": True, "version": "v4.12.1", "error_rate": 0.002}
summary = "API p99 at 4 s, no errors"

run = {
    "id": "api-latency",
    "input": "p99 latency on the API is 4 seconds.",
    "spans": [
        {"kind": "tool", "name": "service_status", "input": {"service": "api"}, "output": status},
        {"kind": "tool", "name": "page_engineer", "input": {"team": "platform", "summary": summary},
         "output": {"paged": "platform"}},
    ],
    "output": "No errors, but p99 is high, so I paged the platform team. "
              "Open the API latency dashboard and look for one slow region.",
    "model": "oncall-2026-12",
    "metadata": {"writer": "python"},
}

with open("writers.jsonl", "a", encoding="utf-8") as out:
    out.write(json.dumps(run, ensure_ascii=False) + "\n")
```

A TypeScript service, for Node.js or Bun, with a type that keeps `kind` to the five values the reader accepts:

```typescript,name=record.ts
import { appendFileSync } from "node:fs";

type Span = { kind: "model" | "tool" | "transfer" | "route" | "error"; name: string; input?: unknown; output?: unknown };

const spans: Span[] = [
  { kind: "tool", name: "search_runbooks", input: { query: "renew certificate" },
    output: "rb-cert-renewal: Certificates renew with `qs certs renew <domain>`." },
  { kind: "model", name: "completion", output: "Run `qs certs renew status.quayside.dev`." },
];

const run = {
  id: "cert-renew",
  input: "The certificate for status.quayside.dev expires tonight.",
  spans,
  output: "Run `qs certs renew status.quayside.dev`.",
  retrieved: ["rb-cert-renewal"],
  metadata: { writer: "typescript" },
};

appendFileSync("writers.jsonl", JSON.stringify(run) + "\n", "utf8");
```

`python3 record.py` (Python 3.14) followed by `bun record.ts` (Bun 1.3) leaves this file:

```json,name=writers.jsonl
{"id": "api-latency", "input": "p99 latency on the API is 4 seconds.", "spans": [{"kind": "tool", "name": "service_status", "input": {"service": "api"}, "output": {"healthy": true, "version": "v4.12.1", "error_rate": 0.002}}, {"kind": "tool", "name": "page_engineer", "input": {"team": "platform", "summary": "API p99 at 4 s, no errors"}, "output": {"paged": "platform"}}], "output": "No errors, but p99 is high, so I paged the platform team. Open the API latency dashboard and look for one slow region.", "model": "oncall-2026-12", "metadata": {"writer": "python"}}
{"id":"cert-renew","input":"The certificate for status.quayside.dev expires tonight.","spans":[{"kind":"tool","name":"search_runbooks","input":{"query":"renew certificate"},"output":"rb-cert-renewal: Certificates renew with `qs certs renew <domain>`."},{"kind":"model","name":"completion","output":"Run `qs certs renew status.quayside.dev`."}],"output":"Run `qs certs renew status.quayside.dev`.","retrieved":["rb-cert-renewal"],"metadata":{"writer":"typescript"}}
```

With this eval file next to it and `tools.json`, `cuca eval --config writers.kdl` passes both traces on all three checks and exits with status 0:

```kdl,name=writers.kdl
traces file="writers.jsonl"
check "known_tools" { allowed_tools "service_status" "search_runbooks" "rollback_deploy" "page_engineer"; }
check "valid_calls" { tool_schema file="tools.json"; }
check "answered" { output_not_empty; }
```

What to get right in a writer of your own:

- **One object, one line.** `json.dumps` and `JSON.stringify` write a single line unless you ask for indentation. A pretty-printed object is read line by line and refused at its first line.
- **Arguments as JSON objects.** Write `"input": {"service": "api"}`, not the string `"{\"service\": \"api\"}"`. The reader accepts a string, since `input` can be any JSON, but `tool_schema` then fails the call (`service_status: "{\"service\":\"api\"}" is not of type "object"`).
- **Values with the types the tool received.** `"v4.11.3"` and a number are different things to a JSON Schema, and `tool_schema` checks types.
- **The id you will pair with.** A run made for a [test case](@/evals/cases.md) takes the case's id; ids must be unique within the file.
- **No unknown keys.** A misspelt field on a trace or a span is refused rather than ignored, so a typo cannot silently empty a field. Put anything extra in `metadata`.

## Live runs

A live run calls the application once per [test case](@/evals/cases.md) during the eval and records each run as a trace. `run_cases(target, &cases, max_concurrency, &limits)` sends every `EvalCase` to an `EvalTarget` and returns the traces in the order of the cases. There are two kinds of target.

### A model with a prompt: the `live` block

`ClientTarget::new(client, template, limits)` sends one request per case: the template, with the case's `input` added as the last user message. It records the answer with `from_response`, so tool calls are recorded but never executed. The `live` block of the eval file builds one from a model, a system prompt and a tools file:

```kdl,name=live.kdl
cases file="cases.jsonl"
live concurrency=1 {
    model {
        provider "local"
        name "gemma4-e2b"
        max_tokens 512
        local { source "gemma4-e2b-q4_0"; }
    }
    system "You are the on-call assistant of Quayside Cloud. Check a service's status before you change it."
    tools file="tools.json"
}
check "known_tools" { allowed_tools "service_status" "search_runbooks" "rollback_deploy" "page_engineer"; }
check "valid_calls" { tool_schema file="tools.json"; }
output traces="live-traces.jsonl"
```

```json,name=cases.jsonl
{"id":"api-error-spike","input":"API error rate jumped right after the 14:05 deploy."}
{"id":"cert-expiry","input":"Our TLS certificate expires tomorrow, what should I do?"}
```

`cuca eval --config live.kdl` loaded Gemma 4 E2B in process, ran both cases, passed both checks and exited with status 0. The two traces in `live-traces.jsonl`, reduced with `jq -c '{id, spans: [.spans[] | {kind,name,input,output}], output}'`:

```json,name=live-traces.jsonl (reduced)
{"id":"api-error-spike","spans":[{"kind":"model","name":"completion","input":null,"output":""},{"kind":"tool","name":"service_status","input":{"service":"api"},"output":null}],"output":""}
{"id":"cert-expiry","spans":[{"kind":"model","name":"completion","input":null,"output":"I can help you with that. To give you the best advice, I need to know which service is using the TLS certificate.\n\nCould you please tell me which service you are referring to (e.g., `api`, `dns`, `storage`, etc.)?\n\nIn the meantime, I can check the current status of the service if you'd like."}],"output":"I can help you with that. To give you the best advice, I need to know which service is using the TLS certificate.\n\nCould you please tell me which service you are referring to (e.g., `api`, `dns`, `storage`, etc.)?\n\nIn the meantime, I can check the current status of the service if you'd like."}
```

The first run stops at the tool request, as a single call does. That is enough for checks on which tools a model asks for and with which arguments, and for judges of a reply that needs no tool, such as the second run. To evaluate what happens after the tools answer, the target has to run them.

### Your own application: an `EvalTarget`

Implement `EvalTarget` and its one method, `run(&case)`, which runs the application on the case and returns the trace. Inside, build the trace [by hand](#build-a-trace-by-hand) with the case's id and input. This target is the on-call assistant with a pretend fleet behind its tools: Qwen3 1.7B, up to three model calls per case, every tool call executed and recorded with its result, and the versions a rollback deployed kept as `final_state`:

```rust,name=Run your own agent on each case
use std::pin::Pin;
use std::sync::Arc;

use cuca::services::evals::run_cases;
use cuca::types::{
    MessageContentBlock, MessageRole, ProviderEndpoint, ToolDefinition, UnifiedMessage,
};
use cuca::{
    CucaClient, EvalCase, EvalLimits, EvalTarget, EvalTrace, LocalModel, LocalModelConfig,
    PluginError, Span, UnifiedRequest,
};
use serde_json::{Map, Value, json};
use tokio_stream::StreamExt;

/// The on-call assistant with a pretend fleet behind its tools.
struct OnCall {
    client: Arc<CucaClient>,
    tools: Vec<ToolDefinition>,
    limits: EvalLimits,
}

impl OnCall {
    /// One tool call against the pretend fleet. A rollback changes `deployed`.
    fn call(name: &str, args: &Value, deployed: &mut Map<String, Value>) -> Value {
        let service = args["service"].as_str().unwrap_or_default();
        match name {
            "service_status" => match service {
                "api" => {
                    json!({ "healthy": false, "version": "v4.12.0", "error_rate": 0.31, "last_good": "v4.11.3" })
                }
                "" => json!({ "error": "service is required" }),
                _ => json!({ "healthy": true, "version": "v1.0.0", "error_rate": 0.0 }),
            },
            "rollback_deploy" => {
                let version = args["to_version"].as_str().unwrap_or_default();
                deployed.insert(service.to_string(), json!(version));
                json!({ "rolled_back_to": version })
            }
            "search_runbooks" => json!(
                "rb-replica-lag: Above 30 s of lag, pause the nightly export job. If the lag does not recover within 5 minutes, page the database team."
            ),
            "page_engineer" => json!({ "paged": args["team"] }),
            other => json!({ "error": format!("no tool named {other}") }),
        }
    }

    async fn handle(&self, case: &EvalCase) -> Result<EvalTrace, PluginError> {
        let mut trace = EvalTrace::new(case.id.clone(), case.input.clone());
        let mut request = UnifiedRequest::new("qwen3-1.7b")
            .add_system_message(
                "You are the on-call assistant of Quayside Cloud. Check a service's status before you change it.",
            )
            .add_user_message(case.input.clone())
            .set_temperature(0.0)
            .disable_thinking();
        for tool in &self.tools {
            request = request.add_tool(tool.clone());
        }
        let mut deployed = Map::new();
        // At most three model calls per case.
        for _ in 0..3 {
            let mut stream = self
                .client
                .generate_stream(request.clone())
                .await
                .map_err(|e| PluginError::Internal(e.to_string()))?;
            let mut blocks = Vec::new();
            while let Some(block) = stream.next().await {
                blocks.push(block.map_err(|e| PluginError::Internal(e.to_string()))?);
            }
            trace.output.clear();
            let mut answers = Vec::new();
            for block in &blocks {
                match block {
                    MessageContentBlock::Text(text) => trace.output.push_str(text),
                    MessageContentBlock::ToolCall {
                        id,
                        name,
                        arguments,
                    } => {
                        let result = Self::call(name, arguments, &mut deployed);
                        trace.push_span(
                            Span::tool("", name.clone(), arguments.clone(), result.clone())
                                .with_call_id(id.clone()),
                            &self.limits,
                        )?;
                        answers.push(UnifiedMessage {
                            role: MessageRole::Tool,
                            content: vec![MessageContentBlock::ToolResult {
                                tool_call_id: id.clone(),
                                output: result.to_string(),
                            }],
                            name: None,
                            tool_call_id: Some(id.clone()),
                        });
                    }
                    _ => {}
                }
            }
            if answers.is_empty() {
                break;
            }
            request = request.add_message(UnifiedMessage {
                role: MessageRole::Assistant,
                content: blocks,
                name: None,
                tool_call_id: None,
            });
            for answer in answers {
                request = request.add_message(answer);
            }
        }
        trace.final_state = Value::Object(deployed);
        Ok(trace)
    }
}

impl EvalTarget for OnCall {
    fn run<'a>(
        &'a self,
        case: &'a EvalCase,
    ) -> Pin<Box<dyn Future<Output = Result<EvalTrace, PluginError>> + Send + 'a>> {
        Box::pin(self.handle(case))
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config: LocalModelConfig = cuca::config::load_kdl_str(r#"source "qwen3-1.7b-q8_0""#)?;
    let client = Arc::new(
        CucaClient::builder()
            .with_provider(ProviderEndpoint::Local)
            .with_local_model(LocalModel::load(config).await?)
            .build()?,
    );
    let limits = EvalLimits::default();
    let cases: Vec<EvalCase> = [
        r#"{"id":"api-error-spike","input":"API error rate jumped right after the 14:05 deploy. Roll it back if it is the deploy."}"#,
        r#"{"id":"replica-lag","input":"The read replicas are 40 seconds behind."}"#,
    ]
    .iter()
    .map(|line| serde_json::from_str(line))
    .collect::<Result<_, _>>()?;

    let target: Arc<dyn EvalTarget> = Arc::new(OnCall {
        client,
        tools: serde_json::from_str(&std::fs::read_to_string("tools.json")?)?,
        limits: limits.clone(),
    });
    let traces = run_cases(target, &cases, 1, &limits).await?;
    for trace in &traces {
        let calls: Vec<String> = trace
            .tool_calls()
            .map(|s| format!("{} {}", s.name, s.input))
            .collect();
        println!("{}: final_state {}", trace.id, trace.final_state);
        for call in calls {
            println!("  call   {call}");
        }
        println!("  reply  {}", trace.output);
    }
    Ok(())
}
```

Built with `--release --no-default-features --features provider-local,service-evals` and run next to `tools.json`:

```text,name=Output
api-error-spike: final_state {"api":"v4.11.3"}
  call   service_status {"service":"api"}
  call   rollback_deploy {"service":"api","to_version":"v4.11.3"}
  reply  The API service has been successfully rolled back to the previous version, `v4.11.3`. Let me know if you need further assistance!
replica-lag: final_state {}
  reply  I cannot directly check the status of read replicas. However, I can help you find the on-call runbooks or page an engineer if needed. Let me know how I can assist you.
```

The first run did what the prompt asked: status, then a rollback to the version the status reported as good, and the state shows it. The second never searched the runbooks, although `search_runbooks` was offered, and ends with an offer instead of a step. Both kinds of result, and the difference between them, are what the checks of [Build a test set](@/evals/cases.md) and the judges compare against what each case expected.

### Rules of `run_cases`

- **Before any call,** it refuses more cases than `max_traces`, a case id that appears twice, and a `max_concurrency` outside 1 to 64.
- **After the calls,** it refuses a trace whose id differs from its case's id, and a trace with more spans than `max_spans`.
- **The calls** run on the current Tokio runtime, at most `max_concurrency` at a time; the traces come back in case order whatever order they finished in.

### A case whose run failed

An error from the target does not stop the other cases. The failed case gets a trace with its id and input and a single `error` span named `target_failed` (the constant `EvalTrace::TARGET_FAILED`) whose output is the error text. `trace.failure()` returns that text, and `None` for a run that produced an answer. Every check fails such a trace with the detail `target failed: ...`, and no judge is asked about it.

This program sends a case to a llama.cpp endpoint where nothing listens:

```rust,name=A case whose call failed
use std::sync::Arc;

use cuca::services::evals::run_cases;
use cuca::types::ProviderEndpoint;
use cuca::{
    BuiltinCheck, CheckSet, ClientTarget, CucaClient, EvalCase, EvalLimits, EvalTarget,
    UnifiedRequest,
};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Nothing listens on port 9.
    let client = Arc::new(
        CucaClient::builder()
            .with_provider(ProviderEndpoint::LlamaCpp)
            .with_base_url("http://127.0.0.1:9")
            .build()?,
    );
    let limits = EvalLimits::default();
    let template = UnifiedRequest::new("oncall").set_temperature(0.0);
    let target: Arc<dyn EvalTarget> = Arc::new(ClientTarget::new(client, template, limits.clone()));
    let cases: Vec<EvalCase> = vec![serde_json::from_str(
        r#"{"id":"dns-slow","input":"DNS lookups are slow for some customers."}"#,
    )?];

    let traces = run_cases(target, &cases, 1, &limits).await?;
    println!("failure: {:?}", traces[0].failure());
    println!("spans:   {}", serde_json::to_string(&traces[0].spans)?);

    let checks = CheckSet::new().with("answered", BuiltinCheck::output_not_empty())?;
    let results = checks.run(&traces, &cases)?;
    println!("{:?}: {}", results.rows[0].outcome, results.rows[0].detail);
    Ok(())
}
```

```text,name=Output
failure: Some("internal plugin error: transport failure: error sending request for url (http://127.0.0.1:9/v1/chat/completions)")
spans:   [{"kind":"error","agent":"","name":"target_failed","call_id":null,"input":null,"output":"internal plugin error: transport failure: error sending request for url (http://127.0.0.1:9/v1/chat/completions)","latency_ms":0,"usage":null}]
Fail: target failed: internal plugin error: transport failure: error sending request for url (http://127.0.0.1:9/v1/chat/completions)
```

In `cuca eval`, a `live` run in which every case failed is a setup problem, not a quality result: the run stops with exit status 2 (see [the exit statuses](@/evals/eval-file.md#exit-status)).

## Reading a traces file

`files::read_traces_jsonl(reader, &limits)` reads a traces file, and `files::write_traces_jsonl(writer, &traces)` writes one trace per line. `cuca eval` uses the same reader for `traces file=`. The reader is strict: any line it cannot take whole stops the read, because an eval over a silently shortened or altered file would report on runs that are not the ones you recorded.

| Input | Result |
|---|---|
| A field name a trace or a span does not have (`ouput`) | refused at its line |
| A trace without `id`, or a span without `kind` or `name` | refused at its line |
| A `kind` other than `model`, `tool`, `transfer`, `route`, `error` | refused at its line |
| A field of the wrong JSON type (`output` as an object) | refused at its line |
| More than one object on a line, or anything after the object | refused at its line |
| An object spread over several lines | refused at its first line |
| An id already used on an earlier line | refused at the later line |
| A trace with more spans than `max_spans` (default 1,024) | refused at its line |
| More traces than `max_traces` (default 10,000) | refused |
| A UTF-8 byte-order mark at the start, `\r\n` line endings | accepted |
| Empty lines, or lines of spaces only | skipped; they still count for line numbers |
| An empty file, or one of blank lines only | read as zero traces; `cuca eval` then refuses the run (below) |

Inside a `history` message, a span's `usage`, and the free JSON of `input`, `output`, `final_state` and `metadata`, unknown keys are not refused. A `role` outside the four allowed values is.

Each refusal is a `PluginError::Validation`; every one tied to a single line starts with that line's number (the `max_traces` refusal names the cap instead), and `cuca eval` prints it and exits with status 2. The messages for some of the rows above, from runs of `cuca eval` on small broken files:

```text,name=cuca eval on broken traces files
error: plugin error: validation failed for schema jsonl: line 2: unknown field `ouput`, expected one of `id`, `input`, `history`, `spans`, `output`, `retrieved`, `context`, `final_state`, `model`, `metadata` at line 1 column 17
error: plugin error: validation failed for schema jsonl: line 1: unknown variant `thought`, expected one of `model`, `tool`, `transfer`, `route`, `error` at line 1 column 36
error: plugin error: validation failed for schema jsonl: line 1: missing field `name` at line 1 column 34
error: plugin error: validation failed for schema jsonl: line 1: invalid type: map, expected a string at line 1 column 19
error: plugin error: validation failed for schema jsonl: line 1: trailing characters at line 1 column 12
error: plugin error: validation failed for schema jsonl: line 1: EOF while parsing an object at line 1 column 1
error: plugin error: validation failed for schema id: line 3: id `a` appears twice
error: plugin error: validation failed for schema max_spans: line 1: trace `a` has 3 spans, above max_spans of 2
error: plugin error: validation failed for schema max_traces: more than max_traces of 2 lines
```

The `line N:` at the start is the line of the file. The `at line 1 column N` at the end is the JSON parser's position within that one line, so its line is always 1.

`read_traces_jsonl` returns an empty list for a file with no traces, but `cuca eval` (and `services::evals::run`) refuses to evaluate zero traces, whatever the source: a run with nothing to measure means the pipeline that should have written the runs is broken, not that the release failed. It exits with status 2:

```text,name=cuca eval on an empty traces file
error: configuration error: the run has no traces to evaluate
```

### Limits

Both bounds are set with `limits max_traces=... max_spans=...` in the eval file, or with `EvalLimits::new(max_traces, max_spans)` in Rust. Each must be at least 1; `EvalLimits::new` and the eval file refuse a zero (`` `max_traces` must be at least 1 ``). The same bounds apply wherever traces come from: `push_span`, `from_response`, `from_records`, the reader, the sessions of `session_dir` and `run_cases`. None of them truncates; each refuses at the bound.

## Related pages

- [Find what to evaluate](@/evals/method.md): what to look for when you read the traces you collected.
- [Build a test set](@/evals/cases.md): the cases a live run sends, and the expectations a trace is checked against.
- [Evaluate agents and tool use](@/evals/agents.md): checks over tool calls, transfers and routes.
- [The eval file](@/evals/eval-file.md): the `traces`, `live`, `limits` and `output` nodes.
- [Session log](@/plugins/session-log.md): the plugin whose recordings `from_session` reads.
