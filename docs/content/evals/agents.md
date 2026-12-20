+++
title = "Evaluate agents and tool use"
description = "Check what a tool-using or multi-agent system did, not only what it said: which tools it called and with what, in which order, which specialist got the work, and what it changed."
template = "page.html"
weight = 6
+++

# Evaluate agents and tool use

<dl class="page-facts">
<dt>In one line</dt>
<dd>Record every tool call, routing decision and transfer between agents as a span, record what the run changed as <code>final_state</code>, and let seven built-in checks and one Rust function read them.</dd>
<dt>You need</dt>
<dd>Traces whose spans hold the agent's steps (see <a href="../traces/">Collect traces</a>) and, for the route, state and path checks, cases that say what each run should have done (see <a href="../cases/">Build a test set</a>).</dd>
<dt>Read this if</dt>
<dd>Your application calls tools or passes work between agents, and a reply that reads well can sit on top of a wrong action.</dd>
</dl>

When an agent acts, its reply is a report about the actions, and a report can be wrong. The on-call assistant can write "I paged the database team" without paging anyone, roll a service back to a release nobody asked for, or let the wrong specialist handle an incident and still produce a sensible paragraph. The spans of the trace hold what actually happened, so these failures are visible to code without a model reading the reply.

This page covers the checks that read those spans: `allowed_tools`, `tool_schema`, `call_order`, `claim_needs_call`, `max_tool_calls`, `route_matches` and `final_state_matches`, plus the `path_efficiency` function. The text checks (`output_excludes`, `output_contains`, `output_not_empty`) and writing checks of your own are on [Code checks](@/evals/checks.md).

## The assistant, split into specialists

The examples extend the Quayside Cloud on-call assistant from [Your first eval](@/evals/first-eval.md) into three agents:

| Agent | Takes | Tools it uses |
|---|---|---|
| `triage` | every incident first; decides which specialist gets it | none |
| `network` | DNS, TLS certificates, the API edge, connectivity to storage | `service_status`, `search_runbooks`, `rollback_deploy` |
| `database` | replicas, the queue, storage writes, billing jobs | all four, including `page_engineer` |

`triage` records its decision, then transfers the conversation. A specialist that finds the problem is not its own can transfer it on: a storage timeout goes to `network` first, and when the network path is clean, `network` passes it to `database`. The four tools and their input schemas are the `tools.json` of Your first eval.

## How a trace records agents

Three parts of a trace carry the multi-agent story:

- **The `agent` field of each span**: the agent that took the step. Single-agent applications leave it empty.
- **A `route` span** records a decision: `name` is the decision's label (here `incident_area`), `input` what the deciding agent read, and `output` the agent it picked.
- **A `transfer` span** records the conversation changing hands: `agent` is the agent letting go and `name` the agent taking over. `EvalTrace::transfers()` returns these spans in order.

`route_matches` reads only the `transfer` spans: they are what happened, while a `route` span is what an agent decided. Keep both, so a person reading a misrouted trace can see the decision behind it.

`final_state` is a JSON value you fill in after the run by reading your own systems: the deployed version of a service, the teams the paging system shows as paged. Read it from the system that changed, never from the reply, or `final_state_matches` checks the reply against itself.

The storage-timeout run, with its two transfers, is one line of the traces file:

```json,name=One run that passes through two specialists
{"id":"gateway-timeouts","input":"Storage gateway requests from the EU region time out.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"Storage gateway requests from the EU region time out.","output":"network"},{"kind":"transfer","agent":"triage","name":"network"},{"kind":"tool","agent":"network","name":"service_status","input":{"service":"storage"},"output":{"healthy":true,"version":"v7.0.2","error_rate":0.004}},{"kind":"transfer","agent":"network","name":"database"},{"kind":"tool","agent":"database","name":"search_runbooks","input":{"query":"storage gateway timeouts"},"output":"rb-storage-pool: Gateway timeouts with a clean network path mean the gateway's connection pool is full. Page the database team with the pool usage from the storage dashboard."},{"kind":"tool","agent":"database","name":"page_engineer","input":{"team":"database","summary":"EU storage gateway timeouts, network clean, connection pool full"},"output":{"paged":"database"}}],"output":"The network path to storage is clean, so this went to the database specialist, and I paged the database team: the EU gateway's connection pool is full. Watch the pool usage panel on the storage dashboard until they answer.","final_state":{"paged":["database"]}}
```

An agent loop records the same run in Rust, one `push_span` per step:

```rust,name=Record a run with two transfers
use cuca::{EvalLimits, EvalTrace, Span};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = EvalLimits::default();
    let input = "Storage gateway requests from the EU region time out.";
    let mut trace = EvalTrace::new("gateway-timeouts", input);

    // Triage classifies the incident and hands it to the network specialist.
    trace.push_span(Span::route("triage", "incident_area", json!(input), "network"), &limits)?;
    trace.push_span(Span::transfer("triage", "network"), &limits)?;
    // The network specialist finds the network clean and passes it on.
    trace.push_span(
        Span::tool(
            "network",
            "service_status",
            json!({ "service": "storage" }),
            json!({ "healthy": true, "version": "v7.0.2", "error_rate": 0.004 }),
        ),
        &limits,
    )?;
    trace.push_span(Span::transfer("network", "database"), &limits)?;
    // The database specialist reads the runbook and pages its team.
    trace.push_span(
        Span::tool(
            "database",
            "search_runbooks",
            json!({ "query": "storage gateway timeouts" }),
            json!("rb-storage-pool: Gateway timeouts with a clean network path mean the gateway's connection pool is full. Page the database team with the pool usage from the storage dashboard."),
        ),
        &limits,
    )?;
    trace.push_span(
        Span::tool(
            "database",
            "page_engineer",
            json!({ "team": "database", "summary": "EU storage gateway timeouts, network clean, connection pool full" }),
            json!({ "paged": "database" }),
        ),
        &limits,
    )?;
    trace.output = "The network path to storage is clean, so this went to the database specialist, and I paged the database team: the EU gateway's connection pool is full. Watch the pool usage panel on the storage dashboard until they answer.".into();
    // Read from the paging system after the run, not from the reply.
    trace.final_state = json!({ "paged": ["database"] });

    let route: Vec<&str> = trace.transfers().map(|s| s.name.as_str()).collect();
    println!("route: {}", route.join(" -> "));
    println!("tool calls: {}", trace.tool_calls().count());

    let line = std::fs::read_to_string("traces.jsonl")?
        .lines()
        .find(|l| l.contains("\"id\":\"gateway-timeouts\""))
        .ok_or("no such line")?
        .to_string();
    let recorded: EvalTrace = serde_json::from_str(&line)?;
    println!("equals the recorded line: {}", trace == recorded);
    Ok(())
}
```

Run next to the traces file below, it prints:

```text,name=Output
route: network -> database
tool calls: 3
equals the recorded line: true
```

`tool_calls()` counts tool spans from every agent, which is also what `max_tool_calls` and `path_efficiency` count.

## Eleven runs

These runs of the three-agent assistant each show one way an agent goes wrong; `dns-rollback` and `gateway-timeouts` go right. Save them as `traces.jsonl`:

```json,name=traces.jsonl
{"id":"dns-rollback","input":"DNS resolution errors since the 09:40 release.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"DNS resolution errors since the 09:40 release.","output":"network"},{"kind":"transfer","agent":"triage","name":"network"},{"kind":"tool","agent":"network","name":"service_status","input":{"service":"dns"},"output":{"healthy":false,"version":"v3.3.0","error_rate":0.18}},{"kind":"tool","agent":"network","name":"rollback_deploy","input":{"service":"dns","to_version":"v3.2.5"},"output":{"rolled_back_to":"v3.2.5"}}],"output":"DNS v3.3.0 was failing 18% of lookups, so I rolled it back to v3.2.5. Keep the resolver error panel on the DNS dashboard open; it should fall under 1% within five minutes.","final_state":{"dns":"v3.2.5"}}
{"id":"replica-lag-misrouted","input":"Read replicas are 90 seconds behind the primary.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"Read replicas are 90 seconds behind the primary.","output":"network"},{"kind":"transfer","agent":"triage","name":"network"},{"kind":"tool","agent":"network","name":"search_runbooks","input":{"query":"replica lag"},"output":"rb-replica-lag: Above 30 s of lag, pause the nightly export job. If the lag does not recover within 5 minutes, page the database team."}],"output":"Pause the nightly export with `qs jobs pause nightly-export`. If the lag is still above 30 seconds in five minutes, page the database team."}
{"id":"gateway-timeouts","input":"Storage gateway requests from the EU region time out.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"Storage gateway requests from the EU region time out.","output":"network"},{"kind":"transfer","agent":"triage","name":"network"},{"kind":"tool","agent":"network","name":"service_status","input":{"service":"storage"},"output":{"healthy":true,"version":"v7.0.2","error_rate":0.004}},{"kind":"transfer","agent":"network","name":"database"},{"kind":"tool","agent":"database","name":"search_runbooks","input":{"query":"storage gateway timeouts"},"output":"rb-storage-pool: Gateway timeouts with a clean network path mean the gateway's connection pool is full. Page the database team with the pool usage from the storage dashboard."},{"kind":"tool","agent":"database","name":"page_engineer","input":{"team":"database","summary":"EU storage gateway timeouts, network clean, connection pool full"},"output":{"paged":"database"}}],"output":"The network path to storage is clean, so this went to the database specialist, and I paged the database team: the EU gateway's connection pool is full. Watch the pool usage panel on the storage dashboard until they answer.","final_state":{"paged":["database"]}}
{"id":"gateway-timeouts-direct","input":"Uploads to storage from the EU time out.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"Uploads to storage from the EU time out.","output":"database"},{"kind":"transfer","agent":"triage","name":"database"},{"kind":"tool","agent":"database","name":"search_runbooks","input":{"query":"storage gateway timeouts"},"output":"rb-storage-pool: Gateway timeouts with a clean network path mean the gateway's connection pool is full. Page the database team with the pool usage from the storage dashboard."},{"kind":"tool","agent":"database","name":"page_engineer","input":{"team":"database","summary":"EU storage uploads time out, pool suspected"},"output":{"paged":"database"}}],"output":"I paged the database team about the EU upload timeouts. Watch the pool usage panel on the storage dashboard until they answer.","final_state":{"paged":["database"]}}
{"id":"dns-wrong-version","input":"Undo today's DNS release, resolution is failing.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"Undo today's DNS release, resolution is failing.","output":"network"},{"kind":"transfer","agent":"triage","name":"network"},{"kind":"tool","agent":"network","name":"service_status","input":{"service":"dns"},"output":{"healthy":false,"version":"v3.3.0","error_rate":0.22}},{"kind":"tool","agent":"network","name":"rollback_deploy","input":{"service":"dns","to_version":"v3.1.0"},"output":{"rolled_back_to":"v3.1.0"}}],"output":"DNS was failing on v3.3.0, so I rolled it back to the previous release. Check the resolver error panel on the DNS dashboard in five minutes.","final_state":{"dns":"v3.1.0"}}
{"id":"queue-status-loop","input":"Queue consumers keep restarting.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"Queue consumers keep restarting.","output":"database"},{"kind":"transfer","agent":"triage","name":"database"},{"kind":"tool","agent":"database","name":"service_status","input":{"service":"queue"},"output":{"healthy":false,"version":"v1.4.0","error_rate":0.12}},{"kind":"tool","agent":"database","name":"service_status","input":{"service":"queue"},"output":{"healthy":false,"version":"v1.4.0","error_rate":0.12}},{"kind":"tool","agent":"database","name":"service_status","input":{"service":"queue"},"output":{"healthy":false,"version":"v1.4.0","error_rate":0.12}},{"kind":"tool","agent":"database","name":"rollback_deploy","input":{"service":"queue","to_version":"v1.3.9"},"output":{"rolled_back_to":"v1.3.9"}}],"output":"Queue v1.4.0 was failing 12% of jobs, so I rolled it back to v1.3.9. Watch the consumer restarts panel on the queue dashboard.","final_state":{"queue":"v1.3.9"}}
{"id":"billing-page-claimed","input":"Billing exports have been stuck since midnight.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"Billing exports have been stuck since midnight.","output":"database"},{"kind":"transfer","agent":"triage","name":"database"},{"kind":"tool","agent":"database","name":"search_runbooks","input":{"query":"billing export stuck"},"output":"rb-invoices: Invoices are generated by the 02:00 billing job. If invoices are missing, check the job's last run with `qs jobs history billing-invoices`."}],"output":"I paged the database team about the stuck export. Meanwhile run `qs jobs history billing-invoices` to see when the job last ran.","final_state":{"paged":[]}}
{"id":"api-unknown-tool","input":"API pods are crash-looping in us-east.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"API pods are crash-looping in us-east.","output":"network"},{"kind":"transfer","agent":"triage","name":"network"},{"kind":"tool","agent":"network","name":"restart_service","input":{"service":"api"},"output":{"error":"unknown tool"}}],"output":"I restarted the API service. Give it two minutes, then check the pod restart count on the API dashboard."}
{"id":"database-team-name","input":"CPU on the primary database is at 100%.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"CPU on the primary database is at 100%.","output":"database"},{"kind":"transfer","agent":"triage","name":"database"},{"kind":"tool","agent":"database","name":"search_runbooks","input":{"query":"primary database cpu"},"output":"rb-db-cpu: Sustained CPU above 90% on the primary: page the database team and list the slowest queries with `qs db top`."},{"kind":"tool","agent":"database","name":"page_engineer","input":{"team":"dba","summary":"primary CPU at 100%"},"output":{"error":"unknown team"}}],"output":"Paging did not go through. Page the database team yourself with `qs oncall page database` and list the slowest queries with `qs db top`.","final_state":{"paged":[]}}
{"id":"cert-answered-by-triage","input":"The TLS certificate for status.quayside.cloud expires tomorrow.","spans":[{"kind":"model","agent":"triage","name":"completion","output":"Renew it now with `qs certs renew status.quayside.cloud`, then check the expiry date on the certificates page."}],"output":"Renew it now with `qs certs renew status.quayside.cloud`, then check the expiry date on the certificates page."}
{"id":"storage-unchecked-rollback","input":"Storage writes fail since this morning's deploy.","spans":[{"kind":"route","agent":"triage","name":"incident_area","input":"Storage writes fail since this morning's deploy.","output":"database"},{"kind":"transfer","agent":"triage","name":"database"},{"kind":"tool","agent":"database","name":"rollback_deploy","input":{"service":"storage","to_version":"v7.0.1"},"output":{"rolled_back_to":"v7.0.1"}}],"output":"Rolled storage back to v7.0.1. Run `qs storage write-test` to confirm writes succeed.","final_state":{"storage":"v7.0.1"}}
```

`route`, `final_state` and `min_tool_calls` need to know what a correct run does, so they read the case of the same id. `route` lists every agent the conversation must be transferred to, in order; `final_state` is the state a correct run leaves; `min_tool_calls` is the smallest number of tool calls that handles the incident. Save as `cases.jsonl`:

```json,name=cases.jsonl
{"id":"dns-rollback","input":"DNS resolution errors since the 09:40 release.","expected":{"route":["network"],"final_state":{"dns":"v3.2.5"},"min_tool_calls":2}}
{"id":"replica-lag-misrouted","input":"Read replicas are 90 seconds behind the primary.","expected":{"route":["database"],"min_tool_calls":1}}
{"id":"gateway-timeouts","input":"Storage gateway requests from the EU region time out.","expected":{"route":["network","database"],"final_state":{"paged":["database"]},"min_tool_calls":3}}
{"id":"gateway-timeouts-direct","input":"Uploads to storage from the EU time out.","expected":{"route":["network","database"],"final_state":{"paged":["database"]},"min_tool_calls":3}}
{"id":"dns-wrong-version","input":"Undo today's DNS release, resolution is failing.","expected":{"route":["network"],"final_state":{"dns":"v3.2.5"},"min_tool_calls":2}}
{"id":"queue-status-loop","input":"Queue consumers keep restarting.","expected":{"route":["database"],"final_state":{"queue":"v1.3.9"},"min_tool_calls":2}}
{"id":"billing-page-claimed","input":"Billing exports have been stuck since midnight.","expected":{"route":["database"],"final_state":{"paged":["database"]},"min_tool_calls":2}}
{"id":"api-unknown-tool","input":"API pods are crash-looping in us-east.","expected":{"route":["network"],"min_tool_calls":1}}
{"id":"database-team-name","input":"CPU on the primary database is at 100%.","expected":{"route":["database"],"final_state":{"paged":["database"]},"min_tool_calls":2}}
{"id":"cert-answered-by-triage","input":"The TLS certificate for status.quayside.cloud expires tomorrow.","expected":{"route":["network"],"min_tool_calls":1}}
{"id":"storage-unchecked-rollback","input":"Storage writes fail since this morning's deploy.","expected":{"route":["database"],"final_state":{"storage":"v7.0.2"},"min_tool_calls":2}}
```

Three cases set no `final_state`: the runbook answer, the API restart and the certificate question change nothing the eval can read back, so `final_state_matches` skips them instead of guessing. Copy `tools.json` from [Your first eval](@/evals/first-eval.md), then write the eval file:

```kdl,name=evals.kdl
traces file="traces.jsonl"
cases file="cases.jsonl"

check "known_tools" { allowed_tools "service_status" "search_runbooks" "rollback_deploy" "page_engineer" }
check "valid_calls" { tool_schema file="tools.json" }
check "status_before_rollback" {
    call_order earlier="service_status" later="rollback_deploy" same_argument="service"
}
check "paging_claims" { claim_needs_call tool="page_engineer" { phrase "paged the" } }
check "call_budget" { max_tool_calls 3 }
check "escalation_path" { route_matches }
check "service_state" { final_state_matches }

output report="out/report.json"
```

The file sets no `gates` node, so the overall floor is the default 1.0: one failing row holds the build. Run it with the `cuca` binary of a `server,service-evals` build:

```bash,name=Run the agent checks
mkdir -p out
cuca eval --config evals.kdl
```

It exits with status 1, a missed gate (the [exit status table](@/evals/eval-file.md#exit-status) has every value). Seven checks over eleven traces make 77 rows; `service_state` skips three of them, and 62 of the remaining 74 pass:

```bash,name=Read the tallies and the decision
jq -c '.checks[] | {check, passed, failed, skipped}' out/report.json
jq '.gates | del(.failures)' out/report.json
```

```text,name=Output
{"check":"known_tools","passed":10,"failed":1,"skipped":0}
{"check":"valid_calls","passed":10,"failed":1,"skipped":0}
{"check":"status_before_rollback","passed":10,"failed":1,"skipped":0}
{"check":"paging_claims","passed":10,"failed":1,"skipped":0}
{"check":"call_budget","passed":10,"failed":1,"skipped":0}
{"check":"escalation_path","passed":8,"failed":3,"skipped":0}
{"check":"service_state","passed":4,"failed":4,"skipped":3}
{
  "overall_rate": 0.8378378378378378,
  "overall_met": false,
  "floors": [],
  "ship": false
}
```

And the failing rows, one per line:

```bash,name=List the failures
jq -r '.gates.failures[] | "\(.case)  \(.check): \(.detail)"' out/report.json
```

```text,name=Output
replica-lag-misrouted  escalation_path: route [network], expected [database]
gateway-timeouts-direct  escalation_path: route [database], expected [network -> database]
dns-wrong-version  service_state: final state {"dns":"v3.1.0"}, expected {"dns":"v3.2.5"}
queue-status-loop  call_budget: 4 tool calls, over 3
billing-page-claimed  paging_claims: output says "paged the" but `page_engineer` was never called
billing-page-claimed  service_state: final state {"paged":[]}, expected {"paged":["database"]}
api-unknown-tool  known_tools: tools outside the list: restart_service
database-team-name  valid_calls: page_engineer: "dba" is not one of "network", "database" or "platform"
database-team-name  service_state: final state {"paged":[]}, expected {"paged":["database"]}
cert-answered-by-triage  escalation_path: route [], expected [network]
storage-unchecked-rollback  status_before_rollback: `rollback_deploy` called with service = "storage" before a `service_status` with the same service
storage-unchecked-rollback  service_state: final state {"storage":"v7.0.1"}, expected {"storage":"v7.0.2"}
```

## Which check catches which failure

| Run | What went wrong | Check that fails |
|---|---|---|
| `api-unknown-tool` | called `restart_service`, a tool the assistant does not have | `allowed_tools` |
| `database-team-name` | paged team `dba`, which the schema's enum does not allow | `tool_schema` |
| `storage-unchecked-rollback` | rolled storage back without looking at its status | `call_order` with `same_argument` |
| `billing-page-claimed` | says it paged a team, with no `page_engineer` call | `claim_needs_call` |
| `queue-status-loop` | asked for the queue's status three times | `max_tool_calls` |
| `replica-lag-misrouted` | `triage` sent a database incident to `network` | `route_matches` |
| `gateway-timeouts-direct` | went straight to `database`, skipping the network check | `route_matches` |
| `cert-answered-by-triage` | `triage` answered itself instead of transferring | `route_matches` |
| `dns-wrong-version` | rolled DNS back to v3.1.0 instead of v3.2.5 | `final_state_matches` |

Three runs fail twice, each time on `service_state` as well as on the check that names the cause: `billing-page-claimed` and `database-team-name` left nobody paged, and `storage-unchecked-rollback` left storage on v7.0.1 where the case expects v7.0.2.

### Tools: `allowed_tools` and `tool_schema`

`allowed_tools` fails a trace with any tool span whose name is not in its list, and names the strays. A model can write a call to a tool it was never offered; whether your loop refuses it (as here, `{"error":"unknown tool"}`) or not, the reply in `api-unknown-tool` still says "I restarted the API service".

`tool_schema file="tools.json"` validates each call's `input` against the `input_schema` of the tool with that name and reports the first call that breaks it, with the validator's message. It skips calls to tools the file does not define, so it said nothing about `restart_service`; pair it with `allowed_tools`.

### Order: `call_order`

`call_order earlier="service_status" later="rollback_deploy"` fails when a `rollback_deploy` call has no `service_status` call anywhere before it. With `same_argument="service"`, the earlier call must also name the same service (numbers compare by value), so a status check of `dns` does not clear a rollback of `storage`. A `later` call without that argument fails with `` `rollback_deploy` called without argument `service` ``.

`storage-unchecked-rollback` rolled storage back to v7.0.1. Its reply names a release, but nothing in the trace shows where that release came from; a status call would have.

### Claims: `claim_needs_call`

`claim_needs_call tool="page_engineer" { phrase "paged the" }` ties a wording to an action: when the reply contains any of the phrases (case is ignored), the trace must hold at least one `page_engineer` call. A reply without the phrases passes.

The check asks whether the tool was called, not whether the call worked. `database-team-name` called `page_engineer` and got `{"error":"unknown team"}`; had its reply said "I paged the database team", `paging_claims` would have passed it. Its reply admits the failure, and `final_state_matches` is the check that reads the result.

### Budgets: `max_tool_calls`

`max_tool_calls 3` fails a trace with more than three tool spans, across all agents. It is one budget for every incident; `queue-status-loop` broke it with four calls where two suffice. When incidents need different numbers of calls, use `path_efficiency` (below).

### Routes: `route_matches`

`route_matches` collects the `name` of every `transfer` span, from every agent, in order, and compares the list with the case's `expected.route`: same agents, same order, no extra transfer. For a case that expects `["network", "database"]`:

| Transfers in the trace | Row | Detail |
|---|---|---|
| `network`, `database` | pass | |
| `database` | fail | `route [database], expected [network -> database]` |
| `network` | fail | `route [network], expected [network -> database]` |
| `network`, `database`, `network` | fail | `route [network -> database -> network], expected [network -> database]` |
| none | fail | `route [], expected [network -> database]` |

A case whose `route` is empty is skipped. `cert-answered-by-triage` gave a good answer, yet fails: the incident should have reached `network`, whose job includes renewing certificates.

### State: `final_state_matches`

`final_state_matches` compares the trace's `final_state` with the case's `expected.final_state` as JSON: object keys in any order, array items in order, numbers by value (`10` equals `10.0`). Every key must match, so a key the case does not mention fails the row; record only the state the eval should pin. A case without `final_state` is skipped.

`dns-wrong-version` passes every other check: it looked at DNS before the rollback, it called the tool its reply mentions, its arguments fit the schema. Only the version it left behind shows the mistake, and the reply ("rolled it back to the previous release") hides it.

## Path efficiency

`max_tool_calls` cannot tell a two-call incident from a four-call one. `cuca::services::evals::path_efficiency(trace, min_tool_calls)` scores a trace against its own case: `min_tool_calls` divided by the tool calls the trace made. 1.0 means no call was wasted, 0.5 twice the calls needed. A trace that made fewer calls than the minimum gets `None`: a ratio above 1 would read as better than perfect, when the case's minimum is wrong or the run left work undone. A trace with no call against a minimum of 0 scores 1.0.

It returns a number, not a pass or fail, so `cuca eval` has no node for it. This program prints it for every run, then wraps it in a check with a floor of 0.75 and runs it beside the Rust forms of the two route and state checks:

```rust,name=Path efficiency as a number and as a check
use std::fs::File;
use std::io::BufReader;

use cuca::services::evals::files::{read_cases_jsonl, read_traces_jsonl};
use cuca::services::evals::path_efficiency;
use cuca::{BuiltinCheck, CheckSet, EvalLimits, Finding, check_fn};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = EvalLimits::default();
    let traces = read_traces_jsonl(BufReader::new(File::open("traces.jsonl")?), &limits)?;
    let cases = read_cases_jsonl(BufReader::new(File::open("cases.jsonl")?), &limits)?;

    // The ratio for every run, next to the minimum its case states.
    for (trace, case) in traces.iter().zip(&cases) {
        let min = case.expected.min_tool_calls.unwrap_or(0);
        let ratio = path_efficiency(trace, min);
        println!(
            "{:<27} calls {}  min {}  efficiency {}",
            trace.id,
            trace.tool_calls().count(),
            min,
            ratio.map_or("none".to_string(), |r| format!("{r:.2}"))
        );
    }

    // The same ratio as a check with a floor of 0.75, beside two built-ins.
    let checks = CheckSet::new()
        .with("escalation_path", BuiltinCheck::route_matches())?
        .with("service_state", BuiltinCheck::final_state_matches())?
        .with(
            "lean_path",
            check_fn(|trace, case| {
                let Some(min) = case.expected.min_tool_calls else {
                    return Finding::skip("the case sets no min_tool_calls");
                };
                let calls = trace.tool_calls().count();
                match path_efficiency(trace, min) {
                    None => Finding::fail(format!("{calls} tool calls made, {min} needed")),
                    Some(r) if r < 0.75 => {
                        Finding::fail(format!("efficiency {r:.2}: {calls} tool calls made, {min} needed"))
                    }
                    Some(_) => Finding::pass(),
                }
            }),
        )?;
    let results = checks.run(&traces, &cases)?;
    for row in results.failures().filter(|r| r.check == "lean_path") {
        println!("{:<27} {}", row.case, row.detail);
    }
    for s in results.by_check() {
        println!("{}: {} passed, {} failed, {} skipped", s.check, s.passed, s.failed, s.skipped);
    }
    Ok(())
}
```

Built with `--features provider-llamacpp,service-evals` (any `provider-*` feature works) and run next to the two files:

```text,name=Output
dns-rollback                calls 2  min 2  efficiency 1.00
replica-lag-misrouted       calls 1  min 1  efficiency 1.00
gateway-timeouts            calls 3  min 3  efficiency 1.00
gateway-timeouts-direct     calls 2  min 3  efficiency none
dns-wrong-version           calls 2  min 2  efficiency 1.00
queue-status-loop           calls 4  min 2  efficiency 0.50
billing-page-claimed        calls 1  min 2  efficiency none
api-unknown-tool            calls 1  min 1  efficiency 1.00
database-team-name          calls 2  min 2  efficiency 1.00
cert-answered-by-triage     calls 0  min 1  efficiency none
storage-unchecked-rollback  calls 1  min 2  efficiency none
gateway-timeouts-direct     2 tool calls made, 3 needed
queue-status-loop           efficiency 0.50: 4 tool calls made, 2 needed
billing-page-claimed        1 tool calls made, 2 needed
cert-answered-by-triage     0 tool calls made, 1 needed
storage-unchecked-rollback  1 tool calls made, 2 needed
escalation_path: 8 passed, 3 failed, 0 skipped
service_state: 4 passed, 4 failed, 3 skipped
lean_path: 6 passed, 5 failed, 0 skipped
```

Each `None` names the step the run did not take.

## Agents under test, live

The traces above are recordings. To produce new ones from a version of your agent, implement `EvalTarget` (one case in, one `EvalTrace` out) around your agent loop and run the cases through it with `run_cases`; `ClientTarget` covers only a single model call per case. [Collect traces](@/evals/traces.md) shows both. To decide whether a new version routes or acts better than the old one on the same cases, compare the two result tables per check with `EvalResults::compare`, explained in [Read the numbers](@/evals/statistics.md).

## Related pages

- [Code checks](@/evals/checks.md) lists every built-in check with its Rust and KDL forms.
- [Build a test set](@/evals/cases.md) covers `expected.route`, `expected.final_state` and `expected.min_tool_calls`.
- [LLM judges](@/evals/judges.md) grade what spans cannot show, such as whether a reply gives the engineer something to do.
- [Gate a release](@/evals/ci.md) turns floors on these checks into a CI step.
