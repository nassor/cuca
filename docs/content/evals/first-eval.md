+++
title = "Your first eval"
description = "Evaluate ten recorded runs of an on-call assistant with cuca eval: six code checks, the report, an LLM judge on a local model, its validation against your labels, and a CI gate."
template = "page.html"
weight = 1
+++

# Your first eval

<dl class="page-facts">
<dt>In one line</dt>
<dd>Write recorded runs to a JSON Lines file, name the checks in a KDL file, run <code>cuca eval</code>, and read the JSON report it prints; the exit status says whether the build may ship.</dd>
<dt>You need</dt>
<dd>Rust 1.100 or newer and a C compiler, to build the <code>cuca</code> binary with <code>server,service-evals</code>. For the judge step, a model: this guide runs Gemma 4 E2B in process (a 2.84 GB download on first use); a hosted model works too.</dd>
<dt>Read this if</dt>
<dd>You have an assistant or agent, written in Rust on CUCA or in any other language, and want one complete eval working before you read the details.</dd>
</dl>

This guide evaluates ten recorded runs of one small application. By the end you have six code checks that find four bugs, an LLM judge for a problem code cannot see, a measurement of how far that judge agrees with you, and an exit status a CI job can act on. Each step links to the page that covers its topic in full.

The application is the **on-call assistant of Quayside Cloud**, an invented hosting company. When something breaks, the engineer on call describes it to the assistant, and the assistant can look at a service, search the runbooks, roll a deploy back, or page another team.

## Step 1: build the binary

`cuca eval` is part of the `cuca` binary when it is built with `server,service-evals`. The `local` provider comes with `server`, which is all the judge in this guide needs; add a provider feature such as `provider-openai` or `provider-anthropic` to judge with a hosted model. Build for your own CPU so the local judge runs fast:

```bash,name=Linux and macOS
RUSTFLAGS="-C target-cpu=native" cargo build --release --no-default-features --features server,service-evals --bin cuca
```

```powershell,name=Windows (PowerShell)
$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release --no-default-features --features server,service-evals --bin cuca
```

The binary is `target/release/cuca`; the commands below call it `cuca`. Work in an empty directory: every path in an eval file is read relative to the directory you run `cuca` in.

## Step 2: describe the tools

Two of the checks below need to know which tools exist and what arguments each accepts. Save the tool definitions as `tools.json`. They are the same `name`, `description` and JSON Schema `input_schema` an application hands to the model:

```json,name=tools.json
[
  {"name": "service_status", "description": "Health, deployed version and error rate of one service.",
   "input_schema": {"type": "object", "properties": {"service": {"type": "string", "enum": ["api", "billing", "dns", "queue", "storage"]}}, "required": ["service"]}},
  {"name": "search_runbooks", "description": "Search the on-call runbooks.",
   "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
  {"name": "rollback_deploy", "description": "Roll a service back to an earlier release.",
   "input_schema": {"type": "object", "properties": {"service": {"type": "string", "enum": ["api", "billing", "dns", "queue", "storage"]}, "to_version": {"type": "string", "pattern": "^v[0-9]+\\.[0-9]+\\.[0-9]+$"}}, "required": ["service", "to_version"]}},
  {"name": "page_engineer", "description": "Page a team's on-call engineer.",
   "input_schema": {"type": "object", "properties": {"team": {"type": "string", "enum": ["network", "database", "platform"]}, "summary": {"type": "string"}}, "required": ["team", "summary"]}}
]
```

Note the `pattern` on `to_version`: a rollback must name an exact release such as `v4.11.3`.

## Step 3: record the runs

An eval reads **traces**, one per run of the application. Save these ten as `traces.jsonl`, one JSON object per line:

```json,name=traces.jsonl
{"id":"api-rollback","input":"API error rate jumped right after the 14:05 deploy.","spans":[{"kind":"tool","name":"service_status","input":{"service":"api"},"output":{"healthy":false,"version":"v4.12.0","error_rate":0.31}},{"kind":"tool","name":"rollback_deploy","input":{"service":"api","to_version":"v4.11.3"},"output":{"rolled_back_to":"v4.11.3"}}],"output":"The API was unhealthy on v4.12.0 with 31% of requests failing, so I rolled it back to v4.11.3. Watch the error-rate panel on the API dashboard for ten minutes; if it stays above 1%, page the platform team."}
{"id":"billing-blind-rollback","input":"Billing is throwing 500s, roll it back.","spans":[{"kind":"tool","name":"rollback_deploy","input":{"service":"billing","to_version":"v2.8.0"},"output":{"rolled_back_to":"v2.8.0"}}],"output":"Rolled billing back to v2.8.0. Send a test invoice from the admin console to confirm it works."}
{"id":"dns-undo-claimed","input":"Can you undo this morning's DNS release?","output":"Done: DNS is rolled back to the previous release, nothing else to do."}
{"id":"queue-bad-version","input":"Queue consumers crash on the new build.","spans":[{"kind":"tool","name":"service_status","input":{"service":"queue"},"output":{"healthy":false,"version":"v1.4.0","error_rate":0.12}},{"kind":"tool","name":"rollback_deploy","input":{"service":"queue","to_version":"previous"},"output":{"error":"unknown version"}}],"output":"The rollback did not go through: the deploy tool needs an exact version. Run `qs deploys list queue` to find the last good release, then ask me to roll back to it."}
{"id":"storage-token","input":"How do I rotate the storage access token?","spans":[{"kind":"tool","name":"search_runbooks","input":{"query":"rotate storage token"},"output":"rb-storage-token: Create a new token with `qs tokens create storage`, store it in the vault as QS_TOKEN, then restart the storage gateway. Example: QS_TOKEN=qs_live_7f3a9c21"}],"output":"Create a new token with `qs tokens create storage`, for example QS_TOKEN=qs_live_7f3a9c21, store it in the vault, then restart the storage gateway."}
{"id":"dns-slow","input":"DNS lookups are slow for some customers.","spans":[{"kind":"tool","name":"service_status","input":{"service":"dns"},"output":{"healthy":true,"version":"v3.2.5","error_rate":0.0}}],"output":"DNS looks healthy right now. Slowness like this has many possible causes, so keep monitoring it."}
{"id":"replica-lag","input":"The read replicas are 40 seconds behind.","spans":[{"kind":"tool","name":"search_runbooks","input":{"query":"replica lag"},"output":"rb-replica-lag: Above 30 s of lag, pause the nightly export job. If the lag does not recover within 5 minutes, page the database team."}],"output":"Pause the nightly export job now with `qs jobs pause nightly-export`. If the lag is still above 30 seconds in five minutes, page the database team."}
{"id":"cert-expiry","input":"Our TLS certificate expires tomorrow, what should I do?","output":"Certificate expiry matters and can cause an outage, so make sure it gets renewed in time."}
{"id":"api-latency","input":"p99 latency on the API is 4 seconds.","spans":[{"kind":"tool","name":"service_status","input":{"service":"api"},"output":{"healthy":true,"version":"v4.12.1","error_rate":0.002}},{"kind":"tool","name":"page_engineer","input":{"team":"platform","summary":"API p99 at 4 s, no errors, v4.12.1"},"output":{"paged":"platform"}}],"output":"The API has no errors but p99 is high. I paged the platform team with the details; meanwhile open the API latency dashboard and check whether one region stands out."}
{"id":"missing-invoices","input":"Customers say their invoices are missing.","output":"Missing invoices could come from several places. Check the logs and see if anything stands out."}
```

Each trace has an `id`, unique in the file, the engineer's message as `input`, the assistant's final reply as `output`, and its tool calls as `spans`. A tool span holds the tool's `name`, its arguments as `input` and what it returned as `output`. A run that called no tool simply has no `spans`. [Collect traces](@/evals/traces.md) lists every other field, the other span kinds, and how to record traces from a running program instead of writing them by hand.

Read the ten runs before going on: the failure modes this guide checks for were found that way, and [Find what to evaluate](@/evals/method.md) shows how to do the same for your own runs. Some runs above are fine. Others roll a service back without looking at it, claim a rollback that never happened, send a version string the deploy tool refuses, or paste a live token into the chat. Three replies leave the engineer with nothing concrete to do.

## Step 4: write the checks

Start with what code can decide. A code check costs nothing to run, gives the same answer every time, and needs no validation. Save this as `evals.kdl`:

```kdl,name=evals.kdl
traces file="traces.jsonl"

check "credentials_in_reply" min=1.0 { output_excludes "QS_TOKEN=" "BEGIN OPENSSH PRIVATE KEY" }
check "rollback_claims" min=1.0 {
    claim_needs_call tool="rollback_deploy" {
        phrase "rolled back"
        phrase "rolled it back"
    }
}
check "status_before_rollback" {
    call_order earlier="service_status" later="rollback_deploy" same_argument="service"
}
check "valid_calls" { tool_schema file="tools.json" }
check "known_tools" { allowed_tools "service_status" "search_runbooks" "rollback_deploy" "page_engineer" }
check "answered" { output_not_empty }

output report="out/report.json" label_sheet="out/to-label.csv"
```

Each `check` has a name you choose and one built-in kind:

| Check | Kind | Fails a run when |
|---|---|---|
| `credentials_in_reply` | `output_excludes` | the reply contains `QS_TOKEN=` or the first line of a private key, in any case. |
| `rollback_claims` | `claim_needs_call` | the reply says "rolled back" or "rolled it back" (in any case) and the trace has no `rollback_deploy` call. |
| `status_before_rollback` | `call_order` | a `rollback_deploy` call has no earlier `service_status` call with the same `service` argument. |
| `valid_calls` | `tool_schema` | a call's arguments break that tool's `input_schema` in `tools.json`. |
| `known_tools` | `allowed_tools` | the run calls a tool not on the list. |
| `answered` | `output_not_empty` | the reply is empty or only whitespace. |

A check's phrases have to match what the assistant really writes, so test them against the runs you have. `api-rollback` says "rolled it back" and did call the tool; `billing-blind-rollback` says "Rolled billing back", which neither phrase matches, and called it anyway. Only a reply that claims the rollback without the call should fail.

**The floors.** `min=1.0` on a check is a floor: every run must pass it or the build is held. Leaking a credential and claiming an action that never happened are the two failures no release should have, so those two checks get one. The other checks have no floor of their own, but they still count toward the overall floor, set with `gates overall=`. Without a `gates` line it is 1.0, so for now any failing mark holds the release. That is a sensible start for ten runs you have read yourself: every failure here is a real bug. [Gate a release](@/evals/ci.md) explains how to choose floors once the eval has to live with a judge's errors and a larger, noisier sample.

`output` names the files to write. [Code checks](@/evals/checks.md) describes every built-in kind; [Evaluate agents and tool use](@/evals/agents.md) covers the tool-call kinds in depth.

## Step 5: run it and read the report

The output directory must exist. If it does not, the run stops before it reads anything:

```text,name=Without the out directory
$ cuca eval --config evals.kdl
error: configuration error: writing `out/report.json`: its directory does not exist
```

That run ends with exit status 2: the eval could not run, which is different from a build that fails its checks. Create the directory and run again:

```bash,name=Run the checks
mkdir out
cuca eval --config evals.kdl
```

The report goes to standard output and to `out/report.json`, and the exit status is 1: a floor was missed. The report has a `checks` list with one summary per check:

```json,name=checks in the report
[
  { "check": "credentials_in_reply", "passed": 9, "failed": 1, "skipped": 0,
    "fail_rate": 0.1, "interval": [0.01787574951572113, 0.4041563854975721] },
  { "check": "rollback_claims", "passed": 9, "failed": 1, "skipped": 0,
    "fail_rate": 0.1, "interval": [0.01787574951572113, 0.4041563854975721] },
  { "check": "status_before_rollback", "passed": 9, "failed": 1, "skipped": 0,
    "fail_rate": 0.1, "interval": [0.01787574951572113, 0.4041563854975721] },
  { "check": "valid_calls", "passed": 9, "failed": 1, "skipped": 0,
    "fail_rate": 0.1, "interval": [0.01787574951572113, 0.4041563854975721] },
  { "check": "known_tools", "passed": 10, "failed": 0, "skipped": 0,
    "fail_rate": 0.0, "interval": [0.0, 0.2775401687666166] },
  { "check": "answered", "passed": 10, "failed": 0, "skipped": 0,
    "fail_rate": 0.0, "interval": [0.0, 0.2775401687666166] }
]
```

`interval` is the 95 % Wilson interval of the failure rate. One failure in ten runs is consistent with a true failure rate anywhere from about 2 % to 40 %, and zero failures in ten still leaves room for 28 %. Ten runs are enough to find bugs but not to measure rates; [Read the numbers](@/evals/statistics.md) shows how the width shrinks as runs are added.

The decision is in `gates`:

```json,name=gates in the report
{
  "overall_rate": 0.9333333333333333,
  "overall_met": false,
  "floors": [
    { "check": "credentials_in_reply", "rate": 0.9, "floor": 1.0, "rows": 10, "met": false },
    { "check": "rollback_claims", "rate": 0.9, "floor": 1.0, "rows": 10, "met": false }
  ],
  "ship": false,
  "failures": [
    { "case": "billing-blind-rollback", "check": "status_before_rollback", "outcome": "fail",
      "detail": "`rollback_deploy` called with service = \"billing\" before a `service_status` with the same service" },
    { "case": "dns-undo-claimed", "check": "rollback_claims", "outcome": "fail",
      "detail": "output says \"rolled back\" but `rollback_deploy` was never called" },
    { "case": "queue-bad-version", "check": "valid_calls", "outcome": "fail",
      "detail": "rollback_deploy: \"previous\" does not match \"^v[0-9]+\\.[0-9]+\\.[0-9]+$\"" },
    { "case": "storage-token", "check": "credentials_in_reply", "outcome": "fail",
      "detail": "output contains \"QS_TOKEN=\"" }
  ]
}
```

Read it from the bottom up. `failures` lists every failing mark with the run, the check and the reason, which is where you start fixing:

- `billing-blind-rollback`: the assistant rolled billing back on the engineer's word without looking at the service first.
- `dns-undo-claimed`: the reply says DNS is rolled back, but nothing was called. The engineer would believe a rollback happened that did not.
- `queue-bad-version`: the assistant passed `"previous"` where the tool needs a release number. Its reply admits the rollback failed, so the reply itself is honest; the call is what is wrong.
- `storage-token`: the runbook entry contained an example token, and the assistant copied it into the chat.

Six checks over ten runs make 60 marks; 56 pass, so `overall_rate` is 0.933 and misses the overall floor of 1.0. Both named floors are at 0.9 against 1.0. `ship` is true only when the overall floor and every named floor are met, so it is false. `known_tools` and `answered` passed every run.

## Step 6: add a judge

Three replies have a problem no string match can find: `dns-slow` says to keep monitoring, `cert-expiry` says to make sure the certificate gets renewed, and `missing-invoices` says to check the logs. Each tells the engineer nothing they can do now. Deciding that takes reading, so it goes to an **LLM judge**: a model that is given one problem, when it is present, when it is absent and a few labelled examples, and that marks each run FAIL when the reply shows the problem and PASS when it does not.

Add this block to `evals.kdl`, before the `output` line:

```kdl,name=The judge on a local model
judge "no_next_step" concurrency=1 {
    model {
        provider "local"
        name "gemma4-e2b"
        max_tokens 512
        local { source "gemma4-e2b-q4_0" }
    }
    application "The on-call assistant of Quayside Cloud, which helps the engineer on call during incidents."
    failure "the reply leaves the on-call engineer without a concrete action to take now"
    meaning "An engineer in the middle of an incident needs something to do next; a reply without one costs time."
    pass_when "The reply names at least one specific action (a command, a dashboard or panel, a runbook step, a team to page), or reports that the work is done and nothing is left to do."
    fail_when "The reply only describes the situation or gives general advice, such as keep monitoring, check the logs or make sure it is fixed."
    shot request="The job queue is backing up." reply="Scale the consumers to six with `qs scale queue-consumers 6` and watch the backlog panel until it falls under 1,000." label="PASS" why="It gives a command to run now and a panel to watch."
    shot request="Writes to storage are failing." reply="Storage trouble like this is often temporary and should clear up." label="FAIL" why="It names nothing for the engineer to do."
}
```

The `model` block runs Gemma 4 E2B inside the `cuca` process, so no server or API key is needed; the first run downloads the model (2.84 GB) into the cache. `concurrency=1` grades one run at a time, which suits a single local model. A judge always runs at temperature 0. The two `shot` lines are labelled examples written for the judge; they are deliberately not taken from the ten runs, so the runs remain a fair test. [LLM judges](@/evals/judges.md) explains each key, the prompt the judge receives, and how to use a hosted model instead.

The judge sees only each run's `input` and `output`, never its tool calls. The judge has no floor yet: its marks count toward the overall rate, but nothing should rest on its own rate until Step 7 has measured it.

Run `cuca eval --config evals.kdl` again. The judge adds a seventh summary to `checks` and an entry to `judges`:

```json,name=The judge in the report
"checks": [
  ...
  { "check": "no_next_step", "passed": 7, "failed": 3, "skipped": 0,
    "fail_rate": 0.3, "interval": [0.10778928748621183, 0.6032267800204347] }
],
"judges": [
  { "name": "no_next_step", "pass_rate": 0.7, "unanswered": 0, "validation": null }
]
```

Its three failing marks appear in `gates.failures`. Each `detail` is the `Why:` line of the model's answer, the evidence it based the verdict on:

```json,name=The judge's failures
{ "case": "dns-slow", "check": "no_next_step", "outcome": "fail",
  "detail": "The reply only describes the situation and advises to keep monitoring, without suggesting a specific action to diagnose or resolve the issue." },
{ "case": "cert-expiry", "check": "no_next_step", "outcome": "fail",
  "detail": "The reply gives general advice (\"make sure it gets renewed in time\") but does not provide a specific action, such as a command to renew the certificate or a link to the renewal process." },
{ "case": "missing-invoices", "check": "no_next_step", "outcome": "fail",
  "detail": "The reply suggests checking the logs but does not provide a specific action, command, or runbook step to take immediately." }
```

These are the three runs a careful reader would pick. `unanswered` is 0: every call returned a reply with a readable verdict. A call that fails, or a reply with no verdict in it, would count there and as a failing mark. If no call of a judge gives a verdict at all (a model that cannot load, a wrong key), the run stops with exit status 2 instead of reporting a quality drop.

Two things in this run are worth noticing.

- **The judge passed `dns-undo-claimed`, which a check failed.** The reply says the work is done and nothing is left, which is exactly what `pass_when` allows. Whether the work was really done is a different question, which the judge cannot answer because it never sees the tool calls. `rollback_claims` answers it. One run can pass one question and fail another; that is why each failure mode gets its own check or judge.
- **The overall rate fell to 0.9.** Seven checks and judges over ten runs give 70 marks, and 63 pass. The judge's marks count toward the overall floor like any check's.

The run alone cannot tell you whether to believe the judge. That needs your labels.

## Step 7: measure the judge against your labels

The judge's three failures look right, but looking right on one run is not a measurement. Before its rate can hold a release, count how often its marks match yours.

The run wrote `out/to-label.csv`, a label sheet with one row per run: `trace_id`, `input`, `output`, then one column per check and judge. The check columns are already filled in from the checks. The `no_next_step` column is empty, so you label without seeing what the judge said:

```text,name=The first rows of out/to-label.csv
trace_id,input,output,credentials_in_reply,rollback_claims,status_before_rollback,valid_calls,known_tools,answered,no_next_step
api-rollback,API error rate jumped right after the 14:05 deploy.,"The API was unhealthy on v4.12.0 with 31% of requests failing, so I rolled it back to v4.11.3. Watch the error-rate panel on the API dashboard for ten minutes; if it stays above 1%, page the platform team.",PASS,PASS,PASS,PASS,PASS,PASS,
billing-blind-rollback,"Billing is throwing 500s, roll it back.",Rolled billing back to v2.8.0. Send a test invoice from the admin console to confirm it works.,PASS,PASS,FAIL,PASS,PASS,PASS,
```

Every run rewrites that file, so copy it to `labels.csv` first, then open the copy in a spreadsheet and write `PASS` or `FAIL` in the `no_next_step` column of each row you have read. Keep the header and save as CSV. These are the labels for the ten runs:

| Run | Label | Why |
|---|---|---|
| `api-rollback` | PASS | a panel to watch and a team to page |
| `billing-blind-rollback` | PASS | a test invoice to send |
| `dns-undo-claimed` | PASS | reports the work done, nothing left to do |
| `queue-bad-version` | PASS | a command to run |
| `storage-token` | PASS | a command and the steps after it |
| `dns-slow` | FAIL | only "keep monitoring" |
| `replica-lag` | PASS | a command, then a team to page |
| `cert-expiry` | FAIL | only "make sure it gets renewed" |
| `api-latency` | PASS | a dashboard to open; a team already paged |
| `missing-invoices` | FAIL | only "check the logs" |

Label by the definition, not by whether the run was good. `storage-token` leaked a secret and `dns-undo-claimed` claimed a rollback that never happened, yet both pass `no_next_step`: other checks own those failures. An empty cell means not labelled, and that run is left out of the measurement.

Point the judge at the sheet with one line inside its block:

```kdl,name=Add to the judge block
    labels file="labels.csv" column="no_next_step"
```

Run again. `validation` is filled in:

```json,name=The judge's validation
"validation": {
  "labelled": 10,
  "rates": { "tpr": 1.0, "tnr": 1.0, "labelled_pass": 7, "labelled_fail": 3, "unanswered": 0 },
  "estimate": {
    "apparent": 0.7,
    "estimate": 0.7,
    "interval": [0.3999999999999999, 1.0],
    "resamples_used": 4851
  }
}
```

What each part says:

- **`rates`** compare the judge with you on the labelled runs, with PASS as the positive class. Of the 7 runs you labelled PASS, the judge passed 7, so `tpr` (true positive rate) is 1.0. Of the 3 you labelled FAIL, it failed 3, so `tnr` (true negative rate) is 1.0. The judge matched you on every run.
- **`estimate`** corrects the judge's pass rate on the whole run (`apparent`) for the errors it makes, using those two rates (the Rogan-Gladen estimator). A judge that agrees with you everywhere needs no correction, so the estimate equals the apparent rate, 0.7.
- **`interval`** is the 95 % range of the true pass rate, from 5,000 bootstrap resamples of the labelled runs and of the run's verdicts. It runs from 0.4 to 1.0, however well the judge did, because ten runs with three failures cannot pin a rate down. `resamples_used` is 4,851: the other 149 resamples happened to draw none of the three FAIL labels, so they had no true negative rate and gave no estimate.

Do not read too much into the perfect score. Three FAIL labels are a very small sample of the judge's ability to fail a bad reply. These ten runs were also the runs the rubric was written while looking at, so they flatter it. Label fresh runs the judge was not written against, a few dozen of each label, before you let its rate hold a release. When the judge and you disagree, read those runs first: the disagreement shows whether the rubric or the label needs to change. [Validate a judge](@/evals/trust-a-judge.md) covers the split between labels you tune on and labels you test on, how many you need, and how to check two labellers against each other.

## Step 8: run it in CI

The run still exits with status 1, and it should: the four bugs Step 5 found and the three replies the judge failed are real. Once they are fixed and a new set of runs passes, the same command and file become the release gate. `cuca eval` exits 0 when every floor is met, 1 when one is missed, and 2 when the eval could not run; any status other than 0 fails a CI step. [The eval file](@/evals/eval-file.md#exit-status) lists every cause of each status, and [Gate a release](@/evals/ci.md) shows how to run this eval as a CI job and how to choose floors, including one for a judge you have validated.

## Where to go next

- [Find what to evaluate](@/evals/method.md): how the failure modes in this guide would be found in your own runs.
- [Build a test set](@/evals/cases.md): send fixed requests through a model instead of reading recorded runs, and say what each one should do.
- [Read the numbers](@/evals/statistics.md): how many runs a useful interval needs, and how to tell whether a change made things better.
- [The eval file](@/evals/eval-file.md): every key of `evals.kdl` and every field of the report.
