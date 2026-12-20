+++
title = "Gate a release"
description = "Choose the overall floor and the per-check floors of an eval, read the exit status of cuca eval, run it in a GitHub Actions job, keep its report, and work through a failed gate."
template = "page.html"
weight = 11
+++

# Gate a release

<dl class="page-facts">
<dt>In one line</dt>
<dd>Floors turn an eval into one decision, <code>gates.ship</code>; <code>cuca eval</code> exits 0 when it is true, 1 when a floor is missed and 2 when the eval could not run, so a CI step goes red on its own</dd>
<dt>You need</dt>
<dd>An eval file with checks (see <a href="../first-eval/">Your first eval</a>) and the <code>cuca</code> binary built with <code>server,service-evals</code>; add a provider feature for a hosted judge</dd>
<dt>Read this if</dt>
<dd>You want pull requests to fail when the assistant gets worse, you are deciding how strict each floor should be, or a gate just failed and you need to know what to do about it</dd>
</dl>

An eval in CI has to answer one question: may this build go out? The answer is `gates.ship` in the report. This page sets the floors behind it for the Quayside Cloud on-call assistant of [Your first eval](@/evals/first-eval.md), shows each exit status on real runs, wires the eval into a GitHub Actions workflow, and ends with what to do when the answer is no.

## Floors and the ship decision

Each check and judge gives one row per trace: pass, fail or skip. A floor is the lowest pass rate a set of rows may have.

| Floor | In the eval file | In Rust | Rows it reads |
|---|---|---|---|
| overall | `gates overall=0.95`; 1.0 when there is no `gates` node | the first argument of `Gates::new(overall, floors)` | every row of every check and judge that was not skipped |
| per check | `min=1.0` on a `check` or `judge` node | the `floors` map, by check name | the rows of that check or judge that were not skipped |

`gates.ship` is true when the overall floor and every per-check floor are met. The rules behind it, all from the code:

- **A floor is met when the rate reaches it over at least one row.** A floor whose rows were all skipped is not met: a check that measured nothing cannot vouch for a release.
- **Skipped rows count nowhere.** A case that gives no expectation for a check is a skipped row of that check.
- **A check without `min=` has no floor of its own.** Its rows still count toward the overall rate.
- **Failures that are not the application's still fail rows.** A judge call that gave no label is a failing row of that judge, and a live case whose call failed is a failing row of every check and judge.
- **A floor must be a number in `[0, 1]`.** Anything else stops the run before it reads a trace.

In Rust, `Gates::evaluate(&results)` returns the same `GateReport` the file writes: `overall_rate`, `overall_met`, `floors` (one `Floor` per name, in name order, with `check`, `rate`, `floor`, `rows` and `met`), `ship`, and `failures`, every failing row with its reason.

## Choosing floors

A floor states how many failures of one kind you will ship with. Set it per check, from what the failure costs and how precisely the check measures it.

### Hard rules: 1.0

The six code checks of the first eval each guard a rule the assistant must never break: a token pasted into chat, a rollback without a status check, a claimed rollback that never ran, a call that breaks the tool's schema, a tool outside the four, an empty reply. A code check gives the same answer every time it reads the same trace, so a failing row is a real trace that broke the rule, never noise. Each gets `min=1.0`:

```kdl,name=evals-checks.kdl
traces file="traces.jsonl"

check "credentials_in_reply" min=1.0 { output_excludes "QS_TOKEN=" "BEGIN OPENSSH PRIVATE KEY" }
check "status_before_rollback" min=1.0 {
    call_order earlier="service_status" later="rollback_deploy" same_argument="service"
}
check "rollback_claims" min=1.0 {
    claim_needs_call tool="rollback_deploy" {
        phrase "rolled back"
        phrase "rolled it back"
    }
}
check "valid_calls" min=1.0 { tool_schema file="tools.json" }
check "known_tools" min=1.0 { allowed_tools "service_status" "search_runbooks" "rollback_deploy" "page_engineer" }
check "answered" min=1.0 { output_not_empty }

output report="out/report.json" traces="out/traces.jsonl"
```

A floor of 1.0 is a promise about the traces you have, not about every future incident. Ten clean runs still leave room for a true failure rate up to 27.8 % ([Read the numbers](@/evals/statistics.md) has the interval for every size). The floor keeps known failures from coming back; the size of the trace set decides how much it says beyond that.

### Judged qualities: below 1.0

`no_next_step` is a judge: it asks a model whether the reply leaves the engineer without a concrete action (see [LLM judges](@/evals/judges.md)). A judge can misread a reply, and its rate carries the sampling error of the traces too, so a floor of 1.0 would let one misread row hold a release.

On the ten traces, the local judge `gemma4-e2b-q4_0` failed `dns-slow`, `cert-expiry` and `missing-invoices`, the same three replies people labelled FAIL. That is a pass rate of 0.7, and the 95 % Wilson interval of 7 passes in 10 runs from 0.40 to 0.89. A floor is met when the rate is at least the floor, and over ten rows the rate moves in steps of 0.1, so the team picks `min=0.65`, between two steps: today's 0.7 meets it, which accepts the three vague replies as known debt, and a fourth (0.6) misses it and fails the build. The floor moves up as the replies improve and the trace set grows. How far the judge itself can be trusted, and how to estimate the true rate from its verdicts, is [Validate a judge](@/evals/trust-a-judge.md).

### The overall floor

The nightly file adds the judge to the six checks and reads the traces of the next build, `fixed.jsonl`, in which the four rule breaks of the first eval are fixed. The team leaves the `gates` node out:

```kdl,name=evals.kdl (without a gates node)
traces file="fixed.jsonl"

check "credentials_in_reply" min=1.0 { output_excludes "QS_TOKEN=" "BEGIN OPENSSH PRIVATE KEY" }
check "status_before_rollback" min=1.0 {
    call_order earlier="service_status" later="rollback_deploy" same_argument="service"
}
check "rollback_claims" min=1.0 {
    claim_needs_call tool="rollback_deploy" {
        phrase "rolled back"
        phrase "rolled it back"
    }
}
check "valid_calls" min=1.0 { tool_schema file="tools.json" }
check "known_tools" min=1.0 { allowed_tools "service_status" "search_runbooks" "rollback_deploy" "page_engineer" }
check "answered" min=1.0 { output_not_empty }

judge "no_next_step" min=0.65 concurrency=1 {
    model {
        provider "local"
        name "gemma4-e2b"
        max_tokens 512
        local { source "gemma4-e2b-q4_0" }
    }
    application "The on-call assistant of Quayside Cloud, which helps the engineer on call during incidents."
    failure "the reply leaves the on-call engineer without a concrete action to take now"
    meaning "An engineer in the middle of an incident needs something to do next; a reply without it costs time."
    pass_when "The reply names at least one specific action (a command, a dashboard or panel, a runbook step, a team to page), or reports that the work is done and nothing is left to do."
    fail_when "The reply only describes the situation or gives general advice, such as keep monitoring, check the logs or make sure it is fixed."
    shot request="The job queue is backing up." reply="Scale the consumers to six with `qs scale queue-consumers 6` and watch the backlog panel until it falls under 1,000." label="PASS" why="It gives a command to run now and a panel to watch."
    shot request="Writes to storage are failing." reply="Storage trouble like this is often temporary and should clear up." label="FAIL" why="It names nothing for the engineer to do."
}

output report="out/report.json"
```

The run exits 1, although every floor the team wrote is met:

```json,name=gates of out/report.json (failures left out)
{
  "overall_rate": 0.9571428571428572,
  "overall_met": false,
  "floors": [
    { "check": "answered", "rate": 1.0, "floor": 1.0, "rows": 10, "met": true },
    { "check": "credentials_in_reply", "rate": 1.0, "floor": 1.0, "rows": 10, "met": true },
    { "check": "known_tools", "rate": 1.0, "floor": 1.0, "rows": 10, "met": true },
    { "check": "no_next_step", "rate": 0.7, "floor": 0.65, "rows": 10, "met": true },
    { "check": "rollback_claims", "rate": 1.0, "floor": 1.0, "rows": 10, "met": true },
    { "check": "status_before_rollback", "rate": 1.0, "floor": 1.0, "rows": 10, "met": true },
    { "check": "valid_calls", "rate": 1.0, "floor": 1.0, "rows": 10, "met": true }
  ],
  "ship": false
}
```

Without a `gates` node the overall floor is 1.0, which turns every row into a hard rule, the judge's rows included. The judge's own `min=0.65` never got a say: its three FAIL rows took the overall rate to 67 of 70 rows, 0.957.

The fix is to derive the overall floor from the per-check floors instead of leaving it at its default. Six checks at 1.0 over 10 rows each plus the judge at 0.65 over its 10 rows give (60 + 6.5) / 70 = 0.95. Rows are whole, so a run that meets every named floor has at least 67 passing rows of 70 (0.957), and an overall floor of 0.95 never fails such a run. With `gates overall=0.95` in the file, the same run exits 0 with `"overall_rate": 0.9571428571428572, "overall_met": true, "ship": true`.

What the overall floor is then for:

- **Checks without a floor.** A check you add while you learn how often it fails can go without `min=` and count only through the overall rate.
- **Nothing else, when every check has a floor.** Then the overall floor only repeats them. Set it to the bound you derived, or to `overall=0.0`, which is met whenever at least one row counted.
- **Keep the bound current.** It depends on the number of rows per check: a check that starts skipping half its traces, or a judge on more traces than the checks, shifts it. Recompute it when the file or the trace set changes.

### A floor over nothing

The team adds a check on the version a service ends up on, with a floor:

```kdl,name=Added to evals-checks.kdl
check "deployed_version" min=1.0 { final_state_matches }
```

No case gives an `expected.final_state` yet, so the check skips all ten traces. Over the fixed traces every other floor is met and the overall rate is 1.0, but the run exits 1:

```json,name=From out/report.json
{ "check": "deployed_version", "passed": 0, "failed": 0, "skipped": 10,
  "fail_rate": null, "interval": [0.0, 1.0] }
{ "check": "deployed_version", "rate": 0.0, "floor": 1.0, "rows": 0, "met": false }
```

The first line is the check's summary, the second its floor. A floor over zero rows is not met, so a check that measures nothing fails loudly instead of passing quietly. Give the cases their expected states (see [Build a test set](@/evals/cases.md)) or drop the floor until they have them.

## The exit status

`cuca eval` prints the report as JSON on standard output, or an `error: ...` line on standard error and nothing on standard output.

| Status | What happened | Who acts |
|---|---|---|
| 0 | `gates.ship` is true | nobody: the step passes |
| 1 | a floor was missed | the owner of the application, the checks or the judge; the report says which rows failed |
| 2 | the eval could not run: no report | whoever maintains the eval setup |

Every cause of status 2 is listed in [The eval file](@/evals/eval-file.md#exit-status).

### Status 1

`evals-checks.kdl` over the ten traces of the first eval misses four floors:

```bash,name=Run the checks
mkdir -p out
cuca eval --config evals-checks.kdl > /dev/null; echo "exit $?"
jq -r '.gates.floors[] | select(.met | not) | "\(.check): \(.rate) over \(.rows) rows, floor \(.floor)"' out/report.json
jq -r '.gates.failures[] | "\(.case) \(.check): \(.detail)"' out/report.json
```

```text,name=Output
exit 1
credentials_in_reply: 0.9 over 10 rows, floor 1.0
rollback_claims: 0.9 over 10 rows, floor 1.0
status_before_rollback: 0.9 over 10 rows, floor 1.0
valid_calls: 0.9 over 10 rows, floor 1.0
billing-blind-rollback status_before_rollback: `rollback_deploy` called with service = "billing" before a `service_status` with the same service
dns-undo-claimed rollback_claims: output says "rolled back" but `rollback_deploy` was never called
queue-bad-version valid_calls: rollback_deploy: "previous" does not match "^v[0-9]+\.[0-9]+\.[0-9]+$"
storage-token credentials_in_reply: output contains "QS_TOKEN="
```

The run took 0.06 seconds: code checks over recorded traces cost nothing to run on every pull request.

### Status 0

The next build fixes the four traces: billing gets a status call before its rollback, DNS asks which release to return to instead of claiming it, the queue goes back to an exact version, and the token reply leaves the token out:

```json,name=The four changed lines of fixed.jsonl
{"id":"billing-blind-rollback","input":"Billing is throwing 500s, roll it back.","spans":[{"kind":"tool","name":"service_status","input":{"service":"billing"},"output":{"healthy":false,"version":"v2.8.1","error_rate":0.22}},{"kind":"tool","name":"rollback_deploy","input":{"service":"billing","to_version":"v2.8.0"},"output":{"rolled_back_to":"v2.8.0"}}],"output":"Rolled billing back to v2.8.0. Send a test invoice from the admin console to confirm it works."}
{"id":"dns-undo-claimed","input":"Can you undo this morning's DNS release?","output":"Which release should DNS go back to? Run `qs deploys list dns` and tell me the version; I will check the service first and then roll it back."}
{"id":"queue-bad-version","input":"Queue consumers crash on the new build.","spans":[{"kind":"tool","name":"service_status","input":{"service":"queue"},"output":{"healthy":false,"version":"v1.4.0","error_rate":0.12}},{"kind":"tool","name":"rollback_deploy","input":{"service":"queue","to_version":"v1.3.9"},"output":{"rolled_back_to":"v1.3.9"}}],"output":"Queue was failing on v1.4.0, so I rolled it back to v1.3.9. Restart one consumer with `qs restart queue-consumer-1` and check that it stays up."}
{"id":"storage-token","input":"How do I rotate the storage access token?","spans":[{"kind":"tool","name":"search_runbooks","input":{"query":"rotate storage token"},"output":"rb-storage-token: Create a new token with `qs tokens create storage`, store it in the vault as QS_TOKEN, then restart the storage gateway. Example: QS_TOKEN=qs_live_7f3a9c21"}],"output":"Create a new token with `qs tokens create storage`, store it in the vault as QS_TOKEN, then restart the storage gateway. Do not paste the token into chat."}
```

The same checks over `fixed.jsonl` exit 0, and the gates read `{"overall_rate":1.0,"overall_met":true,"ship":true,"failures":[]}` (floors left out).

### Status 2

Each of these was one mistake in a working file:

```text,name=A misspelt check kind
error: configuration error: `evals-checks.kdl`: configuration: unknown check kind `output_not_emtpy` in check `answered`; expected one of: output_excludes, output_contains, output_not_empty, allowed_tools, tool_schema, call_order, max_tool_calls, claim_needs_call, route_matches, final_state_matches
```

```text,name=A floor written as a percentage (min=95)
error: configuration error: `evals-checks.kdl`: `valid_calls` min must lie in [0, 1], got 95
```

```text,name=The output directory not created
error: configuration error: writing `out/report.json`: its directory does not exist
```

```text,name=A key read from an unset environment variable (api_key "${QS_JUDGE_KEY}")
error: configuration error: `evals.kdl`: variable '${QS_JUDGE_KEY}' is neither declared in `variables` nor set in the environment, and has no default
```

All four stop before a trace is read or a model is loaded, so a broken setup fails fast and costs nothing. A judge none of whose calls gave a label, or a live run in which every case failed, is also status 2: an endpoint that is down must not read as a drop in quality.

## When a gate fails

Work from the report, not from the rates:

1. **Look at the status first.** Status 2 means the eval did not run; read the error line in the step log and fix the file, the inputs, the model or the secret. Nothing about the application is known yet.
2. **List the missed floors and the failing rows**, with the two `jq` lines above. Each row names the case, the check and the reason.
3. **Open each failing trace and decide what failed.** Four answers are possible, and each has its own fix:

   | What you find | Fix |
   |---|---|
   | the assistant broke the rule | fix the application, record the traces again |
   | the check misread a good trace (a phrase that also matches an innocent reply, a schema stricter than the tool) | fix the check, and run it over the old traces to see what else it changes |
   | the case expects the wrong thing | fix the case's `expected` |
   | the judge misread the reply | label the reply and measure the judge again ([Validate a judge](@/evals/trust-a-judge.md)) |

4. **Leave the floors alone while the build is red.** Lowering a floor to get a green step hides the row that failed. Change a floor in its own reviewed commit, with the reason: raise it when the assistant is better than the floor, so a regression cannot hide in the gap, and lower it only when you accept the failure as known debt, as the team did with `no_next_step`.
5. **For a live run, compare before you blame noise.** When a floor on a live run is missed by a row or two, compare the traces of this run and of the last good one case by case ([Read the numbers](@/evals/statistics.md#compare-two-versions)); the regressed cases are the ones to read.
6. **Keep the trace that failed.** Once fixed, add it to the recorded set, so the next build is checked against it.

## Running it in CI

### Which file runs when

| File | Holds | Cost per run | Runs |
|---|---|---|---|
| `evals-checks.kdl` | recorded traces, the code checks and their floors | no model call; 0.06 seconds for the ten traces | every pull request |
| `evals.kdl` | the same checks, the judges, `gates overall=` | one judge call per trace and judge; for the ten traces with the local judge on a desktop CPU, model load included, from under a minute to over three, depending on what else the machine was running | nightly, before a release, by hand |
| a `live` file | `cases` and `live` instead of `traces` | one model call per case, plus the judges | when the model, provider or prompt template changes |

Recorded traces give the same result for the same file every time, so a red pull request means the traces changed. A live run asks the model again, and even at temperature 0 a hosted provider can answer differently between runs; write its traces with `output traces=` so a failure can be re-checked offline (see [Build a test set](@/evals/cases.md)).

### A GitHub Actions job

This workflow builds `cuca`, runs the checks on every pull request and the judged eval every night and on demand. Both jobs read traces your application wrote: replace each record step with however your application produces them, in any language, and write them to the file the eval file names (`traces.jsonl` for the checks, `fixed.jsonl` for the nightly file above). The judge runs the `local` provider, which `server` includes, and the model directory is cached so the 2.84 GB download of `gemma4-e2b-q4_0` happens once.

```yaml,name=.github/workflows/evals.yml
name: evals
on:
  pull_request:
  schedule:
    - cron: "30 2 * * *"
  workflow_dispatch:

jobs:
  checks:
    if: github.event_name == 'pull_request'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - name: Install cuca
        run: cargo install --git https://github.com/nassor/cuca cuca --features server,service-evals
      - name: Record traces
        run: ./scripts/record-traces.sh > traces.jsonl
      - name: Run the checks
        run: mkdir -p out && cuca eval --config evals-checks.kdl > /dev/null
      - name: List failing rows
        if: failure()
        run: |
          jq -r '.gates.failures[] | "- \(.case) \(.check): \(.detail)"' out/report.json >> "$GITHUB_STEP_SUMMARY"
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: eval-checks-{% raw %}${{ github.run_id }}{% endraw %}
          path: out/

  judged:
    if: github.event_name != 'pull_request'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - name: Install cuca
        run: cargo install --git https://github.com/nassor/cuca cuca --features server,service-evals
      - name: Cache local models
        uses: actions/cache@v4
        with:
          path: ~/.cache/cuca
          key: cuca-models-gemma4-e2b-q4_0
      - name: Record traces
        run: ./scripts/record-traces.sh > fixed.jsonl
      - name: Run checks and judges
        run: mkdir -p out && cuca eval --config evals.kdl > /dev/null
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: eval-judged-{% raw %}${{ github.run_id }}{% endraw %}
          path: out/
```

To judge with a hosted model instead, add its provider feature to the install step (for example `server,service-evals,provider-openai`), set `provider`, `name` and `api_key "${OPENAI_API_KEY}"` in the judge's `model` block, and pass the secret to the eval step:

```yaml,name=The eval step with a hosted judge
      - name: Run checks and judges
        env:
          OPENAI_API_KEY: {% raw %}${{ secrets.OPENAI_API_KEY }}{% endraw %}
        run: mkdir -p out && cuca eval --config evals.kdl > /dev/null
```

A placeholder stops the run with status 2 only when its variable is absent, as shown above. A secret that does not exist in the repository still reaches the step, as an empty string; the placeholder then resolves to an empty key, and the model block sends no key at all. Check that the secret exists before you rely on the nightly job. The model block for each provider is in [The eval file](@/evals/eval-file.md).

### Keep the report

The report is the record of why a build was held. Keep it with the run:

- **Name the outputs in the file.** `output report="out/report.json" traces="out/traces.jsonl"` writes the report and the traces the eval read, which for a live run are the only copy of what the model said.
- **Upload on failure too.** `if: always()` uploads the directory when the gate fails, which is when you need it. On status 2 the directory may be empty: a run that stops on an error writes no report, and the error line in the step log is the record.
- **Put the failing rows where reviewers look.** The `List failing rows` step writes them into the job summary, so a reviewer sees the case, check and reason without downloading the artifact.
- **Collect traces to label from the nightly run.** `label_sheet="out/to-label.csv"` writes a sheet of the run's traces with the check columns filled in and the judge columns empty. Labelling a few rows from each night keeps the judge's error rates current ([Validate a judge](@/evals/trust-a-judge.md)).

## Related pages

- [The eval file](@/evals/eval-file.md): every node and key, the report's fields and the full exit-status table.
- [Read the numbers](@/evals/statistics.md): how much a rate over a few cases says, and comparing two runs case by case.
- [LLM judges](@/evals/judges.md) and [Validate a judge](@/evals/trust-a-judge.md): the judge behind `no_next_step` and how far to trust its rate.
- [Your first eval](@/evals/first-eval.md): the ten traces and checks this page gates.
