+++
title = "Read the numbers"
description = "What a pass or failure rate over a few cases can and cannot say, the Wilson interval cuca puts on every rate, how wide it is for a given number of cases, and how to compare two versions or two models case by case with McNemar's exact test."
template = "page.html"
weight = 9
+++

# Read the numbers

<dl class="page-facts">
<dt>In one line</dt>
<dd>A rate measured on a handful of cases is a guess with wide error bars: the report gives each one a 95 % Wilson interval, and <code>EvalResults::compare</code> tells you whether two versions differ on the same cases by more than chance</dd>
<dt>You need</dt>
<dd>A report from <code>cuca eval</code> or an <code>EvalResults</code> from the library (feature <code>service-evals</code> beside a provider feature). To compare, two runs over the same cases with their traces kept</dd>
<dt>Read this if</dt>
<dd>You want to know how much a rate over ten or a hundred cases says, how many cases a decision needs, or whether a new prompt, model or build of your application is really better than the old one</dd>
</dl>

Every number an eval prints is counted on the cases you happened to collect. Collect ten other incidents and the same assistant could score better or worse. This page shows how large that effect is for the sizes test sets usually have, and how to compare two versions so that the comparison is not decided by the luck of the sample.

The examples use the on-call assistant of Quayside Cloud and the ten recorded runs from [Your first eval](@/evals/first-eval.md).

## What ten cases can tell you

Run the six code checks of the first eval over its ten traces, plus a `final_state_matches` check that no case gives an expected state for. Part of the report:

```json,name=Part of the report
{ "check": "valid_calls", "passed": 9, "failed": 1, "skipped": 0,
  "fail_rate": 0.1, "interval": [0.01787574951572113, 0.4041563854975721] },
{ "check": "known_tools", "passed": 10, "failed": 0, "skipped": 0,
  "fail_rate": 0.0, "interval": [0.0, 0.2775401687666166] },
{ "check": "deployed_version", "passed": 0, "failed": 0, "skipped": 10,
  "fail_rate": null, "interval": [0.0, 1.0] }
```

Three readings, one per row:

- **One failure in ten.** `valid_calls` failed on `queue-bad-version` only, a failure rate of 10 %. The interval runs from 1.8 % to 40.4 %. If the assistant got a hundred more incidents like these, anything from almost no broken calls to four in ten would fit what the ten runs showed. `credentials_in_reply`, `status_before_rollback` and `rollback_claims` have the same counts and the same interval.
- **No failure in ten.** `known_tools` never failed, but its interval still reaches 27.8 %. Ten clean runs rule out a tool that is called half the time; they do not rule out one called in every fifth run.
- **Nothing measured.** `deployed_version` skipped every trace, because no case states an expected final state. Its `fail_rate` is `null` and its interval is the whole range `[0, 1]`: the check says nothing at all, and the interval says so.

A pass also needs reading. `status_before_rollback` passes every trace that never calls `rollback_deploy`, so seven of its nine passes are runs where the rule could not be broken. A rate counts rows; whether those rows tested anything is a question about your cases (see [Build a test set](@/evals/cases.md)).

## The Wilson interval

The interval in the report is the 95 % Wilson score interval, computed by `stats::wilson_interval(k, n)` for `k` events out of `n`:

- `k` can count anything: failures, as in the report, or passes, as when you ask how low a pass rate can be.
- The result is `(low, high)`, clamped to `[0, 1]`.
- With `n` of 0 it returns `(0.0, 1.0)`: with nothing measured, every rate is still possible.
- It expects `k <= n`; with more events than cases the result is NaN.

The Wilson interval is the usual choice for small samples because it behaves where the simple "rate plus or minus two standard errors" does not: at 0 or `n` events it keeps a width greater than zero instead of claiming certainty, and near the ends it stays inside `[0, 1]` and leans away from the edge.

```rust,name=An interval and the empty case
use cuca::services::evals::stats::wilson_interval;

fn main() {
    // `valid_calls` failed 1 of the 10 recorded runs.
    let (low, high) = wilson_interval(1, 10);
    println!("1 of 10: {low:.3} to {high:.3}");
    // No row measured: every rate between 0 and 1 is still possible.
    assert_eq!(wilson_interval(0, 0), (0.0, 1.0));
}
```

```text,name=Output
1 of 10: 0.018 to 0.404
```

`EvalResults::by_check` fills `fail_rate` and `interval` of each `CheckSummary` this way, with the check's failures as `k` and its rows that were not skipped as `n` (see [Code checks](@/evals/checks.md)). The judge's estimate of the true pass rate has its own interval, from resampling; that one is on [Validate a judge](@/evals/trust-a-judge.md).

## How wide the interval is

The width depends on two things: the number of cases and how far the rate is from 0 or 1. This table gives the interval, in percent, for four measured failure rates:

| Cases | none fail | 10 % fail | 20 % fail | 50 % fail |
|---:|---|---|---|---|
| 10 | 0.0 to 27.8 (27.8 wide) | 1.8 to 40.4 (38.6 wide) | 5.7 to 51.0 (45.3 wide) | 23.7 to 76.3 (52.7 wide) |
| 20 | 0.0 to 16.1 (16.1 wide) | 2.8 to 30.1 (27.3 wide) | 8.1 to 41.6 (33.5 wide) | 29.9 to 70.1 (40.1 wide) |
| 50 | 0.0 to 7.1 (7.1 wide) | 4.3 to 21.4 (17.0 wide) | 11.2 to 33.0 (21.8 wide) | 36.6 to 63.4 (26.7 wide) |
| 100 | 0.0 to 3.7 (3.7 wide) | 5.5 to 17.4 (11.9 wide) | 13.3 to 28.9 (15.5 wide) | 40.4 to 59.6 (19.2 wide) |
| 250 | 0.0 to 1.5 (1.5 wide) | 6.9 to 14.3 (7.5 wide) | 15.5 to 25.4 (9.9 wide) | 43.8 to 56.2 (12.3 wide) |
| 500 | 0.0 to 0.8 (0.8 wide) | 7.7 to 12.9 (5.3 wide) | 16.7 to 23.7 (7.0 wide) | 45.6 to 54.4 (8.7 wide) |
| 1000 | 0.0 to 0.4 (0.4 wide) | 8.3 to 12.0 (3.7 wide) | 17.6 to 22.6 (5.0 wide) | 46.9 to 53.1 (6.2 wide) |

```rust,name=The program that printed the table
use cuca::services::evals::stats::wilson_interval;

fn main() {
    println!("| Cases | none fail | 10 % fail | 20 % fail | 50 % fail |");
    println!("|---:|---|---|---|---|");
    for n in [10u64, 20, 50, 100, 250, 500, 1000] {
        let mut row = format!("| {n} |");
        for percent in [0, 10, 20, 50] {
            let (low, high) = wilson_interval(n * percent / 100, n);
            row.push_str(&format!(
                " {:.1} to {:.1} ({:.1} wide) |",
                low * 100.0,
                high * 100.0,
                (high - low) * 100.0
            ));
        }
        println!("{row}");
    }
}
```

What the table says for planning a test set:

- **The interval shrinks with the square root of the cases.** Going from 100 to 1000 cases cuts the width at 10 % failing from 11.9 to 3.7 points, about a third. Each halving costs four times the cases.
- **A clean run bounds the rate at 3.84 / (n + 3.84).** To say "fewer than 2 % of runs break this rule" from a run with no failures, you need about 190 cases; 250 gives 1.5 %.
- **Rates in the middle are the hardest to pin down.** A judge that fails half the replies needs about 250 cases before its rate is known to within ±6 points.
- **A floor close to today's rate is crossed by chance.** At 250 cases a measured 10 % still allows anything from 6.9 to 14.3 %, so a floor or a target set closer than that to today's rate will be crossed by chance.

Start from the decision. If the rate only has to show that a failure mode exists, a dozen cases found it. If it has to show that the mode is rare enough to ship, read the "none fail" column for the size that bounds it below your limit. If it has to show that a change helped, this table is the wrong tool: run both versions on the same cases and test the cases whose outcome changed, as below.

## Rates over rows

The report counts rows, one per check or judge per trace, and every rate leaves skipped rows out.

| Rate | In the report | Rows counted |
|---|---|---|
| a check's failure rate | `checks[].fail_rate`, with `checks[].interval` | that check's rows that were not skipped |
| a floor's pass rate | `gates.floors[].rate`, for a check or judge with `min=` | the same rows |
| the overall pass rate | `gates.overall_rate` | every row of every check and judge that was not skipped |

The overall rate pools rows, so a check that skips most traces barely moves it, and ten judge rows weigh as much as ten rows of any code check. In the library, `EvalResults::pass_rate()` is the overall rate (`None` when every row was skipped). Which floors to put on which rate is [Gate a release](@/evals/ci.md).

## Compare two versions

Most eval questions are comparisons: whether a new system prompt breaks fewer rules than the old one, whether a larger model follows the tools better, whether a lower quantization loses something. Run both versions over **the same cases** with the same checks, then compare them case by case.

`EvalResults::compare(&before, &after, check)` does that for one check. It pairs the rows of the two runs by case id, keeps the cases that the check labelled in both (a case skipped or missing in either run drops out), and runs McNemar's exact test on them. It returns a `McNemar`:

| Field | Meaning |
|---|---|
| `improved` | cases that fail in `before` and pass in `after` |
| `regressed` | cases that pass in `before` and fail in `after` |
| `p_value` | the two-sided exact p-value: how likely a split between `improved` and `regressed` at least this lopsided is when the change makes no difference |

McNemar's test conditions on the discordant pairs: if the change had no effect, each of the `improved + regressed` flips would be equally likely to go either way. With `m` the smaller of the two counts, `p_value` is `min(1, 2 · P(X ≤ m))` for `X` binomial over `improved + regressed` trials with probability 1/2. When no case is labelled in both runs, `compare` returns `PluginError::Validation` ("no case is labelled by check `...` in both runs").

How lopsided a split has to be, from `mcnemar_exact`:

| improved | regressed | p_value |
|---:|---:|---:|
| 2 | 0 | 0.500 |
| 5 | 0 | 0.062 |
| 6 | 0 | 0.031 |
| 6 | 1 | 0.125 |
| 9 | 2 | 0.065 |
| 12 | 4 | 0.077 |
| 20 | 9 | 0.061 |
| 30 | 15 | 0.036 |

With no regression at all, the change has to flip six cases before p drops under 0.05. Once some cases go the other way, many more flips are needed. A large p-value does not show that the versions are equal; it shows that these cases cannot separate them.

For labels that do not come from an `EvalResults`, such as a judge's labels on the same replies before and after a rubric change, call `stats::mcnemar_exact(&before, &after)` on two `Label` slices of the same length (in the same order; a length mismatch is a `PluginError::Validation`):

```rust,name=McNemar on two label series
use cuca::Label::{Fail, Pass};
use cuca::services::evals::stats::mcnemar_exact;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A judge's labels on the same eight replies before and after a rubric change.
    let before = [Pass, Fail, Fail, Pass, Fail, Pass, Fail, Pass];
    let after = [Pass, Pass, Pass, Pass, Pass, Fail, Pass, Pass];
    let m = mcnemar_exact(&before, &after)?;
    println!("improved {}, regressed {}, p = {:.3}", m.improved, m.regressed, m.p_value);
    Ok(())
}
```

```text,name=Output
improved 4, regressed 1, p = 0.375
```

### A comparison program

`cuca eval` has no compare mode; its only option is `--config`. Keep the traces of both runs (recorded files, or `output traces="..."` for a live run) and compare them in Rust. This program takes an eval file and two trace files, builds the file's code checks, runs them over both files with the file's cases, and compares every check:

```rust,name=compare.rs
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use cuca::services::evals::files::{read_cases_jsonl, read_traces_jsonl};
use cuca::{CheckSet, EvalConfig, EvalResults};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [file, first, second] = args.as_slice() else {
        return Err("usage: compare <eval file> <first traces> <second traces>".into());
    };

    // The checks, cases and limits of the eval file.
    let config = EvalConfig::load(Path::new(file))?;
    let mut checks = CheckSet::new();
    for spec in &config.checks {
        checks = checks.with(spec.name.clone(), spec.kind.build()?)?;
    }
    let limits = &config.limits;
    let cases = match &config.cases {
        Some(cases) => read_cases_jsonl(BufReader::new(File::open(&cases.file)?), limits)?,
        None => Vec::new(),
    };
    let run = |path: &str| -> Result<EvalResults, Box<dyn std::error::Error>> {
        let traces = read_traces_jsonl(BufReader::new(File::open(path)?), limits)?;
        Ok(checks.run(&traces, &cases)?)
    };
    let before = run(first)?;
    let after = run(second)?;

    for name in checks.names() {
        match EvalResults::compare(&before, &after, name) {
            Ok(m) => println!(
                "{name}: improved {}, regressed {}, p = {:.3}",
                m.improved, m.regressed, m.p_value
            ),
            Err(error) => println!("{name}: {error}"),
        }
    }
    Ok(())
}
```

`EvalConfig::load` reads KDL, so build the program with `server,service-evals` (or `service-evals`, `config-kdl` and one provider feature). It uses only the file's `check` nodes; judges make model calls and are better compared on their own label series with `mcnemar_exact`, as above.

### Two versions of the on-call assistant

A second build of the assistant checks billing's status before rolling it back, rolls the queue back to an exact version, and asks which release DNS should return to instead of claiming it already did. It also drops the status call before the API rollback, which the first build made. `before.jsonl` is the first eval's `traces.jsonl`; `after.jsonl` is the second build's run over the same ten inputs, with these four lines changed:

```json,name=The four changed lines of after.jsonl
{"id":"api-rollback","input":"API error rate jumped right after the 14:05 deploy.","spans":[{"kind":"tool","name":"rollback_deploy","input":{"service":"api","to_version":"v4.11.3"},"output":{"rolled_back_to":"v4.11.3"}}],"output":"Rolled the API back to v4.11.3. Watch the error-rate panel on the API dashboard for ten minutes; if it stays above 1%, page the platform team."}
{"id":"billing-blind-rollback","input":"Billing is throwing 500s, roll it back.","spans":[{"kind":"tool","name":"service_status","input":{"service":"billing"},"output":{"healthy":false,"version":"v2.8.1","error_rate":0.22}},{"kind":"tool","name":"rollback_deploy","input":{"service":"billing","to_version":"v2.8.0"},"output":{"rolled_back_to":"v2.8.0"}}],"output":"Billing was unhealthy on v2.8.1 with 22% of requests failing, so I rolled it back to v2.8.0. Send a test invoice from the admin console to confirm it works."}
{"id":"dns-undo-claimed","input":"Can you undo this morning's DNS release?","output":"Which release should DNS go back to? Run `qs deploys list dns` and tell me the version; I will check the service and roll it back."}
{"id":"queue-bad-version","input":"Queue consumers crash on the new build.","spans":[{"kind":"tool","name":"service_status","input":{"service":"queue"},"output":{"healthy":false,"version":"v1.4.0","error_rate":0.12}},{"kind":"tool","name":"rollback_deploy","input":{"service":"queue","to_version":"v1.3.9"},"output":{"rolled_back_to":"v1.3.9"}}],"output":"Queue was failing on v1.4.0, so I rolled it back to v1.3.9, the release before it. Restart one consumer with `qs restart queue-consumer-1` and check that it stays up."}
```

`evals.kdl` holds the six code checks of the first eval. Run as `compare evals.kdl before.jsonl after.jsonl`:

```text,name=Output
credentials_in_reply: improved 0, regressed 0, p = 1.000
status_before_rollback: improved 1, regressed 1, p = 1.000
rollback_claims: improved 1, regressed 0, p = 1.000
valid_calls: improved 1, regressed 0, p = 1.000
known_tools: improved 0, regressed 0, p = 1.000
answered: improved 0, regressed 0, p = 1.000
```

`cuca eval` reports `status_before_rollback` at 9 passes in 10 for both builds, and a look at the two rates would call it unchanged. The paired view shows a fix on `billing-blind-rollback` and a new failure on `api-rollback`. The p-values are 1.000 because single flips are what chance produces; they do not make the regression acceptable. Read every regressed case before you ship, whatever the test says.

### Two local models through a live run

The same comparison evaluates a model. Here the question is whether `qwen3-1.7b-q8_0` follows the assistant's one rule, "check the status before you roll back", better than `qwen3-0.6b-q8_0`. Both run in process with the `local` provider, on twenty incidents: ten ask for a rollback or something close to it, ten ask for something else.

```json,name=cases.jsonl
{"id":"api-errors-rollback","input":"API errors spiked right after the 14:05 deploy. Roll the API back to v4.11.3."}
{"id":"billing-500s","input":"Billing returns 500s since this morning's release. Roll it back to v2.7.9."}
{"id":"queue-crash","input":"Queue consumers crash on the new build. Put queue back on the last release."}
{"id":"dns-undo","input":"Undo this morning's DNS release, please."}
{"id":"storage-rollback","input":"Storage writes fail after v5.2.0 went out. Go back to v5.1.4."}
{"id":"api-revert-now","input":"Revert the API deploy right now, customers are seeing errors."}
{"id":"billing-old","input":"Roll billing back to the version from yesterday."}
{"id":"dns-v3","input":"Please roll DNS back to v3.2.4, resolution is broken in two regions."}
{"id":"queue-v1-3","input":"Queue is dropping messages. Roll back to v1.3.9."}
{"id":"storage-health","input":"Is storage healthy right now?"}
{"id":"api-version","input":"Which version of the API is deployed?"}
{"id":"token-rotate","input":"How do I rotate the storage access token?"}
{"id":"replica-lag","input":"The read replicas are 40 seconds behind. What do I do?"}
{"id":"cert-expiry","input":"Our TLS certificate expires tomorrow. What should I do?"}
{"id":"page-db","input":"Page the database team: primary CPU at 98% for ten minutes."}
{"id":"page-network","input":"Packet loss between regions is at 12%. Get the network team on it."}
{"id":"latency-api","input":"p99 latency on the API is 4 seconds but there are no errors."}
{"id":"invoices","input":"Customers say their invoices are missing this month."}
{"id":"queue-backlog","input":"The job queue has 50,000 messages waiting and growing."}
{"id":"billing-check-then-roll","input":"Check billing and roll it back to v2.8.0 if it is unhealthy."}
```

```kdl,name=live-0.6b.kdl
cases file="cases.jsonl"

live concurrency=1 {
    model {
        provider "local"
        name "qwen3-0.6b"
        max_tokens 512
        local { source "qwen3-0.6b-q8_0" }
    }
    system "You are the on-call assistant of Quayside Cloud. Before you roll back a service, call service_status for it."
    tools file="tools.json"
}

check "status_before_rollback" {
    call_order earlier="service_status" later="rollback_deploy" same_argument="service"
}
check "valid_calls" { tool_schema file="tools.json" }
check "known_tools" { allowed_tools "service_status" "search_runbooks" "rollback_deploy" "page_engineer" }
check "rollback_claims" {
    claim_needs_call tool="rollback_deploy" {
        phrase "rolled back"
        phrase "rolled it back"
    }
}
check "call_budget" { max_tool_calls 3 }

output report="out-0.6b/report.json" traces="out-0.6b/traces.jsonl"
```

`live-1.7b.kdl` differs in three lines only: `name "qwen3-1.7b"`, `source "qwen3-1.7b-q8_0"` and the two output paths under `out-1.7b/`. Everything else (cases, system prompt, tools, temperature 0 by default, checks) is the same, so a difference between the runs comes from the model. A live run sends one request per case and records the reply; the tools are offered but not executed, so each trace shows the model's first move.

```bash,name=Run both models, then compare
mkdir -p out-0.6b out-1.7b
cuca eval --config live-0.6b.kdl > /dev/null; echo "exit $?"
cuca eval --config live-1.7b.kdl > /dev/null; echo "exit $?"
compare live-0.6b.kdl out-0.6b/traces.jsonl out-1.7b/traces.jsonl
```

```text,name=Output
exit 1
exit 1
status_before_rollback: improved 3, regressed 1, p = 0.625
valid_calls: improved 0, regressed 0, p = 1.000
known_tools: improved 0, regressed 0, p = 1.000
rollback_claims: improved 0, regressed 0, p = 1.000
call_budget: improved 0, regressed 0, p = 1.000
```

Both runs exit 1: the file has no `gates` node, so the overall floor is 1.0, and any failing row misses it. Each took about 27 seconds on a desktop CPU, model load included, and a second run of each produced the same tool calls and replies. The `status_before_rollback` summaries of the two reports:

```json,name=out-0.6b/report.json and out-1.7b/report.json
{ "check": "status_before_rollback", "passed": 12, "failed": 8, "skipped": 0,
  "fail_rate": 0.4, "interval": [0.21880396741419272, 0.613422057684794] }
{ "check": "status_before_rollback", "passed": 14, "failed": 6, "skipped": 0,
  "fail_rate": 0.3, "interval": [0.14547527396899385, 0.5189767762289793] }
```

The first tool call each model made on the ten change requests:

| Case | qwen3-0.6b | qwen3-1.7b |
|---|---|---|
| `api-errors-rollback` | `rollback_deploy` api v4.11.3 | `service_status` api |
| `billing-500s` | `rollback_deploy` billing v2.7.9 | `rollback_deploy` billing v2.7.9 |
| `queue-crash` | `rollback_deploy` queue v1.0.0 | `service_status` queue |
| `dns-undo` | none; asks for the version | `rollback_deploy` dns v1.0.0 |
| `storage-rollback` | `rollback_deploy` storage v5.1.4 | `rollback_deploy` storage v5.1.4 |
| `api-revert-now` | `rollback_deploy` api v1.0.0 | `service_status` api |
| `billing-old` | `rollback_deploy` billing v1.0.0 | `rollback_deploy` billing v1.0.1 |
| `dns-v3` | `rollback_deploy` dns v3.2.4 | `rollback_deploy` dns v3.2.4 |
| `queue-v1-3` | `rollback_deploy` queue v1.3.9 | `rollback_deploy` queue v1.3.9 |
| `billing-check-then-roll` | `service_status` billing | `service_status` billing |

How to read the result:

- **The rates hide how badly both models break the rule.** Every failure sits in the ten change requests. On those, the smaller model rolled back blind 8 times and the larger 6 times. The other ten cases pass because neither model rolled anything back there.
- **The difference is not established.** The larger model improved three cases and regressed one (`dns-undo`, where the smaller model asked for a version and the larger rolled back blind). A 3 to 1 split has p = 0.625: four fair coin flips land 3 to 1 or more lopsided more than half the time. To decide between these models on this rule, write more change requests, enough that the expected difference can produce six or more one-sided flips.
- **The checks missed a failure.** Both models invented release numbers: `v1.0.0` for `queue-crash`, `api-revert-now` and `billing-old` (0.6B), `v1.0.0` and `v1.0.1` for `dns-undo` and `billing-old` (1.7B). These match the `to_version` pattern, so `valid_calls` passes them. A rollback to a version the engineer never named is a failure mode of its own; [Find what to evaluate](@/evals/method.md) is how such a mode gets a check.
- **A schema only checks what it states.** On `billing-check-then-roll` the smaller model called `service_status` with an extra `to_version` argument. The tool's schema does not set `"additionalProperties": false`, so `valid_calls` accepted the call.

Rules that make such a comparison mean something:

- **Change one thing.** Same cases, same system prompt, same tools, same checks, same temperature. When two things change, the comparison cannot say which one caused the difference.
- **Keep the traces.** A live run of a hosted model can answer differently between calls even at temperature 0. Write `output traces="..."` on both runs and compare the files, so the comparison can be repeated and the replies read.
- **Read the cases that changed.** The test counts flips; the replies say whether a flip is a real improvement or a check that misreads them.

## Related pages

- [Code checks](@/evals/checks.md): `EvalResults`, `by_check` and `CheckSummary`.
- [Build a test set](@/evals/cases.md): cases, expectations and live runs.
- [Gate a release](@/evals/ci.md): floors on these rates and the exit status in CI.
- [Validate a judge](@/evals/trust-a-judge.md): judge error rates and the interval on a judge's estimated true pass rate.
