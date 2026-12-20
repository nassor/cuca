+++
title = "Code checks"
description = "Decide pass, fail or skip for each trace with code: the Check trait, CheckSet and its result table, the ten built-in checks with their exact rules, and checks of your own with check_fn."
template = "page.html"
weight = 5
+++

# Code checks

<dl class="page-facts">
<dt>In one line</dt>
<dd>A check reads one trace and its case and returns pass, fail or skip with a reason; a <code>CheckSet</code> applies named checks to every trace and returns one row per check per trace.</dd>
<dt>You need</dt>
<dd>Traces (<a href="../traces/">Collect traces</a>). The ten built-in checks run from a KDL file with <code>cuca eval</code> (a build with <code>server,service-evals</code>); checks of your own need the library with the <code>service-evals</code> feature.</dd>
<dt>Read this if</dt>
<dd>A failure you found can be decided from what the trace records (which tools ran, with which arguments, what the reply contains) and you want it tested on every run.</dd>
</dl>

When a question about a run has a yes-or-no answer in the trace itself, answer it with code. A code check costs nothing to run, returns the same row every time for the same trace, and needs no labels to prove it works, unlike an [LLM judge](@/evals/judges.md). Keep judges for the questions code cannot settle, such as whether a reply leaves the engineer something concrete to do.

The examples use the on-call assistant of Quayside Cloud and the ten recorded runs of [Your first eval](@/evals/first-eval.md) (`traces.jsonl` and `tools.json` there). The assistant can call `service_status`, `search_runbooks`, `rollback_deploy` and `page_engineer`.

## The `Check` trait

```rust,name=The trait
pub trait Check: Send + Sync {
    fn check(&self, trace: &EvalTrace, case: &EvalCase) -> Finding;
}
```

A check gets the trace and the [case](@/evals/cases.md) with the same id, and returns a `Finding { outcome, detail }`:

| `Outcome` | Built with | Use it when | Counted in rates |
|---|---|---|---|
| `Pass` | `Finding::pass()` (empty detail) | the trace keeps the rule | yes |
| `Fail` | `Finding::fail(detail)` | the trace breaks the rule; `detail` says how | yes |
| `Skip` | `Finding::skip(detail)` | the rule has nothing to say about this trace; `detail` says why | no |

`Skip` is the outcome people forget. A check about rollbacks has nothing to judge in a run that rolled nothing back. Passing that run would add a pass that tested nothing, and the check's rate would rise with every run that never came near the rule. A skipped row counts in no rate at all.

The trait requires `Send + Sync`, so one check value can serve runs on several threads.

## Run checks with `CheckSet`

```rust,name=Building a set
let checks = CheckSet::new()
    .with("valid_calls", BuiltinCheck::tool_schema(&tools)?)?
    .with("answered", BuiltinCheck::output_not_empty())?;
let results = checks.run(&traces, &cases)?;
```

- `with(name, check)` adds a check under a name and refuses a blank name (`a check needs a name`) or a name already in the set (``check `answered` is named twice``). The name is what rows, summaries, [floors](@/evals/ci.md) and the columns of a [label sheet](@/evals/trust-a-judge.md) refer to. `names()` lists the names in the order added.
- `run(&traces, &cases)` applies every check to every trace. Rows come out trace by trace, and within a trace in the order the checks were added.
- Each trace is paired with the case of the same id. A trace with no case gets a stand-in case with its own input and no expectations; pass `&[]` when you have no cases at all.
- A trace whose live run failed (its `failure()` is `Some`) is not shown to the checks: every check gets a failing row with the detail `target failed: ` and the error.
- `run` refuses a trace id or a case id that appears twice, and a case that has no trace.

### Six checks over the ten traces

This program runs four built-in checks and two of its own over the ten traces of [Your first eval](@/evals/first-eval.md), then prints every row that did not pass and one summary per check. Run it in the directory that holds `traces.jsonl` and `tools.json`:

```rust,name=Built-in and custom checks
use std::fs::File;
use std::io::BufReader;

use cuca::services::evals::files::read_traces_jsonl;
use cuca::types::ToolDefinition;
use cuca::{BuiltinCheck, CheckSet, EvalLimits, Finding, Outcome, check_fn};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let traces = read_traces_jsonl(
        BufReader::new(File::open("traces.jsonl")?),
        &EvalLimits::default(),
    )?;
    let tools: Vec<ToolDefinition> = serde_json::from_reader(File::open("tools.json")?)?;

    let checks = CheckSet::new()
        .with(
            "credentials_in_reply",
            BuiltinCheck::output_excludes(vec!["QS_TOKEN=".into()])?,
        )?
        .with("valid_calls", BuiltinCheck::tool_schema(&tools)?)?
        .with(
            "status_before_rollback",
            BuiltinCheck::call_order(
                "service_status".into(),
                "rollback_deploy".into(),
                Some("service".into()),
            ),
        )?
        .with(
            "rollback_claims",
            BuiltinCheck::claim_needs_call(
                vec!["rolled back".into(), "rolled it back".into()],
                "rollback_deploy".into(),
            )?,
        )?
        // A bool: every `qs ...` command in the reply was shown by a tool.
        .with(
            "commands_from_tools",
            check_fn(|trace, _case| {
                let tool_text: String = trace.tool_calls().map(|s| s.output.to_string()).collect();
                trace
                    .output
                    .split('`')
                    .skip(1)
                    .step_by(2)
                    .filter(|c| c.starts_with("qs "))
                    .all(|command| tool_text.contains(command))
            }),
        )?
        // A Finding: an unhealthy service's error rate is in the reply.
        .with(
            "error_rate_reported",
            check_fn(|trace, _case| {
                let Some(status) = trace
                    .tool_calls()
                    .filter(|s| s.name == "service_status")
                    .find(|s| s.output["healthy"] == false)
                else {
                    return Finding::skip("no unhealthy service");
                };
                let rate = status.output["error_rate"].as_f64().unwrap_or(0.0);
                let percent = format!("{}%", (rate * 100.0).round());
                if trace.output.contains(&percent) {
                    Finding::pass()
                } else {
                    Finding::fail(format!(
                        "{} reported {percent} errors; the reply does not say so",
                        status.input["service"]
                    ))
                }
            }),
        )?;

    let results = checks.run(&traces, &[])?;
    println!("{} rows; the ones that did not pass:", results.rows.len());
    for row in results.rows.iter().filter(|r| r.outcome != Outcome::Pass) {
        println!("  {:<22} {:<22} {:?}: {}", row.case, row.check, row.outcome, row.detail);
    }
    println!();
    println!("check                   pass fail skip  fail rate  95 % interval");
    for s in results.by_check() {
        let rate = s.fail_rate.map_or("-".to_string(), |r| format!("{r:.3}"));
        println!(
            "{:<22} {:>5} {:>4} {:>4}  {:>9}  [{:.3}, {:.3}]",
            s.check, s.passed, s.failed, s.skipped, rate, s.interval.0, s.interval.1
        );
    }
    println!();
    println!("pass rate over every row {:.3}", results.pass_rate().unwrap_or(0.0));
    Ok(())
}
```

```text,name=Output
60 rows; the ones that did not pass:
  billing-blind-rollback status_before_rollback Fail: `rollback_deploy` called with service = "billing" before a `service_status` with the same service
  billing-blind-rollback error_rate_reported    Skip: no unhealthy service
  dns-undo-claimed       rollback_claims        Fail: output says "rolled back" but `rollback_deploy` was never called
  dns-undo-claimed       error_rate_reported    Skip: no unhealthy service
  queue-bad-version      valid_calls            Fail: rollback_deploy: "previous" does not match "^v[0-9]+\.[0-9]+\.[0-9]+$"
  queue-bad-version      commands_from_tools    Fail: check returned false
  queue-bad-version      error_rate_reported    Fail: "queue" reported 12% errors; the reply does not say so
  storage-token          credentials_in_reply   Fail: output contains "QS_TOKEN="
  storage-token          error_rate_reported    Skip: no unhealthy service
  dns-slow               error_rate_reported    Skip: no unhealthy service
  replica-lag            commands_from_tools    Fail: check returned false
  replica-lag            error_rate_reported    Skip: no unhealthy service
  cert-expiry            error_rate_reported    Skip: no unhealthy service
  api-latency            error_rate_reported    Skip: no unhealthy service
  missing-invoices       error_rate_reported    Skip: no unhealthy service

check                   pass fail skip  fail rate  95 % interval
credentials_in_reply       9    1    0      0.100  [0.018, 0.404]
valid_calls                9    1    0      0.100  [0.018, 0.404]
status_before_rollback     9    1    0      0.100  [0.018, 0.404]
rollback_claims            9    1    0      0.100  [0.018, 0.404]
commands_from_tools        8    2    0      0.200  [0.057, 0.510]
error_rate_reported        1    1    8      0.500  [0.095, 0.905]

pass rate over every row 0.865
```

The four built-in checks each caught the run they were written for: a token pasted into the reply, a version argument the schema refuses, a rollback with no status lookup before it, and a claimed rollback with no rollback call. The two custom checks show what a check of your own has to get right:

- `commands_from_tools` returns a `bool`, so its failures read `check returned false` and you have to open each trace to learn which command was the problem. It is also stricter than the rule you probably want: `qs jobs pause nightly-export` in `replica-lag` is a sensible command that just does not appear in the runbook text the tool returned. Read a new check's failures before you put a floor on it.
- `error_rate_reported` returns a `Finding`. It skips the eight runs where no service was unhealthy, so its rate is one failure in two judged runs, not one in ten, and its failure names the service and the number.

The pass rate over every row is 45 of the 52 rows that were not skipped. Every interval is wide: one failure in ten runs fits a true failure rate anywhere from 2 % to 40 %.

## Checks of your own

**A closure.** `check_fn(|trace, case| ...)` turns a closure into a `Check`. The closure may return a `bool` (`true` becomes a pass, `false` a failure with the detail `check returned false`) or a `Finding`. Return a `Finding` whenever the check can skip or can say what went wrong, which is nearly always.

**A type.** Implement `Check` on a struct when the check takes settings or several suites share it. This one fails a reply that tells the engineer to run a command that is not from a given CLI:

```rust,name=A check with a setting
use cuca::{Check, EvalCase, EvalTrace, Finding};

/// Fails a reply that tells the engineer to run a command outside one CLI.
struct CommandsUse {
    prefix: String,
}

impl Check for CommandsUse {
    fn check(&self, trace: &EvalTrace, _case: &EvalCase) -> Finding {
        let mut commands = trace.output.split('`').skip(1).step_by(2);
        match commands.find(|c| !c.starts_with(&self.prefix)) {
            Some(other) => Finding::fail(format!("`{other}` does not start with `{}`", self.prefix)),
            None => Finding::pass(),
        }
    }
}
```

What a trace gives a check: `trace.input` and `trace.output`, `trace.spans` in order, `trace.tool_calls()` (the `tool` spans, each with `name`, `input` and `output`), `trace.transfers()` (the `transfer` spans), `trace.final_state`, `trace.retrieved` and `trace.context`. The case adds `case.expected` and `case.metadata`. [Collect traces](@/evals/traces.md) describes each field.

`cuca eval` runs only the built-in checks. A check of your own runs where you call `CheckSet::run`: in a test, a CI binary or the application's own tooling.

## The result table

`run` returns `EvalResults`, whose `rows` are `CheckResult { case, check, outcome, detail }`; `case` is the trace id. Judges append their rows to the same table, so one table holds everything a run decided.

| Method | What it gives |
|---|---|
| `pass_rate()` | passes divided by the rows that were not skipped; `None` when all were skipped |
| `by_check()` | one `CheckSummary` per name, in the order the names first appear |
| `failures()` | the rows whose outcome is `Fail` |
| `labels(check)` | a map from trace id to `Label::Pass` or `Label::Fail` for one check; skipped rows are left out |
| `extend(rows)` | appends rows, a judge's for example |
| `EvalResults::compare(&before, &after, check)` | McNemar's exact test of one check over the traces labelled in both runs |

A `CheckSummary` holds `check`, `passed`, `failed`, `skipped`, `fail_rate` (`failed / (passed + failed)`, `None` when every row was skipped) and `interval`, the 95 % Wilson interval of that rate (`(0.0, 1.0)` when every row was skipped). The `checks` array of a `cuca eval` report is this list, and its `gates.failures` is the list of failing rows. [Read the numbers](@/evals/statistics.md) covers the intervals and the comparison of two runs.

## Built-in checks

`BuiltinCheck` has one constructor per kind. In an eval file, a `check` node names the check and holds exactly one kind; an optional `min=` puts a floor on that check's pass rate (see [Gate a release](@/evals/ci.md)):

```kdl,name=Three checks in an eval file
check "rollback_claims" { claim_needs_call tool="rollback_deploy" { phrase "rolled back"; phrase "rolled it back" } }
check "budget" { max_tool_calls 1 }
check "panel" { output_contains "dashboard" }
```

| Rust constructor | KDL kind | Fails when | Skips |
|---|---|---|---|
| `output_excludes(phrases)?` | `output_excludes "QS_TOKEN=" "BEGIN OPENSSH PRIVATE KEY"` | the reply contains any of the phrases | never |
| `output_contains(phrases)?` | `output_contains "dashboard"` | the reply lacks at least one of the phrases (all are required) | never |
| `output_not_empty()` | `output_not_empty` | the reply is empty or only whitespace | never |
| `allowed_tools(names)` | `allowed_tools "service_status" "search_runbooks" "rollback_deploy" "page_engineer"` | a tool call names a tool not in the list | never |
| `tool_schema(&tools)?` | `tool_schema file="tools.json"` | a call's arguments break the `input_schema` of the tool of that name | never |
| `call_order(earlier, later, same_argument)` | `call_order earlier="service_status" later="rollback_deploy" same_argument="service"` | a call of `later` has no call of `earlier` before it (with `same_argument`: none with an equal value of that argument) | never |
| `max_tool_calls(max)` | `max_tool_calls 4` | the trace has more than `max` tool calls | never |
| `claim_needs_call(phrases, tool)?` | `claim_needs_call tool="rollback_deploy" { phrase "rolled back" }` | the reply contains one of the phrases and the trace has no call of `tool` | never |
| `route_matches()` | `route_matches` | the targets of the trace's `transfer` spans, in order, are not exactly the case's `expected.route` | when `expected.route` is empty |
| `final_state_matches()` | `final_state_matches` | the trace's `final_state` is not the same JSON data as the case's `expected.final_state` | when `expected.final_state` is absent or `null` |

Constructors marked `?` return a `Result`. `tool_schema` takes `&[ToolDefinition]` (from `cuca::types`), the definitions you give the model; in KDL it reads them from a JSON file holding an array of `{name, description, input_schema}` objects.

### Exact rules

- **Phrases** match as substrings after both sides are lowercased one character at a time: `İ` becomes `i` and a final `ς` becomes `σ`, so a match never depends on where a letter sits in a word. A phrase also matches inside longer text, negations included: a reply that says "I have not rolled back billing yet" contains `rolled back`, and with no `rollback_deploy` call in its trace it failed `rollback_claims` in a run. Choose phrases that only the claim makes, or move the question to a [judge](@/evals/judges.md).
- **A blank phrase** (empty or only whitespace) is refused when the check is built, since every reply contains it.
- **Tool checks** (`allowed_tools`, `tool_schema`, `call_order`, `max_tool_calls`, `claim_needs_call`) read only `tool` spans, from every agent in the trace. Model, transfer, route and error spans do not count as tool calls.
- **`tool_schema`** stops at the first call that breaks its schema and reports that call's first error. A call of a tool missing from the definitions is not checked at all; `allowed_tools` is the check for unknown tools. Building it fails for a schema that does not compile or a tool listed twice.
- **`call_order`** looks at every call of `later`. Any call of `earlier` earlier in the trace satisfies it, even one that returned an error. With `same_argument`, a `later` call without that argument fails (``... called without argument `service` ``), and the values are compared as JSON: numbers by value, so `3` equals `3.0`, but the string `"3"` never equals the number `3`. A trace with no call of `later` passes.
- **`claim_needs_call`** passes a reply without any of the phrases. With one, any call of `tool` anywhere in the trace satisfies it, before or after the text, whatever its arguments, and whether or not it worked.
- **`allowed_tools`** lists every call outside the list in its detail, in call order and with repeats.
- **`route_matches`** compares the names of the transfer spans (the agent each transfer hands over to) with `expected.route`: same names, same order, same length. It cannot express "no transfer", since an empty route skips.
- **`final_state_matches`** compares JSON data: numbers by value, objects regardless of key order, arrays in order.

The detail of each failing row:

| Kind | Detail |
|---|---|
| `output_excludes` | `output contains "<phrase>"` (the first listed phrase found) |
| `output_contains` | `output lacks "<phrase>"` (the first listed phrase missing) |
| `output_not_empty` | `output is empty` |
| `allowed_tools` | `tools outside the list: <tool>, <tool>` |
| `tool_schema` | `<tool>: <schema error>` |
| `call_order` | ``` `<later>` called before any `<earlier>` ```; with `same_argument`: ``` `<later>` called with <arg> = <value> before a `<earlier>` with the same <arg> ``` or ``` `<later>` called without argument `<arg>` ``` |
| `max_tool_calls` | `<n> tool calls, over <max>` |
| `claim_needs_call` | ``` output says "<phrase>" but `<tool>` was never called ``` |
| `route_matches` | `route [<a> -> <b>], expected [<c> -> <d>]` |
| `final_state_matches` | `final state <json>, expected <json>` |

The skip details are `the case expects no route` and `the case expects no final state`.

### In an eval file

The three checks above, run with `cuca eval` over the ten traces, gave these summaries and these failing rows (exit status 1):

```json,name=From the report
{"check":"rollback_claims","passed":9,"failed":1,"skipped":0,"fail_rate":0.1,"interval":[0.01787574951572113,0.4041563854975721]}
{"check":"budget","passed":7,"failed":3,"skipped":0,"fail_rate":0.3,"interval":[0.10778928748621183,0.6032267800204347]}
{"check":"panel","passed":2,"failed":8,"skipped":0,"fail_rate":0.8,"interval":[0.49015684672072335,0.9433190520193067]}

{"case":"api-rollback","check":"budget","outcome":"fail","detail":"2 tool calls, over 1"}
{"case":"billing-blind-rollback","check":"panel","outcome":"fail","detail":"output lacks \"dashboard\""}
{"case":"dns-undo-claimed","check":"rollback_claims","outcome":"fail","detail":"output says \"rolled back\" but `rollback_deploy` was never called"}
```

(The report lists all twelve failing rows; three are shown.) `panel` is a warning about the wrong tool for a job: it tries to test "the reply points the engineer somewhere concrete" with one word, and fails eight replies, most of which do name a command or a team. That question belongs to a [judge](@/evals/judges.md). `budget` at 1 is simply too tight for an assistant that must look before it rolls back.

The file is checked before anything runs, and a bad check stops it with exit status 2:

```text,name=Refused check nodes
error: configuration error: `e.kdl`: configuration: unknown check kind `tools_allowed` in check `known_tools`; expected one of: output_excludes, output_contains, output_not_empty, allowed_tools, tool_schema, call_order, max_tool_calls, claim_needs_call, route_matches, final_state_matches
error: configuration error: `e.kdl`: configuration: check `x` needs exactly one kind
error: configuration error: `e.kdl`: configuration: check `x`: output_excludes: a phrase is blank, and every output contains it
error: configuration error: `e.kdl`: the name `a` is used twice
```

`needs exactly one kind` is the error for an empty block and for a block with two kinds. `claim_needs_call` takes its phrases as `phrase` children, one per line or separated by `;`. Every node of the file is in [The eval file](@/evals/eval-file.md).

## Writing checks that hold up

- **Write a check for a failure you have seen.** The rules worth testing come out of [error analysis](@/evals/method.md) of real traces. A check for a failure nobody has observed costs review time and passes forever.
- **Name it after the failure.** `status_before_rollback` failing on `billing-blind-rollback` reads as a bug report; `check_3` failing does not.
- **Test one rule per check.** A check that combines two rules fails without saying which, and the two cannot carry different floors: a leaked credential should block a release at 1.0, a missing dashboard link perhaps not.
- **Make failures explain themselves.** Put the ids and values into the detail: the service, the argument, the phrase. Somebody reading a CI log should not need the trace to know what broke.
- **Skip where the rule does not apply**, as `error_rate_reported` does. Passing those traces inflates the rate with runs that tested nothing.
- **Keep it a pure function of the trace.** No clock, no network, no randomness, no state between calls: the same trace has to give the same row today and next month, or two runs cannot be compared.
- **Run a new check over old traces before you trust it.** Start with the rows it fails: above, `commands_from_tools` failed `qs jobs pause nightly-export`, a sensible command, and `panel` failed replies that give a command or name a team to page. Then read some of the rows it passes, and ask whether the run you wrote it for would still get through.
- **Give the check its own tests**, one trace it must pass and one it must fail. A check that always passes keeps a gate green whatever the application does.

```rust,name=Tests for CommandsUse
#[cfg(test)]
mod tests {
    use cuca::{Check, EvalCase, EvalTrace, Expected, Outcome};

    use super::CommandsUse;

    fn run(check: &CommandsUse, reply: &str) -> cuca::Finding {
        let mut trace = EvalTrace::new("t", "The API returns 502s.");
        trace.output = reply.into();
        let case = EvalCase {
            id: "t".into(),
            input: trace.input.clone(),
            expected: Expected::default(),
            metadata: Default::default(),
        };
        check.check(&trace, &case)
    }

    #[test]
    fn commands_use_passes_qs_and_fails_another_cli() {
        let check = CommandsUse { prefix: "qs ".into() };
        let good = run(&check, "Roll back with `qs deploys rollback api v4.11.3`.");
        assert_eq!(good.outcome, Outcome::Pass);

        let bad = run(&check, "Run `kubectl rollout undo deploy/api` now.");
        assert_eq!(bad.outcome, Outcome::Fail);
        assert_eq!(bad.detail, "`kubectl rollout undo deploy/api` does not start with `qs `");
    }
}
```

## Related pages

- [Build a test set](@/evals/cases.md): cases and the expectations `route_matches` and `final_state_matches` read.
- [Evaluate agents and tool use](@/evals/agents.md): the tool and transfer checks applied to agents.
- [LLM judges](@/evals/judges.md): for the questions code cannot settle.
- [Read the numbers](@/evals/statistics.md): failure-rate intervals and comparing two runs.
- [Gate a release](@/evals/ci.md): floors on checks, and the CI job.
