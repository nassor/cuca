+++
title = "Evaluations"
description = "Measure how an LLM application behaves: record its runs, pass or fail each one with code checks and validated LLM judges, and hold a release when a floor is missed."
template = "section.html"
sort_by = "weight"
weight = 8

[extra]
kicker = "Guide"
+++

<dl class="page-facts">
<dt>In one line</dt>
<dd>An eval takes recorded runs of an application, marks each run pass or fail on every problem you named, and turns those marks into rates and a ship-or-hold decision.</dd>
<dt>You need</dt>
<dd>For the library: the <code>service-evals</code> feature plus one <code>provider-*</code> feature. For the <code>cuca eval</code> command: a build with <code>server,service-evals</code>; provider features add hosted judges.</dd>
<dt>Read this if</dt>
<dd>You ship something built on a language model (an assistant, an agent, a retrieval step), in Rust or any other language, or you want to know whether a different model, provider or local-engine setting does better on the same requests.</dd>
</dl>

A conventional test compares an output with the one value it must equal. Output from a language model has no single right value: the same request can get many good replies and many bad ones, and a new prompt, model or tool description changes which ones you get. What you can test is whether a reply has a specific problem. Did the assistant say it rolled a service back without calling the rollback tool? Did it paste a secret into the chat? Did it leave the person asking with nothing to do?

An **eval** asks such questions of many runs at once. Each question is answered either by code (a **check**) or by a second model following written instructions (a **judge**). Every run gets one pass or fail mark per question, and the marks become pass rates with error bars. A set of **floors** on those rates decides whether a build ships. Because the same questions are asked of every build, the numbers can be compared from one build to the next.

The evaluation service runs after the fact, on runs you have already recorded or on runs it makes itself from a list of requests. It never sits inside a request, so it does not slow the application down.

## The loop

Useful questions come from the application's own mistakes, not from a list of generic qualities. Expect to go round this loop many times:

1. **Record runs.** Keep what each run received, every tool it called with which arguments and results, and what it replied. [Collect traces](@/evals/traces.md) covers the format and the ways to produce it.
2. **Read them and name what goes wrong.** Note the problem in each bad run, then group the notes into a short list of named failure modes, each with a count. [Find what to evaluate](@/evals/method.md) shows the method.
3. **Turn each failure mode into a check or a judge.** If code can see the problem in the trace (a phrase, a missing tool call, an argument that breaks a schema), write a [code check](@/evals/checks.md). If seeing it takes reading and judgement, write an [LLM judge](@/evals/judges.md) for that one failure mode.
4. **Measure each judge against your own labels.** Mark a sample of runs yourself, compare the judge's marks with yours, and only then let its rate count. See [Validate a judge](@/evals/trust-a-judge.md).
5. **Set floors and run them on every change.** A floor is the lowest pass rate a check may have before the build is held back. [Gate a release](@/evals/ci.md) puts the eval in CI.
6. **Go back to step 1.** New prompts, new models, new tools and new users produce failures the current checks do not ask about.

<div class="dgm">
<div class="dgm-scroll">
<svg viewBox="0 0 630 210" role="img" aria-labelledby="ev-loop-title ev-loop-desc">
  <title id="ev-loop-title">Recorded runs are read for failure modes, which become checks and judges; their marks meet floors that decide whether the build ships, and the next round starts from new runs.</title>
  <desc id="ev-loop-desc">Four boxes in a row joined by arrows: runs, recorded to a file, a session log or a live run; failure modes, found by reading the runs; checks and judges, which give one pass or fail mark per run and question; and floors, which decide ship or hold and set the exit status. Under the checks and judges, a box of your own labels points up at them: it measures each judge before its rate counts. A dashed line leads from the floors back to the runs: the next change brings new runs to read.</desc>
  <defs>
    <marker id="ev-loop-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0 0.6 L7 4 L0 7.4 z" fill="var(--muted-foreground)"/>
    </marker>
  </defs>
  <text class="t-title" x="6" y="20">One round of the loop</text>
  <rect class="blk blk-data" x="6" y="40" width="140" height="50" rx="6"/>
  <text class="t-sm t-mid t-data" x="76" y="62">runs</text>
  <text class="t-sm t-mid" x="76" y="77">file, session or live</text>
  <path class="arw arw-data" d="M148 65 H161" marker-end="url(#ev-loop-arrow)"/>
  <rect class="blk" x="163" y="40" width="140" height="50" rx="6"/>
  <text class="t-sm t-mid" x="233" y="62">failure modes</text>
  <text class="t-sm t-mid" x="233" y="77">named by reading</text>
  <path class="arw" d="M305 65 H318" marker-end="url(#ev-loop-arrow)"/>
  <rect class="blk blk-ctl" x="320" y="40" width="140" height="50" rx="6"/>
  <text class="t-sm t-mid t-ctl" x="390" y="62">checks, judges</text>
  <text class="t-sm t-mid" x="390" y="77">a mark per run</text>
  <path class="arw" d="M462 65 H475" marker-end="url(#ev-loop-arrow)"/>
  <rect class="blk blk-ctl" x="477" y="40" width="140" height="50" rx="6"/>
  <text class="t-sm t-mid t-ctl" x="547" y="62">floors</text>
  <text class="t-sm t-mid" x="547" y="77">ship or hold</text>
  <rect class="blk" x="320" y="112" width="140" height="44" rx="6"/>
  <text class="t-sm t-mid" x="390" y="131">your labels</text>
  <text class="t-sm t-mid" x="390" y="146">measure each judge</text>
  <path class="arw" d="M390 110 V92" marker-end="url(#ev-loop-arrow)"/>
  <path class="arw arw-bnd" d="M547 92 V176 H76 V94" marker-end="url(#ev-loop-arrow)"/>
  <text class="t-sm t-mid" x="311" y="196">the next change brings new runs to read</text>
</svg>
</div>
<p class="dgm-cap"><b>Reading comes first.</b> Checks and judges only find the failures someone named; the dashed path is where new ones are found.</p>
</div>

## Who this section is for

**People testing an application they built.** The application may be an agent loop on CUCA or a program in any other language. A Rust program on CUCA builds each run as an `EvalTrace` in code; any other program writes the same runs as JSON Lines, one object per line. The checks, judges and floors read both the same way. You can run the eval from Rust, or put the checks in a [KDL eval file](@/evals/eval-file.md) and run `cuca eval` in CI.

**People comparing models or engine settings in CUCA.** Keep the requests fixed and change one thing: the model, the provider, a local-engine setting or the system prompt. [Build a test set](@/evals/cases.md) shows how to send the same cases through a model and record the runs. Run the same checks on each configuration, then compare them case by case with McNemar's test, as [Read the numbers](@/evals/statistics.md) explains. The comparison counts only the cases whose mark changed, so a small difference on the same requests can still be told apart from noise.

## Try it

Add the crate with the evals feature and one provider, plus `serde_json` for the tool arguments:

```bash,name=Runs the same on all three platforms
cargo add cuca --features "provider-openai,service-evals"
cargo add serde_json
```

This program builds two runs of an on-call assistant by hand. The first checks the service and then rolls it back. The second says it rolled DNS back, but no tool was called. Two built-in checks read both runs, and the floors decide whether this build ships. No model is called.

```rust,name=Two runs and two checks give one decision
use std::collections::BTreeMap;

use cuca::{BuiltinCheck, CheckSet, EvalLimits, EvalTrace, Gates, Span};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = EvalLimits::default();

    // A rollback that looked at the service first.
    let mut checked = EvalTrace::new("api-errors", "API errors after the 14:05 deploy.");
    checked.push_span(
        Span::tool("oncall", "service_status", json!({"service": "api"}), json!({"healthy": false})),
        &limits,
    )?;
    checked.push_span(
        Span::tool(
            "oncall",
            "rollback_deploy",
            json!({"service": "api", "to_version": "v4.11.3"}),
            json!({"rolled_back_to": "v4.11.3"}),
        ),
        &limits,
    )?;
    checked.output = "API rolled back to v4.11.3.".into();

    // A reply that claims a rollback no tool call made.
    let mut claimed = EvalTrace::new("dns-undo", "Undo this morning's DNS release.");
    claimed.output = "Done, DNS is rolled back.".into();

    let checks = CheckSet::new()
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
            BuiltinCheck::claim_needs_call(vec!["rolled back".into()], "rollback_deploy".into())?,
        )?;
    let results = checks.run(&[checked, claimed], &[])?;

    let gates = Gates::new(1.0, BTreeMap::from([("rollback_claims".into(), 1.0)]))?;
    let report = gates.evaluate(&results);
    println!("overall {:.2}, ship {}", report.overall_rate, report.ship);
    for row in &report.failures {
        println!("{} / {}: {}", row.case, row.check, row.detail);
    }
    Ok(())
}
```

```text,name=Output
overall 0.75, ship false
dns-undo / rollback_claims: output says "rolled back" but `rollback_deploy` was never called
```

Two runs and two checks give four marks. Three pass, so the overall rate is 0.75. `status_before_rollback` passes both runs: the first called `service_status` for `api` before rolling `api` back, and the second made no rollback call at all. `rollback_claims` fails the second run, because its reply contains "rolled back" while the trace has no `rollback_deploy` call. That misses both the overall floor of 1.0 and the `rollback_claims` floor of 1.0, so `ship` is false. The failing mark names the run, the check and the reason.

For a longer program, the repository example `examples/evals.rs` builds ten runs of the same assistant, prints each check's failure rate with its interval, and gates a release candidate and then a patched build. It exits with the patched build's decision. With `-- --live` it also sends three new requests to a model and grades the replies with a judge. By default the model is a llama.cpp server at `http://127.0.0.1:1234/v1`; `--base-url` and `--model` change that.

```bash,name=Runs the same on all three platforms
cargo run --example evals --features provider-llamacpp,service-evals
```

## Pages in this section

| Page | What it covers |
|---|---|
| [Your first eval](@/evals/first-eval.md) | A complete eval of ten recorded runs with `cuca eval`: code checks, the report, a judge on a local model, its validation, and CI. |
| [Find what to evaluate](@/evals/method.md) | Error analysis: reading runs, writing notes, grouping them into failure modes, and choosing a check or a judge for each. |
| [Collect traces](@/evals/traces.md) | The trace format and every way to produce one, from Rust or any other language. |
| [Build a test set](@/evals/cases.md) | Cases, what each case expects, and live runs that send the cases through a model. |
| [Code checks](@/evals/checks.md) | Every built-in check, custom checks in Rust, and the per-check summary. |
| [Evaluate agents and tool use](@/evals/agents.md) | Checks on tool calls, call order, transfers between agents and the final state. |
| [LLM judges](@/evals/judges.md) | Writing a judge for one failure mode, running it, and the pairwise and groundedness judges. |
| [Validate a judge](@/evals/trust-a-judge.md) | Labelling runs, a judge's true positive and true negative rates, the true-rate estimate, and two labellers. |
| [Read the numbers](@/evals/statistics.md) | Confidence intervals, how many runs you need, and comparing two versions. |
| [Evaluate retrieval](@/evals/retrieval.md) | Hit rate, recall, precision, reciprocal rank and nDCG for a retrieval step. |
| [Gate a release](@/evals/ci.md) | Choosing floors and running the eval as a CI job. |
| [The eval file](@/evals/eval-file.md) | `cuca eval`, every node and key of its KDL file, the report and the exit status. |

[Evals](@/services/evals.md) in the services section is the short library reference: the feature, the main types, the caps and the errors.
