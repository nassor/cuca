+++
title = "Evals"
description = "Library reference of the service-evals feature: its tier, every entry point and the page that explains it, where each item is exported, the caps and the errors."
template = "page.html"
weight = 8
+++

# Evals

<dl class="page-facts">
<dt>In one line</dt>
<dd>Traces of an application's runs in, pass or fail rows per check and judge out, with intervals, judge validation, retrieval metrics and a ship decision; <code>cuca eval</code> drives the same code from a KDL file</dd>
<dt>You need</dt>
<dd>The <code>service-evals</code> feature, plus a <code>provider-*</code> feature for anything that calls a model. For the <code>cuca eval</code> command, a <code>server,service-evals</code> build</dd>
<dt>Read this if</dt>
<dd>You know what you want to call and need its name, its module, its bounds or its errors. To learn how to evaluate an application, read the <a href="../../evals/">Evaluations</a> section first</dd>
</dl>

This page maps the service's API. Each behaviour is explained, with runs, on one page of the [Evaluations](@/evals/_index.md) section; the table below says which.

## Feature and tier

- Feature: `service-evals = ["plugin-session-log", "dep:tokio", "dep:jsonschema"]`. The edge to `plugin-session-log` is required, because `EvalTrace::from_session` rebuilds a trace from a session recording through `SessionBackend`. The session log knows nothing of evals.
- Tier: a service. Nothing of it runs inside a request and it does not implement `CucaPlugin`. You call it after (or around) the runs it measures, so it adds no latency to the application.
- Model calls: `Judge::grade_traces`, `PairwiseJudge::swap_test` and `run_cases` spawn onto the current Tokio runtime, at most `max_concurrency` (1 to 64) at a time, so they need one. `ClientJudge` and `ClientTarget` call through a `CucaClient`, which needs the provider feature of the model. Checks, statistics, retrieval metrics and gates need no provider and no runtime.
- `EvalConfig::load` and `EvalConfig::from_kdl_str` also need `config-kdl`, which `server` turns on.

## Entry points

| Part | Entry points | Explained in |
|---|---|---|
| Traces | `EvalTrace` (`new`, `push_span`, `from_response`, `from_session`, `from_records`), `Span`, `SpanKind`, `EvalLimits`, `files::read_traces_jsonl`, `files::write_traces_jsonl` | [Collect traces](@/evals/traces.md) |
| Cases and live runs | `EvalCase`, `Expected`, `files::read_cases_jsonl`, `EvalTarget`, `ClientTarget`, `run_cases` | [Build a test set](@/evals/cases.md) |
| Code checks | `Check`, `check_fn`, `FnCheck`, `Finding`, `Outcome`, `BuiltinCheck` (`output_excludes`, `output_contains`, `output_not_empty`), `CheckSet`, `EvalResults`, `CheckResult`, `CheckSummary` | [Code checks](@/evals/checks.md) |
| Tool use and agents | `BuiltinCheck` (`call_order`, `claim_needs_call`, `tool_schema`, `allowed_tools`, `max_tool_calls`, `route_matches`, `final_state_matches`), `path_efficiency`, `EvalTrace::tool_calls`, `EvalTrace::transfers` | [Evaluate agents and tool use](@/evals/agents.md) |
| Judges | `JudgeRubric`, `Shot`, `Judge` (`grade`, `grade_traces`), `JudgeModel`, `ClientJudge`, `Verdict`, `Label`, `PairwiseJudge`, `Matchup`, `Preference`, `OrderTrial`, `OrderReport`, `Groundedness`, `GroundednessReport`, `Statement` | [LLM judges](@/evals/judges.md) |
| Judge validation | `judge_rates`, `JudgeRates`, `rogan_gladen`, `estimate_true_rate`, `TrueRateEstimate`, `LabelSheet`, `files::agreement`, `Agreement`, `stats::observed_agreement`, `stats::cohens_kappa`, `stats::mismatches` | [Validate a judge](@/evals/trust-a-judge.md) |
| Statistics | `stats::wilson_interval`, `EvalResults::by_check`, `EvalResults::compare`, `stats::mcnemar_exact`, `McNemar` | [Read the numbers](@/evals/statistics.md) |
| Retrieval | `retrieval::score_retrieval`, `RetrievalScores`, `retrieval::hit_rate`, `recall`, `precision`, `reciprocal_rank`, `ndcg` | [Evaluate retrieval](@/evals/retrieval.md) |
| Gates | `Gates` (`new`, `evaluate`), `Floor`, `GateReport` | [Gate a release](@/evals/ci.md) |
| The eval file | `EvalConfig`, `run`, `EvalReport`, `JudgeReport`, `JudgeValidation`, `CheckSpec`, `CheckKind`, `JudgeSpec`, `ShotSpec`, `LabelsRef`, `ModelTargetConfig`, `TracesConfig`, `LiveConfig`, `FileRef`, `RetrievalConfig`, `GatesConfig`, `OutputConfig`, `cuca eval` | [The eval file](@/evals/eval-file.md) |

## Where each item lives

Everything is in `cuca::services::evals`. Three groups are reachable from shorter or different paths:

| Path | Items |
|---|---|
| `cuca::` (crate root) | every type in the table above except the eight listed in the next row, including `EvalConfig` and `ModelTargetConfig`; plus `check_fn` |
| `cuca::services::evals::` only | the free functions `run`, `run_cases`, `path_efficiency`, `judge_rates`, `rogan_gladen`, `estimate_true_rate`; the types `TracesConfig`, `LiveConfig`, `FileRef`, `RetrievalConfig`, `GatesConfig`, `OutputConfig`, `LabelsRef`, `ShotSpec` |
| `cuca::services::evals::stats` | `wilson_interval`, `mcnemar_exact`, `observed_agreement`, `cohens_kappa`, `mismatches`; `Label` and `McNemar` are also re-exported at the crate root |
| `cuca::services::evals::retrieval` | `hit_rate`, `recall`, `precision`, `reciprocal_rank`, `ndcg`, `score_retrieval`; `RetrievalScores` is also at the crate root |
| `cuca::services::evals::files` | `read_traces_jsonl`, `write_traces_jsonl`, `read_cases_jsonl`, `agreement`; `LabelSheet` and `Agreement` are also at the crate root |

These imports compile against a `provider-llamacpp,service-evals` build:

```rust,name=Imports
use cuca::services::evals::{path_efficiency, retrieval, stats};
use cuca::{
    BuiltinCheck, CheckSet, EvalCase, EvalLimits, EvalTrace, Finding, Gates, Span, check_fn,
};
```

## Caps and at-cap policy

A cap refuses; it never truncates. An eval over a shortened trace or with a case left out would measure something other than what ran, so the error is the safer result.

| Bound | Default | At the cap |
|---|---|---|
| traces, cases and label-sheet rows per run (`EvalLimits::max_traces`, each counted on its own) | 10,000 (`EvalLimits::DEFAULT_MAX_TRACES`) | refused with `PluginError::Validation`, schema `max_traces` |
| spans per trace (`EvalLimits::max_spans`) | 1,024 (`EvalLimits::DEFAULT_MAX_SPANS`) | `push_span` and every reader refuse, schema `max_spans` |
| a limit of 0 | | refused by `EvalLimits::new` and `validate` |
| result rows | traces × (checks + judges) | bounded by the two caps above |
| bootstrap resamples (`estimate_true_rate`) | `cuca eval` uses 5,000, seed 17 | outside 1 to 100,000 refused |
| concurrent model calls (`max_concurrency`, `concurrency=`) | 4 in the eval file | outside 1 to 64 refused |

## Errors

- Library functions return `PluginError::Validation { schema, message }`, where `schema` names the field, key or input at fault and `message` says what is wrong: a repeated id, a case with no trace, a floor outside `[0, 1]`, a bad JSON Lines line (`line N: ...`), a bad label-sheet cell (named by row and column), a cap passed, series of unequal length. Its text reads `validation failed for schema <schema>: <message>`.
- Reading or writing through a `Read` or `Write` can also fail with `PluginError::Io`, and a model call with the provider's error. A spawned task that panicked is `PluginError::Internal`.
- A judge call that fails does not return an error: `Judge::grade` gives a `Verdict` with no label whose `why` starts with `no reply:`. `Groundedness::check` does return an error for a reply that holds no readable JSON object. `PairwiseJudge::swap_test` counts failed calls in `OrderReport::failed_calls` and marks their trials unstable; it returns the first call's error only when every call failed, so a judge that is down does not read as an unstable one.
- `EvalConfig::load` and `run` return `CucaError::Config` for the file, its paths and its outputs, and `CucaError::Plugin` wrapping the `PluginError` of a refused input. `cuca eval` prints either one as `error: ...` and exits with status 2; [The eval file](@/evals/eval-file.md#exit-status) lists every cause.

## Related pages

- [Evaluations](@/evals/_index.md): the method and the how-to pages, with runs.
- [The eval file](@/evals/eval-file.md): the `cuca eval` command and its KDL file.
- [Session log](@/plugins/session-log.md) records the sessions a trace can be rebuilt from.
- [Replay](@/services/replay.md) plays a recorded session back as a stream.
- [Services](@/services/_index.md) lists every service and the plugins it depends on.
- [Memory discipline](@/concepts/memory-discipline.md) explains why every buffer has a cap.
