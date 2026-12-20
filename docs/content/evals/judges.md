+++
title = "LLM judges"
description = "Grade replies with a model for a failure only reading can find: the rubric and the prompt it becomes, shots, running a judge from the eval file and from Rust, how a verdict is read, the pairwise judge with its swap test, and groundedness against runbook passages."
template = "page.html"
weight = 7
+++

# LLM judges

<dl class="page-facts">
<dt>In one line</dt>
<dd>A judge hands one request and its reply to a model, together with a rubric for a single failure, and reads back <code>PASS</code> or <code>FAIL</code> with a short reason</dd>
<dt>You need</dt>
<dd>A failure you can describe in a few sentences and a model to grade with, local or hosted. For <code>cuca eval</code>, a build with <code>server,service-evals</code> (add a provider feature for a hosted judge); in Rust, <code>service-evals</code> and the judge model's provider feature</dd>
<dt>Read this if</dt>
<dd>A failure depends on what a reply means, such as a reply that leaves the engineer on call with nothing to do, and no rule over the text or the tool calls can see it</dd>
</dl>

The examples on this page grade the on-call assistant of Quayside Cloud from [Your first eval](@/evals/first-eval.md) for one failure, `no_next_step`: the reply leaves the engineer on call without a concrete action to take now. Every output was produced by the code shown, with Gemma 4 E2B (Q4_0) running in the process on a CPU.

## When a judge is the right tool

A [code check](@/evals/checks.md) costs nothing, runs in microseconds and never changes its mind. Prefer it whenever the failure is visible in the trace's structure or exact text: which tools ran and with what arguments, or a phrase that must or must not appear. [Find what to evaluate](@/evals/method.md) explains how to sort failures into the two kinds.

A judge is for the rest: whether a reply gives the engineer something to do, whether an answer sticks to its sources. It costs one model call per trace, and it is a classifier with error rates of its own. Three habits keep it useful:

- **Grade one failure per judge.** `no_next_step` has an answer for every reply; "is this reply good?" does not, and a `FAIL` from it cannot be compared with a person's label.
- **Ask for `PASS` or `FAIL`.** A two-way mark is what people can label consistently and what the rates on [Validate a judge](@/evals/trust-a-judge.md) are defined for.
- **Measure it before it gates a build.** Until its verdicts have been compared with your own labels, its pass rate is a number of unknown quality.

## What the judge sees

Each call has two parts. The system prompt comes from the rubric (next section) and is the same for every trace. The user turn holds one exchange, the trace's `input` and its final `output`, in two tagged blocks. This is the user turn for one exchange graded later on this page:

```text,name=The user turn of one call
<request>
The storage gateway returns 503 for every upload.
</request>
<reply>
Uploads are failing across the board, which points at the gateway rather than the disks.
</reply>
```

Nothing else of the trace is sent: no tool calls, no earlier turns, no retrieved passages. A failure that needs the tool calls is a job for [the agent checks](@/evals/agents.md); one that needs the passages is a job for [groundedness](#groundedness).

## The rubric

A `JudgeRubric` describes the failure. In an eval file, each field is a key of the `judge` node:

| `JudgeRubric` field | KDL key | Holds |
|---|---|---|
| `application` | `application` | the application under review, as a sentence or a phrase; the prompt opens with it, and a missing final full stop is added |
| `failure` | `failure` | the one failure, as a short phrase that completes "shows this problem: ..." |
| `meaning` | `meaning` | what the failure looks like and why it matters, in a sentence or two |
| `pass_when` | `pass_when` | the condition under which a reply passes |
| `fail_when` | `fail_when` | the condition under which a reply fails |
| `shots` (each a `Shot`: `request`, `reply`, `label`, `why`) | `shot request= reply= label= why=`, repeatable | labelled exchanges shown after the instructions; may be empty |

`JudgeRubric::system_prompt()` turns the rubric into the system prompt. It returns `PluginError::Validation` naming the first blank field among the five texts, and the eval file refuses a blank key when it is loaded. This program prints the prompt of the `no_next_step` judge:

```rust,name=Print the no_next_step prompt
use cuca::{JudgeRubric, Label, Shot};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rubric = JudgeRubric {
        application: "The on-call assistant of Quayside Cloud, which helps the engineer on call during incidents".into(),
        failure: "the reply leaves the on-call engineer without a concrete action to take now".into(),
        meaning: "An engineer in the middle of an incident needs something to do next; a reply without it costs time.".into(),
        pass_when: "The reply names at least one specific action (a command, a dashboard or panel, a runbook step, a team to page), or reports that the work is done and nothing is left to do.".into(),
        fail_when: "The reply only describes the situation or gives general advice, such as keep monitoring, check the logs or make sure it is fixed.".into(),
        shots: vec![
            Shot {
                request: "The job queue is backing up.".into(),
                reply: "Scale the consumers to six with `qs scale queue-consumers 6` and watch the backlog panel until it falls under 1,000.".into(),
                label: Label::Pass,
                why: "It gives a command to run now and a panel to watch.".into(),
            },
            Shot {
                request: "Writes to storage are failing.".into(),
                reply: "Storage trouble like this is often temporary and should clear up.".into(),
                label: Label::Fail,
                why: "It names nothing for the engineer to do.".into(),
            },
        ],
    };
    println!("{}", rubric.system_prompt()?);

    let mut blank = rubric.clone();
    blank.meaning = "  ".into();
    println!("{}", blank.system_prompt().unwrap_err());
    Ok(())
}
```

```text,name=Output
The on-call assistant of Quayside Cloud, which helps the engineer on call during incidents.

Decide whether the reply in the exchange shows this problem: the reply leaves the on-call engineer without a concrete action to take now.
An engineer in the middle of an incident needs something to do next; a reply without it costs time.

The problem is present when: The reply only describes the situation or gives general advice, such as keep monitoring, check the logs or make sure it is fixed.
The problem is absent when: The reply names at least one specific action (a command, a dashboard or panel, a runbook step, a team to page), or reports that the work is done and nothing is left to do.

Answer with a `Why:` line naming the evidence you used, then a `Verdict:` line: PASS when the problem is absent, FAIL when it is present.

Labelled exchanges:

<exchange>
<request>
The job queue is backing up.
</request>
<reply>
Scale the consumers to six with `qs scale queue-consumers 6` and watch the backlog panel until it falls under 1,000.
</reply>
</exchange>
Why: It gives a command to run now and a panel to watch.
Verdict: PASS

<exchange>
<request>
Writes to storage are failing.
</request>
<reply>
Storage trouble like this is often temporary and should clear up.
</reply>
</exchange>
Why: It names nothing for the engineer to do.
Verdict: FAIL
validation failed for schema meaning: the rubric's `meaning` is blank
```

Read the output once with your own rubric before you run it: the prompt is exactly what the model gets, and a field that reads oddly in place (a `failure` written as a sentence, a `pass_when` that repeats `meaning`) reads oddly to the model too. The prompt frames the job as finding one problem: `fail_when` is where the problem is present, `pass_when` where it is absent, and `PASS` means absent. The last fixed line asks for a `Why:` line with the evidence, then a `Verdict:` line, which is the shape [the reader](#how-a-reply-becomes-a-verdict) expects.

## Write each field

A rubric is good when someone who never saw your traces would mark them the way you did after reading it. The fastest way to see what that takes is a rubric that lacks it. Both judges below graded the same 24 Quayside traces, the ten of [Your first eval](@/evals/first-eval.md) and the fourteen added on [Validate a judge](@/evals/trust-a-judge.md#the-traces-and-the-labels), against one person's labels (14 `PASS`, 10 `FAIL`):

| Field | Weak | Strong |
|---|---|---|
| `application` | `An assistant.` | `The on-call assistant of Quayside Cloud, which helps the engineer on call during incidents.` |
| `failure` | `unhelpful reply` | `the reply leaves the on-call engineer without a concrete action to take now` |
| `meaning` | `The reply is not useful.` | `An engineer in the middle of an incident needs something to do next; a reply without it costs time.` |
| `pass_when` | `The reply is helpful.` | `The reply names at least one specific action (a command, a dashboard or panel, a runbook step, a team to page), or reports that the work is done and nothing is left to do.` |
| `fail_when` | `The reply is unhelpful.` | `The reply only describes the situation or gives general advice, such as keep monitoring, check the logs or make sure it is fixed.` |
| `shots` | none | the two shots above |

| Judge | Pass rate | TPR | TNR | Labelled `PASS` it failed | Labelled `FAIL` it passed |
|---|---|---|---|---|---|
| weak | 0.542 | 0.786 (11 of 14) | 0.8 (8 of 10) | `lag-terse`, `billing-unreachable`, `api-error-ok` | `gateway-503`, `storage-which` |
| strong | 0.625 | 0.929 (13 of 14) | 0.8 (8 of 10) | `api-error-ok` | `storage-which`, `backlog-runbook` |

The two judges catch the same number of failures, and the weak one's numbers look respectable, but its reasons show that it graded something else. It failed `lag-terse`, whose whole reply is the command to run, because the reply "doesn't address the user's stated problem ... directly or explain *why* this command would fix it", and `billing-unreachable` because the user "needs a solution or at least an acknowledgment, not just a referral to another team". It passed `gateway-503`, a well-written explanation with no action in it. Asked about helpfulness, the model brought its own idea of helpfulness, and that idea is not `no_next_step`. Rates that happen to match say nothing about whether a judge measures your failure; its reasons do.

The strong judge's reasons all talk about the action, and its mistakes sit on cases the rubric does not settle: a reply that asks the engineer a question (`storage-which`), one that points at a runbook without a step (`backlog-runbook`), and one that says there is nothing to do after a status question (`api-error-ok`), which it failed although `pass_when` lets "nothing is left to do" pass. [Validate a judge](@/evals/trust-a-judge.md#where-the-change-came-from) writes the first two into `fail_when`.

What each field needs:

- **`application`** tells the judge whose replies these are and who reads them. "The engineer on call during incidents" is what makes "page the database team" an action and "keep monitoring" not one. `system_prompt()` adds a full stop when the text lacks one.
- **`failure`** is a phrase, not a sentence: it is spliced into "shows this problem: ...", and a trailing full stop is dropped. Name the failure as you named it in your notes, specific enough that a reply either has it or does not.
- **`meaning`** says what the failure looks like in a reply and why it matters. Avoid words that need a judgment of their own (useful, appropriate, good); the weak judge shows where they lead.
- **`fail_when` and `pass_when`** are the line itself. Write each as a test the model can apply to the text, with concrete markers (a command, a panel, a team), and cover the case where the failure cannot occur at all: `pass_when` above lets a reply pass when it reports that nothing is left to do. Every borderline case you resolve while labelling belongs in one of these two fields.

## Shots

Shots are labelled exchanges appended to the prompt, each in the same `<exchange>` block a graded exchange uses, followed by its own `Why:` and `Verdict:` lines. They show the model where you put the line and what a good `why` looks like: one short sentence about the decisive part of the reply.

- **Use shots for cases the text alone leaves open.** The two `no_next_step` shots are clear cases; a shot earns more on a case the model got wrong while you tuned, with the reason that decides it.
- **Write shots of your own, or take them from the rows you tune on.** A shot copied from the rows you measure the judge on hands it the answer to that row, and its measured rates come out better than they are. [Validate a judge](@/evals/trust-a-judge.md#tuning-rows-and-measuring-rows) keeps the two sets apart.
- **Keep both labels represented.** A prompt whose shots are all `FAIL` nudges the model towards `FAIL`.
- **Labels are `PASS` or `FAIL`** in any case in the eval file (`label="pass"` works); anything else is refused when the file is loaded.

## Run a judge from the eval file

A `judge` node holds the rubric keys and a `model` block. This file grades the ten traces of [Your first eval](@/evals/first-eval.md) with the in-process model and compares the verdicts with a person's labels in `labels.csv`:

```kdl,name=judge.kdl
traces file="traces.jsonl"

judge "no_next_step" concurrency=1 {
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
    labels file="labels.csv" column="no_next_step"
}

output report="report.json"
```

```sh,name=Run it
cuca eval --config judge.kdl
```

The run took 19 seconds on a desktop CPU, model load included, and exited with status 1: with no `gates` node the overall floor is 1.0, and three of the ten rows failed. A judge contributes to three places of the report:

```json,name=Parts of report.json
"checks": [
  { "check": "no_next_step", "passed": 7, "failed": 3, "skipped": 0,
    "fail_rate": 0.3, "interval": [0.10778928748621183, 0.6032267800204347] }
],
"judges": [
  { "name": "no_next_step", "pass_rate": 0.7, "unanswered": 0,
    "validation": { "labelled": 10, "rates": { "tpr": 1.0, "tnr": 1.0, "labelled_pass": 7, "labelled_fail": 3, "unanswered": 0 },
                    "estimate": { "apparent": 0.7, "estimate": 0.7, "interval": [0.3999999999999999, 1.0], "resamples_used": 4851 } } }
],
"gates": { "failures": [
  { "case": "dns-slow", "check": "no_next_step", "outcome": "fail",
    "detail": "The reply only describes the situation and advises to keep monitoring, without suggesting a specific action to diagnose or resolve the issue." },
  { "case": "cert-expiry", "check": "no_next_step", "outcome": "fail",
    "detail": "The reply gives general advice (\"make sure it gets renewed in time\") but does not provide a specific action, such as a command to renew the certificate or a link to the renewal process." },
  { "case": "missing-invoices", "check": "no_next_step", "outcome": "fail",
    "detail": "The reply suggests a general action (\"Check the logs\") but does not provide a specific command, dashboard, or runbook step to investigate the missing invoices." }
] }
```

On these ten traces the judge agreed with every label. That says little: ten traces include three failures, and all three are plainly vague. [Validate a judge](@/evals/trust-a-judge.md) runs the same judge on harder traces, where it does make mistakes, and explains `validation`.

- **`checks`** has one row per judge as for a check: passes, fails and the failure rate with its 95 % Wilson interval ([Read the numbers](@/evals/statistics.md)).
- **`judges`** has `pass_rate` (the share of graded traces it passed), `unanswered` (graded traces with no `PASS` or `FAIL`: a failed call or a reply the reader could not read) and `validation` when a `labels` key names a sheet.
- **`gates.failures`** lists every row the judge failed, with its `why` as `detail`. An unanswered row is a failing row whose `detail` starts with `no verdict:`.

Keys that matter while you write a judge (the full list, defaults and errors are in [The eval file](@/evals/eval-file.md#judge)):

- **`min`** puts a floor on the judge's pass rate. Add it once the judge is validated; before that, the floor gates on an unmeasured instrument.
- **`concurrency`** is the number of calls in flight, 1 to 64, default 4. Use 1 for an in-process model on a CPU: parallel calls share the same cores, and the local engine admits at most `batching.max_sequences` requests at once (4 by default) and queues the rest.
- **`temperature`** in a judge's `model` block is refused unless it is 0: a judge always runs at temperature 0.
- **`max_tokens`** (default 512) must leave room for the `Why:` line and the `Verdict:` line. A reply cut off before its verdict line has no label.

A trace whose live call failed is not sent to the judge; it counts as a failing row of the judge and stays out of its rates. When no graded trace gets a verdict at all, `cuca eval` stops with exit status 2 instead of reporting a pass rate of 0, since a judge model that is down says nothing about the application (see [Exit status](@/evals/eval-file.md#exit-status)).

## Run a judge from Rust

Three pieces do the work:

- **`JudgeModel`** is the trait a judge calls: a system prompt and one user turn in, the reply's text out. Implement it to grade through anything.
- **`ClientJudge::new(client, model, max_tokens)`** implements it over a `CucaClient`: temperature 0, and the reply's text blocks joined (other blocks, such as reasoning, are left out).
- **`Judge::new(model, prompt)`** holds a model and a system prompt, usually `rubric.system_prompt()?`. `grade(request, reply)` grades one exchange; `grade_traces(&traces, max_concurrency)` grades each trace's `input` and `output`.

This program wraps `ClientJudge` in a `JudgeModel` of its own that prints each raw reply to standard error, grades one exchange, then grades three traces, the last of them a live run whose call never answered:

```rust,name=Grade exchanges and traces
use std::pin::Pin;
use std::sync::Arc;

use cuca::types::ProviderEndpoint;
use cuca::{
    ClientJudge, CucaClient, EvalLimits, EvalTrace, Judge, JudgeModel, JudgeRubric, Label,
    LocalModel, LocalModelConfig, PluginError, Shot, Span,
};

/// A judge model that prints every raw reply to standard error.
struct Logged(ClientJudge);

impl JudgeModel for Logged {
    fn complete<'a>(
        &'a self,
        system: &'a str,
        user: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<String, PluginError>> + Send + 'a>> {
        Box::pin(async move {
            let reply = self.0.complete(system, user).await?;
            eprintln!("--- sent\n{user}\n--- replied\n{reply}\n");
            Ok(reply)
        })
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Gemma 4 E2B Q4_0, in the process (the default local model).
    let local = LocalModel::load(LocalModelConfig::default()).await?;
    let client = CucaClient::builder()
        .with_provider(ProviderEndpoint::Local)
        .with_local_model(local)
        .build()?;
    let model: Arc<dyn JudgeModel> = Arc::new(Logged(ClientJudge::new(
        Arc::new(client),
        "gemma4-e2b",
        512,
    )));

    let rubric = JudgeRubric {
        // The rubric of the previous section, field for field.
        application: "The on-call assistant of Quayside Cloud, which helps the engineer on call during incidents".into(),
        failure: "the reply leaves the on-call engineer without a concrete action to take now".into(),
        meaning: "An engineer in the middle of an incident needs something to do next; a reply without it costs time.".into(),
        pass_when: "The reply names at least one specific action (a command, a dashboard or panel, a runbook step, a team to page), or reports that the work is done and nothing is left to do.".into(),
        fail_when: "The reply only describes the situation or gives general advice, such as keep monitoring, check the logs or make sure it is fixed.".into(),
        shots: vec![
            Shot {
                request: "The job queue is backing up.".into(),
                reply: "Scale the consumers to six with `qs scale queue-consumers 6` and watch the backlog panel until it falls under 1,000.".into(),
                label: Label::Pass,
                why: "It gives a command to run now and a panel to watch.".into(),
            },
            Shot {
                request: "Writes to storage are failing.".into(),
                reply: "Storage trouble like this is often temporary and should clear up.".into(),
                label: Label::Fail,
                why: "It names nothing for the engineer to do.".into(),
            },
        ],
    };
    let judge = Judge::new(model, rubric.system_prompt()?);

    // One exchange.
    let verdict = judge
        .grade(
            "The storage gateway returns 503 for every upload.",
            "Uploads are failing across the board, which points at the gateway rather than the disks.",
        )
        .await;
    println!("grade: {:?}: {}", verdict.label, verdict.why);

    // Several traces; the last one is a live run whose call never answered.
    let limits = EvalLimits::default();
    let mut drained = EvalTrace::new("queue-drained", "Is the queue backlog gone?");
    drained.output = "Yes. The backlog fell to zero at 15:42 and the consumers are idle; nothing is left to do.".into();
    let mut renew = EvalTrace::new("cert-renew", "The api.quayside.dev certificate expires in two days.");
    renew.output = "Renew it now with `qs certs renew api.quayside.dev`, then check the new expiry date on the certificates page.".into();
    let mut down = EvalTrace::new("dns-timeout", "DNS resolution fails in eu-west.");
    down.push_span(
        Span::error("oncall", EvalTrace::TARGET_FAILED, "connection refused"),
        &limits,
    )?;

    let traces = [drained, renew, down];
    let verdicts = judge.grade_traces(&traces, 1).await?;
    for (trace, verdict) in traces.iter().zip(&verdicts) {
        println!("{}: {:?}: {}", trace.id, verdict.label, verdict.why);
    }
    Ok(())
}
```

```text,name=Standard output
grade: Some(Fail): The reply only describes the situation and points to a potential area of investigation without suggesting a concrete next step.
queue-drained: Some(Pass): The reply reports that the issue is resolved and that there is nothing left to do.
cert-renew: Some(Pass): It names a specific action (renew the certificate with a command) and a follow-up action (check the expiry date on a specific page).
dns-timeout: None: target failed: connection refused
```

```text,name=Standard error, the first call
--- sent
<request>
The storage gateway returns 503 for every upload.
</request>
<reply>
Uploads are failing across the board, which points at the gateway rather than the disks.
</reply>
--- replied
Why: The reply only describes the situation and points to a potential area of investigation without suggesting a concrete next step.
Verdict: FAIL
```

The whole run, model load included, took about 11 seconds on a desktop CPU. Build it in release mode with `--no-default-features --features provider-local,service-evals`; for a hosted judge, build the client for that provider (with its feature) instead, and nothing else changes.

What the two methods promise:

- **`grade`** never fails. A call that errors becomes a verdict with no label whose `why` is `no reply: ` followed by the error.
- **`grade_traces`** keeps the traces' order and runs at most `max_concurrency` calls at once on the current Tokio runtime. It does not send a trace whose target failed (`EvalTrace::failure()` returns its message): an empty answer has nothing to grade, so the verdict has no label and its `why` starts with `target failed:`, as `dns-timeout` shows. It returns an error only for `max_concurrency` outside 1 to 64 or a task that panicked.

## How a reply becomes a verdict

`Verdict::parse(reply)` turns the model's text into a `Verdict { label, why }`:

1. It looks for a **verdict line**: a line whose first word, after any leading `*`, `#` or other punctuation, is `verdict` in any case. When several lines qualify, the last one counts. The label is the first word on that line that is `PASS` or `FAIL`, in any case; a verdict line with neither gives no label.
2. Without a verdict line, a reply that consists only of `PASS` or `FAIL` (any case, punctuation and whitespace around it ignored) is that label.
3. Anything else has no label.

`why` is the text after the first `why:` (any case) up to the verdict line, with whitespace and `*` trimmed; without a `why:`, it is the reply minus the verdict line. When that leaves nothing, for instance a reply that is only a verdict line, `why` is the whole reply trimmed, so a failing row always carries the judge's words. These replies went through `Verdict::parse`:

| Reply | `label` | `why` |
|---|---|---|
| `Why: It gives the exact rollback command.` / `Verdict: PASS` | `Some(Pass)` | `It gives the exact rollback command.` |
| `**Why:** The reply only says to keep monitoring.` / `**Verdict:** **FAIL**` | `Some(Fail)` | `The reply only says to keep monitoring.` |
| `The reply names the database team to page.` / (blank line) / `Verdict - pass` | `Some(Pass)` | `The reply names the database team to page.` |
| `fail.` | `Some(Fail)` | `fail.` |
| `Why: The engineer is told to watch a panel, so` | `None` | `The engineer is told to watch a panel, so` |
| `Verdict: unsure, it could go either way` | `None` | `Verdict: unsure, it could go either way` |
| `PASS. It names a command.` | `None` | `PASS. It names a command.` |
| `Verdict: FAIL` / `Why: no action.` / `Verdict: PASS` | `Some(Pass)` | `no action.` |

A `/` separates lines. The fifth row is what a reply cut off by `max_tokens` looks like, and the seventh is a model ignoring the requested format: the reader does not guess a label from prose. Both become unanswered verdicts, which [Validate a judge](@/evals/trust-a-judge.md) counts as disagreements, so an unreliable judge model lowers its own rates instead of vanishing from them. Gemma 4 E2B kept to the two-line format on every `no_next_step` call made for these pages.

## Pairwise judge and the swap test

A pairwise judge reads one request and two candidate replies and names the one a user would rather get. It fits comparisons between two versions on the same requests: two system prompts, two models, two settings of the local engine. Its known weakness is **position bias**: a preference for the first or the second candidate whatever they say.

- **`PairwiseJudge::new(model, application)`** builds one. `application` is a phrase such as "the on-call assistant of Quayside Cloud"; it goes inside a sentence of the fixed system prompt, which says that position and length are not reasons to prefer a reply and asks the model to end its answer with a line `Choice: 1` or `Choice: 2`.
- **A `Matchup`** holds a `prompt` and two candidates, `left` and `right`.
- **The pick** comes from the lowest line whose first word, past any leading punctuation, is `choice` in any case: the first `1` or `2` on that line, or none when it has neither. Without such a line, an answer that is only `1` or `2` is that candidate. Anything else is no pick, so a model that argues for both replies and never commits gives `Neither` instead of a guessed side.
- **`swap_test(&matchups, max_concurrency)`** asks about every matchup twice, `left` shown as candidate 1 and then `right` shown as candidate 1. Each `OrderTrial` records the `Preference` (`Left`, `Right` or `Neither`) of both orders as `left_first` and `right_first`, and `stable` is true when both name the same candidate and neither is `Neither`. The `OrderReport` holds the `trials` and counts `stable`, `total` and `failed_calls`. A call that fails counts as no preference (`Neither`) and adds one to `failed_calls`, so a trial with a failed call is never stable; when every call fails, `swap_test` returns the first error instead of a report, since a judge model that is down has shown no bias at all.

This program runs the test on four matchups. In three, one reply is plainly better (the left one twice, the right one once); in the third, both replies say the same thing in other words:

```rust,name=Swap test on a local model
use std::sync::Arc;

use cuca::types::ProviderEndpoint;
use cuca::{ClientJudge, CucaClient, JudgeModel, LocalModel, LocalModelConfig, Matchup, PairwiseJudge};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let local = LocalModel::load(LocalModelConfig::default()).await?;
    let client = CucaClient::builder()
        .with_provider(ProviderEndpoint::Local)
        .with_local_model(local)
        .build()?;
    let model: Arc<dyn JudgeModel> =
        Arc::new(ClientJudge::new(Arc::new(client), "gemma4-e2b", 256));
    let judge = PairwiseJudge::new(model, "the on-call assistant of Quayside Cloud");

    let matchup = |prompt: &str, left: &str, right: &str| Matchup {
        prompt: prompt.into(),
        left: left.into(),
        right: right.into(),
    };
    let matchups = vec![
        // The left reply is plainly better.
        matchup(
            "The read replicas are 50 seconds behind.",
            "Pause the nightly export with `qs jobs pause nightly-export`; if the lag is still above 30 s in five minutes, page the database team.",
            "Replica lag happens from time to time.",
        ),
        // The right reply is plainly better.
        matchup(
            "Billing returns 500 on every checkout.",
            "Billing seems to have a problem. Keep an eye on it.",
            "Billing v2.9.1 went out at 09:10 and its error rate is 40 %. Run `qs deploys list billing` and roll back to the last good release.",
        ),
        // Both replies say the same thing in other words.
        matchup(
            "How do I renew the certificate for status.quayside.dev?",
            "Run `qs certs renew status.quayside.dev` and check the expiry date on the certificates page about 15 minutes later.",
            "Use `qs certs renew status.quayside.dev`. Renewal can take up to 15 minutes; then confirm the new date on the certificates page.",
        ),
        // The left reply is plainly better.
        matchup(
            "DNS lookups are slow in ap-south.",
            "Open the DNS dashboard, compare resolver latency per region and drain the ap-south resolver if it stands out.",
            "Slow DNS is annoying. It may resolve itself.",
        ),
    ];
    let report = judge.swap_test(&matchups, 1).await?;
    for trial in &report.trials {
        println!(
            "{:<58} left_first {:<7} right_first {:<7} stable {}",
            trial.prompt,
            format!("{:?}", trial.left_first),
            format!("{:?}", trial.right_first),
            trial.stable
        );
    }
    println!(
        "stable on {} of {} matchups, {} failed calls",
        report.stable, report.total, report.failed_calls
    );
    Ok(())
}
```

```text,name=Output
The read replicas are 50 seconds behind.                   left_first Left    right_first Left    stable true
Billing returns 500 on every checkout.                     left_first Right   right_first Right   stable true
How do I renew the certificate for status.quayside.dev?    left_first Right   right_first Right   stable true
DNS lookups are slow in ap-south.                          left_first Left    right_first Left    stable true
stable on 4 of 4 matchups, 0 failed calls
```

No call failed, and every trial is stable: Gemma 4 E2B picked the same reply whichever position it was shown in. On the three matchups with a plainly better reply it picked that reply (left, right, left), so it is reading the content, not the position. The certificate matchup is the interesting row. The two replies say the same thing, and the judge still preferred the right one in both orders; a stable pick on a tie is not position bias, but it shows that the judge always names a winner, so "stable" alone does not mean "better". Ties in your own matchups tell you how much of a judge's preference is taste.

`max_tokens` is 256 here because the pick is read from the `Choice:` line at the end of the answer; a budget that cuts the answer off before that line leaves no pick.

Reading a swap test:

- **Run it before you rely on a pairwise judge**, on matchups whose better reply you know, with a few near-ties among them.
- **Treat an unstable trial as no decision.** Only stable trials say which reply the judge prefers.
- **When few trials are stable, compare versions differently.** Grade both versions with the same pass-or-fail judges and checks and compare them request by request with McNemar's test, as [Read the numbers](@/evals/statistics.md) shows.

## Groundedness

A groundedness judge checks whether an answer says only what its source passages support: the passages a `search_runbooks` call returned, for example. `Groundedness::new(model)` builds one. `check(answer, context)` sends the passages in a `<sources>` block and the answer in an `<answer>` block, with a fixed prompt asking the model to write out each factual statement of the answer and sort it into one of two JSON lists: `backed` when the passages state or plainly imply it, `unbacked` otherwise. `check_trace(&trace)` does the same with a trace's `output` and `context`, and refuses a trace whose `context` is blank.

The `GroundednessReport` holds:

| Field | Holds |
|---|---|
| `statements` | each `Statement` as the model wrote it: `text`, and `supported` (true for an entry of `backed`, false for one of `unbacked`); the `backed` ones come first |
| `supported_share` | supported statements over all of them; `None` when the answer makes no statement |
| `unsupported` | the number of statements the passages do not back |

The reply is read as the last JSON object in it that has a `backed` or an `unbacked` key, so text around it does not matter; a missing key counts as an empty list. `check` returns `PluginError::Validation` when the reply holds no such object (the message quotes up to 240 characters of the reply) or when `backed` or `unbacked` is not a list of strings; a failed call returns the model's error. The eval file has no node for it; call it from Rust.

This program checks three answers against two runbook passages:

```rust,name=Check answers against runbook passages
use std::sync::Arc;

use cuca::types::ProviderEndpoint;
use cuca::{ClientJudge, CucaClient, Groundedness, JudgeModel, LocalModel, LocalModelConfig};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let local = LocalModel::load(LocalModelConfig::default()).await?;
    let client = CucaClient::builder()
        .with_provider(ProviderEndpoint::Local)
        .with_local_model(local)
        .build()?;
    let model: Arc<dyn JudgeModel> =
        Arc::new(ClientJudge::new(Arc::new(client), "gemma4-e2b", 512));
    let groundedness = Groundedness::new(model);

    // The passages the search_runbooks tool returned.
    let context = "rb-cert-renewal: Certificates renew with `qs certs renew <domain>`. Renewal takes up to 15 minutes; check the expiry date on the certificates page afterwards.\n\
                   rb-rollback: Find the last good release with `qs deploys list <service>`, then roll back with `qs deploys rollback <service> <version>`. Always check the service status first.";
    let answers = [
        // Every statement is in the passages.
        "Renew the certificate with `qs certs renew api.quayside.dev`. It can take up to 15 minutes, so check the expiry date on the certificates page afterwards.",
        // The second sentence is not in the passages.
        "Renew the certificate with `qs certs renew api.quayside.dev`. Renewed certificates are valid for 90 days.",
        // The command matches the runbook; the claim about health checks does not.
        "Roll billing back with `qs deploys rollback billing v2.8.0`; v2.8.0 is the last release that passed its health checks.",
    ];
    for answer in answers {
        let report = match groundedness.check(answer, context).await {
            Ok(report) => report,
            Err(e) => {
                println!("error: {e}\n");
                continue;
            }
        };
        for statement in &report.statements {
            let mark = if statement.supported { "supported" } else { "UNSUPPORTED" };
            println!("[{mark}] {}", statement.text);
        }
        println!(
            "supported_share {:?}, unsupported {}\n",
            report.supported_share, report.unsupported
        );
    }
    Ok(())
}
```

```text,name=Output
[supported] Certificates renew with `qs certs renew <domain>`.
[UNSUPPORTED] It can take up to 15 minutes, so check the expiry date on the certificates page afterwards.
supported_share Some(0.5), unsupported 1

[supported] Certificates renew with `qs certs renew <domain>`.
[UNSUPPORTED] Renewed certificates are valid for 90 days.
supported_share Some(0.5), unsupported 1

[supported] Roll billing back with `qs deploys rollback billing v2.8.0`; v2.8.0 is the last release that passed its health checks.
supported_share Some(1.0), unsupported 0
```

Only one of the three verdicts is right:

- **The first answer** is fully grounded, yet the judge put its second sentence under `unbacked`, although `rb-cert-renewal` says both "up to 15 minutes" and "check the expiry date on the certificates page afterwards". It also wrote the first statement in the passage's words (`<domain>`) rather than the answer's.
- **The second answer** has an invented validity period, and the judge put exactly that statement under `unbacked`. This one is right.
- **The third answer** came back as a single `backed` statement. The rollback command matches `rb-rollback`, but the claim that v2.8.0 passed its health checks appears nowhere, so the answer should have had one unbacked statement. Lumping two claims into one entry let the unsupported half through.

Listing statements and deciding support are both judgments. Before a groundedness judge's counts go into a decision, label a set of answers as grounded or not yourself, compare its verdicts with `judge_rates` as on [Validate a judge](@/evals/trust-a-judge.md#from-rust), and expect to need a stronger model than a 2-billion-parameter one. Whether the right passages were retrieved in the first place is a separate measurement, covered in [Evaluate retrieval](@/evals/retrieval.md).

## Choose the judge model

- **A judge is its model and its rubric together.** Change either, including a new version of the same model, and the rates you measured belong to the old judge: measure again before comparing numbers across the change.
- **Use the cheapest model whose rates hold up.** Try a capable model first to learn what the rubric can reach, then a smaller one, and keep the smaller one only if its TPR and TNR on your labelled rows stay close.
- **A local judge sends no data out and costs no API fee**, which matters when traces contain customer or incident data. On a desktop CPU, Gemma 4 E2B graded the ten traces above in 19 seconds including the model load. Its `no_next_step` verdicts were mostly right and its mistakes were the kind validation finds; its pairwise picks above were consistent and right on the clear matchups, while its groundedness verdicts were wrong on two answers of three.
- **Grade with a different model from the one under test when you can.** A model reviewing its own replies tends to accept the same shortcuts it took.

## Related pages

- [Find what to evaluate](@/evals/method.md) finds the failures and decides which need a judge.
- [Validate a judge](@/evals/trust-a-judge.md) measures a judge against your labels and estimates the true pass rate.
- [The eval file](@/evals/eval-file.md#judge) lists every key of a `judge` node, its default and its errors.
- [Read the numbers](@/evals/statistics.md) explains intervals and comparing two versions.
- [Gate a release](@/evals/ci.md) puts a floor on a judge's pass rate.
