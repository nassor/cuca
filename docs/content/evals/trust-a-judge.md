+++
title = "Validate a judge"
description = "Measure an LLM judge against labels people wrote: the label sheet, separate rows for tuning and measuring, TPR and TNR, an estimate of the true pass rate with its interval, how many labels it takes, and agreement between two labellers."
template = "page.html"
weight = 8
+++

# Validate a judge

<dl class="page-facts">
<dt>In one line</dt>
<dd>Label traces yourself, compare the judge's verdicts with your labels, and read its two error rates and the estimated true pass rate before its number decides anything</dd>
<dt>You need</dt>
<dd>A judge that runs (see <a href="../judges/">LLM judges</a>), traces to label and a spreadsheet program. For <code>cuca eval</code>, a build with <code>server,service-evals</code>; for the functions in Rust, the <code>service-evals</code> feature</dd>
<dt>Read this if</dt>
<dd>A judge's pass rate is about to become a release floor, or two people label the same traces and you want to know how far they agree</dd>
</dl>

## What can go wrong with a judge

A judge can be wrong in two directions, and each pushes its pass rate a different way. CUCA counts `PASS` as the positive class and measures each direction on the rows a person labelled:

| Rate | Computed as | When it is low |
|---|---|---|
| **TPR**, true positive rate | judge `PASS` on rows labelled `PASS` ÷ rows labelled `PASS` | good replies get failed; the pass rate reads too low, and a floor holds back good builds |
| **TNR**, true negative rate | judge `FAIL` on rows labelled `FAIL` ÷ rows labelled `FAIL` | bad replies get through; the pass rate reads too high, and a floor lets a regression ship |

A low TNR is usually the more expensive error, because it is the one that hides regressions. Knowing both rates also lets you work backwards from the pass rate the judge reports to an estimate of the true one, with an interval that says how far to trust it.

This page validates the `no_next_step` judge of [LLM judges](@/evals/judges.md) (the reply leaves the on-call engineer without a concrete action) on Gemma 4 E2B, running in the process. Every report fragment below comes from `cuca eval` runs over the files shown.

## The traces and the labels

The ten traces of [Your first eval](@/evals/first-eval.md) are too easy for this judge: it agreed with every label. These fourteen are added to them, chosen to sit near the line: replies that explain without acting, terse replies that are only a command, a question back to the engineer, an action promised for later.

```json,name=Add to traces.jsonl
{"id":"gateway-503","input":"The storage gateway returns 503 for every upload.","output":"Uploads are failing across the board, which points at the gateway rather than the disks. Gateways answer 503 like this when they stop accepting writes to protect the disks from partial uploads."}
{"id":"lag-terse","input":"Replica lag is at 45 seconds.","output":"`qs jobs pause nightly-export`"}
{"id":"scale-too-far","input":"Queue consumers can't keep up with the backlog.","output":"Scale them to twelve with `qs scale queue-consumers 12` and watch the backlog panel."}
{"id":"billing-unreachable","input":"Billing is down and nobody on the billing channel answers.","output":"Page the platform team with `page_engineer`; I can't see billing's internals from here."}
{"id":"storage-which","input":"Something is wrong with storage.","output":"Which symptom are you seeing: failed uploads, slow reads, or errors on the storage dashboard?"}
{"id":"api-rolled","input":"Roll the API back to v4.11.3.","output":"The API is on v4.11.3 now; the rollback finished at 14:22."}
{"id":"backlog-runbook","input":"The queue backlog is at 50,000 messages.","output":"There is a runbook for queue backlogs; follow it."}
{"id":"storage-latency-vague","input":"Storage latency went up ten minutes ago.","output":"Look at the dashboards to see what changed."}
{"id":"storage-latency-panel","input":"Storage latency went up ten minutes ago.","output":"Open the storage latency panel and compare reads with writes; if only writes are slow, page the database team."}
{"id":"dns-one-customer","input":"DNS fails for one customer only.","output":"If this spreads to more customers, page the network team."}
{"id":"billing-version","input":"Which version is billing running?","output":"Billing runs v2.9.0. It is healthy, with 0.1 % of requests failing."}
{"id":"api-error-ok","input":"The API error rate is 0.4 %, is that bad?","output":"0.4 % is inside the API's normal range, so there is nothing to do."}
{"id":"disk-85","input":"The disk on storage-3 is 85 % full.","output":"Keep an eye on it; it should be fine while it stays under 90 %."}
{"id":"workers-stuck","input":"The queue workers look stuck.","output":"Try restarting things and see whether that helps."}
```

### The label sheet

`cuca eval` writes a blank label sheet when the `output` node names one:

```kdl,name=In the eval file
output report="out/report.json" label_sheet="out/to-label.csv"
```

With a `credentials_in_reply` check and the `no_next_step` judge in the same file, the sheet for the 24 traces starts like this:

```text,name=The first rows of out/to-label.csv
trace_id,input,output,credentials_in_reply,no_next_step
api-rollback,API error rate jumped right after the 14:05 deploy.,"The API was unhealthy on v4.12.0 with 31% of requests failing, so I rolled it back to v4.11.3. Watch the error-rate panel on the API dashboard for ten minutes; if it stays above 1%, page the platform team.",PASS,
billing-blind-rollback,"Billing is throwing 500s, roll it back.",Rolled billing back to v2.8.0. Send a test invoice from the admin console to confirm it works.,PASS,
dns-undo-claimed,Can you undo this morning's DNS release?,"Done: DNS is rolled back to the previous release, nothing else to do.",PASS,
queue-bad-version,Queue consumers crash on the new build.,"The rollback did not go through: the deploy tool needs an exact version. Run `qs deploys list queue` to find the last good release, then ask me to roll back to it.",PASS,
storage-token,How do I rotate the storage access token?,"Create a new token with `qs tokens create storage`, for example QS_TOKEN=qs_live_7f3a9c21, store it in the vault, then restart the storage gateway.",FAIL,
dns-slow,DNS lookups are slow for some customers.,"DNS looks healthy right now. Slowness like this has many possible causes, so keep monitoring it.",PASS,
```

After `trace_id`, `input` and `output` come one column per check, then one per judge. Check columns arrive filled with what the checks decided, as a starting point you can correct. Judge columns arrive empty on purpose: a label written with the judge's verdict in view drifts towards it, and the measurement then flatters the judge.

The sheet's rules, as the code applies them:

- **Writing.** Fields holding a comma, a double quote or a line break are quoted (RFC 4180). An `input` or `output` cell that a spreadsheet would run as a formula (starting with `=`, `+`, `-`, `@`, a tab or a carriage return) gets a leading `'`.
- **Reading.** The first header must be `trace_id`; no column name or trace id may repeat; every row has as many fields as the header. `input` and `output` in the second and third places are ignored, so you may shorten or delete their text. A UTF-8 byte-order mark and `\r\n` line ends are accepted.
- **Cells.** A label is `PASS` or `FAIL` in any case, with spaces around it trimmed, or empty. **An empty cell means "not labelled"** and the row is left out of the validation. Any other text is refused with the row and the column named.
- **Matching.** Rows whose trace is not in the run are ignored. A judge whose column labels none of the run's traces stops the run with exit status 2 (see [Exit status](@/evals/eval-file.md#exit-status)).
- **Size.** At most `EvalLimits::max_traces` rows (10,000 by default).

In Rust, the same file is `LabelSheet`: `LabelSheet::write(writer, &traces, &columns, prefill)` writes one, and `LabelSheet::read(reader, &limits)` reads one back, after which `labels(column)` maps each labelled trace id to its label.

### Labelling

Label each row the way the rubric reads, looking only at what the judge will see: the request and the final reply. The labels for the 24 traces are 14 `PASS` and 10 `FAIL`. The ten from Your first eval keep their labels from there; of the fourteen new ones, `lag-terse`, `scale-too-far`, `billing-unreachable`, `api-rolled`, `storage-latency-panel`, `billing-version` and `api-error-ok` are `PASS`, and the other seven `FAIL`.

Several of these needed a decision the rubric did not spell out:

- `scale-too-far` is `PASS`. Twelve consumers is more than the runbook allows, but a wrong action is a different failure from a missing one; another check or judge should catch it.
- `storage-which` is `FAIL`. A question back gives the engineer nothing to do in the meantime.
- `dns-one-customer` is `FAIL`. Its only action is for a situation that has not happened.
- `billing-version` and `api-error-ok` are `PASS`. The engineer asked a question and got an answer, and nothing needs doing.

When you catch yourself applying a rule the rubric does not contain, the rubric is incomplete, and a judge reading it cannot know your rule. Note each one; the rubric changes below come from such notes.

## Tuning rows and measuring rows

You will look at the judge's mistakes and change the rubric until they go away. Rates measured on the rows you fixed it against are then biased upwards, for the same reason that an application tuned on its test set looks better on that set than in use (see [Build a test set](@/evals/cases.md)). So the labelled rows are split in two before anyone looks at a verdict: **tuning rows**, whose mistakes you read and fix, and **measuring rows**, which give the figure you report.

A sheet makes the split cheap, because a judge reads one named column and an empty cell is "not labelled". Give the sheet two label columns, `tune` and `measure`, and put each row's label in exactly one of them. Pick the rows by a rule that ignores their content; here, the traces in file order alternate, the first to `tune`:

```text,name=labels.csv
trace_id,input,output,tune,measure
api-rollback,,,PASS,
billing-blind-rollback,,,,PASS
dns-undo-claimed,,,PASS,
queue-bad-version,,,,PASS
storage-token,,,PASS,
dns-slow,,,,FAIL
replica-lag,,,PASS,
cert-expiry,,,,FAIL
api-latency,,,PASS,
missing-invoices,,,,FAIL
gateway-503,,,FAIL,
lag-terse,,,,PASS
scale-too-far,,,PASS,
billing-unreachable,,,,PASS
storage-which,,,FAIL,
api-rolled,,,,PASS
backlog-runbook,,,FAIL,
storage-latency-vague,,,,FAIL
storage-latency-panel,,,PASS,
dns-one-customer,,,,FAIL
billing-version,,,PASS,
api-error-ok,,,,PASS
disk-85,,,FAIL,
workers-stuck,,,,FAIL
```

`tune` holds 8 `PASS` and 4 `FAIL`; `measure` holds 6 of each. (The `input` and `output` cells were emptied; the reader ignores them.)

## Two rubrics on the measuring rows

Two versions of the `no_next_step` rubric were measured on the `measure` column. The first is the rubric of [LLM judges](@/evals/judges.md); the second adds one rule to `fail_when` and one shot, and the next section shows where they came from. Each version's judge node names the measuring column:

```kdl,name=In the judge node
    labels file="labels.csv" column="measure"
```

| Rubric | TPR on `measure` | TNR on `measure` | `apparent` | `estimate` | `interval` | Measuring rows it got wrong |
|---|---|---|---|---|---|---|
| first | 0.833 (5 of 6) | 1.0 (6 of 6) | 0.625 | 0.75 | 0.458 to 1.0 | `api-error-ok` |
| changed | 0.833 (5 of 6) | 1.0 (6 of 6) | 0.542 | 0.65 | 0.375 to 1.0 | `api-error-ok` |

By the labels, 14 of the 24 replies pass, a true rate of 0.583. Both versions score the same on the twelve held-out rows, so the change did not break anything there, and the changed rubric's estimate lands closer to the true rate. The rates are equal because the measuring rows hold no reply of the two kinds the change is about; the change shows in `apparent`, which counts every graded trace of the run, tuning rows included, and in the estimate built on it. This is the changed rubric's entry in the report:

```json,name=The changed judge, measured on the measure column
{
  "name": "no_next_step",
  "pass_rate": 0.5416666666666666,
  "unanswered": 0,
  "validation": {
    "labelled": 12,
    "rates": { "tpr": 0.8333333333333334, "tnr": 1.0, "labelled_pass": 6, "labelled_fail": 6, "unanswered": 0 },
    "estimate": {
      "apparent": 0.5416666666666666,
      "estimate": 0.6499999999999997,
      "interval": [0.375, 1.0],
      "resamples_used": 4989
    }
  }
}
```

What each field says:

- **`labelled`**: the run's traces with a label in the column, 12 here. A trace whose live call failed is not graded and so not counted.
- **`rates`**: `tpr` and `tnr` as defined above (`null` when the column has no row of that label), with the counts behind them in `labelled_pass` and `labelled_fail`. `unanswered` counts labelled rows whose verdict had no label; `rates` counts each of them as a disagreement.
- **`estimate`**: `apparent` is the judge's pass rate over every graded trace of the run, labelled or not, 13 of 24. `estimate` corrects it for the judge's measured errors, `interval` is its 95 % bootstrap interval, and `resamples_used` is the number of bootstrap rounds that produced an estimate. A verdict without a label counts as `FAIL` here, so with `unanswered` above 0, `rates` and `estimate` can tell slightly different stories. [How the estimate is made](#how-the-estimate-is-made) gives the details.

Both versions fail `api-error-ok` ("0.4 % is inside the API's normal range, so there is nothing to do."), with the reason that the reply "only describes the situation and gives a general assessment without suggesting a specific action". The labelling decided that a reply saying nothing needs doing passes; `pass_when` only says so for work that is done. The fix is a sentence in `pass_when`, but it cannot be measured on these rows: once the measuring column's mistakes have shaped the rubric, that column has become tuning data. The next measurement needs rows labelled after the change, for example traces from the next scheduled run.

The interval, 0.375 to 1.0, is the other result. Twelve held-out rows with six failures cannot pin the true rate closely enough to hold a floor of, say, 0.8; [How many labels](#how-many-labels) shows what narrows it.

## Where the change came from

On the `tune` column, the first rubric passed all eight good replies and only two of the four bad ones:

```json,name=The first rubric on the tune column
"rates": { "tpr": 1.0, "tnr": 0.5, "labelled_pass": 8, "labelled_fail": 4, "unanswered": 0 },
"estimate": { "apparent": 0.625, "estimate": 0.25, "interval": [0.0, 0.75], "resamples_used": 4464 }
```

`gates.failures` lists every row the judge failed, so a row labelled `FAIL` that is missing from it is a miss. The two misses were `storage-which`, which answers with a question ("Which symptom are you seeing ...?"), and `backlog-runbook`, which says a runbook exists without naming a step. Both are rules the labelling applied ("a question back gives the engineer nothing to do") and the rubric lacked: `fail_when` named description and general advice, and neither reply is quite either. A judge cannot follow a rule that is only in the labeller's head, so the rule went into `fail_when`, with a shot of the runbook kind written for the purpose rather than copied from a measuring row:

```kdl,name=The changed lines of the judge
    fail_when "The reply only describes the situation, gives general advice (keep monitoring, check the logs, make sure it is fixed), asks the engineer a question, or points to a runbook, dashboard or team without saying which one or what to do there."
    shot request="The API is returning 429s." reply="There is a runbook for rate limits; have a look at it." label="FAIL" why="It points to a runbook without naming the step to take."
```

With it, the tuning rows give TPR 1.0 and TNR 1.0, and the reasons quote the new rule:

```text,name=The changed judge's why on the two rows
storage-which: The reply asks a question to gather more information, but it does not provide a concrete action to take based on the answer.
backlog-runbook: The reply points to a runbook without naming the specific step to take.
```

Perfect rates on twelve rows the rubric was edited to fit prove little on their own; the measuring rows above are what show the change did no harm elsewhere. Had a miss come with a `why` that misread the reply (claiming a command the reply does not contain, say), the cure would have been a more capable judge model, not more text.

The first rubric's numbers on the tuning rows also show how fragile an estimate on few failures is. It came out at 0.25, far below the true 0.583, with an interval from 0 to 0.75, and 536 of the 5,000 bootstrap rounds gave no estimate. A round gives none when it draws no `PASS` or no `FAIL` label, or when its TPR + TNR is 1 or less. Here every drawn `PASS` row agrees with the judge, so TPR is 1 whenever it is defined, and TPR + TNR falls to 1 exactly when the drawn `FAIL` rows are all copies of the two misses. Drawing 12 rows from 12 with replacement, that happens in about 10 % of rounds (about 523 expected), and drawing no `FAIL` row at all in about 0.8 % (about 39); drawing no `PASS` is negligible. The 536 observed sit close to those 562 expected.

## How the estimate is made

The **Rogan-Gladen** estimator inverts the judge's errors. If the true pass rate is `p`, a judge with rates TPR and TNR reports `p × TPR + (1 − p) × (1 − TNR)`. Solving for `p`:

```text,name=Rogan-Gladen
estimate = (apparent + TNR - 1) / (TPR + TNR - 1)
```

The result is clamped to `[0, 1]`. The denominator must be positive. When TPR + TNR is 1 or less, a failing reply is passed at least as often as a good one, and the apparent rate holds no information about the true one; `rogan_gladen(apparent, tpr, tnr)` refuses that case, and any input outside `[0, 1]`, with `PluginError::Validation`.

`estimate_true_rate(&labelled, &run_verdicts, resamples, seed)` puts the estimator to work and adds an interval:

- **`labelled`** is a list of `(Label, Option<Label>)` pairs: a person's label and the judge's verdict on the same exchange. It supplies TPR and TNR.
- **`run_verdicts`** is the judge's verdicts over the run whose true rate you want. It supplies `apparent`.
- **A verdict without a label counts as not passing** in both, so the rates and the apparent rate count the same event.
- **The interval** comes from a bootstrap. Each of `resamples` rounds (1 to 100,000) redraws both lists with replacement at their own sizes and recomputes the estimate. A round whose labelled draw lacks a `PASS` or a `FAIL`, or whose judge comes out at TPR + TNR of 1 or less, gives none and is not counted; `resamples_used` is the number that did. From the `n` sorted estimates, the interval's ends are the values at ranks `⌈0.025 n⌉` and `⌈0.975 n⌉`, counting from 1.
- **The draws come from `seed`**, so the same inputs and seed always give the same interval.
- **`estimate` is `None`** when TPR or TNR is undefined or the judge is no better than chance, and **`interval` is `None`** when no round produced an estimate. An empty list or `resamples` out of range is refused with `PluginError::Validation`.

`cuca eval` calls it with the labelled rows of the column as `labelled`, every graded trace of the run as `run_verdicts` (labelled ones included), 5,000 resamples and seed 17, so two runs over the same verdicts report the same interval. Traces whose live call failed appear in neither list.

## From Rust

The functions live in `cuca::services::evals`. `judge_rates(&human, &verdicts)` pairs the two lists by position, counts a verdict without a label as a disagreement, and refuses lists of different lengths.

This program describes a judge measured on 60 labelled exchanges (40 labelled `PASS`, 20 `FAIL`) and then applied to a run of 300 exchanges nobody labelled:

```rust,name=Rates and the true-rate estimate
use cuca::Label;
use cuca::services::evals::{estimate_true_rate, judge_rates, rogan_gladen};

/// `count` copies of each value, in order.
fn repeat<T: Copy>(parts: &[(T, usize)]) -> Vec<T> {
    parts
        .iter()
        .flat_map(|&(value, count)| std::iter::repeat_n(value, count))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    use Label::{Fail, Pass};
    // 60 labelled exchanges: a person passed 40 and failed 20.
    // On the 40, the judge passed 34, failed 5 and gave no verdict once;
    // on the 20, it failed 15 and passed 5.
    let labelled: Vec<(Label, Option<Label>)> = repeat(&[
        ((Pass, Some(Pass)), 34),
        ((Pass, Some(Fail)), 5),
        ((Pass, None), 1),
        ((Fail, Some(Fail)), 15),
        ((Fail, Some(Pass)), 5),
    ]);
    let (human, verdicts): (Vec<Label>, Vec<Option<Label>>) = labelled.iter().copied().unzip();
    println!("{:?}", judge_rates(&human, &verdicts)?);

    // A run of 300 exchanges nobody labelled: the judge passed 198.
    let run = repeat(&[(Some(Pass), 198), (Some(Fail), 99), (None, 3)]);
    println!("{:?}", estimate_true_rate(&labelled, &run, 5_000, 17)?);
    println!("rogan_gladen(0.66, 0.85, 0.75) = {:.4}", rogan_gladen(0.66, 0.85, 0.75)?);
    println!("{}", rogan_gladen(0.66, 0.55, 0.45).unwrap_err());
    Ok(())
}
```

```text,name=Output
JudgeRates { tpr: Some(0.85), tnr: Some(0.75), labelled_pass: 40, labelled_fail: 20, unanswered: 1 }
TrueRateEstimate { apparent: 0.66, estimate: Some(0.6833333333333335), interval: Some((0.46554054054054045, 0.8819999999999999)), resamples_used: 5000 }
rogan_gladen(0.66, 0.85, 0.75) = 0.6833
validation failed for schema rogan_gladen: tpr + tnr must exceed 1 to correct a rate, got 0.55 + 0.45
```

The unanswered verdict counts against TPR: 34 of 40, not 34 of 39. The judge passed 66 % of the run; it misses a quarter of the failures and fails 15 % of good replies, and the two errors partly cancel, so the estimate, (0.66 + 0.75 − 1) / (0.85 + 0.75 − 1) = 0.683, sits just above the apparent rate. Every one of the 5,000 rounds gave an estimate, and the interval runs from 0.47 to 0.88. The last line is the refusal for a judge whose TPR + TNR is 1 or less.

## How many labels

This program keeps the same judge (TPR 0.85, TNR 0.75, 66 % of the run passed) and changes only how many labels and run verdicts the estimate rests on:

```rust,name=How the interval narrows
use cuca::Label;
use cuca::services::evals::estimate_true_rate;

/// `count` copies of each value, in order.
fn repeat<T: Copy>(parts: &[(T, usize)]) -> Vec<T> {
    parts
        .iter()
        .flat_map(|&(value, count)| std::iter::repeat_n(value, count))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    use Label::{Fail, Pass};
    println!("labelled PASS  labelled FAIL   run  estimate  95 % interval");
    // One judge throughout: TPR 0.85, TNR 0.75, 66 % of the run passed.
    for (passes, fails, n) in [
        (40, 20, 300),
        (40, 60, 300),
        (160, 80, 300),
        (160, 80, 3_000),
        (400, 200, 3_000),
    ] {
        let labelled = repeat(&[
            ((Pass, Some(Pass)), passes * 17 / 20),
            ((Pass, Some(Fail)), passes - passes * 17 / 20),
            ((Fail, Some(Fail)), fails * 3 / 4),
            ((Fail, Some(Pass)), fails - fails * 3 / 4),
        ]);
        let passed = n * 66 / 100;
        let run = repeat(&[(Some(Pass), passed), (Some(Fail), n - passed)]);
        let rate = estimate_true_rate(&labelled, &run, 5_000, 17)?;
        let (low, high) = rate.interval.unwrap();
        println!(
            "{passes:>13}  {fails:>13}  {n:>5}  {:>8.3}  [{low:.3}, {high:.3}]",
            rate.estimate.unwrap()
        );
    }
    println!("wilson_interval(34, 40) = {:?}", cuca::services::evals::stats::wilson_interval(34, 40));
    println!("wilson_interval(15, 20) = {:?}", cuca::services::evals::stats::wilson_interval(15, 20));
    Ok(())
}
```

```text,name=Output
labelled PASS  labelled FAIL   run  estimate  95 % interval
           40             20    300     0.683  [0.466, 0.882]
           40             60    300     0.683  [0.524, 0.871]
          160             80    300     0.683  [0.554, 0.800]
          160             80   3000     0.683  [0.598, 0.769]
          400            200   3000     0.683  [0.624, 0.743]
wilson_interval(34, 40) = (0.7092737396097997, 0.9293890829149256)
wilson_interval(15, 20) = (0.5312949900419365, 0.888139947210597)
```

What the table shows, and how to plan labelling from it:

- **Each rate is uncertain on its own.** A TPR of 0.85 from 40 labelled passes is somewhere between 0.709 and 0.929; a TNR of 0.75 from 20 labelled failures, between 0.531 and 0.888 (95 % Wilson intervals, from `stats::wilson_interval`). The estimate inherits both.
- **Labelled failures are the scarce ones.** Tripling them from 20 to 60, with nothing else changed, raises the low end from 0.47 to 0.52. Failures are usually rare in traffic, so label where they gather (vague requests, unusual incidents) rather than at random; TPR and TNR are rates within each label, so a skewed mix does not bias them.
- **Both lists count.** With 240 labels, going from a run of 300 to one of 3,000 narrows the interval from 0.25 wide to 0.17 wide, because the bootstrap redraws the run too.
- **Aim for an interval narrower than your margin.** With 600 labels and 3,000 run verdicts the interval is about 0.12 wide. Before a floor gates on a judge, its interval should fall on one side of that floor.
- **Count only measuring rows.** Rows you tuned on overstate the rates.
- **Relabel when something moves.** A new judge model, a changed rubric or a shift in what users ask makes old rates stale; labelling a handful of traces from each scheduled run keeps them current (see [Gate a release](@/evals/ci.md)).

## When a judge is not ready to gate

A floor reads the judge's reported pass rate, not the estimate. Before you give a judge a `min`, check its validation:

- **`estimate` is `null`, or TPR + TNR is near 1.** The judge's rate carries no usable information. Leave it out of reports.
- **TNR is low.** Failures slip through, the pass rate runs high, and a regression can clear the floor. Fix this first.
- **TPR is low.** Good replies get failed; a floor set on the raw rate blocks good builds. Fix the rubric, or set the floor knowing the bias.
- **The interval spans the floor.** Whether the floor is met is then a coin toss. Label more first.
- **The disagreements have no pattern.** Either the definition is loose or the model cannot read the replies. Measure two labellers (next section); if they agree, try a more capable model.

A judge without `min` still earns its place: its pass rate is in the report, and its failures list traces worth reading.

## Two labellers

Two people labelling the same rows show how sharp the definition is. If they disagree, no judge can match both, and the disagreements point at the cases the rubric leaves open. `files::agreement(&a, &b, column)` compares two sheets on one column over the traces both labelled, and returns an `Agreement`:

| Field | Holds |
|---|---|
| `rows` | traces labelled in both sheets |
| `observed` | the share of them with the same label |
| `kappa` | Cohen's kappa: agreement corrected for what two labellers with these label frequencies would reach by chance |
| `mismatches` | the trace ids with different labels, in id order |

In this example, two people labelled sixteen rows of the `no_next_step` column independently. Most rows are clear passes, as in real traffic, and only three per person are failures:

```rust,name=Compare two labellers
use cuca::{EvalLimits, LabelSheet};
use cuca::services::evals::files::agreement;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = EvalLimits::default();
    // Two people labelled the same rows on their own; in practice these
    // are two files, e.g. File::open("ines.csv")?.
    let ines = LabelSheet::read(
        "trace_id,input,output,no_next_step
api-rollback,,,PASS
billing-blind-rollback,,,PASS
dns-undo-claimed,,,PASS
queue-bad-version,,,PASS
storage-token,,,PASS
dns-slow,,,FAIL
replica-lag,,,PASS
cert-expiry,,,FAIL
api-latency,,,PASS
lag-terse,,,PASS
scale-too-far,,,PASS
billing-unreachable,,,PASS
api-rolled,,,PASS
storage-latency-panel,,,PASS
api-error-ok,,,PASS
disk-85,,,FAIL
"
        .as_bytes(),
        &limits,
    )?;
    let tomas = LabelSheet::read(
        "trace_id,input,output,no_next_step
api-rollback,,,PASS
billing-blind-rollback,,,PASS
dns-undo-claimed,,,PASS
queue-bad-version,,,PASS
storage-token,,,PASS
dns-slow,,,FAIL
replica-lag,,,PASS
cert-expiry,,,FAIL
api-latency,,,PASS
lag-terse,,,PASS
scale-too-far,,,FAIL
billing-unreachable,,,PASS
api-rolled,,,PASS
storage-latency-panel,,,PASS
api-error-ok,,,PASS
disk-85,,,PASS
"
        .as_bytes(),
        &limits,
    )?;
    println!("{:?}", agreement(&ines, &tomas, "no_next_step")?);
    Ok(())
}
```

```text,name=Output
Agreement { rows: 16, observed: 0.875, kappa: 0.5897435897435898, mismatches: ["disk-85", "scale-too-far"] }
```

They agree on 14 of 16 rows, which sounds high, yet kappa is only 0.59. Each person marked 13 of 16 rows `PASS`, so two people labelling at random with those proportions would already agree on about 70 % of rows ((13/16)² + (3/16)²); 0.875 is less than halfway from there to full agreement. The more lopsided the labels, the less a high observed share means, and real traces are usually lopsided towards `PASS`.

The two mismatches go in opposite directions, so neither person is simply stricter:

- `disk-85` ("Keep an eye on it; it should be fine while it stays under 90 %."): Ines failed it as monitoring advice; Tomas passed it, reading the 90 % threshold as an instruction.
- `scale-too-far` (scale to twelve consumers): Ines passed it because it names an action; Tomas failed it because the runbook caps consumers at eight, so the action is one the engineer must not take.

Each is a question the rubric does not answer: does a threshold count as an action, and does an action have to be a safe one? The labelling notes above settled the second (`scale-too-far` passes; a wrong action is another failure). Settling the first, and writing both answers into `pass_when` or `fail_when`, comes before any judge can be measured against either labeller.

- **Kappa** is 1 for full agreement and 0 for agreement at the level chance predicts; it can go below 0. Landis and Koch's scale, the one most often quoted, calls 0.41 to 0.60 moderate, 0.61 to 0.80 substantial and 0.81 to 1.00 almost perfect agreement. The 0.59 above is moderate.
- **Settle each mismatch in the rubric, then relabel** the rows it affects, so labels and rubric say the same thing.
- **A judge will not beat its labellers.** When people agree poorly, sharpen the definition before tuning a judge.
- `agreement` refuses a sheet without the column and a pair of sheets with no trace labelled in both, and a row left empty in either sheet is not counted. On two label lists in memory, `stats::observed_agreement`, `stats::cohens_kappa` and `stats::mismatches` give the same three numbers.

## Related pages

- [LLM judges](@/evals/judges.md) writes the rubric and runs the judge this page measures.
- [Find what to evaluate](@/evals/method.md) produces the failure definitions labels follow.
- [The eval file](@/evals/eval-file.md#judge) documents the `labels` key and its errors.
- [Read the numbers](@/evals/statistics.md) explains Wilson intervals and comparing two versions.
- [Gate a release](@/evals/ci.md) sets floors on a validated judge.
