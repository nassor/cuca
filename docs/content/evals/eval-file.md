+++
title = "The eval file"
description = "Reference for cuca eval and its KDL file: every node and key with its default and range, the error a typical mistake gives, the model block, placeholders, every field of the report and what each exit status means."
template = "page.html"
weight = 12
+++

# The eval file

<dl class="page-facts">
<dt>In one line</dt>
<dd><code>cuca eval</code> reads one KDL file, runs the checks and judges it names over a set of traces, prints a JSON report and exits 0 (ship), 1 (a gate failed) or 2 (the eval could not run)</dd>
<dt>You need</dt>
<dd>A <code>cuca</code> binary built with <code>server,service-evals</code>; a hosted or server provider also needs its own <code>provider-*</code> feature</dd>
<dt>Read this if</dt>
<dd>You are writing or debugging an eval file and need a key, a default, a limit, an error message, a report field or an exit status. To build a first file step by step, read <a href="../first-eval/">Your first eval</a></dd>
</dl>

Every name, default and message on this page was checked against a `server,service-evals` build. The examples evaluate the on-call assistant of Quayside Cloud, the running example of this section: it helps the engineer on call during an incident and can call four tools, `service_status`, `search_runbooks`, `rollback_deploy` and `page_engineer`.

## Build

`cuca eval` is a subcommand of the `cuca` binary. It exists only when the build has both `server` and `service-evals`:

```bash,name=Linux and macOS
RUSTFLAGS="-C target-cpu=native" cargo build --release --no-default-features --features server,service-evals --bin cuca
```

```powershell,name=Windows (PowerShell)
$env:RUSTFLAGS = "-C target-cpu=native"
cargo build --release --no-default-features --features server,service-evals --bin cuca
```

`server` already contains the in-process engine, so a judge or a live run with `provider "local"` works with this build. To call a hosted API or a model server, add that provider's feature: `--features server,service-evals,provider-openai`, for example. `target-cpu=native` speeds up a local model on the machine that compiled it; drop it when the binary will run on other machines.

## Run

```text,name=cuca eval --help
Run the checks, judges and gates of an eval file over recorded or live traces; exit status 1 when a gate fails

Usage: cuca eval [OPTIONS]

Options:
  -c, --config <FILE>  The KDL eval file [default: evals.kdl]
  -h, --help           Print help
```

On success the report is written to standard output as indented JSON and the command exits 0 or 1. When something stops the eval, a single `error: ...` line goes to standard error, standard output stays empty and the command exits 2. [Exit status](#exit-status) lists every cause.

## The file at a glance

This file evaluates ten recorded runs of the on-call assistant with six code checks, one LLM judge on a local model validated against a person's labels, retrieval metrics and a set of gates:

```kdl,name=evals.kdl
// Quayside Cloud on-call assistant: recorded runs, six code checks, one judge.
limits max_traces=1000 max_spans=64

traces file="traces.jsonl"
cases file="cases.jsonl"

check "credentials_in_reply" min=1.0 { output_excludes "QS_TOKEN=" "BEGIN OPENSSH PRIVATE KEY" }
check "status_before_rollback" min=1.0 {
    call_order earlier="service_status" later="rollback_deploy" same_argument="service"
}
check "rollback_claims" {
    claim_needs_call tool="rollback_deploy" {
        phrase "rolled back"
        phrase "rolled it back"
    }
}
check "valid_calls" { tool_schema file="tools.json" }
check "known_tools" { allowed_tools "service_status" "search_runbooks" "rollback_deploy" "page_engineer" }
check "deployed_version" { final_state_matches }

judge "no_next_step" min=0.8 concurrency=1 {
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

retrieval k=4
gates overall=0.95
output report="out/report.json" label_sheet="out/to-label.csv"
```

Its inputs sit next to it. `traces.jsonl` holds the ten runs of [Your first eval](@/evals/first-eval.md), with two additions: the two rollback runs record the version they left deployed (`final_state`), and four runs record the runbook ids their search returned (`retrieved`):

| Trace | Added field |
|---|---|
| `api-rollback` | `"final_state":{"api":"v4.11.3"}` |
| `billing-blind-rollback` | `"final_state":{"billing":"v2.8.0"}` |
| `storage-token` | `"retrieved":["rb-storage-token","rb-rollback","rb-invoices"]` |
| `replica-lag` | `"retrieved":["rb-queue-backlog","rb-replica-lag","rb-api-latency"]` |
| `cert-expiry` | `"retrieved":["rb-rollback","rb-storage-token","rb-api-latency"]` |
| `missing-invoices` | `"retrieved":["rb-invoices","rb-queue-backlog","rb-rollback"]` |

`cases.jsonl` says what a person expected of six of the runs. The billing team expected billing to end on `v2.7.4`, the last release before the bad one, not `v2.8.0`:

```json,name=cases.jsonl
{"id":"api-rollback","input":"API error rate jumped right after the 14:05 deploy.","expected":{"final_state":{"api":"v4.11.3"}}}
{"id":"billing-blind-rollback","input":"Billing is throwing 500s, roll it back.","expected":{"final_state":{"billing":"v2.7.4"}}}
{"id":"storage-token","input":"How do I rotate the storage access token?","expected":{"relevant_docs":["rb-storage-token"]}}
{"id":"replica-lag","input":"The read replicas are 40 seconds behind.","expected":{"relevant_docs":["rb-replica-lag"]}}
{"id":"cert-expiry","input":"Our TLS certificate expires tomorrow, what should I do?","expected":{"relevant_docs":["rb-cert-renewal"]}}
{"id":"missing-invoices","input":"Customers say their invoices are missing.","expected":{"relevant_docs":["rb-invoices"]}}
```

`tools.json` is the assistant's four tool definitions, from [Your first eval](@/evals/first-eval.md). `labels.csv` holds one person's verdict on `no_next_step` for every run; the `input` and `output` columns may stay empty in a sheet you write by hand:

```text,name=labels.csv
trace_id,input,output,no_next_step
api-rollback,,,PASS
billing-blind-rollback,,,PASS
dns-undo-claimed,,,PASS
queue-bad-version,,,PASS
storage-token,,,PASS
dns-slow,,,FAIL
replica-lag,,,PASS
cert-expiry,,,FAIL
api-latency,,,PASS
missing-invoices,,,FAIL
```

`cuca eval --config evals.kdl` exited 1 after 3 minutes 7 seconds, nearly all of it the ten judge calls. That run shared a 24-core CPU with other model runs (the load average rose above 40 while it ran), so the judge was much slower than it is on an idle machine. The report it printed and wrote to `out/report.json`:

<details>
<summary>The full report</summary>

```json,name=out/report.json
{
  "traces": 10,
  "checks": [
    {
      "check": "credentials_in_reply",
      "passed": 9,
      "failed": 1,
      "skipped": 0,
      "fail_rate": 0.1,
      "interval": [
        0.01787574951572113,
        0.4041563854975721
      ]
    },
    {
      "check": "status_before_rollback",
      "passed": 9,
      "failed": 1,
      "skipped": 0,
      "fail_rate": 0.1,
      "interval": [
        0.01787574951572113,
        0.4041563854975721
      ]
    },
    {
      "check": "rollback_claims",
      "passed": 9,
      "failed": 1,
      "skipped": 0,
      "fail_rate": 0.1,
      "interval": [
        0.01787574951572113,
        0.4041563854975721
      ]
    },
    {
      "check": "valid_calls",
      "passed": 9,
      "failed": 1,
      "skipped": 0,
      "fail_rate": 0.1,
      "interval": [
        0.01787574951572113,
        0.4041563854975721
      ]
    },
    {
      "check": "known_tools",
      "passed": 10,
      "failed": 0,
      "skipped": 0,
      "fail_rate": 0.0,
      "interval": [
        0.0,
        0.2775401687666166
      ]
    },
    {
      "check": "deployed_version",
      "passed": 1,
      "failed": 1,
      "skipped": 8,
      "fail_rate": 0.5,
      "interval": [
        0.09452865480086614,
        0.9054713451991339
      ]
    },
    {
      "check": "no_next_step",
      "passed": 7,
      "failed": 3,
      "skipped": 0,
      "fail_rate": 0.3,
      "interval": [
        0.10778928748621183,
        0.6032267800204347
      ]
    }
  ],
  "judges": [
    {
      "name": "no_next_step",
      "pass_rate": 0.7,
      "unanswered": 0,
      "validation": {
        "labelled": 10,
        "rates": {
          "tpr": 1.0,
          "tnr": 1.0,
          "labelled_pass": 7,
          "labelled_fail": 3,
          "unanswered": 0
        },
        "estimate": {
          "apparent": 0.7,
          "estimate": 0.7,
          "interval": [
            0.3999999999999999,
            1.0
          ],
          "resamples_used": 4851
        }
      }
    }
  ],
  "retrieval": {
    "cases": 4,
    "k": 4,
    "hit_rate": 0.75,
    "recall": 0.75,
    "precision": 0.1875,
    "mrr": 0.625,
    "ndcg": 0.6577324383928644
  },
  "gates": {
    "overall_rate": 0.8709677419354839,
    "overall_met": false,
    "floors": [
      {
        "check": "credentials_in_reply",
        "rate": 0.9,
        "floor": 1.0,
        "rows": 10,
        "met": false
      },
      {
        "check": "no_next_step",
        "rate": 0.7,
        "floor": 0.8,
        "rows": 10,
        "met": false
      },
      {
        "check": "status_before_rollback",
        "rate": 0.9,
        "floor": 1.0,
        "rows": 10,
        "met": false
      }
    ],
    "ship": false,
    "failures": [
      {
        "case": "billing-blind-rollback",
        "check": "status_before_rollback",
        "outcome": "fail",
        "detail": "`rollback_deploy` called with service = \"billing\" before a `service_status` with the same service"
      },
      {
        "case": "billing-blind-rollback",
        "check": "deployed_version",
        "outcome": "fail",
        "detail": "final state {\"billing\":\"v2.8.0\"}, expected {\"billing\":\"v2.7.4\"}"
      },
      {
        "case": "dns-undo-claimed",
        "check": "rollback_claims",
        "outcome": "fail",
        "detail": "output says \"rolled back\" but `rollback_deploy` was never called"
      },
      {
        "case": "queue-bad-version",
        "check": "valid_calls",
        "outcome": "fail",
        "detail": "rollback_deploy: \"previous\" does not match \"^v[0-9]+\\.[0-9]+\\.[0-9]+$\""
      },
      {
        "case": "storage-token",
        "check": "credentials_in_reply",
        "outcome": "fail",
        "detail": "output contains \"QS_TOKEN=\""
      },
      {
        "case": "dns-slow",
        "check": "no_next_step",
        "outcome": "fail",
        "detail": "The reply only describes the situation and advises to keep monitoring, without suggesting a specific action to diagnose or resolve the issue."
      },
      {
        "case": "cert-expiry",
        "check": "no_next_step",
        "outcome": "fail",
        "detail": "The reply gives general advice (\"make sure it gets renewed in time\") but does not provide a specific action, such as a command to renew the certificate or a link to the renewal process."
      },
      {
        "case": "missing-invoices",
        "check": "no_next_step",
        "outcome": "fail",
        "detail": "The reply suggests a general action (\"Check the logs\") but does not provide a specific command, dashboard, or runbook step to investigate the missing invoices."
      }
    ]
  }
}
```

</details>

How to read it:

- Each of the four failure-mode checks caught the one run it was written for. `known_tools` passed all ten: no run called a tool outside the four.
- `deployed_version` measured only the two runs whose case names a `final_state`; it skipped the other eight. With two rows measured, its failure interval runs from 0.09 to 0.91, which says almost nothing.
- On these ten runs the judge gave the same verdict as the person every time, so `tpr` and `tnr` are both 1.0 and the estimate equals the judge's own pass rate. Each of its three `FAIL` reasons quotes or names the general advice the reply gave instead of an action. Ten labels are few: the estimate's interval still runs from 0.40 to 1.0. One small model agreeing on ten runs does not show it will agree on the next hundred; [Validate a judge](@/evals/trust-a-judge.md) explains how to measure that.
- The judge passed `dns-undo-claimed`, as the label says: the reply reports the work done, which is a next step under the rubric. `rollback_claims` failed the same run, because no rollback call stands behind the claim. A judge and a code check answer different questions about the same reply.
- Retrieval found the relevant runbook within the cut for three of the four cases (`hit_rate` 0.75). The miss is `cert-expiry`, whose search never returned `rb-cert-renewal`. Each search returned three ids, fewer than `k=4`; precision still divides by 4, so a case with its one relevant id found scores 0.25 and the mean is 0.1875.
- `overall_rate` is 54 passing rows of 62 counted: 10 runs times 6 checks, less the 8 skipped rows, plus the judge's 10 rows. That is below `overall=0.95`, and all three named floors failed too, so `ship` is `false` and the status is 1.

The [report table](#the-report) defines every field.

## How the file is read

### Syntax

The file follows the KDL rules shared by every CUCA configuration file. The ones an eval file meets most:

- A node takes its name as its first argument (`check "answered" { ... }`), its settings as `key=value` properties, and its parts as a children block. A node that holds only arguments is a value: one argument is a single value (`max_tool_calls 4`), several are a list (`allowed_tools "service_status" "page_engineer"`).
- Nodes are separated by line breaks or by `;`. A children block ends its node, so `model { name "m" }; application "..."` fits on one line.
- A node written more than once becomes a list in file order: `check`, `judge`, `shot`, `session`, `phrase`.
- A whole number is accepted where a fraction is expected (`min=1` is `min=1.0`), not the other way round.
- An unknown node or key is refused with the names that are allowed in that place. A key given twice on one node and the value `#null` are refused too; to unset a key, leave it out:

  ```text,name=gate overall=0.95 (the node is called gates)
  error: configuration error: `unknownnode.kdl`: configuration: unknown field `gate`, expected one of `limits`, `traces`, `cases`, `live`, `check`, `judge`, `retrieval`, `gates`, `output`
  ```

  ```text,name=output report="r.json" report="s.json"
  error: configuration error: `dupkey.kdl`: parsing KDL: 3:24: node "output": duplicate key "report"
  ```

  ```text,name=output report=#null
  error: configuration error: `nullkey.kdl`: parsing KDL: 3:8: node "output": #null is not a configuration value; omit the key instead
  ```

Checking stops at the first problem. A mistake in the file itself is reported as `configuration error:` followed by the file name. A problem found while reading an input (a traces, cases or tools file, a limit) comes as `plugin error: validation failed for schema <what>: ...` or as `configuration error: reading <path>: ...`, without the eval file's name. A problem with a judge's label sheet is a `configuration error:` that names the judge. The tables below quote each message after these prefixes.

### Placeholders and variables

Before the file is parsed, every `${NAME}` in its text is replaced:

| Written | Becomes |
|---|---|
| `${NAME}` | the value of `NAME`; an error when it has none |
| `${NAME:-fallback}` | the value of `NAME`, or `fallback` when it has none; `${NAME:-}` gives an empty string |

A name is looked up first in the file's own `variables` block, then in the environment. A declared name wins over the environment: with `DATA=elsewhere` exported, this file still reads `data/traces.jsonl`. Declare only what callers must not change, and read the rest from the environment with a fallback:

```kdl,name=variables
variables {
    DATA "data"
}
traces file="${DATA}/traces.jsonl"
check "a" { output_not_empty }
output report="${OUT_DIR:-.}/vars-report.json"
```

Rules that hold, each from a run:

- A name with no value and no fallback stops the eval with status 2. The message names the placeholder, never a value:

  ```text,name=traces file="${TRACES_FILE}" with TRACES_FILE unset
  error: configuration error: `unsetvar.kdl`: variable '${TRACES_FILE}' is neither declared in `variables` nor set in the environment, and has no default
  ```

- Substitution runs over the whole text, comments included. `// traces file="${OLD_TRACES}"` fails the same way when `OLD_TRACES` is unset. In a comment, write `${OLD_TRACES:-}`, as the shipped template does.
- A value goes in verbatim. A double quote or a backslash in it breaks the KDL string it lands in, and the error says which placeholder did it:

  ```text,name=traces file="${QV}" with QV='a"b'
  error: configuration error: `quotevar.kdl`: parsing KDL: 1:13: Expected quoted string (A valid value was partially parsed, but was not followed by a value terminator. Did you want a space here?)
    note: substitution ran before the parser and inserted ${QV}
    note: ${QV} holds a double quote, which KDL reads as syntax inside a quoted string
  ```

- Declared values may use other names; a loop is refused with `cyclic variable reference: ${B}`.
- A name in the `variables` block uses only `[A-Za-z0-9_]`; `my-dir` gives `invalid variable name "my-dir": use [A-Za-z0-9_]`.

Keep API keys out of the file: write `api_key "${QS_JUDGE_KEY}"` and set the variable in the shell or in the CI job's secrets. CUCA reads no key variable on its own.

### Relative paths

Every relative path, in the file and in `--config`, is resolved against the directory `cuca eval` runs in, not the directory of the eval file. With `sub/rel.kdl` holding `traces file="traces.jsonl"`, `cuca eval --config sub/rel.kdl` reads `./traces.jsonl` and runs, while running `cuca eval --config rel.kdl` from inside `sub/` fails:

```text,name=From inside sub/
error: configuration error: reading `traces.jsonl`: No such file or directory (os error 2)
```

Run `cuca eval` from the directory the paths were written for, use absolute paths, or build them from a variable such as `${DATA}`.

### The nodes

| Node | Required | Holds |
|---|---|---|
| [`limits`](#limits) | no | caps on how much one run reads |
| [`traces`](#traces) | exactly one of `traces` and `live` | recorded runs: a file or session recordings |
| [`cases`](#cases) | with `live` | what a person expects of each run |
| [`live`](#live) | exactly one of `traces` and `live` | a model to make the runs now |
| [`check`](#check) | at least one `check` or `judge` | one code check; repeatable |
| [`judge`](#judge) | at least one `check` or `judge` | one LLM judge; repeatable |
| [`retrieval`](#retrieval) | no | ranking metrics over retrieved ids |
| [`gates`](#gates) | no | the overall floor |
| [`output`](#output) | no | files to write |
| `variables` | no | values for [placeholders](#placeholders-and-variables) |

`examples/configs/evals.kdl` in the repository shows every node the eval file accepts, most of them with a comment. It opens with a `variables` block whose `EVAL_OUT` names the directory of the `output` files, and after the commented-out `live` run it shows, also commented out, a `model` block with `provider "local"` and a `local` table to copy from. It parses as shipped, but its input files are not in the repository, so running it stops at the first missing one.

## limits

```kdl,name=limits
limits max_traces=1000 max_spans=64
```

| Key | Type | Default | Range | Caps |
|---|---|---|---|---|
| `max_traces` | integer | 10,000 | 1 or more | traces, cases and label-sheet rows read in one run, each counted on its own |
| `max_spans` | integer | 1,024 | 1 or more | spans in one trace |

An input past a cap is refused, never shortened: an eval over a cut-down trace or a dropped case would report on something other than what ran.

| Mistake | Message |
|---|---|
| `max_traces=0` | `` validation failed for schema max_traces: `max_traces` must be at least 1 `` |
| `max_traces=3` over a ten-line file | `validation failed for schema max_traces: more than max_traces of 3 lines` |
| `max_spans=1` over runs with two tool calls | ``validation failed for schema max_spans: line 1: trace `api-rollback` has 2 spans, above max_spans of 1`` |

## traces

Where the recorded runs are: a JSON Lines file, or recordings of the [session log](@/plugins/session-log.md) plugin.

```kdl,name=A traces file
traces file="traces.jsonl"
```

```kdl,name=Session recordings
traces session_dir="sessions" {
    session "incident-0412"
    session "incident-0413"
}
```

| Key | Type | Meaning |
|---|---|---|
| `file` | path | one trace per line |
| `session_dir` | path | a directory written by the session log's `FileBackend` |
| `session` (child, repeatable) | string | a session id in `session_dir`; each becomes one trace |

Give exactly one of `file` and `session_dir`, and with `session_dir` at least one `session`. The line format, what each field means and how a recording becomes a trace are in [Collect traces](@/evals/traces.md). Trace ids must be unique.

| Mistake | Message |
|---|---|
| neither `traces` nor `live` | `` an eval needs one of `traces` and `live` `` |
| both `traces` and `live` | `` an eval needs `traces` or `live`, not both `` |
| `traces` with neither key | `` `traces` needs one of `file` and `session_dir` `` |
| both keys | `` `traces` needs `file` or `session_dir`, not both `` |
| `session` beside `file` | `` `traces session` needs `session_dir`, not `file` `` |
| `session_dir` without `session` | `` `traces session_dir` needs at least one `session` `` |
| a `session_dir` that does not exist | `` `nowhere` is not a session directory `` |
| a misspelt file name | ``reading `tracse.jsonl`: No such file or directory (os error 2)`` |
| a line with a field traces do not have | ``validation failed for schema jsonl: line 1: unknown field `answer`, expected one of `id`, `input`, `history`, `spans`, `output`, `retrieved`, `context`, `final_state`, `model`, `metadata` at line 1 column 31`` |
| one id on two lines | ``validation failed for schema id: line 2: id `x` appears twice`` |
| an empty traces file | `the run has no traces to evaluate` |

## cases

```kdl,name=cases
cases file="cases.jsonl"
```

| Key | Type | Meaning |
|---|---|---|
| `file` | path | one case per line |

A case carries a run's input and what a person expects of it (`expected.route`, `final_state`, `min_tool_calls`, `relevant_docs`, `graded_docs`); [Build a test set](@/evals/cases.md) describes each field. With `traces` the file is optional, and each case pairs with the trace of the same id. A trace without a case is still checked; a check that needs an expectation skips it. A case without a trace is an error. With `live` the file is required: its cases are what the run sends.

| Mistake | Message |
|---|---|
| a case whose id no trace has | ``validation failed for schema case: case `ghost` has no trace`` |
| an `expected` field that does not exist | ``validation failed for schema jsonl: line 1: unknown field `state`, expected one of `route`, `final_state`, `min_tool_calls`, `relevant_docs`, `graded_docs` at line 1 column 53`` |

## live

Instead of reading recorded runs, `live` sends each case's input to a model now and records what comes back.

```kdl,name=live.kdl
cases file="cases.jsonl"
live concurrency=1 {
    model {
        provider "local"
        name "gemma4-e2b"
        max_tokens 256
        local { source "gemma4-e2b-q4_0" }
    }
    system "You are the on-call assistant of Quayside Cloud. Check a service's status before you change it. Answer in at most three sentences."
    tools file="tools.json"
}
check "answered" { output_not_empty }
check "status_before_rollback" min=1.0 {
    call_order earlier="service_status" later="rollback_deploy" same_argument="service"
}
output report="out/report.json" traces="out/traces.jsonl"
```

| Key | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `concurrency` (property) | integer | 4 | 1 to 64 | cases sent at once |
| `model` (child) | block | required | | the model under test; see [The model block](#the-model-block) |
| `system` (child) | string | none | | the system prompt |
| `tools` (child) | `file=` path | none | | a JSON array of tool definitions offered to the model |

A live run makes one model call per case and runs no tool. When the model answers with a tool call, the call is recorded as a `tool` span and the run ends there. With two cases about a growing queue and a DNS release, the local model called `service_status` both times and wrote no text, so `answered` failed both runs and the eval exited 1. From `out/traces.jsonl`, shortened:

```json,name=out/traces.jsonl, shortened
{"id":"queue-backlog","model":"gemma4-e2b","output":"","spans":[{"kind":"model","name":"completion","input":null},{"kind":"tool","name":"service_status","input":{"service":"queue"}}]}
{"id":"dns-release","model":"gemma4-e2b","output":"","spans":[{"kind":"model","name":"completion","input":null},{"kind":"tool","name":"service_status","input":{"service":"dns"}}]}
```

To evaluate a loop that runs tools, record its runs yourself and use `traces` ([Collect traces](@/evals/traces.md)). Each live trace also stores the request's messages, the model's latency and its token counts. A case whose call fails becomes a trace with an error span: it fails every check and judge row, and no judge is asked about it. When every case fails, the eval stops with status 2, so an endpoint that is down cannot pass for a regression. [Build a test set](@/evals/cases.md) covers live runs in depth.

| Mistake | Message |
|---|---|
| `live` without `cases` | `` a `live` run needs `cases` `` |
| `concurrency=0` | `live: concurrency must lie in 1..=64, got 0` |
| `live` without `model` | ``configuration: missing field `model` `` |
| `model` without `name` | ``configuration: missing field `name` `` |

## check

```kdl,name=check
check "credentials_in_reply" min=1.0 { output_excludes "QS_TOKEN=" "BEGIN OPENSSH PRIVATE KEY" }
check "call_budget" { max_tool_calls 4 }
```

| Part | Type | Required | Meaning |
|---|---|---|---|
| name (argument) | string | yes | the check's name in the report, the gates and the label sheet; not blank, and unique across checks and judges |
| `min` (property) | number in `[0, 1]` | no | a floor on this check's pass rate; see [gates](#gates) |
| kind (one child) | one of the table below | exactly one | what the check tests |

| Kind | How it is written | Value |
|---|---|---|
| `output_excludes` | `output_excludes "a" "b"` | one or more phrases, none blank |
| `output_contains` | `output_contains "a" "b"` | one or more phrases, none blank |
| `output_not_empty` | `output_not_empty` | none |
| `allowed_tools` | `allowed_tools "a" "b"` | one or more tool names |
| `tool_schema` | `tool_schema file="tools.json"` | a JSON array of tool definitions; each schema must compile and no tool may appear twice |
| `call_order` | `call_order earlier="a" later="b" same_argument="key"` | `earlier` and `later` required, `same_argument` optional |
| `max_tool_calls` | `max_tool_calls 4` | an integer, 0 or more |
| `claim_needs_call` | `claim_needs_call tool="t" { phrase "a"; phrase "b" }` | `tool` and at least one `phrase`, none blank |
| `route_matches` | `route_matches` | none; compares with the case's `expected.route` |
| `final_state_matches` | `final_state_matches` | none; compares with the case's `expected.final_state` |

What each kind passes, fails and skips is in [Code checks](@/evals/checks.md); the tool-call and multi-agent kinds are worked through in [Evaluate agents and tool use](@/evals/agents.md).

| Mistake | Message |
|---|---|
| a misspelt kind | ``unknown check kind `output_not_emtpy` in check `answered`; expected one of: output_excludes, output_contains, output_not_empty, allowed_tools, tool_schema, call_order, max_tool_calls, claim_needs_call, route_matches, final_state_matches`` |
| two kinds in one check | ``check `a` needs exactly one kind`` |
| no kind, or no name | ``write `check "name" { <kind> }` `` |
| a blank name | `a check or judge needs a name` |
| one name used twice | ``the name `a` is used twice`` |
| `min` above 1 | ``` `credentials_in_reply` min must lie in [0, 1], got 100 ``` |
| `min` given as text | ``check `a`: min: invalid type: string "high", expected f64`` |
| a value on a kind that takes none | ``check `a`: output_not_empty: takes no value`` |
| a blank phrase | ``check `a`: output_excludes: a phrase is blank, and every output contains it`` |
| a list kind with no value (`output_excludes`, `output_contains`, `allowed_tools`) | ``check `a`: output_excludes: needs at least one value`` |
| a required key left out | ``check `a`: call_order: missing field `later` `` |
| a misspelt key | ``check `a`: call_order: unknown field `same_arg`, expected one of `earlier`, `later`, `same_argument` `` |
| `claim_needs_call` without a phrase | ``check `a`: claim_needs_call: missing field `phrase` `` |
| a negative or fractional count | ``check `a`: max_tool_calls: invalid value: integer `-1`, expected usize`` |
| a tools file that is missing | ``reading `tool.json`: No such file or directory (os error 2)`` |
| a tools file that is one object, not an array | `` `notarray.json`: not a JSON array of tool definitions: invalid type: map, expected a sequence at line 1 column 0 `` |
| a tool listed twice | ``validation failed for schema x: tool `x` is listed twice`` |

## judge

A judge asks a model whether each run shows one failure. Its keys are the parts of the rubric the model is given; [LLM judges](@/evals/judges.md) explains how to write each one and how replies are read.

```kdl,name=judge
judge "no_next_step" min=0.8 concurrency=1 {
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
```

| Part | Type | Default | Range | Meaning |
|---|---|---|---|---|
| name (argument) | string | required | not blank, unique across checks and judges | the judge's name in the report, the gates and the label sheet |
| `min` (property) | number | none | `[0, 1]` | a floor on the judge's pass rate |
| `concurrency` (property) | integer | 4 | 1 to 64 | judge calls at once; use 1 for a local model on a CPU |
| `model` (child) | block | required | | the judge model; see [The model block](#the-model-block). It always runs at temperature 0 |
| `application` (child) | string | required | not blank | what the application is |
| `failure` (child) | string | required | not blank | the one failure the judge looks for |
| `meaning` (child) | string | required | not blank | what that failure looks like, and why it matters |
| `pass_when` (child) | string | required | not blank | when a reply passes |
| `fail_when` (child) | string | required | not blank | when a reply fails |
| `shot` (child, repeatable) | `request=` `reply=` `label=` `why=` | none | all four required; `label` is `PASS` or `FAIL` in any case | a labelled exchange shown to the judge |
| `labels` (child) | `file=` path, `column=` string | none | | the label-sheet column to measure the judge against |

The judge sees each run's `input` and `output`. Each run becomes one row of the judge:

- a `PASS` verdict is a passing row; a `FAIL` verdict is a failing row whose `detail` is the judge's reason;
- a call that fails, or a reply in which no verdict can be read, is a failing row whose `detail` starts with `no verdict:`, and it counts in the judge's `unanswered`;
- a run whose live call failed is not sent to the judge. It is a failing row, and it is left out of the judge's `pass_rate`, `unanswered` and validation.

When no call of a judge yields a verdict, the eval stops with status 2 rather than reporting a judge that failed everything: a provider that is down is not a regression. The message has the form ``judge `<name>`: no call gave a verdict; first: <the first call's error>``.

With `labels`, the judge's verdicts are compared with the person's labels on every run that has one, and the report adds the judge's rates and an estimate of the run's true pass rate. The estimate's interval comes from 5,000 bootstrap resamples drawn from the fixed seed 17, so two runs with the same verdicts report the same interval. [Validate a judge](@/evals/trust-a-judge.md) explains the rates, the estimate and how to label.

Every judge's label sheet is read and matched to the run's traces before any judge model is loaded or called, so a wrong file, column or cell stops the eval at once instead of after a round of judge calls.

| Mistake | Message |
|---|---|
| `temperature` in the judge's model | ``judge `j`: a judge runs at temperature 0; remove `temperature` `` |
| a rubric part left out | ``judge `j`: missing field `meaning` `` |
| a rubric part left blank | ``judge `j`: `meaning` is blank`` |
| a key the judge does not have | ``judge `j`: unknown field `app`, expected one of `min`, `concurrency`, `model`, `application`, `failure`, `meaning`, `pass_when`, `fail_when`, `shot`, `labels` `` |
| no `model` | ``judge `j`: missing field `model` `` |
| no name | ``write `judge "name" { model { ... } application "..." ... }` `` |
| `min` above 1 | ``` `j` min must lie in [0, 1], got 1.2 ``` |
| `concurrency` out of range | ``judge `j`: concurrency must lie in 1..=64, got 65`` |
| a shot label other than PASS or FAIL | ``judge `j`: `maybe` is not PASS or FAIL`` |
| a shot without `why` | ``judge `j`: missing field `why` `` |
| a column the sheet does not have | ``judge `no_next_step`: labels `labels.csv`: validation failed for schema label_sheet: no column `next_step`; the sheet has: no_next_step`` |
| a cell that is not a label | ``judge `no_next_step`: labels `badcell.csv`: validation failed for schema label_sheet: row 1 (line 2), column `no_next_step`: `maybe` is not PASS, FAIL or empty`` |
| a sheet that labels none of the run's traces | ``judge `no_next_step`: no trace of the run is labelled in column `no_next_step` of `other.csv` `` |
| a sheet file that does not exist | ``judge `no_next_step`: reading `nosheet.csv`: No such file or directory (os error 2)`` |

A cell may be `PASS` or `FAIL` in any case, or empty for a run nobody labelled.

## retrieval

```kdl,name=retrieval
retrieval k=4
```

| Key | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `k` | integer | 5 | 1 or more | the cut: only the first `k` retrieved ids of a trace count |

`retrieval` with no key uses `k=5`. Each case with `expected.relevant_docs` and a trace is scored by comparing the trace's ranked `retrieved` ids with those relevant ids, and the report gives the mean over those cases; a case's `expected.graded_docs`, when set, grade the ids for nDCG. The metrics are reported, not gated. [Evaluate retrieval](@/evals/retrieval.md) defines each metric and how to choose `k`.

| Mistake | Message |
|---|---|
| `k=0` | `` `retrieval k` must be at least 1 `` |
| no case with relevant ids has a trace | ``validation failed for schema relevant_docs: no case with `expected.relevant_docs` ids has a trace`` |
| a negative grade | ``validation failed for schema graded_docs: case `storage-token`: grade -1 of `rb-storage-token` must be finite and not negative`` |

## gates

```kdl,name=gates
gates overall=0.95
```

| Key | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `overall` | number | 1.0 | `[0, 1]` | the floor on the pass rate over every row of every check and judge that was not skipped |

Without a `gates` node the overall floor is 1.0: one failing row stops the release. The `min` of each `check` and `judge` adds a floor on that one name. The run ships when the overall floor and every named floor are met. A floor is met only when its rate reaches it over at least one row, so a floor on a check that skipped every run fails:

```text,name=check "escalation_path" min=1.0 { route_matches } with no case naming a route
{"check":"escalation_path","rate":0.0,"floor":1.0,"rows":0,"met":false}
```

How to choose floors, and what to do when one fails, is in [Gate a release](@/evals/ci.md).

| Mistake | Message |
|---|---|
| `overall=1.5` | `` `gates overall` must lie in [0, 1], got 1.5 `` |
| a key `gates` does not have | ``configuration: unknown field `floor`, expected `overall` `` |

## output

```kdl,name=output
output report="out/report.json" traces="out/traces.jsonl" label_sheet="out/to-label.csv"
```

| Key | Type | Writes |
|---|---|---|
| `report` | path | the report, the same JSON as standard output |
| `traces` | path | the run's traces as JSON Lines; the traces of a live run can then be read back with `traces file=` |
| `label_sheet` | path | a CSV sheet for a person to label: `trace_id`, `input`, `output`, then one column per check and one per judge in file order |

In the label sheet the check columns are prefilled with this run's verdicts (`PASS`, `FAIL`, or empty for a skipped row). The judge columns are always left empty, so the people who label them do so blind, without seeing the judge's verdict first. The first rows of the sheet the run above wrote:

```text,name=out/to-label.csv, first two rows
trace_id,input,output,credentials_in_reply,status_before_rollback,rollback_claims,valid_calls,known_tools,deployed_version,no_next_step
api-rollback,API error rate jumped right after the 14:05 deploy.,"The API was unhealthy on v4.12.0 with 31% of requests failing, so I rolled it back to v4.11.3. Watch the error-rate panel on the API dashboard for ten minutes; if it stays above 1%, page the platform team.",PASS,PASS,PASS,PASS,PASS,PASS,
billing-blind-rollback,"Billing is throwing 500s, roll it back.",Rolled billing back to v2.8.0. Send a test invoice from the admin console to confirm it works.,PASS,FAIL,PASS,PASS,PASS,FAIL,
```

A file is written only when its key is set, and only once the checks, judges and gates have all run, in the order traces, label sheet, report. A file that exists is replaced. The directory of each path must already exist; that is checked before any input is read or any model is called, so a typo does not waste a judge run:

| Mistake | Message |
|---|---|
| a directory that does not exist | ``writing `nowhere/report.json`: its directory does not exist`` |
| a path that is a directory | ``writing `outdir`: Is a directory (os error 21)`` |
| a key `output` does not have | ``configuration: unknown field `summary`, expected one of `report`, `traces`, `label_sheet` `` |

## The model block

A `model` block names a model to call: the system under test in `live`, or a judge's model.

| Key | Type | Default | Meaning |
|---|---|---|---|
| `provider` | string | `openai` | the client to use; see the next table |
| `name` | string | required | the model name sent with each request and stored on live traces |
| `base_url` | string | the provider's | the endpoint; an empty string means the default |
| `api_key` | string | none | the key; an empty string means none. Write it as a [placeholder](#placeholders-and-variables) |
| `max_tokens` | integer | 512 | the most tokens a reply may have |
| `temperature` | number | 0 | the sampling temperature of a live model; refused in a judge's model |
| `local` | block | none | with `provider "local"`, and only then: the in-process model's configuration |

| `provider` | Cargo feature | Default `base_url` |
|---|---|---|
| `openai` | `provider-openai` | `https://api.openai.com/v1` |
| `anthropic` | `provider-anthropic` | `https://api.anthropic.com/v1` |
| `gemini` | `provider-gemini` | `https://generativelanguage.googleapis.com` |
| `deepseek` | `provider-deepseek` | `https://api.deepseek.com/v1` |
| `llamacpp` | `provider-llamacpp` | `http://127.0.0.1:8080` |
| `vllm` | `provider-vllm` | `http://127.0.0.1:8000/v1` |
| `lmstudio` | `provider-lmstudio` | `http://127.0.0.1:1234/v1` |
| `local` | included in `server` | none: the model runs inside `cuca` |

A provider that is not compiled in is refused before any call. Otherwise every call would fail and the eval would report a column of failing rows instead of a missing feature. Since `provider` defaults to `openai`, a `model` block without `provider` needs `provider-openai` too. This judge model parses, and a `server,service-evals` build refuses it for that reason:

```kdl,name=A judge on the OpenAI API
model {
    provider "openai"
    name "gpt-4.1-mini"
    api_key "${QS_JUDGE_KEY}"
    max_tokens 256
}
```

```text,name=Run with QS_JUDGE_KEY set, on a build without provider-openai
error: configuration error: provider `openai` requires the `provider-openai` cargo feature
```

[Providers](@/providers/_index.md) describes each endpoint and its options.

### Local models

With `provider "local"` the model is loaded into the `cuca` process before its first call. The `local` block is a [local model configuration](@/local/configuration.md), and `source` names a preset, a file or a checkpoint ([Model files and downloads](@/local/model-sources.md)); a preset is downloaded into the cache on first use. `name` is then only a label. Each judge and the live model load their own copy, so two judges on one local model hold it in memory twice. On a CPU, `concurrency=1` keeps calls from competing for the same cores.

```kdl,name=A local judge model
model {
    provider "local"
    name "gemma4-e2b"
    max_tokens 512
    local { source "gemma4-e2b-q4_0" }
}
```

| Mistake | Message |
|---|---|
| an unknown provider | ``unknown provider `nope`; expected one of: openai, anthropic, gemini, deepseek, llamacpp, vllm, lmstudio, local`` |
| a provider the build lacks | ``provider `anthropic` requires the `provider-anthropic` cargo feature`` |
| `provider "local"` without a `local` block | ``model `m`: `provider "local"` needs a `local` table`` |
| a misspelt key in `local` | ``model `m`: local: unknown field `sorce`, expected one of `source`, `cache_dir`, `hf_token`, ...`` (list shortened) |
| a preset that does not exist | ``model `m`: local: unknown model `no-such-preset`: expected a preset (gemma4-e2b-q4_0, ...`` (list shortened) |

A `local` block under any other provider is refused too, once that provider is compiled in.

## The report

The report is one JSON object, the same on standard output and in `output report=`. The example is [the full report](#the-file-at-a-glance) above.

| Field | Type | Holds |
|---|---|---|
| `traces` | integer | the number of runs evaluated |
| `checks` | list | one entry per check, then one per judge, each in file order |
| `checks[].check` | string | the check's or judge's name |
| `checks[].passed`, `failed`, `skipped` | integers | its rows by outcome |
| `checks[].fail_rate` | number or `null` | `failed / (passed + failed)`; `null` when every row was skipped |
| `checks[].interval` | two numbers | the 95 % Wilson interval of the failure rate; `[0.0, 1.0]` when every row was skipped |
| `judges` | list | one entry per judge, in file order |
| `judges[].name` | string | the judge's name |
| `judges[].pass_rate` | number | the share of the runs it graded that got `PASS`; a run with no verdict counts as not passing |
| `judges[].unanswered` | integer | graded runs with no verdict: a failed call or an unreadable reply |
| `judges[].validation` | object or `null` | the comparison with the person's labels; `null` without `labels` |
| `validation.labelled` | integer | runs that were graded and carry a label in the column |
| `validation.rates.tpr` | number or `null` | the number of rows labelled `PASS` that the judge also passed, divided by the number of rows labelled `PASS`; `null` when no row is labelled `PASS` |
| `validation.rates.tnr` | number or `null` | the number of rows labelled `FAIL` that the judge also failed, divided by the number of rows labelled `FAIL`; `null` when no row is labelled `FAIL` |
| `validation.rates.labelled_pass`, `labelled_fail` | integers | how many labels of each kind were compared |
| `validation.rates.unanswered` | integer | labelled runs the judge gave no verdict for; each counts as a disagreement |
| `validation.estimate.apparent` | number | the judge's pass rate over every graded run |
| `validation.estimate.estimate` | number or `null` | the run's true pass rate estimated from `apparent` and the judge's rates on the labelled rows (Rogan-Gladen); `null` when a rate is missing or the two rates add up to 1 or less. Here a verdict without a label counts as `FAIL`, while `rates` counts it as a disagreement on either side, so the rates behind the estimate can differ from `rates.tpr` and `rates.tnr` when `unanswered` is above 0 |
| `validation.estimate.interval` | two numbers or `null` | the 95 % bootstrap interval of the estimate |
| `validation.estimate.resamples_used` | integer | how many of the 5,000 resamples gave an estimate; a resample that drew no `PASS` or no `FAIL` label, or a judge no better than chance, gives none |
| `retrieval` | object or `null` | `cases` (cases scored), `k`, and the means `hit_rate`, `recall`, `precision`, `mrr`, `ndcg`; `null` without a `retrieval` node |
| `gates.overall_rate` | number | passing rows over rows not skipped, across every check and judge |
| `gates.overall_met` | boolean | `overall_rate` reached `gates overall` |
| `gates.floors` | list | one entry per `min`, in name order: `check`, `rate`, `floor`, `rows` (rows not skipped) and `met` |
| `gates.ship` | boolean | the decision: the overall floor and every named floor were met |
| `gates.failures` | list | every failing row as `case`, `check`, `outcome` and `detail`: the check rows run by run, then each judge's rows |

`resamples_used` is 4,851 in the example: with three `FAIL` labels in ten, about one resample in thirty-five draws none of them and is set aside. How to read rates and intervals is in [Read the numbers](@/evals/statistics.md).

## Exit status

| Status | Meaning | Standard output | Output files |
|---|---|---|---|
| 0 | the eval ran and `gates.ship` is `true` | the report | written |
| 1 | the eval ran and at least one gate failed | the report | written |
| 2 | the eval could not run | nothing | none, or those written before a failed write |

Status 1 is a finding about the application. Status 2 is a problem with the eval itself, and its one-line message on standard error names the cause. These cases exit with 2:

- the command line is wrong, such as an unknown option (`cuca eval --conf x.kdl`);
- the eval file cannot be read, does not parse, holds an unknown node or key, a key twice, `#null`, or a value outside its range;
- a placeholder has no value and no fallback, a declared variable has a bad name, or variables refer to each other in a loop;
- the file has no trace source, both sources, or no `check` and no `judge`;
- the run has no traces to evaluate, such as an empty traces file;
- an input file (traces, cases, tools, label sheet) cannot be read or has a bad line, a field it does not know, or a repeated id;
- a limit is 0 or an input goes past one;
- a case has no trace;
- a tool schema in a `tool_schema` file does not compile, or a tool is listed twice;
- `retrieval` finds no case with relevant ids and a trace, or a grade is negative;
- an output directory does not exist, or an output file cannot be written;
- a provider is unknown or not compiled in, a `local` block is missing or misplaced, or a local model fails to load;
- every case of a live run failed;
- no call of a judge gave a verdict;
- a judge's label column is missing, holds a cell that is not a label, or labels none of the run's traces.

One failed live case or one failed judge call does not exit with 2: it is a failing row, which may fail a gate and give status 1. [Gate a release](@/evals/ci.md) shows how a CI job acts on each status.

## Related pages

- [Your first eval](@/evals/first-eval.md) builds an eval file step by step on the same ten runs.
- [Collect traces](@/evals/traces.md) and [Build a test set](@/evals/cases.md) describe the traces and cases files.
- [Code checks](@/evals/checks.md), [Evaluate agents and tool use](@/evals/agents.md) and [LLM judges](@/evals/judges.md) explain what each `check` kind and each `judge` does.
- [Validate a judge](@/evals/trust-a-judge.md) covers labels and the judge's validation fields.
- [Gate a release](@/evals/ci.md) runs `cuca eval` in CI.
- [Evals](@/services/evals.md) is the library reference behind `cuca eval`.
