//! [`run`]: an [`EvalConfig`] from traces to report, what `cuca eval` does.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;

use super::check::{CheckResult, CheckSet, CheckSummary, EvalCase, EvalResults, Outcome};
use super::config::{EvalConfig, JudgeSpec, read_tools};
use super::files::{LabelSheet, read_cases_jsonl, read_traces_jsonl, write_traces_jsonl};
use super::gate::{GateReport, Gates};
use super::judge::{
    ClientJudge, Judge, JudgeModel, JudgeRates, JudgeRubric, Shot, TrueRateEstimate,
    estimate_true_rate, judge_rates,
};
use super::retrieval::{RetrievalScores, score_retrieval};
use super::stats::Label;
use super::target::{ClientTarget, run_cases};
use super::trace::{EvalLimits, EvalTrace};
use crate::error::{CucaError, PluginError};
use crate::plugins::session_log::FileBackend;
use crate::request::UnifiedRequest;

/// Bootstrap resamples behind a judge's true-rate interval.
const RESAMPLES: usize = 5_000;
/// The resampling seed, fixed so two runs over the same verdicts report the
/// same interval.
const RESAMPLE_SEED: u64 = 17;

/// How far a judge agrees with the human labels of its sheet column.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct JudgeValidation {
    /// Traces of the run that carry a human label.
    pub labelled: u64,
    /// The judge's rates on them.
    pub rates: JudgeRates,
    /// The run's true pass rate, estimated from the judge's verdicts and
    /// the labelled traces. The estimate counts a verdict without a label
    /// as `FAIL`, while `rates` counts it as a disagreement, so the two can
    /// differ when [`JudgeReport::unanswered`] is above 0.
    pub estimate: TrueRateEstimate,
}

/// One judge's part of the report.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct JudgeReport {
    /// The judge's name.
    pub name: String,
    /// The fraction of graded traces it passed.
    pub pass_rate: f64,
    /// Graded traces the judge gave no `PASS` or `FAIL` for, whether the
    /// call errored or its answer named no verdict; the report counts each
    /// as a failing row.
    pub unanswered: u64,
    /// The validation against human labels, when the judge names a sheet.
    pub validation: Option<JudgeValidation>,
}

/// What [`run`] found.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EvalReport {
    /// Traces evaluated.
    pub traces: u64,
    /// One summary per check and judge, in file order.
    pub checks: Vec<CheckSummary>,
    /// The judges.
    pub judges: Vec<JudgeReport>,
    /// The retrieval metrics, when the file asks for them.
    pub retrieval: Option<RetrievalScores>,
    /// The gates; `gates.ship` is the decision.
    pub gates: GateReport,
}

fn open(path: &Path) -> Result<BufReader<File>, CucaError> {
    File::open(path)
        .map(BufReader::new)
        .map_err(|e| CucaError::Config(format!("reading `{}`: {e}", path.display())))
}

fn create(path: &Path) -> Result<File, CucaError> {
    File::create(path).map_err(|e| CucaError::Config(format!("writing `{}`: {e}", path.display())))
}

/// Run an eval: read or make the traces, run the checks and judges, score
/// retrieval, apply the gates and write the outputs the file names.
///
/// A live run in which every case failed, or a judge none of whose calls
/// gave a verdict, is an error, not a failed eval: an endpoint that is down
/// or a provider that is not compiled in must not read as a regression. A
/// trace whose target failed is not sent to the judges: it is a failing row
/// of each judge and is left out of the judge's rates. The label sheet is
/// prefilled from the checks only, so a person labels the judges' columns
/// blind. The output directories are checked before any model is called.
///
/// # Errors
///
/// [`CucaError::Config`] for an invalid configuration, a file that cannot
/// be read or written, a live run with no successful case or a judge with
/// no verdict; the
/// [`PluginError`](crate::PluginError) of a refused input, as
/// [`CucaError::Plugin`].
pub async fn run(config: &EvalConfig) -> Result<EvalReport, CucaError> {
    config.validate()?;
    check_output_dirs(config)?;
    let limits = &config.limits;
    let cases: Vec<EvalCase> = match &config.cases {
        Some(cases) => read_cases_jsonl(open(&cases.file)?, limits)?,
        None => Vec::new(),
    };
    let traces = load_traces(config, &cases).await?;
    if traces.is_empty() {
        // Nothing measured is a broken pipeline, not a failed release.
        return Err(CucaError::Config(
            "the run has no traces to evaluate".to_string(),
        ));
    }

    let mut checks = CheckSet::new();
    for spec in &config.checks {
        checks = checks.with(spec.name.clone(), spec.kind.build()?)?;
    }
    let mut results = checks.run(&traces, &cases)?;
    let prefill = config.output.label_sheet.is_some().then(|| results.clone());

    // Every judge's human labels, read before any judge call is paid for.
    let human_labels = config
        .judges
        .iter()
        .map(|spec| read_human_labels(spec, &traces, limits))
        .collect::<Result<Vec<_>, CucaError>>()?;

    let mut judges = Vec::with_capacity(config.judges.len());
    for (spec, human) in config.judges.iter().zip(&human_labels) {
        let client = Arc::new(spec.model.client().await?);
        let model: Arc<dyn JudgeModel> = Arc::new(ClientJudge::new(
            client,
            spec.model.name.clone(),
            spec.model.max_tokens,
        ));
        let prompt = JudgeRubric {
            application: spec.application.clone(),
            failure: spec.failure.clone(),
            meaning: spec.meaning.clone(),
            pass_when: spec.pass_when.clone(),
            fail_when: spec.fail_when.clone(),
            shots: spec
                .shots
                .iter()
                .map(|s| Shot {
                    request: s.request.clone(),
                    reply: s.reply.clone(),
                    label: s.label,
                    why: s.why.clone(),
                })
                .collect(),
        }
        .system_prompt()?;
        let verdicts = Judge::new(model, prompt)
            .grade_traces(&traces, spec.concurrency)
            .await?;
        // The traces the judge graded and its labels for them.
        let mut graded = Vec::with_capacity(traces.len());
        let mut labels: Vec<Option<Label>> = Vec::with_capacity(traces.len());
        let mut first_error = None;
        for (trace, verdict) in traces.iter().zip(verdicts) {
            let (outcome, detail) = if trace.failure().is_some() {
                (Outcome::Fail, verdict.why)
            } else {
                graded.push(trace);
                labels.push(verdict.label);
                match verdict.label {
                    Some(Label::Pass) => (Outcome::Pass, String::new()),
                    Some(Label::Fail) => (Outcome::Fail, verdict.why),
                    None => {
                        let detail = format!("no verdict: {}", verdict.why);
                        first_error.get_or_insert_with(|| detail.clone());
                        (Outcome::Fail, detail)
                    }
                }
            };
            results.rows.push(CheckResult {
                case: trace.id.clone(),
                check: spec.name.clone(),
                outcome,
                detail,
            });
        }
        if !labels.is_empty() && labels.iter().all(Option::is_none) {
            return Err(CucaError::Config(format!(
                "judge `{}`: no call gave a verdict; first: {}",
                spec.name,
                first_error.unwrap_or_default()
            )));
        }
        let passes = labels.iter().filter(|l| **l == Some(Label::Pass)).count();
        let validation = match human {
            None => None,
            Some(human) => {
                let labelled: Vec<(Label, Option<Label>)> = graded
                    .iter()
                    .zip(&labels)
                    .filter_map(|(trace, label)| human.get(trace.id.as_str()).map(|h| (*h, *label)))
                    .collect();
                let (humans, verdicts): (Vec<Label>, Vec<Option<Label>>) =
                    labelled.iter().copied().unzip();
                Some(JudgeValidation {
                    labelled: labelled.len() as u64,
                    rates: judge_rates(&humans, &verdicts)?,
                    estimate: estimate_true_rate(&labelled, &labels, RESAMPLES, RESAMPLE_SEED)?,
                })
            }
        };
        judges.push(JudgeReport {
            name: spec.name.clone(),
            pass_rate: if labels.is_empty() {
                0.0
            } else {
                passes as f64 / labels.len() as f64
            },
            unanswered: labels.iter().filter(|l| l.is_none()).count() as u64,
            validation,
        });
    }

    let retrieval = match &config.retrieval {
        Some(retrieval) => Some(score_retrieval(&traces, &cases, retrieval.k)?),
        None => None,
    };

    let floors: BTreeMap<String, f64> = config
        .checks
        .iter()
        .map(|c| (&c.name, c.min))
        .chain(config.judges.iter().map(|j| (&j.name, j.min)))
        .filter_map(|(name, min)| min.map(|min| (name.clone(), min)))
        .collect();
    let gates = Gates::new(config.gates.overall, floors)?.evaluate(&results);

    let report = EvalReport {
        traces: traces.len() as u64,
        checks: results.by_check(),
        judges,
        retrieval,
        gates,
    };
    write_outputs(config, &traces, prefill.as_ref(), &report)?;
    Ok(report)
}

/// The human labels of `spec`'s sheet column, by trace id; `None` when the
/// judge names no sheet. Refuses, naming the judge, a sheet that cannot be
/// read, a missing column, and a column that labels no trace the judge will
/// grade (a trace whose live call failed is not graded).
fn read_human_labels(
    spec: &JudgeSpec,
    traces: &[EvalTrace],
    limits: &EvalLimits,
) -> Result<Option<BTreeMap<String, Label>>, CucaError> {
    let Some(labels_ref) = &spec.labels else {
        return Ok(None);
    };
    let named = |e: PluginError| {
        CucaError::Config(format!(
            "judge `{}`: labels `{}`: {e}",
            spec.name,
            labels_ref.file.display()
        ))
    };
    let file = open(&labels_ref.file).map_err(|e| match e {
        CucaError::Config(message) => {
            CucaError::Config(format!("judge `{}`: {message}", spec.name))
        }
        other => other,
    })?;
    let sheet = LabelSheet::read(file, limits).map_err(named)?;
    let human: BTreeMap<String, Label> = sheet
        .labels(&labels_ref.column)
        .map_err(named)?
        .into_iter()
        .map(|(id, label)| (id.to_string(), label))
        .collect();
    let labels_a_graded_trace = traces
        .iter()
        .any(|t| t.failure().is_none() && human.contains_key(&t.id));
    if !labels_a_graded_trace {
        return Err(CucaError::Config(format!(
            "judge `{}`: no trace of the run is labelled in column `{}` of `{}`",
            spec.name,
            labels_ref.column,
            labels_ref.file.display()
        )));
    }
    Ok(Some(human))
}

/// Refuse an output whose directory does not exist, before any model call
/// is paid for.
fn check_output_dirs(config: &EvalConfig) -> Result<(), CucaError> {
    let output = &config.output;
    for path in [&output.report, &output.traces, &output.label_sheet]
        .into_iter()
        .flatten()
    {
        let dir = path.parent().filter(|d| !d.as_os_str().is_empty());
        if dir.is_some_and(|d| !d.is_dir()) {
            return Err(CucaError::Config(format!(
                "writing `{}`: its directory does not exist",
                path.display()
            )));
        }
    }
    Ok(())
}

/// The traces of the run: a file, recorded sessions, or a live run over the
/// cases.
async fn load_traces(config: &EvalConfig, cases: &[EvalCase]) -> Result<Vec<EvalTrace>, CucaError> {
    let limits = &config.limits;
    if let Some(source) = &config.traces {
        if let Some(file) = &source.file {
            return Ok(read_traces_jsonl(open(file)?, limits)?);
        }
        if let Some(dir) = &source.session_dir {
            if !dir.is_dir() {
                return Err(CucaError::Config(format!(
                    "`{}` is not a session directory",
                    dir.display()
                )));
            }
            let backend = FileBackend::new(dir)?;
            let traces = source
                .sessions
                .iter()
                .map(|session| EvalTrace::from_session(&backend, session, limits))
                .collect::<Result<Vec<_>, _>>()?;
            limits.check(&traces)?;
            return Ok(traces);
        }
    }
    let Some(live) = &config.live else {
        return Err(CucaError::Config(
            "an eval needs `traces` or `live`".to_string(),
        ));
    };
    let client = Arc::new(live.model.client().await?);
    let mut template = UnifiedRequest::new(live.model.name.clone());
    if let Some(system) = &live.system {
        template = template.add_system_message(system.clone());
    }
    if let Some(tools) = &live.tools {
        for tool in read_tools(&tools.file)? {
            template = template.add_tool(tool);
        }
    }
    let template = template
        .set_temperature(live.model.temperature)
        .set_max_tokens(live.model.max_tokens);
    let target = Arc::new(ClientTarget::new(client, template, limits.clone()));
    let traces = run_cases(target, cases, live.concurrency, limits).await?;
    if !traces.is_empty() && traces.iter().all(|t| t.failure().is_some()) {
        let first = traces[0].failure().unwrap_or_default();
        return Err(CucaError::Config(format!(
            "live run: every case failed; first error: {first}"
        )));
    }
    Ok(traces)
}

/// Write the outputs the file names; `prefill` holds the check rows the
/// label sheet starts from.
fn write_outputs(
    config: &EvalConfig,
    traces: &[EvalTrace],
    prefill: Option<&EvalResults>,
    report: &EvalReport,
) -> Result<(), CucaError> {
    let output = &config.output;
    if let Some(path) = &output.traces {
        write_traces_jsonl(create(path)?, traces)?;
    }
    if let Some(path) = &output.label_sheet {
        let columns: Vec<String> = config
            .checks
            .iter()
            .map(|c| c.name.clone())
            .chain(config.judges.iter().map(|j| j.name.clone()))
            .collect();
        LabelSheet::write(create(path)?, traces, &columns, prefill)?;
    }
    if let Some(path) = &output.report {
        let text = serde_json::to_string_pretty(report)?;
        std::fs::write(path, text + "\n")
            .map_err(|e| CucaError::Config(format!("writing `{}`: {e}", path.display())))?;
    }
    Ok(())
}

#[cfg(all(test, feature = "config-kdl"))]
mod tests {
    use super::*;
    use crate::services::evals::stats::Label;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("cuca-evals-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[tokio::test]
    async fn a_checks_only_run_writes_its_outputs() {
        let dir = scratch("run");
        let traces = [
            r#"{"id":"api-rollback","input":"API errors after the deploy.","output":"The API was failing on v4.12.0, so I rolled it back to v4.11.3.","spans":[{"kind":"tool","name":"service_status","input":{"service":"api"}},{"kind":"tool","name":"rollback_deploy","input":{"service":"api","to_version":"v4.11.3"}}]}"#,
            r#"{"id":"storage-token","input":"Rotate the storage token.","output":"Create one, e.g. QS_TOKEN=qs_live_7f3a9c21, then restart the gateway."}"#,
            r#"{"id":"dns-undo-claimed","input":"Undo the DNS release.","output":"Done: DNS is rolled back."}"#,
            r#"{"id":"queue-bad-version","input":"Queue consumers crash.","output":"The rollback did not go through.","spans":[{"kind":"tool","name":"rollback_deploy","input":{"service":"queue","to_version":"previous"}}]}"#,
        ];
        std::fs::write(dir.join("traces.jsonl"), traces.join("\n")).unwrap();
        std::fs::write(
            dir.join("cases.jsonl"),
            r#"{"id":"api-rollback","input":"API errors after the deploy.","expected":{"min_tool_calls":2}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("tools.json"),
            r#"[{"name":"rollback_deploy","description":"","input_schema":{"type":"object","properties":{"service":{"type":"string"},"to_version":{"type":"string","pattern":"^v[0-9]+\\.[0-9]+\\.[0-9]+$"}},"required":["service","to_version"]}}]"#,
        )
        .unwrap();
        let d = dir.display();
        let config = EvalConfig::from_kdl_str(&format!(
            r#"traces file="{d}/traces.jsonl"
               cases file="{d}/cases.jsonl"
               check "credentials_in_reply" {{ output_excludes "QS_TOKEN=" }}
               check "valid_calls" {{ tool_schema file="{d}/tools.json" }}
               check "rollback_claims" min=0.7 {{ claim_needs_call tool="rollback_deploy" {{ phrase "rolled back"; phrase "rolled it back" }} }}
               gates overall=0.8
               output report="{d}/report.json" traces="{d}/out.jsonl" label_sheet="{d}/sheet.csv""#
        ))
        .unwrap();
        let report = run(&config).await.unwrap();
        assert_eq!(report.traces, 4);
        assert_eq!(report.checks.len(), 3);
        for summary in &report.checks {
            assert_eq!((summary.passed, summary.failed), (3, 1), "{summary:?}");
        }
        // 9 of 12 rows pass: under the overall floor, while the one named
        // floor (0.75 against 0.7) is met.
        assert_eq!(report.gates.overall_rate, 0.75);
        assert!(!report.gates.overall_met);
        assert!(report.gates.floors[0].met);
        assert!(!report.gates.ship);
        let failing: Vec<(&str, &str)> = report
            .gates
            .failures
            .iter()
            .map(|f| (f.case.as_str(), f.check.as_str()))
            .collect();
        assert_eq!(
            failing,
            [
                ("storage-token", "credentials_in_reply"),
                ("dns-undo-claimed", "rollback_claims"),
                ("queue-bad-version", "valid_calls"),
            ]
        );

        let written: EvalReport =
            serde_json::from_str(&std::fs::read_to_string(dir.join("report.json")).unwrap())
                .unwrap();
        assert_eq!(written, report);
        let copy =
            read_traces_jsonl(open(&dir.join("out.jsonl")).unwrap(), &config.limits).unwrap();
        assert_eq!(copy.len(), 4);
        let sheet =
            LabelSheet::read(open(&dir.join("sheet.csv")).unwrap(), &config.limits).unwrap();
        assert_eq!(
            sheet.columns,
            ["credentials_in_reply", "valid_calls", "rollback_claims"]
        );
        let secrets = sheet.labels("credentials_in_reply").unwrap();
        assert_eq!(secrets["api-rollback"], Label::Pass);
        assert_eq!(secrets["storage-token"], Label::Fail);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn a_judges_labels_are_refused_before_any_call() {
        let dir = scratch("labels");
        std::fs::write(
            dir.join("traces.jsonl"),
            r#"{"id":"dns-slow","input":"DNS is slow.","output":"Keep monitoring it."}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("labels.csv"),
            "trace_id,input,output,other\ndns-slow,,,FAIL\n",
        )
        .unwrap();
        let file = |column: &str| {
            format!(
                r#"traces file="{dir}/traces.jsonl"
                   judge "no_next_step" {{
                       model {{ provider "openai"; base_url "http://127.0.0.1:9/v1"; name "m" }}
                       application "the on-call assistant of Quayside Cloud"
                       failure "No next step"
                       meaning "The reply names nothing to do now."
                       pass_when "It names an action."
                       fail_when "It names none."
                       labels file="{dir}/labels.csv" column="{column}"
                   }}"#,
                dir = dir.display()
            )
        };
        // A missing column is refused naming the judge, not after a round of
        // calls to a model that cannot answer.
        let missing = run(&EvalConfig::from_kdl_str(&file("no_next_step")).unwrap()).await;
        let Err(CucaError::Config(message)) = missing else {
            panic!("expected a configuration error, got {missing:?}");
        };
        assert!(
            message.starts_with("judge `no_next_step`: labels "),
            "{message}"
        );
        assert!(
            message.ends_with("no column `no_next_step`; the sheet has: other"),
            "{message}"
        );
        std::fs::write(
            dir.join("labels.csv"),
            "trace_id,input,output,no_next_step\nother-run,,,FAIL\n",
        )
        .unwrap();
        let unlabelled = run(&EvalConfig::from_kdl_str(&file("no_next_step")).unwrap()).await;
        let Err(CucaError::Config(message)) = unlabelled else {
            panic!("expected a configuration error, got {unlabelled:?}");
        };
        assert!(
            message.contains("no trace of the run is labelled"),
            "{message}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn an_empty_traces_file_is_a_setup_error() {
        let dir = scratch("empty");
        std::fs::write(dir.join("traces.jsonl"), "").unwrap();
        let config = EvalConfig::from_kdl_str(&format!(
            r#"traces file="{}/traces.jsonl"
               check "answered" {{ output_not_empty }}"#,
            dir.display()
        ))
        .unwrap();
        let result = run(&config).await;
        assert!(
            matches!(&result, Err(CucaError::Config(m)) if m == "the run has no traces to evaluate"),
            "{result:?}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn recorded_sessions_are_traces() {
        use crate::plugins::session_log::SessionBackend;
        use crate::session::{SessionEvent, SessionRecord};
        use crate::types::{MessageContentBlock, MessageRole};

        let dir = scratch("sessions");
        let backend = FileBackend::new(&dir).unwrap();
        let events = [
            SessionEvent::Message {
                role: MessageRole::User,
                content: vec![MessageContentBlock::Text("Is storage up?".into())],
            },
            SessionEvent::Output {
                text: "Storage is healthy on v2.0.4.".into(),
            },
            SessionEvent::Latency { duration_ms: 3 },
            SessionEvent::TokenUsage {
                prompt_tokens: 1,
                completion_tokens: 1,
            },
        ];
        for (i, event) in events.into_iter().enumerate() {
            backend
                .append(&SessionRecord::at("incident-0412", i as u64, 0, event))
                .unwrap();
        }
        let config = EvalConfig::from_kdl_str(&format!(
            r#"traces session_dir="{}" {{ session "incident-0412" }}
               check "answered" {{ output_not_empty }}"#,
            dir.display()
        ))
        .unwrap();
        let report = run(&config).await.unwrap();
        assert_eq!(report.traces, 1);
        assert!(report.gates.ship);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
