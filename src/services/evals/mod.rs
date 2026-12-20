//! Evaluation of applications built on cuca (`service-evals`).
//!
//! An eval reads **traces** (what one run of the application received, called
//! and answered), runs **checks** over them, measures how far an **LLM judge**
//! can be trusted, and decides through **gates** whether a build ships. It
//! serves two audiences: cuca's own tests, and a developer testing the agent
//! or retrieval pipeline they built on the library. An explicit-call service,
//! never a [`CucaPlugin`](crate::plugin::CucaPlugin) ([`crate::services`] owns
//! that contract): it drives runs and reads recordings rather than observing
//! a live pipeline.
//!
//! # Entry points, in call order
//!
//! 1. Build or load traces: [`EvalTrace::new`] plus [`EvalTrace::push_span`]
//!    from an agent loop, [`EvalTrace::from_response`] from one client call,
//!    [`EvalTrace::from_session`] from a session-log recording,
//!    [`files::read_traces_jsonl`] from a file, or [`run_cases`] over an
//!    [`EvalTarget`] (a [`ClientTarget`], or the developer's own loop).
//! 2. [`CheckSet::run`] over the traces and their [`EvalCase`]s: built-in
//!    checks ([`BuiltinCheck`]) and closures ([`check_fn`]) give an
//!    [`EvalResults`] table; [`EvalResults::by_check`] adds Wilson intervals
//!    and [`EvalResults::compare`] McNemar's test between two runs
//!    ([`stats`]).
//! 3. [`Judge`] with a [`JudgeRubric`] for what code cannot check, measured
//!    against people's labels with [`judge_rates`], and its pass rate on a
//!    run turned into an estimate of the true one with [`rogan_gladen`] and
//!    [`estimate_true_rate`]; [`PairwiseJudge::swap_test`] for position bias
//!    and [`Groundedness`] for answers against their sources.
//!    [`files::LabelSheet`] is the CSV round trip with the people who label.
//! 4. [`retrieval::score_retrieval`] for the ranking a retriever produced.
//! 5. [`Gates::evaluate`] for the ship decision ([`GateReport::ship`]).
//!
//! [`EvalConfig`] and [`run`] do all of it from a KDL file; the `cuca eval`
//! subcommand is that pair.
//!
//! # Plugin-tier edge
//!
//! `service-evals = ["plugin-session-log", ...]`. [`EvalTrace::from_session`]
//! reads a recording through [`SessionBackend`](crate::SessionBackend), the
//! whole surface it needs; the session-log module stays ignorant that evals
//! exist.
//!
//! # Runtime
//!
//! The model calls ([`Judge::grade_traces`], [`PairwiseJudge::swap_test`],
//! [`run_cases`]) spawn onto the current Tokio runtime, at most
//! `max_concurrency` (1 to 64) at once, so they need one.
//!
//! # Bounds
//!
//! Every bound refuses at the cap rather than truncating: a shortened trace
//! or a dropped case is a wrong eval.
//!
//! | What | Bound |
//! |---|---|
//! | traces, cases and label-sheet rows per run | [`EvalLimits::max_traces`] (10,000) |
//! | spans per trace | [`EvalLimits::max_spans`] (1,024) |
//! | result rows | traces × (checks + judges) |
//! | bootstrap resamples | at most 100,000 |
//! | concurrent model calls | 1 to 64 |
//!
//! Reasoning blocks are not part of a trace: [`EvalTrace::from_records`]
//! leaves `Reasoning` records out.

mod check;
mod config;
pub mod files;
mod gate;
mod judge;
pub mod retrieval;
mod run;
pub mod stats;
mod target;
mod trace;

pub use self::check::{
    BuiltinCheck, Check, CheckResult, CheckSet, CheckSummary, EvalCase, EvalResults, Expected,
    Finding, FnCheck, Outcome, check_fn, path_efficiency,
};
pub use self::config::{
    CheckKind, CheckSpec, EvalConfig, FileRef, GatesConfig, JudgeSpec, LabelsRef, LiveConfig,
    ModelTargetConfig, OutputConfig, RetrievalConfig, ShotSpec, TracesConfig,
};
pub use self::files::{Agreement, LabelSheet};
pub use self::gate::{Floor, GateReport, Gates};
pub use self::judge::{
    ClientJudge, Groundedness, GroundednessReport, Judge, JudgeModel, JudgeRates, JudgeRubric,
    Matchup, OrderReport, OrderTrial, PairwiseJudge, Preference, Shot, Statement, TrueRateEstimate,
    Verdict, estimate_true_rate, judge_rates, rogan_gladen,
};
pub use self::retrieval::RetrievalScores;
pub use self::run::{EvalReport, JudgeReport, JudgeValidation, run};
pub use self::stats::{Label, McNemar};
pub use self::target::{ClientTarget, EvalTarget, run_cases};
pub use self::trace::{EvalLimits, EvalTrace, Span, SpanKind};
