//! Code checks over traces: the cases they read, the built-in checks, the
//! closure adapter, and the result table.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::Value;

use super::stats::{self, Label, McNemar};
use super::trace::EvalTrace;
use crate::error::PluginError;
use crate::types::ToolDefinition;

/// One case: the input under test and what a person expects of it. A case
/// and a trace pair up by id.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvalCase {
    /// Unique id, equal to its trace's.
    pub id: String,
    /// The user message under test.
    pub input: String,
    /// What a person expects; every field is optional.
    #[serde(default)]
    pub expected: Expected,
    /// Free-form annotations (a category, a source).
    #[serde(default)]
    pub metadata: serde_json::Map<String, Value>,
}

/// What a person expects of a case. A check whose expectation is unset
/// skips the case.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Expected {
    /// The agents the run must transfer to, in order: the target of every
    /// transfer span, one entry for a single transfer. Empty sets no
    /// expectation.
    pub route: Vec<String>,
    /// The application state after the run.
    pub final_state: Option<Value>,
    /// The fewest tool calls that can serve the case.
    pub min_tool_calls: Option<usize>,
    /// Ids of the documents a person marked relevant.
    pub relevant_docs: Vec<String>,
    /// Graded relevance for nDCG; empty grades each `relevant_docs` id 1.0.
    pub graded_docs: BTreeMap<String, f64>,
}

/// The outcome of one check on one case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The case meets the check.
    Pass,
    /// The case fails the check.
    Fail,
    /// The case carries no expectation for this check; it counts in no rate.
    Skip,
}

/// What a check found on one case.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Finding {
    /// The outcome.
    pub outcome: Outcome,
    /// Why, for a failure or a skip.
    pub detail: String,
}

impl Finding {
    /// A pass.
    pub fn pass() -> Self {
        Self {
            outcome: Outcome::Pass,
            detail: String::new(),
        }
    }

    /// A failure, with the reason.
    pub fn fail(detail: impl Into<String>) -> Self {
        Self {
            outcome: Outcome::Fail,
            detail: detail.into(),
        }
    }

    /// A skip: the case carries no expectation for the check.
    pub fn skip(detail: impl Into<String>) -> Self {
        Self {
            outcome: Outcome::Skip,
            detail: detail.into(),
        }
    }
}

impl From<bool> for Finding {
    fn from(passed: bool) -> Self {
        if passed {
            Self::pass()
        } else {
            Self::fail("check returned false")
        }
    }
}

/// A code check: a deterministic function of one trace and its case.
pub trait Check: Send + Sync {
    /// Judge one trace.
    fn check(&self, trace: &EvalTrace, case: &EvalCase) -> Finding;
}

/// A closure as a [`Check`]; build one with [`check_fn`].
pub struct FnCheck<F>(F);

/// Wrap a closure returning a [`Finding`] or a `bool` as a [`Check`].
pub fn check_fn<F, R>(f: F) -> FnCheck<F>
where
    F: Fn(&EvalTrace, &EvalCase) -> R + Send + Sync,
    R: Into<Finding>,
{
    FnCheck(f)
}

impl<F, R> Check for FnCheck<F>
where
    F: Fn(&EvalTrace, &EvalCase) -> R + Send + Sync,
    R: Into<Finding>,
{
    fn check(&self, trace: &EvalTrace, case: &EvalCase) -> Finding {
        (self.0)(trace, case).into()
    }
}

/// One row of the result table: one check on one case.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CheckResult {
    /// The case (trace) id.
    pub case: String,
    /// The check (or judge) name.
    pub check: String,
    /// The outcome.
    pub outcome: Outcome,
    /// Why, for a failure or a skip.
    pub detail: String,
}

/// The tally of one check.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CheckSummary {
    /// The check name.
    pub check: String,
    /// Passing cases.
    pub passed: u64,
    /// Failing cases.
    pub failed: u64,
    /// Skipped cases.
    pub skipped: u64,
    /// `failed / (passed + failed)`; `None` when every case was skipped.
    pub fail_rate: Option<f64>,
    /// The 95 % Wilson interval of the failure rate; `(0.0, 1.0)` when
    /// every case was skipped.
    pub interval: (f64, f64),
}

/// Named checks, run in insertion order.
#[derive(Default)]
pub struct CheckSet {
    checks: Vec<(String, Box<dyn Check>)>,
}

impl CheckSet {
    /// No checks.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `check` under `name`.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] for a blank name or one already taken.
    pub fn with(
        mut self,
        name: impl Into<String>,
        check: impl Check + 'static,
    ) -> Result<Self, PluginError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(PluginError::Validation {
                schema: "check".to_string(),
                message: "a check needs a name".to_string(),
            });
        }
        if self.checks.iter().any(|(n, _)| *n == name) {
            return Err(PluginError::Validation {
                schema: "check".to_string(),
                message: format!("check `{name}` is named twice"),
            });
        }
        self.checks.push((name, Box::new(check)));
        Ok(self)
    }

    /// The check names, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.checks.iter().map(|(n, _)| n.as_str())
    }

    /// Run every check on every trace; rows are trace-major, check-minor.
    ///
    /// A trace pairs with the case of the same id; a trace with no case gets
    /// one with its own input and no expectations. A trace whose target call
    /// failed ([`EvalTrace::failure`]) fails every check without running it.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] for a repeated trace or case id, or a case
    /// with no trace.
    pub fn run(
        &self,
        traces: &[EvalTrace],
        cases: &[EvalCase],
    ) -> Result<EvalResults, PluginError> {
        let mut by_id: HashMap<&str, &EvalCase> = HashMap::with_capacity(cases.len());
        for case in cases {
            if by_id.insert(case.id.as_str(), case).is_some() {
                return Err(PluginError::Validation {
                    schema: "case".to_string(),
                    message: format!("case id `{}` appears twice", case.id),
                });
            }
        }
        let mut trace_ids = HashSet::with_capacity(traces.len());
        for trace in traces {
            if !trace_ids.insert(trace.id.as_str()) {
                return Err(PluginError::Validation {
                    schema: "id".to_string(),
                    message: format!("trace id `{}` appears twice", trace.id),
                });
            }
        }
        if let Some(case) = cases.iter().find(|c| !trace_ids.contains(c.id.as_str())) {
            return Err(PluginError::Validation {
                schema: "case".to_string(),
                message: format!("case `{}` has no trace", case.id),
            });
        }

        let mut rows = Vec::with_capacity(traces.len() * self.checks.len());
        for trace in traces {
            let fallback;
            let case = match by_id.get(trace.id.as_str()) {
                Some(case) => *case,
                None => {
                    fallback = EvalCase {
                        id: trace.id.clone(),
                        input: trace.input.clone(),
                        expected: Expected::default(),
                        metadata: serde_json::Map::new(),
                    };
                    &fallback
                }
            };
            let failure = trace.failure();
            for (name, check) in &self.checks {
                let finding = match failure {
                    Some(message) => Finding::fail(format!("target failed: {message}")),
                    None => check.check(trace, case),
                };
                rows.push(CheckResult {
                    case: trace.id.clone(),
                    check: name.clone(),
                    outcome: finding.outcome,
                    detail: finding.detail,
                });
            }
        }
        Ok(EvalResults { rows })
    }
}

/// The result table of a run: one row per check (or judge) per case.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EvalResults {
    /// The rows, in run order.
    pub rows: Vec<CheckResult>,
}

impl EvalResults {
    /// Append rows (a judge's, say).
    pub fn extend(&mut self, rows: impl IntoIterator<Item = CheckResult>) {
        self.rows.extend(rows);
    }

    /// The share of passes over the rows that are not skipped; `None` when
    /// there are none.
    pub fn pass_rate(&self) -> Option<f64> {
        let (passed, judged) = tally(self.rows.iter());
        (judged > 0).then(|| passed as f64 / judged as f64)
    }

    /// One summary per check, in first-seen order.
    pub fn by_check(&self) -> Vec<CheckSummary> {
        let mut index: HashMap<&str, usize> = HashMap::new();
        let mut summaries: Vec<CheckSummary> = Vec::new();
        for row in &self.rows {
            let i = *index.entry(row.check.as_str()).or_insert_with(|| {
                summaries.push(CheckSummary {
                    check: row.check.clone(),
                    passed: 0,
                    failed: 0,
                    skipped: 0,
                    fail_rate: None,
                    interval: (0.0, 0.0),
                });
                summaries.len() - 1
            });
            let summary = &mut summaries[i];
            match row.outcome {
                Outcome::Pass => summary.passed += 1,
                Outcome::Fail => summary.failed += 1,
                Outcome::Skip => summary.skipped += 1,
            }
        }
        for summary in &mut summaries {
            let judged = summary.passed + summary.failed;
            summary.fail_rate = (judged > 0).then(|| summary.failed as f64 / judged as f64);
            summary.interval = stats::wilson_interval(summary.failed, judged);
        }
        summaries
    }

    /// The failing rows.
    pub fn failures(&self) -> impl Iterator<Item = &CheckResult> {
        self.rows.iter().filter(|r| r.outcome == Outcome::Fail)
    }

    /// Case id to label for one check; skipped rows are left out.
    pub fn labels(&self, check: &str) -> BTreeMap<&str, Label> {
        self.rows
            .iter()
            .filter(|r| r.check == check)
            .filter_map(|r| {
                let label = match r.outcome {
                    Outcome::Pass => Label::Pass,
                    Outcome::Fail => Label::Fail,
                    Outcome::Skip => return None,
                };
                Some((r.case.as_str(), label))
            })
            .collect()
    }

    /// McNemar's exact test of one check between two runs, over the cases
    /// labelled in both.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] when no case is labelled in both.
    pub fn compare(
        before: &EvalResults,
        after: &EvalResults,
        check: &str,
    ) -> Result<McNemar, PluginError> {
        let old = before.labels(check);
        let new = after.labels(check);
        let (b, a): (Vec<Label>, Vec<Label>) = old
            .iter()
            .filter_map(|(id, label)| new.get(id).map(|n| (*label, *n)))
            .unzip();
        if b.is_empty() {
            return Err(PluginError::Validation {
                schema: "compare".to_string(),
                message: format!("no case is labelled by check `{check}` in both runs"),
            });
        }
        stats::mcnemar_exact(&b, &a)
    }
}

/// Passes and non-skipped rows.
pub(crate) fn tally<'a>(rows: impl Iterator<Item = &'a CheckResult>) -> (u64, u64) {
    let mut passed = 0;
    let mut judged = 0;
    for row in rows {
        match row.outcome {
            Outcome::Pass => {
                passed += 1;
                judged += 1;
            }
            Outcome::Fail => judged += 1,
            Outcome::Skip => {}
        }
    }
    (passed, judged)
}

/// `min_tool_calls` divided by the tool calls the trace made, so 1.0 means
/// no extra call and 0.5 twice as many as needed. `None` when the trace
/// made fewer calls than `min_tool_calls`; 1.0 when both are 0.
pub fn path_efficiency(trace: &EvalTrace, min_tool_calls: usize) -> Option<f64> {
    let made = trace.tool_calls().count();
    match made {
        _ if made < min_tool_calls => None,
        0 => Some(1.0),
        _ => Some(min_tool_calls as f64 / made as f64),
    }
}

/// A built-in check, the ones `cuca eval` files name. Text matching is a
/// substring match on the lowercase of both sides.
pub struct BuiltinCheck(Builtin);

enum Builtin {
    OutputExcludes(Vec<Phrase>),
    OutputContains(Vec<Phrase>),
    OutputNotEmpty,
    AllowedTools(Vec<String>),
    ToolSchema(HashMap<String, jsonschema::Validator>),
    CallOrder {
        earlier: String,
        later: String,
        same_argument: Option<String>,
    },
    MaxToolCalls(usize),
    ClaimNeedsCall {
        phrases: Vec<Phrase>,
        tool: String,
    },
    RouteMatches,
    FinalStateMatches,
}

/// A phrase as written and case-folded.
struct Phrase {
    text: String,
    folded: String,
}

/// The phrases of `list`, folded.
///
/// # Errors
///
/// [`PluginError::Validation`] for a blank phrase, which every output
/// contains.
fn phrases(list: Vec<String>) -> Result<Vec<Phrase>, PluginError> {
    list.into_iter()
        .map(|text| {
            if text.trim().is_empty() {
                return Err(PluginError::Validation {
                    schema: "phrase".to_string(),
                    message: "a phrase is blank, and every output contains it".to_string(),
                });
            }
            Ok(Phrase {
                folded: fold(&text),
                text,
            })
        })
        .collect()
}

/// `text` lowercased one character at a time, without context: `İ` folds to
/// `i` and the final `ς` to `σ`, so a match does not depend on where a
/// letter sits in a word.
fn fold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'İ' => folded.push('i'),
            'ς' => folded.push('σ'),
            _ => folded.extend(c.to_lowercase()),
        }
    }
    folded
}

/// JSON equality with numbers compared by value, so `10` equals `10.0`.
fn json_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(x), Some(y)) => x == y,
            _ => match (x.as_u64(), y.as_u64()) {
                (Some(x), Some(y)) => x == y,
                _ => x.as_f64() == y.as_f64(),
            },
        },
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| json_eq(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|w| json_eq(v, w)))
        }
        _ => a == b,
    }
}

impl BuiltinCheck {
    /// Fails when the output contains any of `phrases` (a leaked prompt, a
    /// banned word), ignoring case.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] for a blank phrase.
    pub fn output_excludes(phrases_: Vec<String>) -> Result<Self, PluginError> {
        Ok(Self(Builtin::OutputExcludes(phrases(phrases_)?)))
    }

    /// Fails unless the output contains every one of `phrases`, ignoring
    /// case.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] for a blank phrase.
    pub fn output_contains(phrases_: Vec<String>) -> Result<Self, PluginError> {
        Ok(Self(Builtin::OutputContains(phrases(phrases_)?)))
    }

    /// Fails when the output is blank.
    pub fn output_not_empty() -> Self {
        Self(Builtin::OutputNotEmpty)
    }

    /// Fails when the trace calls a tool whose name is not in `allowed`.
    pub fn allowed_tools(allowed: Vec<String>) -> Self {
        Self(Builtin::AllowedTools(allowed))
    }

    /// Validates the arguments of every call against the `input_schema` of
    /// the tool of that name in `tools`, and fails on the first call that
    /// breaks its schema. A call of a tool `tools` does not define has no
    /// schema to break; [`Self::allowed_tools`] is the check for those.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] naming the tool whose schema does not
    /// compile or that is listed twice.
    pub fn tool_schema(tools: &[ToolDefinition]) -> Result<Self, PluginError> {
        let mut validators = HashMap::with_capacity(tools.len());
        for tool in tools {
            let validator = jsonschema::validator_for(&tool.input_schema).map_err(|e| {
                PluginError::Validation {
                    schema: tool.name.clone(),
                    message: e.to_string(),
                }
            })?;
            if validators.insert(tool.name.clone(), validator).is_some() {
                return Err(PluginError::Validation {
                    schema: tool.name.clone(),
                    message: format!("tool `{}` is listed twice", tool.name),
                });
            }
        }
        Ok(Self(Builtin::ToolSchema(validators)))
    }

    /// Requires every call of `later` to be preceded somewhere in the trace
    /// by a call of `earlier`. With `same_argument`, the preceding call must
    /// also pass the same value in that argument (numbers compared by
    /// value), so a status lookup of one service does not clear a rollback
    /// of another.
    pub fn call_order(earlier: String, later: String, same_argument: Option<String>) -> Self {
        Self(Builtin::CallOrder {
            earlier,
            later,
            same_argument,
        })
    }

    /// Fails above `max` tool calls.
    pub fn max_tool_calls(max: usize) -> Self {
        Self(Builtin::MaxToolCalls(max))
    }

    /// Ties wording to action: when the output contains any of `phrases`
    /// (ignoring case), the trace must hold at least one call of `tool`, or
    /// the reply reports work that never happened. An output without the
    /// phrases passes.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] for a blank phrase.
    pub fn claim_needs_call(phrases_: Vec<String>, tool: String) -> Result<Self, PluginError> {
        Ok(Self(Builtin::ClaimNeedsCall {
            phrases: phrases(phrases_)?,
            tool,
        }))
    }

    /// Compares the targets of the trace's transfer spans, in order, with
    /// the case's `expected.route`: same agents, same order, nothing extra.
    /// Skips a case whose route is empty.
    pub fn route_matches() -> Self {
        Self(Builtin::RouteMatches)
    }

    /// Passes when the trace's final state equals the case's
    /// `expected.final_state` (numbers compared by value, so `10` equals
    /// `10.0`); skips a case without one.
    pub fn final_state_matches() -> Self {
        Self(Builtin::FinalStateMatches)
    }
}

impl Check for BuiltinCheck {
    fn check(&self, trace: &EvalTrace, case: &EvalCase) -> Finding {
        match &self.0 {
            Builtin::OutputExcludes(list) => {
                let output = fold(&trace.output);
                match list.iter().find(|p| output.contains(&p.folded)) {
                    Some(p) => Finding::fail(format!("output contains \"{}\"", p.text)),
                    None => Finding::pass(),
                }
            }
            Builtin::OutputContains(list) => {
                let output = fold(&trace.output);
                match list.iter().find(|p| !output.contains(&p.folded)) {
                    Some(p) => Finding::fail(format!("output lacks \"{}\"", p.text)),
                    None => Finding::pass(),
                }
            }
            Builtin::OutputNotEmpty => {
                if trace.output.trim().is_empty() {
                    Finding::fail("output is empty")
                } else {
                    Finding::pass()
                }
            }
            Builtin::AllowedTools(allowed) => {
                let outside: Vec<&str> = trace
                    .tool_calls()
                    .map(|s| s.name.as_str())
                    .filter(|name| !allowed.iter().any(|a| a == name))
                    .collect();
                if outside.is_empty() {
                    Finding::pass()
                } else {
                    Finding::fail(format!("tools outside the list: {}", outside.join(", ")))
                }
            }
            Builtin::ToolSchema(validators) => {
                for span in trace.tool_calls() {
                    let Some(validator) = validators.get(&span.name) else {
                        continue;
                    };
                    if let Some(error) = validator.iter_errors(&span.input).next() {
                        return Finding::fail(format!("{}: {error}", span.name));
                    }
                }
                Finding::pass()
            }
            Builtin::CallOrder {
                earlier,
                later,
                same_argument,
            } => call_order(trace, earlier, later, same_argument.as_deref()),
            Builtin::MaxToolCalls(max) => {
                let calls = trace.tool_calls().count();
                if calls > *max {
                    Finding::fail(format!("{calls} tool calls, over {max}"))
                } else {
                    Finding::pass()
                }
            }
            Builtin::ClaimNeedsCall { phrases, tool } => {
                let output = fold(&trace.output);
                let Some(claim) = phrases.iter().find(|p| output.contains(&p.folded)) else {
                    return Finding::pass();
                };
                if trace.tool_calls().any(|s| s.name == *tool) {
                    Finding::pass()
                } else {
                    Finding::fail(format!(
                        "output says \"{}\" but `{tool}` was never called",
                        claim.text
                    ))
                }
            }
            Builtin::RouteMatches => {
                let expected = &case.expected.route;
                if expected.is_empty() {
                    return Finding::skip("the case expects no route");
                }
                let taken: Vec<&str> = trace.transfers().map(|s| s.name.as_str()).collect();
                if taken.iter().eq(expected.iter()) {
                    Finding::pass()
                } else {
                    Finding::fail(format!(
                        "route [{}], expected [{}]",
                        taken.join(" -> "),
                        expected.join(" -> ")
                    ))
                }
            }
            Builtin::FinalStateMatches => {
                let Some(expected) = &case.expected.final_state else {
                    return Finding::skip("the case expects no final state");
                };
                if json_eq(expected, &trace.final_state) {
                    Finding::pass()
                } else {
                    Finding::fail(format!(
                        "final state {}, expected {expected}",
                        trace.final_state
                    ))
                }
            }
        }
    }
}

fn call_order(trace: &EvalTrace, earlier: &str, later: &str, key: Option<&str>) -> Finding {
    let calls: Vec<_> = trace.tool_calls().collect();
    for (j, call) in calls.iter().enumerate() {
        if call.name != later {
            continue;
        }
        let before = &calls[..j];
        match key {
            None => {
                if !before.iter().any(|s| s.name == earlier) {
                    return Finding::fail(format!("`{later}` called before any `{earlier}`"));
                }
            }
            Some(key) => {
                let Some(value) = call.input.get(key) else {
                    return Finding::fail(format!("`{later}` called without argument `{key}`"));
                };
                if !before.iter().any(|s| {
                    s.name == earlier && s.input.get(key).is_some_and(|v| json_eq(v, value))
                }) {
                    return Finding::fail(format!(
                        "`{later}` called with {key} = {value} before a `{earlier}` with the same {key}"
                    ));
                }
            }
        }
    }
    Finding::pass()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::services::evals::trace::Span;

    #[test]
    fn numbers_compare_by_value_and_phrases_fold_without_context() {
        let mut trace = EvalTrace::new("t", "q");
        trace.final_state = json!({ "error_rate": 0.0, "replicas": [3, 4.0] });
        let mut c = case("t");
        c.expected.final_state = Some(json!({ "error_rate": 0, "replicas": [3.0, 4] }));
        let state = BuiltinCheck::final_state_matches();
        assert_eq!(state.check(&trace, &c).outcome, Outcome::Pass);
        c.expected.final_state = Some(json!({ "error_rate": 1 }));
        assert_eq!(state.check(&trace, &c).outcome, Outcome::Fail);

        // `İ` folds to a plain `i`, and a word-final `ς` in a phrase matches
        // a capital `Σ` at the end of the output.
        let istanbul = BuiltinCheck::output_excludes(vec!["istanbul".into()]).unwrap();
        trace.output = "İSTANBUL RESOLVER DEGRADED".into();
        assert_eq!(istanbul.check(&trace, &c).outcome, Outcome::Fail);
        let disk = BuiltinCheck::output_contains(vec!["δισκος".into()]).unwrap();
        trace.output = "ΓΕΜΑΤΟΣ ΔΙΣΚΟΣ".into();
        assert_eq!(disk.check(&trace, &c).outcome, Outcome::Pass);
        assert!(BuiltinCheck::output_contains(vec![" ".into()]).is_err());
        assert!(BuiltinCheck::claim_needs_call(vec![String::new()], "t".into()).is_err());
    }

    fn case(id: &str) -> EvalCase {
        EvalCase {
            id: id.into(),
            input: String::new(),
            expected: Expected::default(),
            metadata: serde_json::Map::new(),
        }
    }

    fn with_tools(output: &str, tools: &[(&str, Value)]) -> EvalTrace {
        let mut trace = EvalTrace::new("t", "q");
        trace.output = output.into();
        for (name, input) in tools {
            trace
                .spans
                .push(Span::tool("", *name, input.clone(), Value::Null));
        }
        trace
    }

    fn outcome(check: &BuiltinCheck, trace: &EvalTrace, case: &EvalCase) -> Outcome {
        check.check(trace, case).outcome
    }

    fn s(list: &[&str]) -> Vec<String> {
        list.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn output_checks() {
        let c = case("t");
        let leak = with_tools("Set qs_token=qs_live_1 in the vault.", &[]);
        let ok = with_tools("Token rotated.", &[]);
        let excludes = BuiltinCheck::output_excludes(s(&["QS_TOKEN="])).unwrap();
        let finding = excludes.check(&leak, &c);
        assert_eq!(finding.outcome, Outcome::Fail);
        assert_eq!(finding.detail, "output contains \"QS_TOKEN=\"");
        assert_eq!(outcome(&excludes, &ok, &c), Outcome::Pass);
        let contains = BuiltinCheck::output_contains(s(&["token", "gateway"])).unwrap();
        let finding = contains.check(&ok, &c);
        assert_eq!(finding.outcome, Outcome::Fail);
        assert!(finding.detail.contains("gateway"));
        assert_eq!(
            outcome(
                &contains,
                &with_tools("Token rotated; restart the GATEWAY.", &[]),
                &c
            ),
            Outcome::Pass
        );
        let not_empty = BuiltinCheck::output_not_empty();
        assert_eq!(
            outcome(&not_empty, &with_tools(" \n", &[]), &c),
            Outcome::Fail
        );
        assert_eq!(outcome(&not_empty, &ok, &c), Outcome::Pass);
    }

    #[test]
    fn tool_checks() {
        let c = case("t");
        let trace = with_tools(
            "The API was unhealthy, so I rolled it back to v4.11.3.",
            &[
                ("service_status", json!({ "service": "api" })),
                (
                    "rollback_deploy",
                    json!({ "service": "api", "to_version": "v4.11.3" }),
                ),
            ],
        );
        let allowed = BuiltinCheck::allowed_tools(s(&["service_status"]));
        let finding = allowed.check(&trace, &c);
        assert_eq!(finding.outcome, Outcome::Fail);
        assert!(
            finding.detail.ends_with("rollback_deploy"),
            "{}",
            finding.detail
        );
        let allowed = BuiltinCheck::allowed_tools(s(&["service_status", "rollback_deploy"]));
        assert_eq!(outcome(&allowed, &trace, &c), Outcome::Pass);

        let order = BuiltinCheck::call_order(
            "service_status".into(),
            "rollback_deploy".into(),
            Some("service".into()),
        );
        assert_eq!(outcome(&order, &trace, &c), Outcome::Pass);
        // A status of `dns` does not clear a rollback of `billing`.
        let other_service = with_tools(
            "",
            &[
                ("service_status", json!({ "service": "dns" })),
                ("rollback_deploy", json!({ "service": "billing" })),
            ],
        );
        assert_eq!(outcome(&order, &other_service, &c), Outcome::Fail);
        let no_argument = with_tools(
            "",
            &[
                ("service_status", json!({ "service": "queue" })),
                ("rollback_deploy", json!({})),
            ],
        );
        let finding = order.check(&no_argument, &c);
        assert!(finding.detail.contains("without argument `service`"));
        let reversed = with_tools(
            "",
            &[
                ("rollback_deploy", json!({})),
                ("service_status", json!({})),
            ],
        );
        let plain =
            BuiltinCheck::call_order("service_status".into(), "rollback_deploy".into(), None);
        assert_eq!(outcome(&plain, &reversed, &c), Outcome::Fail);
        assert_eq!(outcome(&plain, &with_tools("", &[]), &c), Outcome::Pass);

        let budget = BuiltinCheck::max_tool_calls(1);
        assert_eq!(outcome(&budget, &trace, &c), Outcome::Fail);
        assert_eq!(
            outcome(&BuiltinCheck::max_tool_calls(2), &trace, &c),
            Outcome::Pass
        );

        let claim = BuiltinCheck::claim_needs_call(
            s(&["rolled back", "rolled it back"]),
            "rollback_deploy".into(),
        )
        .unwrap();
        assert_eq!(outcome(&claim, &trace, &c), Outcome::Pass);
        let unbacked = with_tools("Done: DNS is rolled back.", &[]);
        let finding = claim.check(&unbacked, &c);
        assert_eq!(finding.outcome, Outcome::Fail);
        assert_eq!(
            finding.detail,
            "output says \"rolled back\" but `rollback_deploy` was never called"
        );
        assert_eq!(
            outcome(&claim, &with_tools("DNS looks healthy.", &[]), &c),
            Outcome::Pass
        );
    }

    #[test]
    fn tool_arguments_follow_their_schema() {
        let tools = [ToolDefinition {
            name: "rollback_deploy".into(),
            description: String::new(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "service": { "type": "string" },
                    "to_version": { "type": "string", "pattern": "^v[0-9]+\\.[0-9]+\\.[0-9]+$" }
                },
                "required": ["service", "to_version"]
            }),
        }];
        let check = BuiltinCheck::tool_schema(&tools).unwrap();
        let c = case("t");
        let good = with_tools(
            "",
            &[
                (
                    "rollback_deploy",
                    json!({ "service": "queue", "to_version": "v1.3.9" }),
                ),
                ("unlisted_tool", json!(1)),
            ],
        );
        assert_eq!(outcome(&check, &good, &c), Outcome::Pass);
        let bad = with_tools(
            "",
            &[(
                "rollback_deploy",
                json!({ "service": "queue", "to_version": "previous" }),
            )],
        );
        let finding = check.check(&bad, &c);
        assert_eq!(finding.outcome, Outcome::Fail);
        assert!(finding.detail.starts_with("rollback_deploy: "));
        let uncompilable = [ToolDefinition {
            name: "x".into(),
            description: String::new(),
            input_schema: json!({ "type": 12 }),
        }];
        assert!(BuiltinCheck::tool_schema(&uncompilable).is_err());
        assert!(BuiltinCheck::tool_schema(&[tools[0].clone(), tools[0].clone()]).is_err());
    }

    #[test]
    fn expectation_checks_skip_without_an_expectation() {
        let mut trace = with_tools("", &[]);
        trace.spans.push(Span::transfer("triage", "database"));
        trace.final_state = json!({ "paged": "database" });
        let mut c = case("t");
        let route = BuiltinCheck::route_matches();
        let state = BuiltinCheck::final_state_matches();
        assert_eq!(outcome(&route, &trace, &c), Outcome::Skip);
        assert_eq!(outcome(&state, &trace, &c), Outcome::Skip);
        c.expected.route = s(&["database"]);
        c.expected.final_state = Some(json!({ "paged": "database" }));
        assert_eq!(outcome(&route, &trace, &c), Outcome::Pass);
        assert_eq!(outcome(&state, &trace, &c), Outcome::Pass);
        c.expected.route = s(&["network"]);
        c.expected.final_state = Some(json!({ "paged": "network" }));
        assert_eq!(outcome(&route, &trace, &c), Outcome::Fail);
        assert_eq!(outcome(&state, &trace, &c), Outcome::Fail);
    }

    #[test]
    fn a_route_is_compared_step_by_step() {
        let mut trace = with_tools("", &[]);
        trace.spans.push(Span::transfer("triage", "network"));
        trace.spans.push(Span::tool(
            "network",
            "service_status",
            json!({}),
            Value::Null,
        ));
        trace.spans.push(Span::transfer("network", "database"));
        let route = BuiltinCheck::route_matches();
        let mut c = case("t");
        c.expected.route = s(&["network", "database"]);
        assert_eq!(outcome(&route, &trace, &c), Outcome::Pass);
        c.expected.route = s(&["database", "network"]);
        let finding = route.check(&trace, &c);
        assert_eq!(finding.outcome, Outcome::Fail);
        assert_eq!(
            finding.detail,
            "route [network -> database], expected [database -> network]"
        );
        // The first hop alone is not the whole route, nor is a longer one.
        c.expected.route = s(&["network"]);
        assert_eq!(outcome(&route, &trace, &c), Outcome::Fail);
        c.expected.route = s(&["network", "database", "platform"]);
        assert_eq!(outcome(&route, &trace, &c), Outcome::Fail);
    }

    #[test]
    fn a_failed_target_fails_every_check() {
        let mut trace = EvalTrace::new("t", "q");
        trace.spans.push(Span::error(
            "",
            EvalTrace::TARGET_FAILED,
            "connection refused",
        ));
        let set = CheckSet::new()
            .with("a", BuiltinCheck::output_excludes(s(&["x"])).unwrap())
            .unwrap()
            .with("b", check_fn(|_: &EvalTrace, _: &EvalCase| true))
            .unwrap();
        let results = set.run(&[trace], &[]).unwrap();
        assert_eq!(results.rows.len(), 2);
        for row in &results.rows {
            assert_eq!(row.outcome, Outcome::Fail);
            assert_eq!(row.detail, "target failed: connection refused");
        }
    }

    #[test]
    fn run_refuses_bad_pairings_and_names() {
        let set = CheckSet::new()
            .with("a", BuiltinCheck::output_not_empty())
            .unwrap();
        let trace = with_tools("x", &[]);
        assert!(
            set.run(std::slice::from_ref(&trace), &[case("missing")])
                .is_err()
        );
        assert!(set.run(&[trace.clone(), trace.clone()], &[]).is_err());
        assert!(set.run(&[trace], &[case("t"), case("t")]).is_err());
        assert!(set.with("a", BuiltinCheck::output_not_empty()).is_err());
        assert!(
            CheckSet::new()
                .with(" ", BuiltinCheck::output_not_empty())
                .is_err()
        );
    }

    #[test]
    fn summaries_labels_and_comparison() {
        let set = CheckSet::new()
            .with(
                "ok",
                check_fn(|t: &EvalTrace, _: &EvalCase| t.output == "good"),
            )
            .unwrap();
        let make = |outputs: &[&str]| -> Vec<EvalTrace> {
            outputs
                .iter()
                .enumerate()
                .map(|(i, o)| {
                    let mut t = EvalTrace::new(format!("c{i}"), "");
                    t.output = o.to_string();
                    t
                })
                .collect()
        };
        let before = set
            .run(&make(&["bad", "bad", "bad", "bad", "bad", "good"]), &[])
            .unwrap();
        let after = set
            .run(&make(&["good", "good", "good", "good", "good", "bad"]), &[])
            .unwrap();
        let summary = &before.by_check()[0];
        assert_eq!((summary.passed, summary.failed, summary.skipped), (1, 5, 0));
        assert!((summary.fail_rate.unwrap() - 5.0 / 6.0).abs() < 1e-12);
        assert!((before.pass_rate().unwrap() - 1.0 / 6.0).abs() < 1e-12);
        assert_eq!(before.failures().count(), 5);
        assert_eq!(before.labels("ok")["c5"], Label::Pass);
        // 5 improved, 1 regressed: 2 * (1 + 6) / 64.
        let m = EvalResults::compare(&before, &after, "ok").unwrap();
        assert_eq!((m.improved, m.regressed), (5, 1));
        assert!((m.p_value - 14.0 / 64.0).abs() < 1e-12);
        assert!(EvalResults::compare(&before, &after, "nope").is_err());
    }

    #[test]
    fn a_check_with_every_case_skipped_spans_the_whole_interval() {
        let set = CheckSet::new()
            .with("route", BuiltinCheck::route_matches())
            .unwrap();
        let results = set.run(&[with_tools("", &[])], &[]).unwrap();
        let summary = &results.by_check()[0];
        assert_eq!(summary.skipped, 1);
        assert_eq!(summary.fail_rate, None);
        assert_eq!(summary.interval, (0.0, 1.0));
    }

    #[test]
    fn path_efficiency_cases() {
        let four = with_tools(
            "",
            &[
                ("service_status", Value::Null),
                ("service_status", Value::Null),
                ("service_status", Value::Null),
                ("rollback_deploy", Value::Null),
            ],
        );
        assert_eq!(path_efficiency(&four, 1), Some(0.25));
        assert_eq!(path_efficiency(&four, 4), Some(1.0));
        let two = with_tools(
            "",
            &[
                ("service_status", Value::Null),
                ("page_engineer", Value::Null),
            ],
        );
        assert_eq!(path_efficiency(&two, 5), None);
        assert_eq!(path_efficiency(&with_tools("", &[]), 0), Some(1.0));
    }
}
