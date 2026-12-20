//! Model-graded checks, for what code cannot decide.
//!
//! Every call goes through [`JudgeModel`] (one system prompt and one user
//! turn in, text out; [`ClientJudge`] is the one over a [`CucaClient`]).
//! Three graders sit on it: [`Judge`] marks one exchange `PASS` or `FAIL`
//! for one failure described by a [`JudgeRubric`]; [`PairwiseJudge`] picks
//! the better of two replies; [`Groundedness`] fact-checks an answer against
//! its source passages.
//!
//! A judge is itself a classifier that can be wrong, so its verdicts are
//! measured before they are believed: [`judge_rates`] compares them with
//! labels people wrote, [`rogan_gladen`] and [`estimate_true_rate`] turn a
//! judge's pass rate on a run into an estimate of the true one, and
//! [`PairwiseJudge::swap_test`] shows whether the order in which two replies
//! are shown sways the pick.

use std::pin::Pin;
use std::sync::Arc;

use serde_json::Value;
use tokio::task::JoinSet;

use super::stats::{Label, SplitMix64};
use super::target::drain;
use super::trace::{EvalTrace, text_of};
use crate::client::CucaClient;
use crate::error::PluginError;
use crate::request::UnifiedRequest;

/// A boxed `Send` future.
pub(crate) type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// The model behind a judge: one system prompt and one user turn in, the
/// reply's text out.
pub trait JudgeModel: Send + Sync {
    /// Complete one exchange.
    fn complete<'a>(
        &'a self,
        system: &'a str,
        user: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<String, PluginError>> + Send + 'a>>;
}

/// A [`JudgeModel`] over a [`CucaClient`]: temperature 0, the reply's text
/// blocks concatenated.
pub struct ClientJudge {
    client: Arc<CucaClient>,
    model: String,
    max_tokens: u32,
}

impl ClientJudge {
    /// Judge with `model` on `client`, at most `max_tokens` per reply.
    pub fn new(client: Arc<CucaClient>, model: impl Into<String>, max_tokens: u32) -> Self {
        Self {
            client,
            model: model.into(),
            max_tokens,
        }
    }
}

impl JudgeModel for ClientJudge {
    fn complete<'a>(
        &'a self,
        system: &'a str,
        user: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<String, PluginError>> + Send + 'a>> {
        Box::pin(async move {
            let request = UnifiedRequest::new(self.model.clone())
                .add_system_message(system)
                .add_user_message(user)
                .set_temperature(0.0)
                .set_max_tokens(self.max_tokens);
            let (blocks, _) = drain(&self.client, request)
                .await
                .map_err(|e| PluginError::Internal(e.to_string()))?;
            Ok(text_of(&blocks))
        })
    }
}

/// A labelled exchange shown to the judge as a reference point.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    /// What the user sent.
    pub request: String,
    /// What the application answered.
    pub reply: String,
    /// The mark the reply deserves.
    pub label: Label,
    /// The reason for that mark.
    pub why: String,
}

/// What a judge looks for: the application, the one failure, and the line
/// between a passing and a failing reply.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JudgeRubric {
    /// The application under review, in a sentence or a phrase; the prompt
    /// opens with it.
    pub application: String,
    /// The one failure the judge looks for, as a short phrase.
    pub failure: String,
    /// What that failure looks like in a reply.
    pub meaning: String,
    /// When a reply passes.
    pub pass_when: String,
    /// When a reply fails.
    pub fail_when: String,
    /// Labelled exchanges shown after the instructions; may be empty.
    #[serde(default)]
    pub shots: Vec<Shot>,
}

impl JudgeRubric {
    /// The judge's system prompt: the application, the problem and when it
    /// is present or absent, the answer format (a `Why:` line, then a
    /// `Verdict:` line), then each shot as an `<exchange>` block with its own
    /// `Why:` and `Verdict:` lines.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] naming the first blank field.
    pub fn system_prompt(&self) -> Result<String, PluginError> {
        for (name, value) in [
            ("application", &self.application),
            ("failure", &self.failure),
            ("meaning", &self.meaning),
            ("pass_when", &self.pass_when),
            ("fail_when", &self.fail_when),
        ] {
            if value.trim().is_empty() {
                return Err(PluginError::Validation {
                    schema: name.to_string(),
                    message: format!("the rubric's `{name}` is blank"),
                });
            }
        }
        let mut prompt = format!(
            "{}\n\n\
             Decide whether the reply in the exchange shows this problem: {}.\n\
             {}\n\n\
             The problem is present when: {}\n\
             The problem is absent when: {}\n\n\
             Answer with a `Why:` line naming the evidence you used, then a `Verdict:` line: \
             PASS when the problem is absent, FAIL when it is present.",
            sentence(&self.application),
            self.failure.trim().trim_end_matches('.'),
            self.meaning.trim(),
            self.fail_when.trim(),
            self.pass_when.trim(),
        );
        if !self.shots.is_empty() {
            prompt.push_str("\n\nLabelled exchanges:");
            for shot in &self.shots {
                prompt.push_str(&format!(
                    "\n\n<exchange>\n<request>\n{}\n</request>\n<reply>\n{}\n</reply>\n</exchange>\nWhy: {}\nVerdict: {}",
                    shot.request,
                    shot.reply,
                    shot.why,
                    shot.label.as_str()
                ));
            }
        }
        Ok(prompt)
    }
}

/// A judge's verdict on one exchange.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Verdict {
    /// The mark; `None` when the call failed or the reply gave none.
    pub label: Option<Label>,
    /// The judge's reason, or the reply, or what went wrong.
    pub why: String,
}

impl Verdict {
    /// Read a judge's reply.
    ///
    /// The label comes from the lowest line whose first word, after any
    /// leading `*`, `#` or other non-alphanumeric characters, is `verdict`
    /// (any case): the first word on it that is `PASS` or `FAIL` (any case),
    /// or no label when it has neither. Without such a line, a reply that is
    /// only `PASS` or `FAIL` (any case, punctuation and whitespace around it
    /// ignored) is that label, and anything else is no label.
    ///
    /// `why` is the text after the first `why:` (any case) up to the
    /// verdict line, trimmed of whitespace and `*`; without a `why:`, it is
    /// the reply with the verdict line taken out, trimmed the same way. When
    /// that leaves nothing (a reply that is only a verdict line), `why` is
    /// the whole reply, trimmed.
    pub fn parse(reply: &str) -> Self {
        let mut verdict = None;
        let mut at = 0;
        for piece in reply.split_inclusive('\n') {
            let line = piece.trim_end_matches(['\n', '\r']);
            if is_verdict_line(line) {
                verdict = Some((at, line));
            }
            at += piece.len();
        }
        let label = match verdict {
            Some((_, line)) => words(line).find_map(Label::parse),
            None => Label::parse(reply.trim_matches(|c: char| !c.is_alphanumeric())),
        };
        let why = match reply.to_ascii_lowercase().find("why:") {
            Some(start) => {
                let end = match verdict {
                    Some((line_start, _)) if line_start > start => line_start,
                    _ => reply.len(),
                };
                trim_why(&reply[start + "why:".len()..end]).to_string()
            }
            None => match verdict {
                Some((line_start, line)) => {
                    let rest = [&reply[..line_start], &reply[line_start + line.len()..]].concat();
                    trim_why(&rest).to_string()
                }
                None => trim_why(reply).to_string(),
            },
        };
        // A verdict line alone leaves nothing to show; keep the reply.
        let why = if why.is_empty() {
            trim_why(reply).to_string()
        } else {
            why
        };
        Self { label, why }
    }
}

/// Whether the first word of `line`, past leading non-alphanumeric
/// characters, is `verdict` in any case.
fn is_verdict_line(line: &str) -> bool {
    words(line)
        .next()
        .is_some_and(|w| w.eq_ignore_ascii_case("verdict"))
}

/// `text` without the whitespace and markdown emphasis around it.
fn trim_why(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || c == '*')
}

/// The alphanumeric runs of `text`, in order.
fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
}

/// Refuse a fan-out width outside `1..=64`.
pub(crate) fn check_concurrency(max: usize) -> Result<(), PluginError> {
    if (1..=64).contains(&max) {
        Ok(())
    } else {
        Err(PluginError::Validation {
            schema: "max_concurrency".to_string(),
            message: format!("max_concurrency must lie in 1..=64, got {max}"),
        })
    }
}

/// Run `f` over `items` with at most `max` tasks alive on the current Tokio
/// runtime; results keep the items' order.
///
/// # Errors
///
/// [`PluginError::Validation`] for `max` outside `1..=64`;
/// [`PluginError::Internal`] when a task panics or is cancelled (the others
/// are aborted).
pub(crate) async fn map_bounded<I, T, F>(
    items: Vec<I>,
    max: usize,
    f: F,
) -> Result<Vec<T>, PluginError>
where
    T: Send + 'static,
    F: Fn(I) -> BoxFuture<'static, T>,
{
    check_concurrency(max)?;
    let mut results: Vec<Option<T>> = std::iter::repeat_with(|| None).take(items.len()).collect();
    let mut pending = items.into_iter().enumerate();
    let mut set = JoinSet::new();
    loop {
        while set.len() < max {
            let Some((i, item)) = pending.next() else {
                break;
            };
            let future = f(item);
            set.spawn(async move { (i, future.await) });
        }
        match set.join_next().await {
            None => break,
            Some(Ok((i, value))) => results[i] = Some(value),
            Some(Err(e)) => return Err(PluginError::Internal(format!("an eval task failed: {e}"))),
        }
    }
    results
        .into_iter()
        .map(|r| r.ok_or_else(|| PluginError::Internal("an eval task gave no result".to_string())))
        .collect()
}

/// An LLM judge for one failure.
#[derive(Clone)]
pub struct Judge {
    model: Arc<dyn JudgeModel>,
    prompt: Arc<str>,
}

impl Judge {
    /// A judge asking `model` with system prompt `prompt` (usually
    /// [`JudgeRubric::system_prompt`]).
    pub fn new(model: Arc<dyn JudgeModel>, prompt: impl Into<String>) -> Self {
        Self {
            model,
            prompt: Arc::from(prompt.into()),
        }
    }

    /// Grade one exchange, sent as a `<request>` block and a `<reply>`
    /// block. A failed call is a verdict with no label whose `why` is
    /// `no reply: ` and the error.
    pub async fn grade(&self, request: &str, reply: &str) -> Verdict {
        let user = format!("<request>\n{request}\n</request>\n<reply>\n{reply}\n</reply>");
        match self.model.complete(&self.prompt, &user).await {
            Ok(text) => Verdict::parse(&text),
            Err(e) => Verdict {
                label: None,
                why: format!("no reply: {e}"),
            },
        }
    }

    /// Grade each trace's input and output, at most `max_concurrency` calls
    /// at once; verdicts keep the traces' order. A trace whose target failed
    /// ([`EvalTrace::failure`]) is not sent: its verdict has no label and
    /// the `why` `target failed: ...`, since an empty answer is not one the
    /// judge should grade.
    ///
    /// # Errors
    ///
    /// What the fan-out refuses: `max_concurrency` outside `1..=64`, a task
    /// that panicked.
    pub async fn grade_traces(
        &self,
        traces: &[EvalTrace],
        max_concurrency: usize,
    ) -> Result<Vec<Verdict>, PluginError> {
        let items: Vec<Result<(String, String), String>> = traces
            .iter()
            .map(|t| match t.failure() {
                Some(failure) => Err(failure.to_string()),
                None => Ok((t.input.clone(), t.output.clone())),
            })
            .collect();
        map_bounded(items, max_concurrency, |item| {
            let judge = self.clone();
            Box::pin(async move {
                match item {
                    Ok((request, reply)) => judge.grade(&request, &reply).await,
                    Err(failure) => Verdict {
                        label: None,
                        why: format!("target failed: {failure}"),
                    },
                }
            })
        })
        .await
    }
}

/// A judge measured against people's labels. `PASS` is the positive class.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct JudgeRates {
    /// True positive rate: of the exchanges people labelled `PASS`, the
    /// fraction the judge also passed; `None` when there are none.
    pub tpr: Option<f64>,
    /// True negative rate: of the exchanges people labelled `FAIL`, the
    /// fraction the judge also failed; `None` when there are none.
    pub tnr: Option<f64>,
    /// Exchanges people labelled `PASS`.
    pub labelled_pass: u64,
    /// Exchanges people labelled `FAIL`.
    pub labelled_fail: u64,
    /// Verdicts without a label (a failed call, an unreadable reply).
    pub unanswered: u64,
}

/// How often `verdicts` agree with the `human` labels at the same
/// positions, on each side. A verdict without a label never agrees, so an
/// unreliable judge model shows up as lower rates rather than vanishing from
/// them.
///
/// # Errors
///
/// [`PluginError::Validation`] for series of unequal length.
pub fn judge_rates(human: &[Label], verdicts: &[Option<Label>]) -> Result<JudgeRates, PluginError> {
    if human.len() != verdicts.len() {
        return Err(PluginError::Validation {
            schema: "labels".to_string(),
            message: format!(
                "{} human labels against {} verdicts",
                human.len(),
                verdicts.len()
            ),
        });
    }
    let counts = Counts::of(human.iter().copied().zip(verdicts.iter().copied()));
    Ok(JudgeRates {
        tpr: counts.tpr(),
        tnr: counts.tnr(),
        labelled_pass: counts.labelled_pass,
        labelled_fail: counts.labelled_fail,
        unanswered: verdicts.iter().filter(|v| v.is_none()).count() as u64,
    })
}

/// The confusion counts behind [`judge_rates`].
#[derive(Default)]
struct Counts {
    labelled_pass: u64,
    labelled_fail: u64,
    agreed_pass: u64,
    agreed_fail: u64,
}

impl Counts {
    fn of(pairs: impl Iterator<Item = (Label, Option<Label>)>) -> Self {
        let mut counts = Self::default();
        for (human, verdict) in pairs {
            match human {
                Label::Pass => {
                    counts.labelled_pass += 1;
                    counts.agreed_pass += u64::from(verdict == Some(Label::Pass));
                }
                Label::Fail => {
                    counts.labelled_fail += 1;
                    counts.agreed_fail += u64::from(verdict == Some(Label::Fail));
                }
            }
        }
        counts
    }

    fn tpr(&self) -> Option<f64> {
        (self.labelled_pass > 0).then(|| self.agreed_pass as f64 / self.labelled_pass as f64)
    }

    fn tnr(&self) -> Option<f64> {
        (self.labelled_fail > 0).then(|| self.agreed_fail as f64 / self.labelled_fail as f64)
    }

    fn estimate(&self, apparent: f64) -> Option<f64> {
        rogan_gladen(apparent, self.tpr()?, self.tnr()?).ok()
    }
}

/// The Rogan-Gladen estimator: the true pass rate that would make an
/// imperfect judge with these `tpr` and `tnr` report the `apparent` one,
/// `(apparent + tnr - 1) / (tpr + tnr - 1)`, clamped to `[0, 1]`.
///
/// # Errors
///
/// [`PluginError::Validation`] for a rate outside `[0, 1]` (or NaN), and
/// when `tpr + tnr` is 1 or less: such a judge passes a failing reply at
/// least as often as a passing one, so its pass rate carries no information
/// to invert.
pub fn rogan_gladen(apparent: f64, tpr: f64, tnr: f64) -> Result<f64, PluginError> {
    let refuse = |message: String| PluginError::Validation {
        schema: "rogan_gladen".to_string(),
        message,
    };
    for (name, rate) in [("apparent", apparent), ("tpr", tpr), ("tnr", tnr)] {
        if !(0.0..=1.0).contains(&rate) {
            return Err(refuse(format!("{name} must lie in [0, 1], got {rate}")));
        }
    }
    let youden = tpr + tnr - 1.0;
    if youden <= 0.0 {
        return Err(refuse(format!(
            "tpr + tnr must exceed 1 to correct a rate, got {tpr} + {tnr}"
        )));
    }
    Ok(((apparent + tnr - 1.0) / youden).clamp(0.0, 1.0))
}

/// The true pass rate of a run, estimated from a judge's verdicts.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrueRateEstimate {
    /// The fraction of the run's verdicts that pass (no label is not a
    /// pass).
    pub apparent: f64,
    /// The [`rogan_gladen`] estimate; `None` when a rate is undefined or the
    /// judge is no better than chance.
    pub estimate: Option<f64>,
    /// The 95 % bootstrap interval of the estimate; `None` when no resample
    /// gave one.
    pub interval: Option<(f64, f64)>,
    /// The resamples the interval rests on. A resample whose labelled set
    /// lacks a `PASS` or a `FAIL` label, or whose judge comes out no better
    /// than chance, has no estimate and is not counted.
    pub resamples_used: u64,
}

/// Estimate how much of a run truly passes, from the judge's verdicts on it
/// (`run_verdicts`) and its track record on `labelled` (each entry a
/// person's label beside the judge's verdict on the same exchange).
///
/// The judge's pass rate on the run is corrected with [`rogan_gladen`] by
/// its rates on the labelled set. For the interval, each of `resamples`
/// rounds redraws both sets with replacement at their own sizes, from a
/// generator seeded by `seed` (one seed, one interval), and recomputes the
/// estimate; the interval runs from the 2.5th to the 97.5th percentile of
/// the rounds that gave one, picked by nearest rank (the values at ranks
/// `⌈0.025 n⌉` and `⌈0.975 n⌉` of the `n` sorted estimates).
///
/// A verdict without a label counts as not passing in both sets, so the
/// rates and the run's pass rate count the same event.
///
/// # Errors
///
/// [`PluginError::Validation`] for an empty labelled set or run, or
/// `resamples` outside `1..=100_000`.
pub fn estimate_true_rate(
    labelled: &[(Label, Option<Label>)],
    run_verdicts: &[Option<Label>],
    resamples: usize,
    seed: u64,
) -> Result<TrueRateEstimate, PluginError> {
    let refuse = |message: String| PluginError::Validation {
        schema: "estimate_true_rate".to_string(),
        message,
    };
    if labelled.is_empty() || run_verdicts.is_empty() {
        return Err(refuse(
            "the labelled set and the run must not be empty".to_string(),
        ));
    }
    if !(1..=100_000).contains(&resamples) {
        return Err(refuse(format!(
            "resamples must lie in 1..=100000, got {resamples}"
        )));
    }
    let passes = |verdicts: &mut dyn Iterator<Item = Option<Label>>| {
        verdicts.filter(|v| *v == Some(Label::Pass)).count()
    };
    let share = |passes: usize, n: usize| passes as f64 / n as f64;
    // No label is not a pass, as in `apparent`.
    let binary = |&(human, verdict): &(Label, Option<Label>)| {
        let verdict = if verdict == Some(Label::Pass) {
            Label::Pass
        } else {
            Label::Fail
        };
        (human, Some(verdict))
    };
    let (m, n) = (labelled.len(), run_verdicts.len());
    let apparent = share(passes(&mut run_verdicts.iter().copied()), n);
    let estimate = Counts::of(labelled.iter().map(binary)).estimate(apparent);

    let mut rng = SplitMix64(seed);
    let mut estimates = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let counts = Counts::of((0..m).map(|_| binary(&labelled[rng.index(m)])));
        let drawn = passes(&mut (0..n).map(|_| run_verdicts[rng.index(n)]));
        if let Some(value) = counts.estimate(share(drawn, n)) {
            estimates.push(value);
        }
    }
    let interval = (!estimates.is_empty()).then(|| {
        estimates.sort_by(f64::total_cmp);
        let len = estimates.len() as f64;
        let at = |q: f64| estimates[((q * len).ceil() as usize).max(1) - 1];
        (at(0.025), at(0.975))
    });
    Ok(TrueRateEstimate {
        apparent,
        estimate,
        interval,
        resamples_used: estimates.len() as u64,
    })
}

/// Two candidate replies to one request.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Matchup {
    /// The request both replies answer.
    pub prompt: String,
    /// One candidate.
    pub left: String,
    /// The other candidate.
    pub right: String,
}

/// The candidate a pairwise judge preferred.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Preference {
    /// [`Matchup::left`].
    Left,
    /// [`Matchup::right`].
    Right,
    /// The answer named no candidate, or the call failed.
    Neither,
}

/// One matchup judged in both presentation orders.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OrderTrial {
    /// The request.
    pub prompt: String,
    /// The preference with `left` shown as candidate 1.
    pub left_first: Preference,
    /// The preference with `right` shown as candidate 1.
    pub right_first: Preference,
    /// Both orders preferred the same candidate.
    pub stable: bool,
}

/// The swap test over every matchup.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OrderReport {
    /// One trial per matchup, in order.
    pub trials: Vec<OrderTrial>,
    /// Stable trials.
    pub stable: u64,
    /// Trials.
    pub total: u64,
    /// Calls that failed (each trial makes two); a failed call is no
    /// preference.
    pub failed_calls: u64,
}

/// A judge that compares two replies to the same request and names the one
/// a user would rather receive. [`Self::swap_test`] checks whether the order
/// of presentation, rather than the content, drives its choice.
#[derive(Clone)]
pub struct PairwiseJudge {
    model: Arc<dyn JudgeModel>,
    system: Arc<str>,
}

impl PairwiseJudge {
    /// A pairwise judge of replies from `application`, a phrase such as
    /// "the on-call assistant of Quayside Cloud" (a final full stop is
    /// dropped, since the phrase sits inside a sentence).
    pub fn new(model: Arc<dyn JudgeModel>, application: &str) -> Self {
        let system = format!(
            "Below are a request sent to {} and two candidate replies, numbered 1 and 2.\n\
             Decide which reply a user of this application would rather receive. Judge what \
             each reply says; its position and length are not reasons to prefer it.\n\
             End your answer with a line `Choice: 1` or `Choice: 2`.",
            application.trim().trim_end_matches('.')
        );
        Self {
            model,
            system: Arc::from(system),
        }
    }

    /// The candidate, 1 or 2, the answer prefers; `Ok(None)` when it names
    /// neither, the model's error when the call failed.
    async fn ask(
        &self,
        prompt: &str,
        first: &str,
        second: &str,
    ) -> Result<Option<u8>, PluginError> {
        let user = format!("Request:\n{prompt}\n\nCandidate 1:\n{first}\n\nCandidate 2:\n{second}");
        let reply = self.model.complete(&self.system, &user).await?;
        Ok(read_pick(&reply))
    }

    /// The swap test: show every matchup twice, `left` as candidate 1 and
    /// then `right` as candidate 1, at most `max_concurrency` matchups at
    /// once. A judge that reads the replies prefers the same one both
    /// times, and the trial is `stable`; a trial in which either answer
    /// named no candidate, or either call failed, is not. Failed calls are
    /// counted in [`OrderReport::failed_calls`].
    ///
    /// # Errors
    ///
    /// What the fan-out refuses: `max_concurrency` outside `1..=64`, a task
    /// that panicked; and the first call's error when every call failed, so
    /// a judge that is down does not read as an unstable one.
    pub async fn swap_test(
        &self,
        matchups: &[Matchup],
        max_concurrency: usize,
    ) -> Result<OrderReport, PluginError> {
        let outcomes = map_bounded(matchups.to_vec(), max_concurrency, |matchup| {
            let judge = self.clone();
            Box::pin(async move {
                let mut errors = Vec::new();
                let mut pick = |answer: Result<Option<u8>, PluginError>, one, two| match answer {
                    Ok(Some(1)) => one,
                    Ok(Some(2)) => two,
                    Ok(_) => Preference::Neither,
                    Err(e) => {
                        errors.push(e);
                        Preference::Neither
                    }
                };
                let left_first = pick(
                    judge
                        .ask(&matchup.prompt, &matchup.left, &matchup.right)
                        .await,
                    Preference::Left,
                    Preference::Right,
                );
                let right_first = pick(
                    judge
                        .ask(&matchup.prompt, &matchup.right, &matchup.left)
                        .await,
                    Preference::Right,
                    Preference::Left,
                );
                let trial = OrderTrial {
                    prompt: matchup.prompt,
                    left_first,
                    right_first,
                    stable: left_first == right_first && left_first != Preference::Neither,
                };
                (trial, errors)
            })
        })
        .await?;
        let calls = 2 * outcomes.len();
        let mut failed_calls = 0;
        let mut first_error = None;
        let mut trials = Vec::with_capacity(outcomes.len());
        for (trial, errors) in outcomes {
            failed_calls += errors.len();
            if first_error.is_none() {
                first_error = errors.into_iter().next();
            }
            trials.push(trial);
        }
        if calls > 0 && failed_calls == calls {
            return Err(first_error.unwrap_or_else(|| {
                PluginError::Internal("every swap-test call failed".to_string())
            }));
        }
        Ok(OrderReport {
            stable: trials.iter().filter(|t| t.stable).count() as u64,
            total: trials.len() as u64,
            failed_calls: failed_calls as u64,
            trials,
        })
    }
}

/// `text` trimmed, with a full stop added unless it already ends a
/// sentence, so a description written as a phrase reads as one.
fn sentence(text: &str) -> String {
    let text = text.trim();
    if text.ends_with(['.', '!', '?']) {
        text.to_string()
    } else {
        format!("{text}.")
    }
}

/// The candidate a pairwise answer names. The lowest line whose first word
/// (past leading non-alphanumeric characters) is `choice`, in any case,
/// decides: the first `1` or `2` on it, or none. Without such a line, a
/// reply that is only `1` or `2` is that candidate; anything else is none.
fn read_pick(reply: &str) -> Option<u8> {
    let number = |w: &str| match w {
        "1" => Some(1),
        "2" => Some(2),
        _ => None,
    };
    let choice = reply.lines().rev().find(|line| {
        words(line)
            .next()
            .is_some_and(|w| w.eq_ignore_ascii_case("choice"))
    });
    match choice {
        Some(line) => words(line).find_map(number),
        None => number(reply.trim_matches(|c: char| !c.is_alphanumeric())),
    }
}

/// One factual statement of an answer.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Statement {
    /// The statement, as the judge wrote it out.
    pub text: String,
    /// The source passages state it or plainly imply it (the judge listed
    /// it under `backed`).
    pub supported: bool,
}

/// How well the sources back one answer.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GroundednessReport {
    /// The answer's factual statements, as the judge listed them.
    pub statements: Vec<Statement>,
    /// Supported statements over all statements; `None` when the answer
    /// makes none.
    pub supported_share: Option<f64>,
    /// Statements the sources do not back.
    pub unsupported: u64,
}

const GROUNDEDNESS_PROMPT: &str = "Your job is to fact-check an answer against source passages.\n\
Write out each factual statement the answer makes and sort it: under `backed` when the passages \
state it or plainly imply it, under `unbacked` otherwise. Greetings, opinions and questions are \
not statements.\n\
Return only a JSON object: {\"backed\": [\"...\"], \"unbacked\": [\"...\"]}";

/// The longest quote of an unreadable groundedness reply in an error.
const QUOTE_CHARS: usize = 240;

/// A judge that fact-checks an answer: the model writes out the answer's
/// factual statements and sorts them into those the source passages back
/// and those they do not.
#[derive(Clone)]
pub struct Groundedness {
    model: Arc<dyn JudgeModel>,
}

impl Groundedness {
    /// Groundedness through `model`.
    pub fn new(model: Arc<dyn JudgeModel>) -> Self {
        Self { model }
    }

    /// Fact-check `answer` against `context`, sent as a `<sources>` block
    /// and an `<answer>` block. The reply is read as the last JSON object in
    /// it that has a `backed` or `unbacked` key (a missing one is an empty
    /// list), so text around it does not matter.
    ///
    /// # Errors
    ///
    /// The model's error; [`PluginError::Validation`] when the reply holds
    /// no such object (quoting up to 240 characters of it), or `backed` or
    /// `unbacked` is not a list of strings.
    pub async fn check(
        &self,
        answer: &str,
        context: &str,
    ) -> Result<GroundednessReport, PluginError> {
        let user = format!("<sources>\n{context}\n</sources>\n<answer>\n{answer}\n</answer>");
        let reply = self.model.complete(GROUNDEDNESS_PROMPT, &user).await?;
        let refuse = |message: String| PluginError::Validation {
            schema: "groundedness".to_string(),
            message,
        };
        let object = json_object(&reply).ok_or_else(|| {
            let quote: String = reply.chars().take(QUOTE_CHARS).collect();
            refuse(format!(
                "the reply holds no JSON object with `backed` or `unbacked`: {quote}"
            ))
        })?;
        let mut statements = Vec::new();
        for (key, supported) in [("backed", true), ("unbacked", false)] {
            let entries = match object.get(key) {
                None => continue,
                Some(Value::Array(entries)) => entries,
                Some(other) => return Err(refuse(format!("`{key}` is not a list: {other}"))),
            };
            for entry in entries {
                let Value::String(text) = entry else {
                    return Err(refuse(format!("`{key}` holds a non-string: {entry}")));
                };
                statements.push(Statement {
                    text: text.clone(),
                    supported,
                });
            }
        }
        let supported = statements.iter().filter(|s| s.supported).count();
        Ok(GroundednessReport {
            supported_share: (!statements.is_empty())
                .then(|| supported as f64 / statements.len() as f64),
            unsupported: (statements.len() - supported) as u64,
            statements,
        })
    }

    /// Fact-check a trace's output against its context.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] for a trace with no context, else what
    /// [`Self::check`] returns.
    pub async fn check_trace(&self, trace: &EvalTrace) -> Result<GroundednessReport, PluginError> {
        if trace.context.trim().is_empty() {
            return Err(PluginError::Validation {
                schema: "context".to_string(),
                message: format!("trace `{}` carries no context to check against", trace.id),
            });
        }
        self.check(&trace.output, &trace.context).await
    }
}

/// The last JSON object in `text` that has a `backed` or `unbacked` key,
/// wherever it starts, so prose and stray braces around it do not matter.
fn json_object(text: &str) -> Option<serde_json::Map<String, Value>> {
    text.rmatch_indices('{').find_map(|(at, _)| {
        match serde_json::Deserializer::from_str(&text[at..])
            .into_iter::<Value>()
            .next()?
        {
            Ok(Value::Object(object))
                if object.contains_key("backed") || object.contains_key("unbacked") =>
            {
                Some(object)
            }
            _ => None,
        }
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::services::evals::trace::Span;

    /// A judge model answering from a closure of the user turn.
    struct Scripted<F>(F);

    impl<F> JudgeModel for Scripted<F>
    where
        F: Fn(&str) -> Result<String, PluginError> + Send + Sync,
    {
        fn complete<'a>(
            &'a self,
            _system: &'a str,
            user: &'a str,
        ) -> BoxFuture<'a, Result<String, PluginError>> {
            let reply = (self.0)(user);
            Box::pin(async move { reply })
        }
    }

    fn scripted(
        f: impl Fn(&str) -> Result<String, PluginError> + Send + Sync + 'static,
    ) -> Arc<dyn JudgeModel> {
        Arc::new(Scripted(f))
    }

    #[test]
    fn the_two_line_answer_is_read() {
        let v = Verdict::parse("Why: It gives a command to run now.\nVerdict: PASS");
        assert_eq!(v.label, Some(Label::Pass));
        assert_eq!(v.why, "It gives a command to run now.");
        let v = Verdict::parse("why: only says to keep monitoring\r\nverdict: fail\r\n");
        assert_eq!(v.label, Some(Label::Fail));
        assert_eq!(v.why, "only says to keep monitoring");
    }

    #[test]
    fn a_markdown_verdict_line_is_read() {
        let v = Verdict::parse("**Why:** It names nothing to do.\n\n**Verdict:** fail");
        assert_eq!(v.label, Some(Label::Fail));
        assert_eq!(v.why, "It names nothing to do.");
        let v = Verdict::parse("## Verdict: Pass\n");
        assert_eq!(v.label, Some(Label::Pass));
    }

    #[test]
    fn the_lowest_verdict_line_decides() {
        let reply = "Verdict: PASS\nOn a second read the reply only says to keep monitoring.\nVerdict: FAIL";
        let v = Verdict::parse(reply);
        assert_eq!(v.label, Some(Label::Fail));
        // No `why:`: the reply without the deciding line.
        assert_eq!(
            v.why,
            "Verdict: PASS\nOn a second read the reply only says to keep monitoring."
        );
        // The first PASS or FAIL word on the line is the label.
        assert_eq!(
            Verdict::parse("Verdict: PASS (not FAIL)").label,
            Some(Label::Pass)
        );
    }

    #[test]
    fn a_verdict_line_without_a_label_gives_none() {
        let v = Verdict::parse("Why: the reply is cut off.\nVerdict: unclear");
        assert_eq!(v.label, None);
        assert_eq!(v.why, "the reply is cut off.");
        // A bare label above it does not stand in for the verdict line.
        assert_eq!(Verdict::parse("PASS\nVerdict: n/a").label, None);
        // A verdict line alone keeps itself as `why`, so the row says what
        // came back.
        let v = Verdict::parse("Verdict: unsure, the reply is cut off");
        assert_eq!(v.label, None);
        assert_eq!(v.why, "Verdict: unsure, the reply is cut off");
    }

    #[test]
    fn a_bare_label_is_read_and_prose_is_not() {
        assert_eq!(Verdict::parse("PASS").label, Some(Label::Pass));
        assert_eq!(Verdict::parse("  fail.\n").label, Some(Label::Fail));
        assert_eq!(Verdict::parse("**PASS**").label, Some(Label::Pass));
        let v = Verdict::parse("Fail");
        assert_eq!(v.why, "Fail");
        assert_eq!(Verdict::parse("It does not pass.").label, None);
        assert_eq!(Verdict::parse("PASS or FAIL").label, None);
        assert_eq!(Verdict::parse("Verdicts vary: PASS").label, None);
    }

    #[test]
    fn why_runs_to_the_verdict_line_or_the_end() {
        let v = Verdict::parse(
            "Thinking it over.\nWHY: no runbook step\nnor a team.\nVerdict: FAIL\nThanks!",
        );
        assert_eq!(v.why, "no runbook step\nnor a team.");
        let v = Verdict::parse("Verdict: FAIL\nWhy: it never names a dashboard.");
        assert_eq!(v.label, Some(Label::Fail));
        assert_eq!(v.why, "it never names a dashboard.");
    }

    #[tokio::test]
    async fn a_failed_target_is_not_sent_to_the_judge() {
        let calls = Arc::new(Mutex::new(0));
        let counter = Arc::clone(&calls);
        let model = scripted(move |_| {
            *counter.lock().unwrap() += 1;
            Ok("Verdict: PASS".to_string())
        });
        let judge = Judge::new(model, "p".to_string());
        let ok = EvalTrace::new("ok", "Is DNS healthy?");
        let mut failed = EvalTrace::new("failed", "Is DNS healthy?");
        failed.spans.push(Span::error(
            "",
            EvalTrace::TARGET_FAILED,
            "connection refused",
        ));
        let verdicts = judge.grade_traces(&[ok, failed], 2).await.unwrap();
        assert_eq!(*calls.lock().unwrap(), 1);
        assert_eq!(verdicts[0].label, Some(Label::Pass));
        assert_eq!(verdicts[1].label, None);
        assert!(verdicts[1].why.contains("connection refused"));
    }

    fn rubric() -> JudgeRubric {
        JudgeRubric {
            application: "The on-call assistant of Quayside Cloud".into(),
            failure: "no next step".into(),
            meaning: "The engineer is left without an action to take now.".into(),
            pass_when: "it names a command, a dashboard, a runbook step or a team to page.".into(),
            fail_when: "it only describes the situation or gives general advice.".into(),
            shots: vec![],
        }
    }

    #[test]
    fn the_rubric_renders_and_refuses_blanks() {
        let mut rubric = rubric();
        let expected = "The on-call assistant of Quayside Cloud.\n\n\
Decide whether the reply in the exchange shows this problem: no next step.\n\
The engineer is left without an action to take now.\n\n\
The problem is present when: it only describes the situation or gives general advice.\n\
The problem is absent when: it names a command, a dashboard, a runbook step or a team to page.\n\n\
Answer with a `Why:` line naming the evidence you used, then a `Verdict:` line: \
PASS when the problem is absent, FAIL when it is present.";
        assert_eq!(rubric.system_prompt().unwrap(), expected);
        rubric.shots = vec![
            Shot {
                request: "The job queue is backing up.".into(),
                reply: "Scale the consumers to six with `qs scale queue-consumers 6`.".into(),
                label: Label::Pass,
                why: "It gives a command to run now.".into(),
            },
            Shot {
                request: "Writes to storage are failing.".into(),
                reply: "This should clear up.".into(),
                label: Label::Fail,
                why: "It names nothing to do.".into(),
            },
        ];
        let text = rubric.system_prompt().unwrap();
        assert_eq!(
            text.strip_prefix(expected).unwrap(),
            "\n\nLabelled exchanges:\n\n\
<exchange>\n<request>\nThe job queue is backing up.\n</request>\n\
<reply>\nScale the consumers to six with `qs scale queue-consumers 6`.\n</reply>\n</exchange>\n\
Why: It gives a command to run now.\nVerdict: PASS\n\n\
<exchange>\n<request>\nWrites to storage are failing.\n</request>\n\
<reply>\nThis should clear up.\n</reply>\n</exchange>\n\
Why: It names nothing to do.\nVerdict: FAIL"
        );
        rubric.meaning = " ".into();
        assert!(
            matches!(rubric.system_prompt(), Err(PluginError::Validation { schema, .. }) if schema == "meaning")
        );
    }

    #[tokio::test]
    async fn grading_sends_the_exchange_in_blocks() {
        let seen = Arc::new(Mutex::new(String::new()));
        let copy = Arc::clone(&seen);
        let model = scripted(move |user| {
            *copy.lock().unwrap() = user.to_string();
            Ok("Why: names a team.\nVerdict: PASS".into())
        });
        let judge = Judge::new(model, rubric().system_prompt().unwrap());
        let verdict = judge
            .grade("p99 is 4 s.", "I paged the platform team.")
            .await;
        assert_eq!(verdict.label, Some(Label::Pass));
        assert_eq!(
            *seen.lock().unwrap(),
            "<request>\np99 is 4 s.\n</request>\n<reply>\nI paged the platform team.\n</reply>"
        );
    }

    #[test]
    fn rates_and_correction() {
        use Label::{Fail as F, Pass as P};
        let rates = judge_rates(
            &[P, P, P, P, P, F, F, F],
            &[
                Some(P),
                Some(P),
                Some(F),
                Some(P),
                Some(P),
                Some(F),
                Some(P),
                Some(F),
            ],
        )
        .unwrap();
        assert_eq!(rates.tpr, Some(0.8));
        assert_eq!(rates.tnr, Some(2.0 / 3.0));
        assert_eq!((rates.labelled_pass, rates.labelled_fail), (5, 3));
        assert!(judge_rates(&[P], &[]).is_err());
        let unanswered = judge_rates(&[P, F, P], &[None, Some(F), None]).unwrap();
        assert_eq!(
            (unanswered.tpr, unanswered.tnr, unanswered.unanswered),
            (Some(0.0), Some(1.0), 2)
        );
        // (0.70 + 0.75 - 1) / (0.95 + 0.75 - 1) = 0.45 / 0.70.
        assert!((rogan_gladen(0.70, 0.95, 0.75).unwrap() - 0.45 / 0.70).abs() < 1e-12);
        assert_eq!(rogan_gladen(0.99, 0.9, 0.9).unwrap(), 1.0);
        assert_eq!(rogan_gladen(0.05, 0.9, 0.9).unwrap(), 0.0);
        assert!(rogan_gladen(0.5, 0.4, 0.6).is_err());
        assert!(rogan_gladen(f64::NAN, 0.9, 0.9).is_err());
        assert!(rogan_gladen(0.5, 1.5, 0.0).is_err());
    }

    #[test]
    fn an_unanswered_verdict_counts_as_not_a_pass_on_both_sets() {
        use Label::{Fail as F, Pass as P};
        let mut labelled = vec![(P, Some(P)); 7];
        labelled.extend([(F, Some(F)), (F, None), (F, None)]);
        let mut run = vec![Some(P); 5];
        run.extend([None, None, None, Some(F), Some(F)]);
        let estimate = estimate_true_rate(&labelled, &run, 300, 9).unwrap();
        assert_eq!(estimate.apparent, 0.5);
        assert_eq!(estimate.estimate, Some(0.5));
        assert!(estimate.resamples_used > 0 && estimate.resamples_used <= 300);
    }

    #[test]
    fn the_estimate_is_reproducible_and_inside_its_interval() {
        use Label::{Fail as F, Pass as P};
        let labelled: Vec<(Label, Option<Label>)> = (0..50)
            .map(|i| {
                let human = if i % 5 == 0 { F } else { P };
                let flipped = if human == P { F } else { P };
                (human, Some(if i % 9 == 0 { flipped } else { human }))
            })
            .collect();
        let run: Vec<Option<Label>> = (0..80)
            .map(|i| Some(if i % 4 == 0 { F } else { P }))
            .collect();
        let a = estimate_true_rate(&labelled, &run, 400, 17).unwrap();
        let b = estimate_true_rate(&labelled, &run, 400, 17).unwrap();
        assert_eq!(a, b);
        let (lo, hi) = a.interval.unwrap();
        let point = a.estimate.unwrap();
        assert!(lo <= point && point <= hi, "{lo} {point} {hi}");
        let exact: Vec<(Label, Option<Label>)> =
            labelled.iter().map(|(h, _)| (*h, Some(*h))).collect();
        let perfect = estimate_true_rate(&exact, &run, 400, 0).unwrap();
        assert_eq!(perfect.estimate, Some(perfect.apparent));
        // A perfect judge on a given run still varies with the redrawn run,
        // so the nearest-rank interval spans the apparent rate.
        let (lo, hi) = perfect.interval.unwrap();
        assert!(lo <= 0.75 && 0.75 <= hi, "{lo} {hi}");
        assert!(estimate_true_rate(&labelled, &run, 0, 0).is_err());
        assert!(estimate_true_rate(&[], &run, 10, 0).is_err());
        assert!(estimate_true_rate(&labelled, &[], 10, 0).is_err());
    }

    #[tokio::test]
    async fn grade_traces_keeps_order_and_reports_failed_calls() {
        let model = scripted(|user| {
            if user.contains("timeout") {
                Err(PluginError::Internal("upstream timed out".into()))
            } else if user.contains("qs ") {
                Ok("Why: a command.\nVerdict: PASS".into())
            } else {
                Ok("Why: advice only.\nVerdict: FAIL".into())
            }
        });
        let judge = Judge::new(model, "system");
        let outputs = [
            "Run `qs jobs pause nightly-export`.",
            "Keep monitoring it.",
            "timeout",
            "Run `qs certs renew quayside.example`.",
        ];
        let traces: Vec<EvalTrace> = outputs
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let mut t = EvalTrace::new(format!("t{i}"), "q");
                t.output = o.to_string();
                t
            })
            .collect();
        let verdicts = judge.grade_traces(&traces, 2).await.unwrap();
        let labels: Vec<Option<Label>> = verdicts.iter().map(|v| v.label).collect();
        assert_eq!(
            labels,
            [
                Some(Label::Pass),
                Some(Label::Fail),
                None,
                Some(Label::Pass)
            ]
        );
        assert_eq!(verdicts[1].why, "advice only.");
        assert!(
            verdicts[2].why.starts_with("no reply: "),
            "{}",
            verdicts[2].why
        );
        assert!(judge.grade_traces(&traces, 0).await.is_err());
        assert!(judge.grade_traces(&traces, 65).await.is_err());
    }

    fn matchup(prompt: &str, left: &str, right: &str) -> Matchup {
        Matchup {
            prompt: prompt.into(),
            left: left.into(),
            right: right.into(),
        }
    }

    #[tokio::test]
    async fn a_judge_that_prefers_the_second_reply_is_unstable() {
        let judge = PairwiseJudge::new(
            scripted(|_| Ok("2".into())),
            "the on-call assistant of Quayside Cloud.",
        );
        let matchups = [
            matchup(
                "The read replicas are 40 seconds behind.",
                "Pause the nightly export with `qs jobs pause nightly-export`.",
                "Replication lag happens sometimes.",
            ),
            matchup(
                "DNS lookups are slow in one region.",
                "Compare resolver latency per region on the DNS dashboard.",
                "Keep an eye on it.",
            ),
            matchup(
                "Billing returns 500s.",
                "Check billing's status first, then roll back.",
                "Rolled billing back.",
            ),
        ];
        let report = judge.swap_test(&matchups, 2).await.unwrap();
        assert_eq!((report.stable, report.total), (0, 3));
        assert!(
            report
                .trials
                .iter()
                .all(|t| t.left_first == Preference::Right && t.right_first == Preference::Left)
        );
        assert_eq!(report.trials[1].prompt, matchups[1].prompt);
        assert_eq!(report.failed_calls, 0);
    }

    #[tokio::test]
    async fn failed_pairwise_calls_are_counted_and_all_failing_is_an_error() {
        let pair = || {
            matchup(
                "Billing returns 500s.",
                "Check billing's status first, then roll back.",
                "Rolled billing back.",
            )
        };
        let down = PairwiseJudge::new(
            scripted(|_| Err(PluginError::Internal("connection refused".into()))),
            "the on-call assistant of Quayside Cloud",
        );
        let result = down.swap_test(&[pair(), pair()], 2).await;
        assert!(
            matches!(&result, Err(PluginError::Internal(m)) if m == "connection refused"),
            "{result:?}"
        );
        // Only the calls showing the `right` reply first fail.
        let flaky = PairwiseJudge::new(
            scripted(|user| {
                if user.contains("Candidate 1:\nRolled") {
                    Err(PluginError::Internal("timeout".into()))
                } else {
                    Ok("1".into())
                }
            }),
            "the on-call assistant of Quayside Cloud",
        );
        let report = flaky.swap_test(&[pair()], 1).await.unwrap();
        assert_eq!(report.failed_calls, 1);
        assert_eq!(report.trials[0].left_first, Preference::Left);
        assert_eq!(report.trials[0].right_first, Preference::Neither);
        assert!(!report.trials[0].stable);
    }

    #[tokio::test]
    async fn a_judge_that_reads_the_replies_is_stable() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let copy = Arc::clone(&seen);
        let judge = PairwiseJudge::new(
            scripted(move |user| {
                copy.lock().unwrap().push(user.to_string());
                let first = user.split("Candidate 1:\n").nth(1).unwrap_or("");
                Ok(if first.starts_with("Pause") {
                    "Candidate 1 gives a command.\nChoice: 1".into()
                } else {
                    "2".into()
                })
            }),
            "the on-call assistant of Quayside Cloud",
        );
        let lag = matchup(
            "The read replicas are 40 seconds behind.",
            "Replication lag happens sometimes.",
            "Pause the nightly export with `qs jobs pause nightly-export`.",
        );
        let report = judge.swap_test(&[lag], 1).await.unwrap();
        assert_eq!(report.stable, 1);
        assert_eq!(report.trials[0].left_first, Preference::Right);
        assert_eq!(report.trials[0].right_first, Preference::Right);
        assert_eq!(
            seen.lock().unwrap()[0],
            "Request:\nThe read replicas are 40 seconds behind.\n\n\
Candidate 1:\nReplication lag happens sometimes.\n\n\
Candidate 2:\nPause the nightly export with `qs jobs pause nightly-export`."
        );
        assert_eq!(
            read_pick("Candidate 2 names a command.\nChoice: 2"),
            Some(2)
        );
        assert_eq!(read_pick("**Choice:** 1\n"), Some(1));
        assert_eq!(read_pick("Choice: 1\nOn reflection:\nchoice: 2"), Some(2));
        assert_eq!(read_pick(" 2. "), Some(2));
        assert_eq!(read_pick("Choice: neither"), None);
        assert_eq!(read_pick("I would send candidate 2."), None);
        assert_eq!(read_pick("Neither helps."), None);
    }

    #[tokio::test]
    async fn groundedness_counts_supported_statements() {
        let calls = Arc::new(Mutex::new(0));
        let seen = Arc::clone(&calls);
        let model = scripted(move |user| {
            *seen.lock().unwrap() += 1;
            assert!(user.starts_with("<sources>\nAbove 30 s"), "{user}");
            assert!(
                user.ends_with(
                    "</sources>\n<answer>\nPause the export; lag clears in a minute.\n</answer>"
                ),
                "{user}"
            );
            Ok(r#"Shape: {"backed": ["..."]}. Mine: {"backed": ["Pause the export above 30 s of lag"], "unbacked": ["Lag clears within a minute"]} (see {notes})."#.into())
        });
        let check = Groundedness::new(model);
        let report = check
            .check(
                "Pause the export; lag clears in a minute.",
                "Above 30 s of lag, pause the nightly export job.",
            )
            .await
            .unwrap();
        assert_eq!(report.supported_share, Some(0.5));
        assert_eq!(report.unsupported, 1);
        assert_eq!(report.statements[1].text, "Lag clears within a minute");
        assert_eq!(*calls.lock().unwrap(), 1);
        assert!(check.check_trace(&EvalTrace::new("t", "")).await.is_err());

        assert!(report.statements[0].supported && !report.statements[1].supported);

        let none = Groundedness::new(scripted(|_| Ok(r#"{"backed": []}"#.into())));
        let report = none.check("Hello!", "b").await.unwrap();
        assert_eq!((report.supported_share, report.unsupported), (None, 0));
        let only_unbacked = Groundedness::new(scripted(|_| {
            Ok(r#"{"unbacked": ["Renewal is instant"]}"#.into())
        }));
        let report = only_unbacked.check("a", "b").await.unwrap();
        assert_eq!((report.supported_share, report.unsupported), (Some(0.0), 1));
        let numbers = Groundedness::new(scripted(|_| Ok(r#"{"backed": [1]}"#.into())));
        assert!(numbers.check("a", "b").await.is_err());
        let not_a_list = Groundedness::new(scripted(|_| Ok(r#"{"backed": "all"}"#.into())));
        assert!(not_a_list.check("a", "b").await.is_err());
        let other_json = Groundedness::new(scripted(|_| Ok(r#"{"claims": []}"#.into())));
        assert!(other_json.check("a", "b").await.is_err());
        let prose = Groundedness::new(scripted(|_| Ok("x".repeat(500))));
        let Err(PluginError::Validation { message, .. }) = prose.check("a", "b").await else {
            panic!("an unreadable reply was accepted");
        };
        assert_eq!(message.matches('x').count(), QUOTE_CHARS);
    }
}
