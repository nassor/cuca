//! Live runs: the application under test as an [`EvalTarget`], and the
//! bounded fan-out of cases over it.

use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use super::check::EvalCase;
use super::judge::map_bounded;
use super::trace::{EvalLimits, EvalTrace, Span};
use crate::client::CucaClient;
use crate::error::{CucaError, PluginError};
use crate::request::{UnifiedRequest, UnifiedResponse};
use crate::types::MessageContentBlock;

/// The application under test: one case in, the trace of its run out.
///
/// The seam for a developer's own agent loop: build the trace with
/// [`EvalTrace::new`] (id and input of the case) and
/// [`EvalTrace::push_span`] for each step.
pub trait EvalTarget: Send + Sync {
    /// Run one case.
    fn run<'a>(
        &'a self,
        case: &'a EvalCase,
    ) -> Pin<Box<dyn Future<Output = Result<EvalTrace, PluginError>> + Send + 'a>>;
}

/// An [`EvalTarget`] that sends each case's input as the last user message
/// of a request template through a [`CucaClient`].
pub struct ClientTarget {
    client: Arc<CucaClient>,
    template: UnifiedRequest,
    limits: EvalLimits,
}

impl ClientTarget {
    /// Run cases through `client`, each as `template` plus the case's input.
    pub fn new(client: Arc<CucaClient>, template: UnifiedRequest, limits: EvalLimits) -> Self {
        Self {
            client,
            template,
            limits,
        }
    }
}

impl EvalTarget for ClientTarget {
    fn run<'a>(
        &'a self,
        case: &'a EvalCase,
    ) -> Pin<Box<dyn Future<Output = Result<EvalTrace, PluginError>> + Send + 'a>> {
        Box::pin(async move {
            let request = self.template.clone().add_user_message(case.input.clone());
            let started = Instant::now();
            let (blocks, response) = drain(&self.client, request.clone())
                .await
                .map_err(|e| PluginError::Internal(e.to_string()))?;
            // The handle stays empty on the orchestrator path without a
            // prompt cache: rebuild what the stream showed.
            let response = response.unwrap_or_else(|| UnifiedResponse {
                model: request.model.clone(),
                provider: self.client.selected_provider().clone(),
                duration_secs: started.elapsed().as_secs_f64(),
                prompt_tokens: 0,
                completion_tokens: 0,
                finish_reason: None,
                content: blocks,
                prompt_cache_usage: None,
                usage: None,
            });
            EvalTrace::from_response(case.id.clone(), &request, &response, &self.limits)
        })
    }
}

/// Send `request` and read its stream to the end: the blocks, and the
/// terminal response when the client recorded one.
pub(crate) async fn drain(
    client: &CucaClient,
    request: UnifiedRequest,
) -> Result<(Vec<MessageContentBlock>, Option<UnifiedResponse>), CucaError> {
    let (mut stream, handle) = client.generate_stream_with_response(request).await?;
    let mut blocks = Vec::new();
    while let Some(item) = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        blocks.push(item?);
    }
    Ok((blocks, handle.take()))
}

/// Run every case through `target`, at most `max_concurrency` at once;
/// traces keep the cases' order.
///
/// An error from the target does not abort the fan-out: that case's trace
/// carries one [`EvalTrace::TARGET_FAILED`] error span holding the error
/// text instead of an answer, the other cases go on, and every check marks
/// the failed case as failing, so the report shows it.
///
/// # Errors
///
/// [`PluginError::Validation`] for more than `limits.max_traces` cases or a
/// repeated case id (both before any call), `max_concurrency` outside
/// `1..=64`, a target's trace whose id is not its case's, or a target's
/// trace with too many spans; [`PluginError::Internal`] when a task
/// panicked.
pub async fn run_cases(
    target: Arc<dyn EvalTarget>,
    cases: &[EvalCase],
    max_concurrency: usize,
    limits: &EvalLimits,
) -> Result<Vec<EvalTrace>, PluginError> {
    if cases.len() > limits.max_traces {
        return Err(PluginError::Validation {
            schema: "max_traces".to_string(),
            message: format!(
                "{} cases, over max_traces of {}",
                cases.len(),
                limits.max_traces
            ),
        });
    }
    let mut ids = std::collections::HashSet::with_capacity(cases.len());
    if let Some(case) = cases.iter().find(|c| !ids.insert(c.id.as_str())) {
        return Err(PluginError::Validation {
            schema: "id".to_string(),
            message: format!("case id `{}` appears twice", case.id),
        });
    }
    let traces = map_bounded(cases.to_vec(), max_concurrency, |case| {
        let target = Arc::clone(&target);
        Box::pin(async move {
            match target.run(&case).await {
                Ok(trace) => trace,
                Err(error) => {
                    let mut trace = EvalTrace::new(case.id, case.input);
                    trace
                        .spans
                        .push(Span::error("", EvalTrace::TARGET_FAILED, error.to_string()));
                    trace
                }
            }
        })
    })
    .await?;
    if let Some((case, trace)) = cases.iter().zip(&traces).find(|(c, t)| c.id != t.id) {
        return Err(PluginError::Validation {
            schema: "id".to_string(),
            message: format!(
                "the target answered case `{}` with a trace of id `{}`",
                case.id, trace.id
            ),
        });
    }
    limits.check(&traces)?;
    Ok(traces)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::evals::check::{BuiltinCheck, CheckSet, Expected, Outcome};

    struct Echo;

    impl EvalTarget for Echo {
        fn run<'a>(
            &'a self,
            case: &'a EvalCase,
        ) -> Pin<Box<dyn Future<Output = Result<EvalTrace, PluginError>> + Send + 'a>> {
            Box::pin(async move {
                if case.input == "fail" {
                    return Err(PluginError::Internal("refused".into()));
                }
                let mut trace = EvalTrace::new(case.id.clone(), case.input.clone());
                trace.output = case.input.to_uppercase();
                Ok(trace)
            })
        }
    }

    fn case(id: &str, input: &str) -> EvalCase {
        EvalCase {
            id: id.into(),
            input: input.into(),
            expected: Expected::default(),
            metadata: serde_json::Map::new(),
        }
    }

    #[tokio::test]
    async fn a_failed_case_becomes_a_failing_trace() {
        let cases = [case("a", "hi"), case("b", "fail"), case("c", "yo")];
        let traces = run_cases(Arc::new(Echo), &cases, 2, &EvalLimits::default())
            .await
            .unwrap();
        assert_eq!(
            traces.iter().map(|t| t.id.as_str()).collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
        assert_eq!(traces[0].output, "HI");
        assert!(traces[1].failure().unwrap().contains("refused"));
        let results = CheckSet::new()
            .with("answered", BuiltinCheck::output_not_empty())
            .unwrap()
            .run(&traces, &cases)
            .unwrap();
        let outcomes: Vec<Outcome> = results.rows.iter().map(|r| r.outcome).collect();
        assert_eq!(outcomes, [Outcome::Pass, Outcome::Fail, Outcome::Pass]);
        let tight = EvalLimits::new(2, 8).unwrap();
        assert!(run_cases(Arc::new(Echo), &cases, 2, &tight).await.is_err());
    }
}
