//! Ranking metrics: how well the ids a retriever returned, best first, cover
//! the ids a person marked relevant.
//!
//! Every metric counts each id once, at its first rank, and looks at the
//! first `k` distinct ids.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::check::EvalCase;
use super::trace::EvalTrace;
use crate::error::PluginError;

/// The first `k` distinct ids, in rank order.
fn top_k(retrieved: &[String], k: usize) -> Vec<&str> {
    let mut seen = HashSet::with_capacity(k.min(retrieved.len()));
    let mut top = Vec::with_capacity(k.min(retrieved.len()));
    for id in retrieved {
        if top.len() == k {
            break;
        }
        if seen.insert(id.as_str()) {
            top.push(id.as_str());
        }
    }
    top
}

fn hits(ranking: &[String], relevant_docs: &HashSet<String>, k: usize) -> usize {
    top_k(ranking, k)
        .into_iter()
        .filter(|id| relevant_docs.contains(*id))
        .count()
}

/// Hit rate at `k`: 1.0 for a ranking whose cut holds any id of
/// `relevant_docs`, 0.0 for one whose cut misses them all.
pub fn hit_rate(ranking: &[String], relevant_docs: &HashSet<String>, k: usize) -> f64 {
    if hits(ranking, relevant_docs, k) > 0 {
        1.0
    } else {
        0.0
    }
}

/// Recall at `k`: how many of `relevant_docs` the cut found, as a fraction
/// of all of them. An empty `relevant_docs` leaves nothing to find and
/// scores 0.0.
pub fn recall(ranking: &[String], relevant_docs: &HashSet<String>, k: usize) -> f64 {
    if relevant_docs.is_empty() {
        return 0.0;
    }
    hits(ranking, relevant_docs, k) as f64 / relevant_docs.len() as f64
}

/// Precision at `k`: the relevant ids in the cut divided by `k`, even when
/// the ranking holds fewer than `k` ids. A cut of 0 scores 0.0.
pub fn precision(ranking: &[String], relevant_docs: &HashSet<String>, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    hits(ranking, relevant_docs, k) as f64 / k as f64
}

/// Reciprocal rank: `1 / rank` of the first relevant id, ranks counted
/// from 1. With `k`, only the first `k` distinct ids are searched; a
/// ranking with no relevant id there scores 0.0.
pub fn reciprocal_rank(
    ranking: &[String],
    relevant_docs: &HashSet<String>,
    k: Option<usize>,
) -> f64 {
    top_k(ranking, k.unwrap_or(usize::MAX))
        .into_iter()
        .position(|id| relevant_docs.contains(id))
        .map_or(0.0, |i| 1.0 / (i + 1) as f64)
}

/// Normalized discounted cumulative gain at `k`: each id's grade over
/// `log2(rank + 1)`, divided by the same sum for the grades in descending
/// order; 0.0 when that ideal sum is 0. Grades must be finite and not
/// negative ([`score_retrieval`] refuses others), or the result can leave
/// `[0, 1]`.
pub fn ndcg(ranking: &[String], graded_docs: &BTreeMap<String, f64>, k: usize) -> f64 {
    let dcg: f64 = top_k(ranking, k)
        .into_iter()
        .enumerate()
        .map(|(i, id)| graded_docs.get(id).copied().unwrap_or(0.0) / discount(i))
        .sum();
    let mut ideal: Vec<f64> = graded_docs.values().copied().collect();
    ideal.sort_by(|a, b| b.total_cmp(a));
    let idcg: f64 = ideal
        .into_iter()
        .take(k)
        .enumerate()
        .map(|(i, grade)| grade / discount(i))
        .sum();
    if idcg == 0.0 { 0.0 } else { dcg / idcg }
}

/// `log2(rank + 1)` for the 0-based position `i`.
fn discount(i: usize) -> f64 {
    ((i + 2) as f64).log2()
}

/// Mean retrieval metrics over the cases that name relevant ids.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RetrievalScores {
    /// Cases averaged.
    pub cases: u64,
    /// The cut.
    pub k: usize,
    /// Mean [`hit_rate`].
    pub hit_rate: f64,
    /// Mean [`recall`].
    pub recall: f64,
    /// Mean [`precision`].
    pub precision: f64,
    /// Mean [`reciprocal_rank`] within `k`.
    pub mrr: f64,
    /// Mean [`ndcg`].
    pub ndcg: f64,
}

/// Average the metrics at `k` over every case with a non-empty
/// `expected.relevant_docs` whose trace exists. A case without
/// `expected.graded_docs` grades each relevant id 1.0.
///
/// # Errors
///
/// [`PluginError::Validation`] when `k` is 0, a grade is negative or not
/// finite (named by case), or no case qualifies.
pub fn score_retrieval(
    traces: &[EvalTrace],
    cases: &[EvalCase],
    k: usize,
) -> Result<RetrievalScores, PluginError> {
    if k == 0 {
        return Err(PluginError::Validation {
            schema: "k".to_string(),
            message: "retrieval needs k of at least 1".to_string(),
        });
    }
    let mut scores = RetrievalScores {
        cases: 0,
        k,
        hit_rate: 0.0,
        recall: 0.0,
        precision: 0.0,
        mrr: 0.0,
        ndcg: 0.0,
    };
    let by_id: HashMap<&str, &EvalTrace> = traces.iter().map(|t| (t.id.as_str(), t)).collect();
    for case in cases
        .iter()
        .filter(|c| !c.expected.relevant_docs.is_empty())
    {
        let Some(trace) = by_id.get(case.id.as_str()) else {
            continue;
        };
        if let Some((id, grade)) = case
            .expected
            .graded_docs
            .iter()
            .find(|(_, g)| !g.is_finite() || **g < 0.0)
        {
            return Err(PluginError::Validation {
                schema: "graded_docs".to_string(),
                message: format!(
                    "case `{}`: grade {grade} of `{id}` must be finite and not negative",
                    case.id
                ),
            });
        }
        let relevant: HashSet<String> = case.expected.relevant_docs.iter().cloned().collect();
        let flat;
        let grades = if case.expected.graded_docs.is_empty() {
            flat = relevant.iter().map(|id| (id.clone(), 1.0)).collect();
            &flat
        } else {
            &case.expected.graded_docs
        };
        let retrieved = &trace.retrieved;
        scores.cases += 1;
        scores.hit_rate += hit_rate(retrieved, &relevant, k);
        scores.recall += recall(retrieved, &relevant, k);
        scores.precision += precision(retrieved, &relevant, k);
        scores.mrr += reciprocal_rank(retrieved, &relevant, Some(k));
        scores.ndcg += ndcg(retrieved, grades, k);
    }
    if scores.cases == 0 {
        return Err(PluginError::Validation {
            schema: "relevant_docs".to_string(),
            message: "no case with `expected.relevant_docs` ids has a trace".to_string(),
        });
    }
    let n = scores.cases as f64;
    scores.hit_rate /= n;
    scores.recall /= n;
    scores.precision /= n;
    scores.mrr /= n;
    scores.ndcg /= n;
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::evals::check::Expected;

    fn ids(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn metrics_at_four_and_five() {
        let ranking = ids(&[
            "rb-dns-latency",
            "rb-api-latency",
            "rb-rollback",
            "rb-replica-lag",
            "rb-invoices",
        ]);
        let wanted: HashSet<String> = ids(&["rb-api-latency", "rb-invoices", "rb-cert-renewal"])
            .into_iter()
            .collect();
        assert_eq!(hit_rate(&ranking, &wanted, 4), 1.0);
        assert_eq!(hit_rate(&ranking, &wanted, 1), 0.0);
        assert!((recall(&ranking, &wanted, 4) - 1.0 / 3.0).abs() < 1e-12);
        assert!((recall(&ranking, &wanted, 5) - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(precision(&ranking, &wanted, 4), 0.25);
        assert_eq!(precision(&ranking, &wanted, 5), 0.4);
        // A cut longer than the ranking still divides by the cut.
        assert!((precision(&ranking, &wanted, 10) - 0.2).abs() < 1e-12);
        assert_eq!(reciprocal_rank(&ranking, &wanted, None), 0.5);
        assert_eq!(reciprocal_rank(&ranking, &wanted, Some(1)), 0.0);
        let grades = BTreeMap::from([
            ("rb-api-latency".to_string(), 3.0),
            ("rb-invoices".to_string(), 1.0),
            ("rb-cert-renewal".to_string(), 2.0),
        ]);
        // (3 / log2 3 + 1 / log2 6) / (3 + 2 / log2 3 + 1 / 2).
        assert!((ndcg(&ranking, &grades, 5) - 0.478729).abs() < 1e-6);
        assert_eq!(precision(&ranking, &wanted, 0), 0.0);
        assert_eq!(recall(&ranking, &HashSet::new(), 3), 0.0);
    }

    #[test]
    fn a_repeated_id_takes_one_place_in_the_cut() {
        let ranking = ids(&[
            "rb-rollback",
            "rb-rollback",
            "rb-rollback",
            "rb-api-latency",
        ]);
        let wanted: HashSet<String> = ids(&["rb-api-latency"]).into_iter().collect();
        assert_eq!(hit_rate(&ranking, &wanted, 2), 1.0);
        assert_eq!(precision(&ranking, &wanted, 2), 0.5);
        let both: HashSet<String> = ids(&["rb-rollback", "rb-api-latency"])
            .into_iter()
            .collect();
        assert_eq!(recall(&ranking, &both, 3), 1.0);
        assert_eq!(precision(&ranking, &both, 3), 2.0 / 3.0);
    }

    #[test]
    fn scores_average_over_qualifying_cases() {
        let mut trace = EvalTrace::new("replica-lag", "");
        trace.retrieved = ids(&["rb-api-latency", "rb-replica-lag"]);
        let case = EvalCase {
            id: "replica-lag".into(),
            input: String::new(),
            expected: Expected {
                relevant_docs: ids(&["rb-replica-lag"]),
                ..Expected::default()
            },
            metadata: serde_json::Map::new(),
        };
        let other = EvalCase {
            id: "dns-slow".into(),
            input: String::new(),
            expected: Expected::default(),
            metadata: serde_json::Map::new(),
        };
        let scores = score_retrieval(&[trace.clone()], &[case.clone(), other.clone()], 2).unwrap();
        assert_eq!(scores.cases, 1);
        assert_eq!(scores.mrr, 0.5);
        assert_eq!(scores.precision, 0.5);
        assert!(
            score_retrieval(std::slice::from_ref(&trace), std::slice::from_ref(&case), 0).is_err()
        );
        assert!(score_retrieval(std::slice::from_ref(&trace), &[other], 2).is_err());
        let mut negative = case;
        negative.expected.graded_docs = BTreeMap::from([("rb-replica-lag".to_string(), -1.0)]);
        assert!(score_retrieval(&[trace], &[negative], 2).is_err());
    }
}
