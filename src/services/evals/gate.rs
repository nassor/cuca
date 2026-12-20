//! Release gates: a pass-rate floor over every row of a run, plus floors on
//! named checks.

use std::collections::BTreeMap;

use super::check::{CheckResult, EvalResults, Outcome, tally};
use crate::error::PluginError;

/// The pass-rate floors a run must meet to ship.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Gates {
    /// The floor on the pass rate over every non-skipped row.
    pub overall: f64,
    /// Floors on single checks (or judges), by name.
    pub floors: BTreeMap<String, f64>,
}

/// The outcome of one named floor.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Floor {
    /// The check name.
    pub check: String,
    /// Its pass rate over non-skipped rows (0.0 when there are none).
    pub rate: f64,
    /// The floor it had to reach.
    pub floor: f64,
    /// Non-skipped rows the rate counts.
    pub rows: u64,
    /// The rate reached the floor over at least one row.
    pub met: bool,
}

/// The outcome of every gate.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GateReport {
    /// The pass rate over every non-skipped row (0.0 when there are none).
    pub overall_rate: f64,
    /// The overall rate reached its floor over at least one row.
    pub overall_met: bool,
    /// The named floors, in name order.
    pub floors: Vec<Floor>,
    /// The overall floor and every named floor were met.
    pub ship: bool,
    /// Every failing row.
    pub failures: Vec<CheckResult>,
}

fn rate(value: f64, what: &str) -> Result<(), PluginError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(PluginError::Validation {
            schema: what.to_string(),
            message: format!("a pass-rate floor must lie in [0, 1], got {value}"),
        })
    }
}

impl Gates {
    /// A floor of `overall` on the whole run and `floors` on named checks.
    ///
    /// # Errors
    ///
    /// [`PluginError::Validation`] for a floor that is not a finite number in
    /// `[0, 1]`.
    pub fn new(overall: f64, floors: BTreeMap<String, f64>) -> Result<Self, PluginError> {
        rate(overall, "overall")?;
        for (name, value) in &floors {
            rate(*value, name)?;
        }
        Ok(Self { overall, floors })
    }

    /// Apply the floors to `results`. A floor over no non-skipped row is not
    /// met: nothing was measured against it.
    pub fn evaluate(&self, results: &EvalResults) -> GateReport {
        let (passed, judged) = tally(results.rows.iter());
        let overall_rate = share(passed, judged);
        let overall_met = judged > 0 && overall_rate >= self.overall;
        let floors: Vec<Floor> = self
            .floors
            .iter()
            .map(|(name, floor)| {
                let (passed, judged) = tally(results.rows.iter().filter(|r| r.check == *name));
                let rate = share(passed, judged);
                Floor {
                    check: name.clone(),
                    rate,
                    floor: *floor,
                    rows: judged,
                    met: judged > 0 && rate >= *floor,
                }
            })
            .collect();
        let ship = overall_met && floors.iter().all(|f| f.met);
        GateReport {
            overall_rate,
            overall_met,
            floors,
            ship,
            failures: results
                .rows
                .iter()
                .filter(|r| r.outcome == Outcome::Fail)
                .cloned()
                .collect(),
        }
    }
}

fn share(passed: u64, judged: u64) -> f64 {
    if judged == 0 {
        0.0
    } else {
        passed as f64 / judged as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(case: usize, check: &str, outcome: Outcome) -> CheckResult {
        CheckResult {
            case: format!("c{case}"),
            check: check.into(),
            outcome,
            detail: String::new(),
        }
    }

    #[test]
    fn every_named_floor_met_does_not_ship_a_run_below_the_overall_floor() {
        let mut results = EvalResults::default();
        for case in 0..4 {
            results.rows.push(row(case, "answered", Outcome::Pass));
            let outcome = if case % 2 == 0 {
                Outcome::Pass
            } else {
                Outcome::Fail
            };
            results.rows.push(row(case, "valid_calls", outcome));
        }
        let floors = BTreeMap::from([
            ("answered".to_string(), 1.0),
            ("valid_calls".to_string(), 0.5),
        ]);
        let report = Gates::new(0.8, floors.clone()).unwrap().evaluate(&results);
        assert_eq!(report.overall_rate, 0.75);
        assert!(!report.overall_met);
        assert!(report.floors.iter().all(|f| f.met));
        assert_eq!(report.floors[1].rate, 0.5);
        assert_eq!(report.floors[1].rows, 4);
        assert!(!report.ship);
        assert_eq!(report.failures.len(), 2);
        assert!(Gates::new(0.75, floors).unwrap().evaluate(&results).ship);
    }

    #[test]
    fn a_gate_over_nothing_fails_and_bad_floors_are_refused() {
        let mut results = EvalResults::default();
        results.rows.push(row(0, "a", Outcome::Pass));
        results.rows.push(row(0, "skipper", Outcome::Skip));
        let gates = Gates::new(0.0, BTreeMap::from([("skipper".to_string(), 0.0)])).unwrap();
        let report = gates.evaluate(&results);
        assert!(report.overall_met);
        assert!(!report.floors[0].met);
        assert_eq!(report.floors[0].rows, 0);
        assert!(!report.ship);
        assert!(
            !Gates::new(1.0, BTreeMap::new())
                .unwrap()
                .evaluate(&EvalResults::default())
                .overall_met
        );
        assert!(Gates::new(1.5, BTreeMap::new()).is_err());
        assert!(Gates::new(0.5, BTreeMap::from([("x".to_string(), f64::NAN)])).is_err());
    }
}
