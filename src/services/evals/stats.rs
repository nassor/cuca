//! The statistics an eval reports: confidence intervals on failure rates, a
//! paired test between two runs, and agreement between two labellers.
//!
//! Standard formulas only: the Wilson score interval, McNemar's exact test
//! (two-sided binomial over the discordant pairs) and Cohen's kappa.

use std::collections::HashMap;
use std::hash::Hash;

use crate::error::PluginError;

/// A binary judgment of one case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Label {
    /// The case meets the criterion.
    Pass,
    /// The case fails the criterion.
    Fail,
}

impl Label {
    /// `PASS` or `FAIL`, trimmed, ASCII case-insensitive.
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        if text.eq_ignore_ascii_case("PASS") {
            Some(Self::Pass)
        } else if text.eq_ignore_ascii_case("FAIL") {
            Some(Self::Fail)
        } else {
            None
        }
    }

    /// `PASS` or `FAIL`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
        }
    }
}

/// The 95 % Wilson score interval for a proportion of `k` out of `n`
/// (a failure rate, a pass rate), clamped to `[0, 1]`. With `n` of 0 nothing
/// was measured, so every rate stays possible: `(0.0, 1.0)`. The lower bound
/// is exactly 0.0 when `k` is 0 and the upper exactly 1.0 when `k` is `n`,
/// as the formula gives before floating-point rounding. Expects `k <= n`;
/// above it the result is NaN.
pub fn wilson_interval(k: u64, n: u64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    const Z: f64 = 1.96;
    let (none, all) = (k == 0, k == n);
    let n = n as f64;
    let p = k as f64 / n;
    let z2 = Z * Z;
    let denominator = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denominator;
    let half = Z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt() / denominator;
    (
        if none {
            0.0
        } else {
            (center - half).clamp(0.0, 1.0)
        },
        if all {
            1.0
        } else {
            (center + half).clamp(0.0, 1.0)
        },
    )
}

/// McNemar's exact test between two runs over the same cases.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct McNemar {
    /// Cases labelled `FAIL` in the first run and `PASS` in the second.
    pub improved: u64,
    /// Cases labelled `PASS` in the first run and `FAIL` in the second.
    pub regressed: u64,
    /// Two-sided exact p-value: the chance of a split at least this uneven if
    /// the change made no difference.
    pub p_value: f64,
}

/// McNemar's exact test over paired labels (`before[i]` and `after[i]` are
/// one case).
///
/// # Errors
///
/// [`PluginError::Validation`] when the series differ in length.
pub fn mcnemar_exact(before: &[Label], after: &[Label]) -> Result<McNemar, PluginError> {
    same_length(before.len(), after.len(), "mcnemar")?;
    let mut improved = 0u64;
    let mut regressed = 0u64;
    for (b, a) in before.iter().zip(after) {
        match (b, a) {
            (Label::Fail, Label::Pass) => improved += 1,
            (Label::Pass, Label::Fail) => regressed += 1,
            _ => {}
        }
    }
    Ok(McNemar {
        improved,
        regressed,
        p_value: binomial_two_sided(improved, regressed),
    })
}

/// `min(1, 2 * P(X <= min(a, b)))` for `X ~ Binomial(a + b, 1/2)`, summed in
/// log space so no term overflows or underflows.
fn binomial_two_sided(a: u64, b: u64) -> f64 {
    let n = a + b;
    if n == 0 {
        return 1.0;
    }
    let k = a.min(b);
    let nf = n as f64;
    // Online log-sum-exp over ln C(n, i), i = 0..=k: `sum` is the sum of
    // `exp(term - max)` so far.
    let mut ln_choose = 0.0f64;
    let mut max = 0.0f64;
    let mut sum = 1.0f64;
    for i in 1..=k {
        ln_choose += ((n - i + 1) as f64).ln() - (i as f64).ln();
        if ln_choose > max {
            sum = sum * (max - ln_choose).exp() + 1.0;
            max = ln_choose;
        } else {
            sum += (ln_choose - max).exp();
        }
    }
    let ln_tail = max + sum.ln() - nf * std::f64::consts::LN_2;
    (2.0 * ln_tail.exp()).min(1.0)
}

fn same_length(a: usize, b: usize, schema: &str) -> Result<(), PluginError> {
    if a == b {
        Ok(())
    } else {
        Err(PluginError::Validation {
            schema: schema.to_string(),
            message: format!("the two series differ in length: {a} and {b}"),
        })
    }
}

fn paired(a: usize, b: usize, schema: &str) -> Result<(), PluginError> {
    same_length(a, b, schema)?;
    if a == 0 {
        return Err(PluginError::Validation {
            schema: schema.to_string(),
            message: "the series are empty".to_string(),
        });
    }
    Ok(())
}

/// The fraction of paired positions that carry the same label in `a` and
/// `b`.
///
/// # Errors
///
/// [`PluginError::Validation`] for series of unequal length or empty ones.
pub fn observed_agreement<L: Eq>(a: &[L], b: &[L]) -> Result<f64, PluginError> {
    paired(a.len(), b.len(), "agreement")?;
    let agree = a.iter().zip(b).filter(|(x, y)| x == y).count();
    Ok(agree as f64 / a.len() as f64)
}

/// Cohen's kappa of two labellers: how far their [`observed_agreement`]
/// exceeds the agreement two independent labellers with the same label
/// frequencies would reach, scaled so that 1 is full agreement and 0 is no
/// better than that baseline. When both wrote one and the same label on
/// every position the baseline is already full agreement, and the result is
/// `1.0`.
///
/// # Errors
///
/// [`PluginError::Validation`] for series of unequal length or empty ones.
pub fn cohens_kappa<L: Eq + Hash>(a: &[L], b: &[L]) -> Result<f64, PluginError> {
    let observed = observed_agreement(a, b)?;
    let n = a.len() as f64;
    let mut counts: HashMap<&L, (u64, u64)> = HashMap::new();
    for x in a {
        counts.entry(x).or_default().0 += 1;
    }
    for y in b {
        counts.entry(y).or_default().1 += 1;
    }
    let expected: f64 = counts
        .values()
        .map(|&(ca, cb)| (ca as f64 / n) * (cb as f64 / n))
        .sum();
    if (1.0 - expected).abs() < f64::EPSILON {
        return Ok(1.0);
    }
    Ok((observed - expected) / (1.0 - expected))
}

/// The indices at which `a` and `b` hold different labels, compared up to
/// the shorter series.
pub fn mismatches<L: Eq>(a: &[L], b: &[L]) -> Vec<usize> {
    a.iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| x != y)
        .map(|(i, _)| i)
        .collect()
}

/// SplitMix64: the deterministic source of bootstrap resamples.
pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// An index in `0..len`; `len` must not be 0.
    pub(crate) fn index(&mut self, len: usize) -> usize {
        (self.next() % len as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round3(x: f64) -> f64 {
        (x * 1000.0).round() / 1000.0
    }

    #[test]
    fn wilson_matches_the_formula() {
        let (lo, hi) = wilson_interval(3, 40);
        assert_eq!((round3(lo), round3(hi)), (0.026, 0.199));
        let (lo, hi) = wilson_interval(11, 60);
        assert_eq!((round3(lo), round3(hi)), (0.106, 0.299));
        assert_eq!(wilson_interval(0, 0), (0.0, 1.0));
        for n in 1..=200 {
            assert_eq!(wilson_interval(0, n).0, 0.0, "n = {n}");
            assert_eq!(wilson_interval(n, n).1, 1.0, "n = {n}");
        }
        let (_, hi) = wilson_interval(0, 12);
        assert!(hi > 0.0 && hi < 1.0);
        let (lo, hi) = wilson_interval(12, 12);
        assert!(lo > 0.0 && lo < 1.0);
        assert_eq!(hi, 1.0);
    }

    #[test]
    fn mcnemar_is_exact_and_stable_for_large_counts() {
        let m = mcnemar_exact(&[Label::Fail; 5], &[Label::Pass; 5]).unwrap();
        assert_eq!((m.improved, m.regressed), (5, 0));
        assert!((m.p_value - 0.0625).abs() < 1e-12, "{}", m.p_value);

        // 7 improved, 2 regressed, 3 unchanged: 2 * (1 + 9 + 36) / 512.
        use Label::{Fail as F, Pass as P};
        let before = [F, F, F, F, F, F, F, P, P, P, F, P];
        let after = [P, P, P, P, P, P, P, F, F, P, F, P];
        let m = mcnemar_exact(&before, &after).unwrap();
        assert_eq!((m.improved, m.regressed), (7, 2));
        assert!((m.p_value - 92.0 / 512.0).abs() < 1e-12, "{}", m.p_value);

        let mut before = vec![Label::Fail; 2000];
        before.extend(vec![Label::Pass; 2000]);
        let mut after = vec![Label::Pass; 2000];
        after.extend(vec![Label::Fail; 2000]);
        let m = mcnemar_exact(&before, &after).unwrap();
        assert!(m.p_value.is_finite());
        assert_eq!(m.p_value, 1.0);
        assert_eq!(mcnemar_exact(&[], &[]).unwrap().p_value, 1.0);
        assert!(mcnemar_exact(&[Label::Pass], &[]).is_err());
    }

    #[test]
    fn agreement_and_kappa() {
        use Label::{Fail as F, Pass as P};
        let a = [P, P, F, F, P, F];
        let b = [P, F, F, F, P, P];
        // Observed 4/6, chance 1/2: kappa (2/3 - 1/2) / (1 - 1/2) = 1/3.
        assert!((observed_agreement(&a, &b).unwrap() - 4.0 / 6.0).abs() < 1e-12);
        assert!((cohens_kappa(&a, &b).unwrap() - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(cohens_kappa(&a, &a).unwrap(), 1.0);
        assert_eq!(mismatches(&a, &b), vec![1, 5]);
        assert!(observed_agreement::<Label>(&[], &[]).is_err());
        let one_label = [F; 4];
        assert_eq!(cohens_kappa(&one_label, &one_label).unwrap(), 1.0);
    }

    #[test]
    fn labels_parse_loosely() {
        assert_eq!(Label::parse(" pass\n"), Some(Label::Pass));
        assert_eq!(Label::parse("FAIL"), Some(Label::Fail));
        assert_eq!(Label::parse("maybe"), None);
        assert_eq!(serde_json::to_string(&Label::Pass).unwrap(), "\"PASS\"");
    }

    #[test]
    fn splitmix_is_deterministic() {
        let mut a = SplitMix64(7);
        let mut b = SplitMix64(7);
        for _ in 0..10 {
            assert_eq!(a.next(), b.next());
        }
        assert!(SplitMix64(1).index(5) < 5);
    }
}
