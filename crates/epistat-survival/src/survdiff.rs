//! The log-rank test and the G-rho family for two or more groups, and the
//! one-sample test against expected survival, as `survival::survdiff`.
//!
//! # Method
//!
//! Take one stratum. At each distinct event time `t` let `n` be the number at
//! risk, `d` the number of events and `n_j` the number at risk in group `j`.
//! Under the hypothesis that the groups share one hazard, group `j` expects
//! `d n_j / n` of the events, and the counts of the groups, given `n` and `d`,
//! are multivariate hypergeometric with covariance
//!
//! ```text
//! d (n - d) / (n - 1) * (n_j [j = l] / n  -  n_j n_l / n^2).
//! ```
//!
//! The G-rho weight `w(t) = S(t-)^rho` is the left-continuous Kaplan-Meier
//! estimate of the pooled stratum raised to `rho`. Weighting the observed
//! count of each time by `w`, the expected count `w d n_j / n` and the
//! covariance by `w^2` gives, summed over the event times of every stratum,
//! the observed counts `O_j`, the expected counts `E_j` and the variance
//! matrix `V`. `rho = 0` is the log-rank test, `rho = 1` is the Peto and Peto
//! modification of the Gehan-Wilcoxon test that Harrington and Fleming
//! describe. Any finite `rho` is accepted.
//!
//! The statistic is `(O - E)' V^- (O - E)`, chi-square distributed with the
//! rank of `V` degrees of freedom. The groups' counts are tied together, since
//! `O - E` and every row of `V` sum to zero, so `V` has rank at most one less
//! than the number of groups, and a generalised inverse is needed. `V` is
//! symmetric and small, so it is diagonalised by cyclic Jacobi rotations, an
//! eigenvalue below the rank tolerance is treated as zero, and the statistic is
//! the sum over the other eigenvalues of `(u' (O - E))^2 / lambda` with `u` the
//! eigenvector. This is the same number as `survdiff` gets by dropping the
//! first group and solving, because on the subspace where `O - E` lives the
//! generalised inverse is unique. A group that is never at risk when an event
//! occurs has a zero row and column in `V`, which `survdiff` drops by hand
//! and this drops by its zero eigenvalue.
//!
//! # Errors of the computed numbers
//!
//! `O_j`, `E_j` and `V` are sums over at most `m` event times of terms that
//! are bounded by the expected count, so each carries a relative error of the
//! order `m (1 + |rho|) eps`, the second factor from the powers of the product
//! of up to `m` Kaplan-Meier factors. The variance is a sum of non-negative
//! terms with one subtraction per term. The null eigenvalue of `V` is
//! computed as about `m eps` times the largest. Jacobi's eigenvalues have an
//! absolute error of a small multiple of `k eps lambda_max`. The rank
//! tolerance is therefore `4 (m + k) eps lambda_max`, an eigenvalue below it
//! is zero, and the statistic has a relative error of order
//! `(m + k) eps lambda_max / lambda_min` over the retained eigenvalues, the
//! condition number of `V` on its range. The p-value follows through the
//! chi-square tail.
//!
//! # What survdiff supports
//!
//! Right-censored data only. A start column (counting-process data) and
//! several event codes (competing risks, multi-state) are refused, as
//! `survdiff` refuses them. `survdiff` has no case weights, so weights other
//! than 0 and 1 are refused here, and a row of weight 0 is left out.
//! Stratification is the stratum column of the data.
//!
//! # References
//!
//! - Mantel N (1966). Evaluation of survival data and two new rank order
//!   statistics arising in its consideration. Cancer Chemotherapy Reports
//!   50:163-170.
//! - Peto R, Peto J (1972). Asymptotically efficient rank invariant test
//!   procedures. Journal of the Royal Statistical Society A 135:185-207.
//! - Harrington DP, Fleming TR (1982). A class of rank test procedures for
//!   censored survival data. Biometrika 69:553-566.
//! - Therneau TM, Grambsch PM (2000). Modeling Survival Data: Extending the
//!   Cox Model. Springer.

use rayon::prelude::*;

use epistat_core::{Covariance, InputError};
use epistat_linalg::eigen::pinv_quadratic_form;
use epistat_stats::dist::chi_square::sf as chi_square_sf;

use crate::check::check_lengths;
use crate::error::{Error, Result};
use crate::surv::SurvData;
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;

/// Strata handled by one task. The partial sums of the variance matrix are
/// formed per block of this many strata and added in block order, so the
/// result does not depend on the number of threads.
const STRATA_PER_BLOCK: usize = 1024;


/// The result of [`fn@test`]. Matrices are row-major.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Survdiff {
    /// The caller's code of each group present among the rows used, ascending.
    pub groups: Vec<u32>,
    /// The number of rows used in each group.
    pub n: Vec<usize>,
    /// The weighted observed events of each group, over all strata.
    pub observed: Vec<f64>,
    /// The weighted expected events of each group, over all strata.
    pub expected: Vec<f64>,
    /// The variance matrix of the expected counts, `groups` by `groups`,
    /// summed over the strata.
    pub covariance: Covariance,
    /// The caller's stratum code of each stratum with rows used, ascending, or
    /// `None` without a stratum column.
    pub strata: Option<Vec<u32>>,
    /// The number of strata with rows used, 1 without a stratum column.
    pub n_strata: usize,
    /// Observed events per stratum and group, `n_strata * groups`.
    pub observed_by_stratum: Vec<f64>,
    /// Expected events per stratum and group, `n_strata * groups`.
    pub expected_by_stratum: Vec<f64>,
    /// The chi-square statistic, or `None` when the variance matrix has rank
    /// 0, when no stratum has an event.
    pub statistic: Option<f64>,
    /// The degrees of freedom, the rank of the variance matrix.
    pub df: Option<usize>,
    /// The upper tail of the chi-square distribution at the statistic.
    pub p_value: Option<f64>,
    /// The number of distinct event times summed over, counted within strata.
    pub n_event_times: usize,
    /// The number of rows of the data, including rows of weight 0.
    pub n_rows: usize,
    /// The number of rows used, which are the rows of weight 1.
    pub n_used: usize,
}

/// The one-sample test of [`one_sample`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OneSample {
    /// The observed events.
    pub observed: f64,
    /// The expected events, the sum of `-ln` of the expected survival.
    pub expected: f64,
    /// The variance of the observed minus the expected.
    pub variance: f64,
    /// The chi-square statistic on one degree of freedom, or `None` when the
    /// variance is 0.
    pub statistic: Option<f64>,
    /// The upper tail of the chi-square distribution on one degree of freedom.
    pub p_value: Option<f64>,
    /// The number of rows of the data, including rows of weight 0.
    pub n_rows: usize,
    /// The number of rows used.
    pub n_used: usize,
}

/// What the data must be for survdiff, and the rows it uses.
fn prepare<'a>(data: &SurvData<'a>, opts: &SurvdiffOptions) -> Result<SurvData<'a>> {
    let data = data.clone().with_timefix(opts.timefix)?;
    let surv = data.followup();
    if surv.start().is_some() {
        return Err(Error::not_applicable(
            "survdiff is defined for right-censored data: leave the start column out",
        ));
    }
    if surv.n_codes() != 1 {
        return Err(Error::not_applicable(
            "survdiff is defined for one event type: n_codes must be 1",
        ));
    }
    if !opts.rho.is_finite() {
        return Err(Error::options("rho must be finite"));
    }
    #[expect(clippy::float_cmp, reason = "a weight of 0 or 1 is exact")]
    if data
        .weight()
        .is_some_and(|w| w.iter().any(|&w| w != 0.0 && w != 1.0))
    {
        return Err(Error::value(
            "survdiff has no case weights: a weight is 0, to leave the row out, or 1",
        ));
    }
    if data.n_used() == 0 {
        return Err(Error::no_information(
            "no row has weight 1, so there is nothing to test",
        ));
    }
    Ok(data)
}

/// The partial result of one block of strata.
struct Block {
    variance: Vec<f64>,
    observed: Vec<f64>,
    expected: Vec<f64>,
    event_times: usize,
}


/// One stratum, with its rows ordered by time. Adds to `observed`, `expected`
/// and `variance`, and returns the number of event times.
#[expect(clippy::too_many_arguments, reason = "the pieces of one pass")]
#[expect(clippy::float_cmp, reason = "tied times are equal after the tie rule")]
#[expect(
    clippy::cast_precision_loss,
    reason = "counts of rows are exact below 2^53"
)]
fn one_stratum(
    rows: &[u32],
    grp: &[u32],
    time: &[f64],
    status: &[i32],
    rho: f64,
    risk: &mut [f64],
    observed: &mut [f64],
    expected: &mut [f64],
    variance: &mut [f64],
) -> usize {
    let k = risk.len();
    risk.fill(0.0);
    for &g in grp {
        risk[g as usize] += 1.0;
    }
    let mut at_risk = rows.len() as f64;
    // The Kaplan-Meier estimate just before the current time, pooled over
    // the groups of the stratum.
    let mut km = 1.0_f64;
    let mut event_times = 0;
    let mut i = 0;
    while i < rows.len() {
        let t = time[rows[i] as usize];
        let mut j = i;
        let mut deaths = 0.0;
        while j < rows.len() && time[rows[j] as usize] == t {
            deaths += f64::from(status[rows[j] as usize]);
            j += 1;
        }
        if deaths > 0.0 {
            event_times += 1;
            let w = if rho == 0.0 { 1.0 } else { km.powf(rho) };
            for idx in i..j {
                if status[rows[idx] as usize] != 0 {
                    observed[grp[idx] as usize] += w;
                }
            }
            for g in 0..k {
                if risk[g] > 0.0 {
                    expected[g] += w * deaths * risk[g] / at_risk;
                }
            }
            if at_risk > 1.0 {
                let scale = w * w * deaths * (at_risk - deaths) / (at_risk * (at_risk - 1.0));
                for a in 0..k {
                    if risk[a] == 0.0 {
                        continue;
                    }
                    let term = scale * risk[a];
                    variance[a * k + a] += term;
                    for b in 0..k {
                        variance[a * k + b] -= term * risk[b] / at_risk;
                    }
                }
            }
        }
        if rho != 0.0 {
            km *= (at_risk - deaths) / at_risk;
        }
        for &g in &grp[i..j] {
            risk[g as usize] -= 1.0;
        }
        at_risk -= (j - i) as f64;
        i = j;
    }
    event_times
}

/// `d' V^- d` for a symmetric non-negative `V` of order `k` by its
/// eigendecomposition, with the rank of `V`. The statistic is `None` for rank 0.
#[expect(clippy::cast_precision_loss, reason = "counts are far below 2^53")]
fn quadratic_form(v: &[f64], d: &[f64], event_times: usize) -> (Option<f64>, usize) {
    let k = d.len();
    let rank_tolerance = |largest: f64| 4.0 * (event_times + k) as f64 * f64::EPSILON * largest;
    match pinv_quadratic_form(v, d, rank_tolerance) {
        Some((statistic, rank)) => (Some(statistic), rank),
        None => (None, 0),
    }
}


