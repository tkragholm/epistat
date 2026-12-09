//! The performance of an estimator in a simulation study, with the Monte
//! Carlo standard error of each measure.
//!
//! # Measures
//!
//! With $n$ replicates, estimates $t_i$, model standard errors $s_i$, true
//! values $\theta_i$, $\bar t$ the mean estimate and $z$ the normal quantile at
//! the level's upper probability, the measures of Morris, White and
//! Crowther \[1\] (their Table 6) are
//!
//! $$
//! \begin{aligned}
//! \text{mean} &= \bar t = \frac{1}{n} \sum_{i=1}^{n} t_i, \cr
//! \text{bias} &= \frac{1}{n} \sum_{i=1}^{n} (t_i - \theta_i), \cr
//! \text{empirical SE} &= E = \sqrt{\frac{1}{n - 1} \sum_{i=1}^{n} (t_i - \bar t)^2}, \cr
//! \text{model SE} &= M = \sqrt{\frac{1}{n} \sum_{i=1}^{n} s_i^2}, \cr
//! \text{relative error} &= 100 \thinspace (M / E - 1), \cr
//! \text{coverage} &= C = \frac{1}{n} \sum_{i=1}^{n} \mathbf{1}\bigl(t_i - z s_i \le \theta_i \le t_i + z s_i\bigr),
//! \end{aligned}
//! $$
//!
//! and their Monte Carlo standard errors, in the same order, are
//!
//! $$
//! \frac{E}{\sqrt n}, \quad \frac{E}{\sqrt n}, \quad \frac{E}{\sqrt{2 (n - 1)}}, \quad
//! \sqrt{\frac{V}{4 n M^2}}, \quad 100 \thinspace \frac{M}{E} \sqrt{\frac{V}{4 n M^4} + \frac{1}{2 (n - 1)}}, \quad
//! \sqrt{\frac{C (1 - C)}{n}},
//! $$
//!
//! where $V = \sum_{i=1}^{n} \bigl(s_i^2 - \overline{s^2}\bigr)^2 / (n - 1)$ is the variance of the
//! squared model standard errors and $\overline{s^2}$ their mean. The model standard error is the root of
//! the mean model variance, not the mean of the standard errors. These are the
//! definitions of R's `rsimsum::simsum` \[2\], whose `thetamean` has no
//! Monte Carlo standard error; the mean's here is that of the bias, since the
//! two differ by the mean true value.
//!
//! # Edge cases
//!
//! A replicate whose fit failed has no estimate; leave it out and report the
//! number left, which [`SimulationSummary::replicates`] gives. No
//! replicates, inputs of different lengths, values that are not finite and a
//! negative standard error are errors. With one replicate every measure
//! that divides by $n - 1$ is `None`, and a relative error is `None` when the
//! empirical standard error is 0. The sums run over the fixed lanes of
//! `epistat_stats::sum::lanes`.
//!
//! # References
//!
//! 1. Morris TP, White IR, Crowther MJ. Using simulation studies to evaluate
//!    statistical methods. Stat Med. 2019;38(11):2074-102.
//! 2. Gasparini A. rsimsum: summarise results from Monte Carlo simulation
//!    studies. J Open Source Softw. 2018;3(26):739.

use std::fmt;

use epistat_core::{InputError, Level, check};
use epistat_stats::sum::lanes;

use crate::Error;
use crate::interval::normal_limits;

/// A measure and its Monte Carlo standard error, each `None` where it is
/// undefined.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measure {
    /// The value of the measure.
    pub value: Option<f64>,
    /// Its Monte Carlo standard error.
    pub mcse: Option<f64>,
}

/// The performance measures of an estimator over the replicates of a
/// simulation study; see the [module](self).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimulationSummary {
    /// The number of replicates.
    pub replicates: usize,
    /// The level of the intervals whose coverage is reported.
    pub level: Level,
    /// The mean estimate.
    pub mean: Measure,
    /// The mean of the estimate less the true value.
    pub bias: Measure,
    /// The standard deviation of the estimates.
    pub empirical_se: Measure,
    /// The root of the mean squared model standard error.
    pub model_se: Measure,
    /// The relative error of the model standard error, in percent.
    pub relative_error: Measure,
    /// The share of replicates whose normal interval covers the true value.
    pub coverage: Measure,
}

/// The performance of the `estimates` with model `standard_errors` against
/// `truth`, one true value for all replicates or one per replicate, with the
/// coverage of normal intervals at `level`; see the [module](self).
///
/// ```
/// use epistat_core::Level;
/// use epistat_inference::simulation::summarise;
///
/// let estimates = [0.9, 1.3, 1.1, 0.7, 1.2, 1.0];
/// let standard_errors = [0.2, 0.25, 0.2, 0.15, 0.2, 0.2];
/// let summary = summarise(&estimates, &standard_errors, &[1.0], Level::P95)?;
/// assert!((summary.bias.value.unwrap() - 0.033_333_333_333_333_33).abs() < 1e-15);
/// // One replicate in six, 0.7 with a standard error of 0.15, misses 1.
/// assert!((summary.coverage.value.unwrap() - 5.0 / 6.0).abs() < 1e-15);
/// # Ok::<(), epistat_inference::Error>(())
/// ```
///
/// # Errors
///
/// [`InputError::Empty`] for no replicates, [`InputError::Length`] for
/// standard errors of another length than the estimates or a truth of
/// neither one value nor one per estimate, [`InputError::NotFinite`] for a
/// value that is not finite, and [`InputError::Domain`] for a negative
/// standard error.
pub fn summarise(
    estimates: &[f64],
    standard_errors: &[f64],
    truth: &[f64],
    level: Level,
) -> Result<SimulationSummary, Error> {
    let n = estimates.len();
    check::non_empty("estimates", n)?;
    check::same_length("standard errors", n, standard_errors.len())?;
    if truth.len() != 1 {
        check::same_length("true values", n, truth.len())?;
    }
    check::finite("estimates", estimates)?;
    check::finite("standard errors", standard_errors)?;
    check::finite("true values", truth)?;
    if let Some(row) = standard_errors.iter().position(|&s| s < 0.0) {
        return Err(InputError::Domain {
            what: "standard errors",
            value: standard_errors[row],
            domain: "[0, inf)",
            row: Some(row),
        }
        .into());
    }
    let true_value = |i: usize| truth[if truth.len() == 1 { 0 } else { i }];
    let nf = n as f64;
    let before = (n > 1).then_some(nf - 1.0);

    let mean = lanes::sum(estimates) / nf;
    let bias = lanes::sum_indexed(n, |i| estimates[i] - true_value(i)) / nf;
    let empirical = before.map(|m| (lanes::centred_squares(estimates, mean) / m).sqrt());
    let mean_mcse = empirical.map(|e| e / nf.sqrt());

    let variances: Vec<f64> = standard_errors.iter().map(|s| s * s).collect();
    let mean_variance = lanes::sum(&variances) / nf;
    let model = mean_variance.sqrt();
    let spread = before.map(|m| lanes::centred_squares(&variances, mean_variance) / m);
    let model_mcse = spread
        .filter(|_| model > 0.0)
        .map(|v| (v / (4.0 * nf * model * model)).sqrt());
    let ratio = empirical.filter(|&e| e > 0.0).map(|e| model / e);
    let relative_mcse = ratio.zip(spread).zip(before).and_then(|((r, v), m)| {
        let fourth = model * model * model * model;
        (fourth > 0.0).then(|| 100.0 * r * (v / (4.0 * nf * fourth) + 1.0 / (2.0 * m)).sqrt())
    });

    let covered = (0..n)
        .filter(|&i| {
            let interval = normal_limits(estimates[i], standard_errors[i], level);
            let theta = Some(true_value(i));
            interval.lower <= theta && theta <= interval.upper
        })
        .count();
    let coverage = covered as f64 / nf;

    Ok(SimulationSummary {
        replicates: n,
        level,
        mean: Measure {
            value: Some(mean),
            mcse: mean_mcse,
        },
        bias: Measure {
            value: Some(bias),
            mcse: mean_mcse,
        },
        empirical_se: Measure {
            value: empirical,
            mcse: empirical.zip(before).map(|(e, m)| e / (2.0 * m).sqrt()),
        },
        model_se: Measure {
            value: Some(model),
            mcse: model_mcse,
        },
        relative_error: Measure {
            value: ratio.map(|r| 100.0 * (r - 1.0)),
            mcse: relative_mcse,
        },
        coverage: Measure {
            value: Some(coverage),
            mcse: Some((coverage * (1.0 - coverage) / nf).sqrt()),
        },
    })
}

impl fmt::Display for SimulationSummary {
    /// One line per measure, with its Monte Carlo standard error in
    /// parentheses.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let show = |m: Measure| match (m.value, m.mcse) {
            (Some(v), Some(s)) => format!("{v:.4} ({s:.4})"),
            (Some(v), None) => format!("{v:.4}"),
            _ => "-".to_string(),
        };
        writeln!(f, "{} replicates", self.replicates)?;
        for (name, measure) in [
            ("mean", self.mean),
            ("bias", self.bias),
            ("empirical SE", self.empirical_se),
            ("model SE", self.model_se),
            ("relative error (%)", self.relative_error),
            ("coverage", self.coverage),
        ] {
            writeln!(f, "{name:<20}{}", show(measure))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_replicate_leaves_the_spread_undefined() {
        let s = summarise(&[1.2], &[0.3], &[1.0], Level::P95).unwrap();
        assert_eq!(s.mean.value, Some(1.2));
        assert_eq!(s.mean.mcse, None);
        assert_eq!(s.empirical_se.value, None);
        assert_eq!(s.relative_error.value, None);
        assert_eq!(s.coverage.value, Some(1.0));
        assert_eq!(s.coverage.mcse, Some(0.0));
    }

    #[test]
    fn a_truth_per_replicate_is_used_row_by_row() {
        let (est, se) = ([1.0, 2.0, 3.0], [0.1, 0.1, 0.1]);
        let s = summarise(&est, &se, &[1.0, 2.0, 3.0], Level::P95).unwrap();
        assert_eq!(s.bias.value, Some(0.0));
        assert_eq!(s.coverage.value, Some(1.0));
        assert!(s.to_string().contains("coverage"));
    }

    #[test]
    fn refuses_bad_input() {
        let p = Level::P95;
        assert!(summarise(&[], &[], &[1.0], p).is_err());
        assert!(summarise(&[1.0, 2.0], &[0.1], &[1.0], p).is_err());
        assert!(summarise(&[1.0, 2.0], &[0.1, 0.1], &[1.0, 2.0, 3.0], p).is_err());
        assert!(summarise(&[1.0, f64::NAN], &[0.1, 0.1], &[1.0], p).is_err());
        assert!(summarise(&[1.0, 2.0], &[0.1, -0.1], &[1.0], p).is_err());
    }
}
