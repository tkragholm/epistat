//! Student's t-tests of one mean, of two means with a pooled variance or
//! with Welch's variance, and of paired differences, as R's `t.test`.
//!
//! # Method
//!
//! With `n` values of mean `m` and variance `s^2` (divisor `n - 1`), the
//! one-sample test of the mean `mu0` is
//!
//! ```text
//! se = sqrt(s^2 / n),    df = n - 1,    t = (m - mu0) / se.
//! ```
//!
//! The paired test is the one-sample test of the differences `x_i - y_i`.
//! Two samples of sizes `n_x`, `n_y`, means `m_x`, `m_y` and variances
//! `s_x^2`, `s_y^2` give the difference `d = m_x - m_y` and, with a pooled
//! variance,
//!
//! ```text
//! s_p^2 = ((n_x - 1) s_x^2 + (n_y - 1) s_y^2) / (n_x + n_y - 2)
//! se    = sqrt(s_p^2 (1 / n_x + 1 / n_y)),    df = n_x + n_y - 2,
//! ```
//!
//! where a group of one value adds nothing to the sum; or, with Welch's
//! variance \[1\] and the Satterthwaite degrees of freedom \[2\],
//!
//! ```text
//! v_x = s_x^2 / n_x,    v_y = s_y^2 / n_y,    se = sqrt(v_x + v_y),
//! df  = (v_x + v_y)^2 / (v_x^2 / (n_x - 1) + v_y^2 / (n_y - 1)).
//! ```
//!
//! In each case `t = (d - mu0) / se` is referred to Student's t with `df`
//! degrees of freedom. The p-value and the interval at confidence `c` follow
//! the alternative:
//!
//! ```text
//! two-sided   p = 2 P(T > |t|)    d ± q_{(1 + c) / 2} se
//! greater     p = P(T > t)        [d - q_c se, ∞)
//! less        p = P(T < t)        (-∞, d + q_c se]
//! ```
//!
//! with `q_a` the `a` quantile of `T`. An infinite limit is `None` in the
//! [`Interval`].
//!
//! The means and variances are those of [`crate::moments`], summed over
//! fixed lanes, so the result has the same bits on every target. They take
//! two passes over the values, the second for the squared deviations from
//! the mean, and the paired test forms the differences as it sums them.
//!
//! # Edge cases
//!
//! As R, the tests need two values in a sample whose variance they use, and
//! a pooled test needs three values in all. Data whose standard error is
//! below `10 ε` times the largest absolute mean are essentially constant and
//! give [`Error::Constant`], where R stops with the same message. Values
//! that are NaN or infinite are refused; R drops missing values first.
//!
//! # References
//!
//! 1. Welch BL. The generalization of "Student's" problem when several
//!    different population variances are involved. Biometrika.
//!    1947;34(1-2):28-35.
//! 2. Satterthwaite FE. An approximate distribution of estimates of variance
//!    components. Biometrics Bulletin. 1946;2(6):110-4.

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{Estimate, InputError, Interval, Level, Missing, Scale, Table, Test};

use crate::Error;
use crate::dist::t;
use crate::sum::lanes;

/// The alternative hypothesis of a test of one parameter. The three are all
/// there are, so the enum is exhaustive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Alternative {
    /// The parameter is above its null value.
    Greater,
    /// The parameter differs from its null value.
    #[default]
    TwoSided,
    /// The parameter is below its null value.
    Less,
}

/// The variance of a two-sample test.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum TTestVariance {
    /// Welch's separate variances with Satterthwaite's degrees of freedom,
    /// R's default `var.equal = FALSE`.
    #[default]
    Welch,
    /// One variance pooled over both groups, `var.equal = TRUE`.
    Pooled,
}

epistat_core::spec! {
    /// Student's t-test, as R's `t.test`: one sample, paired, or two samples.
    ///
    /// [`test`](Self::test) reads a table: the `outcome` alone is the
    /// one-sample test, with `paired` the paired test of `outcome - paired`,
    /// and with `treatment` the two-sample test of the treated rows against
    /// the others.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_stats::ttest::{TTest, TTestVariance};
    ///
    /// let data = Table::builder()
    ///     .col("sbp", &[5.1, 4.9, 5.6, 5.8, 6.0, 5.3, 4.2, 4.8, 4.4, 5.0, 4.1])
    ///     .col("statin", &[true, true, true, true, true, true, false, false, false, false, false])
    ///     .build()?;
    /// let welch = TTest::new().outcome("sbp").treatment("statin").test(&data)?;
    /// let pooled = TTest::new()
    ///     .outcome("sbp")
    ///     .treatment("statin")
    ///     .variance(TTestVariance::Pooled)
    ///     .test(&data)?;
    /// assert_eq!(pooled.test().df, Some(9.0));
    /// assert!(welch.test().df.unwrap() < 9.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct TTest {
        optional {
            /// The mean, or difference of means, under the null hypothesis.
            mu / get_mu: f64 = 0.0, r "mu";
            /// The alternative hypothesis.
            alternative / get_alternative: Alternative = Alternative::TwoSided, r "alternative";
            /// The confidence level of the interval.
            level / get_level: Level = Level::P95, r "conf.level";
            /// The variance of a two-sample test.
            variance / get_variance: TTestVariance = TTestVariance::Welch, r "var.equal";
            /// What a null in a column the test reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the values tested.
            outcome / get_outcome: String as into, r "x";
            /// The column of the second value of each pair, for the paired
            /// test of `outcome - paired`.
            paired / get_paired: String as into, r "y";
            /// The binary column that splits the rows into the two samples,
            /// treated minus untreated. R's formula `y ~ g` takes the first
            /// level minus the second instead.
            treatment / get_treatment: String as into, r "formula";
        }
    }
}

impl Default for TTest {
    fn default() -> Self {
        Self::new()
    }
}

/// The result of a t-test: the estimate it tests and the test.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TTestResult {
    estimate: Estimate,
    test: Test,
    means: Option<(f64, f64)>,
}

impl TTestResult {
    /// The mean, the difference of means `x - y` or the mean of the paired
    /// differences, with its standard error, its interval under the
    /// alternative and the p-value of [`test`](Self::test).
    #[must_use]
    pub const fn estimate(&self) -> &Estimate {
        &self.estimate
    }

    /// The t statistic, its degrees of freedom and its p-value.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }

    /// The means of `x` and `y` of a two-sample test; `None` for a
    /// one-sample or paired test.
    #[must_use]
    pub const fn means(&self) -> Option<(f64, f64)> {
        self.means
    }
}

impl AsRef<Test> for TTestResult {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for TTestResult {
    /// `t = 2.10 on 14 df, p = 0.054` and the estimate with its interval on
    /// the next line, as R's `print.htest` gives them.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.test)?;
        write!(f, "estimate: {}", self.estimate)
    }
}

impl TTest {
    /// The test of the table's columns: one sample, paired or two samples,
    /// as the roles set say; see the [type](Self).
    ///
    /// # Errors
    ///
    /// [`InputError::RoleNotSet`] without an `outcome`;
    /// [`Error::Conflicting`] with both `paired` and `treatment`; the
    /// errors of the role readers for a missing column, a column of another
    /// kind or a null under [`Missing::Error`]; and those of
    /// [`one_sample_data`](Self::one_sample_data),
    /// [`paired_data`](Self::paired_data) and
    /// [`two_sample_data`](Self::two_sample_data).
    pub fn test(&self, data: &Table<'_>) -> Result<TTestResult, Error> {
        let outcome = self
            .outcome
            .as_deref()
            .ok_or(InputError::RoleNotSet { role: "outcome" })?;
        let paired = self.paired.as_deref();
        let treatment = self.treatment.as_deref();
        if paired.is_some() && treatment.is_some() {
            return Err(Error::Conflicting {
                first: "paired",
                second: "treatment",
            });
        }
        let kept;
        let data = match self.missing {
            Missing::DropRows => {
                let names: Vec<&str> = [Some(outcome), paired, treatment]
                    .into_iter()
                    .flatten()
                    .collect();
                kept = data.select(&data.complete_rows(&names)?)?;
                &kept
            }
            _ => data,
        };
        let x = Role::new("outcome", outcome).numeric(data)?;
        match (paired, treatment) {
            (Some(paired), _) => {
                let y = Role::new("paired", paired).numeric(data)?;
                self.paired_data(x.values(), y.values())
            }
            (None, Some(treatment)) => {
                let arm = Role::new("treatment", treatment).binary(data)?;
                let (treated, untreated): (Vec<_>, Vec<_>) = x
                    .values()
                    .iter()
                    .zip(arm.values())
                    .partition(|&(_, &treated)| treated);
                let treated: Vec<f64> = treated.into_iter().map(|(&v, _)| v).collect();
                let untreated: Vec<f64> = untreated.into_iter().map(|(&v, _)| v).collect();
                self.two_sample_data(&treated, &untreated)
            }
            (None, None) => self.one_sample_data(x.values()),
        }
    }

    /// The one-sample t-test of the mean of `x`, as `t.test(x, mu = mu)`;
    /// see the [module](self).
    ///
    /// ```
    /// use epistat_stats::ttest::TTest;
    ///
    /// let x = [5.1, 4.9, 5.6, 5.8, 6.0, 5.3, 4.7, 5.5];
    /// let result = TTest::new().mu(5.0).one_sample_data(&x)?;
    /// assert_eq!(result.test().df, Some(7.0));
    /// assert!(result.estimate().interval.unwrap().contains(5.3625) == Some(true));
    /// # Ok::<(), epistat_stats::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for fewer than two values, a value that is NaN or
    /// infinite, or a null value that is not finite; [`Error::Constant`] for
    /// essentially constant values.
    pub fn one_sample_data(&self, x: &[f64]) -> Result<TTestResult, Error> {
        check_null(self.mu)?;
        let (m, v) = sample("x", x, 2)?;
        one_sample_of(m, v, x.len(), self)
    }

    /// The paired t-test of the differences `x_i - y_i`, as
    /// `t.test(x, y, paired = TRUE, mu = mu)`; see the [module](self).
    ///
    /// ```
    /// use epistat_stats::ttest::TTest;
    ///
    /// let before = [140.0, 152.0, 138.0, 147.0, 160.0, 155.0];
    /// let after = [135.0, 150.0, 136.0, 141.0, 152.0, 151.0];
    /// let result = TTest::new().paired_data(&before, &after)?;
    /// assert!((result.estimate().estimate - 4.5).abs() < 1e-12);
    /// # Ok::<(), epistat_stats::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `x` and `y` differ in length, and those of
    /// [`TTest::one_sample_data`] for the differences.
    pub fn paired_data(&self, x: &[f64], y: &[f64]) -> Result<TTestResult, Error> {
        if x.len() != y.len() {
            return Err(InputError::Length {
                what: "y",
                expected: x.len(),
                found: y.len(),
            }
            .into());
        }
        // The differences are formed where they are summed. A sum that is not
        // finite sends the columns, then the differences, through the checks
        // of the values in the order the errors are reported.
        let total = lanes::sum_map2(x, y, |a, b| a - b);
        let checked = total.is_finite();
        if !checked {
            finite("x", x)?;
            finite("y", y)?;
        }
        check_null(self.mu)?;
        if !checked && let Some(row) = x.iter().zip(y).position(|(a, b)| !(a - b).is_finite()) {
            return Err(InputError::NotFinite {
                what: "x",
                row,
                column: None,
            }
            .into());
        }
        least("x", x.len(), 2)?;
        let (m, v) = mean_variance(total, x.len(), |m| {
            lanes::sum_map2(x, y, |a, b| {
                let d = a - b;
                (d - m) * (d - m)
            })
        });
        one_sample_of(m, v, x.len(), self)
    }

    /// The two-sample t-test of the difference of the means of `x` and `y`,
    /// as `t.test(x, y, var.equal = ..., mu = mu)`, with the variance of
    /// [`TTest::variance`]; see the [module](self).
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a value that is NaN or infinite, a null value
    /// that is not finite, and too few values: two in each group for Welch's
    /// test, and one in each and three in all for the pooled test;
    /// [`Error::Constant`] for essentially constant values.
    pub fn two_sample_data(&self, x: &[f64], y: &[f64]) -> Result<TTestResult, Error> {
        check_null(self.mu)?;
        let least = match self.variance {
            TTestVariance::Welch => 2,
            TTestVariance::Pooled => 1,
        };
        let (mx, vx) = sample("x", x, least)?;
        let (my, vy) = sample("y", y, least)?;
        let (nx, ny) = (x.len() as f64, y.len() as f64);
        let (se, df) = match self.variance {
            TTestVariance::Welch => {
                let (ax, ay) = (vx / nx, vy / ny);
                let se2 = ax + ay;
                (
                    se2.sqrt(),
                    se2 * se2 / (ax * ax / (nx - 1.0) + ay * ay / (ny - 1.0)),
                )
            }
            TTestVariance::Pooled => {
                if x.len() + y.len() < 3 {
                    return Err(InputError::Length {
                        what: "x and y together",
                        expected: 3,
                        found: x.len() + y.len(),
                    }
                    .into());
                }
                let df = nx + ny - 2.0;
                let mut pooled = 0.0;
                if x.len() > 1 {
                    pooled += (nx - 1.0) * vx;
                }
                if y.len() > 1 {
                    pooled += (ny - 1.0) * vy;
                }
                pooled /= df;
                ((pooled * (1.0 / nx + 1.0 / ny)).sqrt(), df)
            }
        };
        constant(se, mx.abs().max(my.abs()))?;
        Ok(finish(mx - my, se, df, Some((mx, my)), self))
    }
}

/// The one-sample test of `n` values with mean `m` and variance `v`.
fn one_sample_of(m: f64, v: f64, n: usize, options: &TTest) -> Result<TTestResult, Error> {
    let n = n as f64;
    let se = (v / n).sqrt();
    constant(se, m.abs())?;
    Ok(finish(m, se, n - 1.0, None, options))
}

/// The mean and variance of `values`, with at least `at_least` of them; the
/// variance is 0 for a single value, which only a pooled test allows.
///
/// They are those of [`crate::moments`] in two passes: the lane sum, which
/// is finite when every value is unless it overflows, so the values are
/// checked one by one only when it is not, and the centred squares.
fn sample(what: &'static str, values: &[f64], at_least: usize) -> Result<(f64, f64), Error> {
    let total = lanes::sum(values);
    if !total.is_finite() {
        finite(what, values)?;
    }
    least(what, values.len(), at_least)?;
    Ok(mean_variance(total, values.len(), |m| {
        lanes::centred_squares(values, m)
    }))
}

/// The mean of `n` values, at least one, from their lane sum `total`, and
/// their variance with divisor `n - 1` from `centred(mean)`, the lane sum of
/// their squared deviations from the mean; the variance is 0 for one value.
fn mean_variance(total: f64, n: usize, centred: impl Fn(f64) -> f64) -> (f64, f64) {
    let mean = total / n as f64;
    let variance = if n > 1 {
        centred(mean) / (n - 1) as f64
    } else {
        0.0
    };
    (mean, variance)
}

/// Refuses fewer than `at_least` values, and none.
fn least(what: &'static str, n: usize, at_least: usize) -> Result<(), Error> {
    if n < at_least.max(1) {
        return Err(InputError::Length {
            what,
            expected: at_least.max(1),
            found: n,
        }
        .into());
    }
    Ok(())
}

fn finite(what: &'static str, values: &[f64]) -> Result<(), Error> {
    match values.iter().position(|v| !v.is_finite()) {
        Some(row) => Err(InputError::NotFinite {
            what,
            row,
            column: None,
        }
        .into()),
        None => Ok(()),
    }
}

fn check_null(mu: f64) -> Result<(), Error> {
    if mu.is_finite() {
        Ok(())
    } else {
        Err(InputError::Domain {
            what: "mu",
            value: mu,
            domain: "finite",
            row: None,
        }
        .into())
    }
}

/// [`Error::Constant`] when the standard error `se` is below `10 ε` of the
/// largest absolute mean `scale`, or is 0.
fn constant(se: f64, scale: f64) -> Result<(), Error> {
    if se < 10.0 * f64::EPSILON * scale || se <= 0.0 {
        Err(Error::Constant {
            what: "the data of a t-test",
        })
    } else {
        Ok(())
    }
}

/// The test of the estimate `d` with standard error `se` on `df` degrees of
/// freedom.
fn finish(d: f64, se: f64, df: f64, means: Option<(f64, f64)>, options: &TTest) -> TTestResult {
    let statistic = (d - options.mu) / se;
    let c = options.level.confidence_value();
    let (p, lower, upper) = match options.alternative {
        Alternative::TwoSided => {
            let q = t::quantile(options.level.upper_probability(), df);
            (
                t::two_sided_p(statistic, df),
                Some(d - q * se),
                Some(d + q * se),
            )
        }
        Alternative::Greater => (
            t::sf(statistic, df),
            Some(d - t::quantile(c, df) * se),
            None,
        ),
        Alternative::Less => (
            t::cdf(statistic, df),
            None,
            Some(d + t::quantile(c, df) * se),
        ),
    };
    TTestResult {
        estimate: Estimate::new(
            d,
            Some(se),
            Some(Interval::new(lower, upper, options.level)),
            Some(p),
            Scale::Identity,
        ),
        test: Test::student_t(Some(statistic), df, Some(p)),
        means,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_paired_test_is_the_one_sample_test_of_the_differences() {
        let x: Vec<f64> = (0..37).map(|i| f64::from(i).sin() * 3.0 + 10.0).collect();
        let y: Vec<f64> = (0..37).map(|i| f64::from(i).cos() + 9.5).collect();
        let differences: Vec<f64> = x.iter().zip(&y).map(|(a, b)| a - b).collect();
        let options = TTestOptions::default();
        assert_eq!(
            paired(&x, &y, options).unwrap(),
            one_sample(&differences, options).unwrap()
        );
        // A difference that overflows is refused as the difference column.
        let error = paired(&[1.0, f64::MAX], &[0.0, -f64::MAX], options).unwrap_err();
        assert_eq!(
            error,
            Error::from(InputError::NotFinite {
                what: "x",
                row: 1,
                column: None,
            })
        );
        assert!(paired(&[1.0, f64::NAN], &[0.0, 1.0], options).is_err());
    }
}
