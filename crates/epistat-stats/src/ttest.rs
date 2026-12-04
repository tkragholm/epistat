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
//! fixed lanes, so the result has the same bits on every target.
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

use epistat_core::{Estimate, Extensible, InputError, Interval, Level, Reference, Scale, Test};

use crate::Error;
use crate::dist::t;
use crate::moments::{self, Divisor};

/// The alternative hypothesis of a test of one parameter. The three are all
/// there are, so the enum is exhaustive.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
pub enum Variance {
    /// Welch's separate variances with Satterthwaite's degrees of freedom,
    /// R's default `var.equal = FALSE`.
    #[default]
    Welch,
    /// One variance pooled over both groups, `var.equal = TRUE`.
    Pooled,
}

/// The options of a t-test.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TTestOptions {
    /// The mean, or difference of means, under the null hypothesis, R's
    /// `mu`. Default 0.
    pub null: f64,
    /// The alternative hypothesis. Default two-sided.
    pub alternative: Alternative,
    /// The confidence level of the interval. Default 95%.
    pub level: Level,
    #[doc(hidden)]
    pub _extensible: Extensible,
}

impl Default for TTestOptions {
    fn default() -> Self {
        Self {
            null: 0.0,
            alternative: Alternative::TwoSided,
            level: Level::P95,
            _extensible: Extensible::NEW,
        }
    }
}

/// The result of a t-test.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TTest {
    /// The mean, the difference of means `x - y` or the mean of the paired
    /// differences, with its standard error, its interval under the
    /// alternative and the p-value of [`TTest::test`].
    pub estimate: Estimate,
    /// The t statistic, its degrees of freedom and its p-value.
    pub test: Test,
    /// The means of `x` and `y` of a two-sample test; `None` for a one-sample
    /// or paired test.
    pub means: Option<(f64, f64)>,
}

/// The one-sample t-test of the mean of `x`, as `t.test(x, mu = null)`; see
/// the [module](self).
///
/// ```
/// use epistat_stats::ttest::{TTestOptions, one_sample};
///
/// let x = [5.1, 4.9, 5.6, 5.8, 6.0, 5.3, 4.7, 5.5];
/// let result = one_sample(&x, TTestOptions { null: 5.0, ..TTestOptions::default() })?;
/// assert_eq!(result.test.df, Some(7.0));
/// assert!(result.estimate.interval.unwrap().contains(5.3625) == Some(true));
/// # Ok::<(), epistat_stats::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for fewer than two values, a value that is NaN or
/// infinite, or a null value that is not finite; [`Error::Constant`] for
/// essentially constant values.
pub fn one_sample(x: &[f64], options: TTestOptions) -> Result<TTest, Error> {
    check_null(options.null)?;
    let (m, v) = sample("x", x, 2)?;
    let n = x.len() as f64;
    let se = (v / n).sqrt();
    constant(se, m.abs())?;
    Ok(finish(m, se, n - 1.0, None, options))
}

/// The paired t-test of the differences `x_i - y_i`, as
/// `t.test(x, y, paired = TRUE, mu = null)`; see the [module](self).
///
/// ```
/// use epistat_stats::ttest::{TTestOptions, paired};
///
/// let before = [140.0, 152.0, 138.0, 147.0, 160.0, 155.0];
/// let after = [135.0, 150.0, 136.0, 141.0, 152.0, 151.0];
/// let result = paired(&before, &after, TTestOptions::default())?;
/// assert!((result.estimate.estimate - 4.5).abs() < 1e-12);
/// # Ok::<(), epistat_stats::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when `x` and `y` differ in length, and those of
/// [`one_sample`] for the differences.
pub fn paired(x: &[f64], y: &[f64], options: TTestOptions) -> Result<TTest, Error> {
    if x.len() != y.len() {
        return Err(InputError::Length {
            what: "y",
            expected: x.len(),
            found: y.len(),
        }
        .into());
    }
    finite("x", x)?;
    finite("y", y)?;
    let differences: Vec<f64> = x.iter().zip(y).map(|(a, b)| a - b).collect();
    one_sample(&differences, options)
}

/// The two-sample t-test of the difference of the means of `x` and `y`, as
/// `t.test(x, y, var.equal = ..., mu = null)`; see the [module](self).
///
/// ```
/// use epistat_stats::ttest::{TTestOptions, Variance, two_sample};
///
/// let x = [5.1, 4.9, 5.6, 5.8, 6.0, 5.3];
/// let y = [4.2, 4.8, 4.4, 5.0, 4.1];
/// let welch = two_sample(&x, &y, Variance::Welch, TTestOptions::default())?;
/// let pooled = two_sample(&x, &y, Variance::Pooled, TTestOptions::default())?;
/// assert_eq!(pooled.test.df, Some(9.0));
/// assert!(welch.test.df.unwrap() < 9.0);
/// # Ok::<(), epistat_stats::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for a value that is NaN or infinite, a null value that is
/// not finite, and too few values: two in each group for Welch's test, and
/// one in each and three in all for the pooled test; [`Error::Constant`]
/// for essentially constant values.
pub fn two_sample(
    x: &[f64],
    y: &[f64],
    variance: Variance,
    options: TTestOptions,
) -> Result<TTest, Error> {
    check_null(options.null)?;
    let least = match variance {
        Variance::Welch => 2,
        Variance::Pooled => 1,
    };
    let (mx, vx) = sample("x", x, least)?;
    let (my, vy) = sample("y", y, least)?;
    let (nx, ny) = (x.len() as f64, y.len() as f64);
    let (se, df) = match variance {
        Variance::Welch => {
            let (ax, ay) = (vx / nx, vy / ny);
            let se2 = ax + ay;
            (
                se2.sqrt(),
                se2 * se2 / (ax * ax / (nx - 1.0) + ay * ay / (ny - 1.0)),
            )
        }
        Variance::Pooled => {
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
    Ok(finish(mx - my, se, df, Some((mx, my)), options))
}

/// The mean and variance of `values`, with at least `least` of them; the
/// variance is 0 for a single value, which only a pooled test allows.
fn sample(what: &'static str, values: &[f64], least: usize) -> Result<(f64, f64), Error> {
    finite(what, values)?;
    if values.len() < least.max(1) {
        return Err(InputError::Length {
            what,
            expected: least.max(1),
            found: values.len(),
        }
        .into());
    }
    let mean = moments::mean(values).ok_or(InputError::Empty { what })?;
    let variance = moments::variance(values, Divisor::NMinusOne).unwrap_or(0.0);
    Ok((mean, variance))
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

fn check_null(null: f64) -> Result<(), Error> {
    if null.is_finite() {
        Ok(())
    } else {
        Err(InputError::Domain {
            what: "null",
            value: null,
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
fn finish(d: f64, se: f64, df: f64, means: Option<(f64, f64)>, options: TTestOptions) -> TTest {
    let statistic = (d - options.null) / se;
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
    TTest {
        estimate: Estimate::new(
            d,
            Some(se),
            Some(Interval::new(lower, upper, options.level)),
            Some(p),
            Scale::Identity,
        ),
        test: Test::new(Some(statistic), Some(df), Some(p), Reference::StudentT),
        means,
    }
}
