//! The standardised incidence or mortality ratio of observed to expected
//! events, with exact, Byar, Wald and profile likelihood intervals, an exact
//! test, the likelihood ratio tests of homogeneity and trend over strata, and
//! the excess absolute risk.
//!
//! The expected count $E = \sum_s y_s \lambda_s$ comes from the person-time $y_s$
//! in each stratum $s$ of a cohort and the rates $\lambda_s$ of a reference
//! population, for which see
//! `epistat_survival::ratetable`. The reference rates are taken as fixed.
//!
//! # Algorithm
//!
//! With $O$ observed and $E$ expected events, $\mathrm{SIR} = O / E$. Four
//! intervals are offered, all for the Poisson mean $O$ and divided by $E$.
//! The exact limits of Garwood are
//!
//! $$
//! \text{lower} = Q_\Gamma(a; O) / E, \qquad \text{upper} = Q_\Gamma(1 - a; O + 1) / E,
//! $$
//!
//! with $Q_\Gamma(p; k)$ the $p$ quantile of the gamma distribution of shape
//! $k$ and scale 1. Byar's limits are the cube-root form of
//! `epistat_stats::dist::poisson`, divided by $E$. The Wald limits are
//!
//! $$
//! \exp\bigl(\log \mathrm{SIR} \mp z / \sqrt{O}\bigr),
//! $$
//!
//! undefined for $O = 0$. The profile limits are the two $t$, one on each side
//! of $O / E$, with
//!
//! $$
//! 2 \bigl[ O \log\bigl(O / (E t)\bigr) - (O - E t) \bigr] = z^2.
//! $$
//!
//! Here $a$ is the level's [`Level::lower_probability`], $(1 - \text{level}) / 2$
//! for a confidence, and $z$ the normal quantile at its
//! [`Level::upper_probability`].
//!
//! The profile limits are the likelihood ratio interval of a Poisson mean with
//! offset $\log E$. Each is the root of a smooth function that is monotone on its
//! side of $O$. The root is found by Newton steps inside a bracket, and a step
//! that leaves the bracket is replaced by a bisection, so the iteration always
//! ends. It stops when a step is within four units in the last place of the
//! value. For $O = 0$ the lower limit is 0 and the upper is $z^2 / (2 E)$.
//!
//! The p-value is the exact two-sided one of `stats::poisson.test(O, E)`: the
//! total probability of the counts that are not more likely than $O$ under a
//! Poisson distribution of mean $E$, within a relative `1e-7`. It needs an
//! integer count and is `None` for a fractional $O$.
//!
//! Over strata $g$ with $\mathrm{SIR}_ {\text{all}} = \sum_g O_g / \sum_g E_g$,
//! the likelihood ratio test of equal SIRs is
//!
//! $$
//! G = 2 \sum_g \bigl[ O_g \log\bigl(O_g / (E_g \mathrm{SIR}_ {\text{all}})\bigr) - (O_g - E_g \mathrm{SIR}_ {\text{all}}) \bigr]
//! $$
//!
//! on one degree of freedom less than the strata, with $O \log(O / x) = 0$ at
//! $O = 0$. The test of trend is the likelihood ratio test of
//! $\log \mathrm{SIR}_ g = a + b s_g$ against $b = 0$, with the scores $s_g$
//! and 1 degree of freedom. The model is a Poisson regression with offset
//! $\log E_g$, fitted by Newton steps with step halving from the null model on
//! the centred scores, so the log-likelihood increases at every step. With
//! $\eta_g = a + b s_g$ and $\mu_g = E_g e^{\eta_g}$ at the fit and
//! $a_0 = \log \mathrm{SIR}_ {\text{all}}$, the statistic is accumulated per
//! stratum as
//!
//! $$
//! 2 \sum_g \bigl[ O_g (\eta_g - a_0) - (\mu_g - E_g e^{a_0}) \bigr],
//! $$
//!
//! which does not cancel.
//!
//! The excess absolute risk is $(O - E) / \text{time}$ times the multiplier of a
//! [`Per`] for the unit of the person-time.
//!
//! The observed and expected counts are named fields of
//! [`ObservedExpected`], and the counts of strata of [`SirStrata`], so the two
//! cannot be swapped.
//!
//! # Undefined values
//!
//! With $E = 0$ there is no ratio, and [`sir`] is the error
//! [`Error::ZeroExpected`]. With $O = 0$ and $E > 0$ the ratio is 0 and the
//! lower limit is 0, except with the Wald interval, which is then `None`. A
//! stratum with $E = 0$ in a test over strata is the same error, since its
//! ratio is undefined and dropping it would change the question. A test over
//! fewer than two strata, a test of trend with equal scores or with no
//! maximum likelihood estimate of the slope, and an excess risk over no
//! person-time are [`Error::Undefined`].
//!
//! # Accuracy
//!
//! The exact limits and the exact p-value have the accuracy of
//! [`epistat_stats::dist::gamma::quantile`] and of the Poisson point probabilities, about
//! `1e-13` relative. The profile limits are roots of a function whose
//! derivative is $2 (E - O / t)$ at the root, so their relative error is a few
//! units of machine epsilon times the condition of the root, which is about
//! $\sqrt{O}$ for large $O$. The tests state the deviation from R.
//!
//! # References
//!
//! 1. Breslow NE, Day NE. Statistical Methods in Cancer Research, volume II.
//!    IARC 1987, chapters 2 and 3.
//! 2. Garwood F. Fiducial limits for the Poisson distribution. Biometrika
//!    1936;28:437-442.
//! 3. Byar's approximation is given in Breslow and Day \[1\], section 2.5.

use crate::Error;
use crate::error::{count, undefined};
use std::fmt;

use crate::exact::poisson_two_sided;
use crate::limits::interval;
use epistat_core::role::Role;
use epistat_core::{Estimate, Level, Per, Scale, Table, Test, TimeUnit, check};
use epistat_kernels::math;
use epistat_stats::dist::chi_square::sf as chi_square_sf;
use epistat_stats::dist::normal;
use epistat_stats::dist::poisson::{self, Method};
use epistat_stats::sum::compensated;

/// Why an SIR was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SirError {
    /// The interval of the expected count could not be formed.
    Expected,
    /// A stratum has an expected count of 0.
    ZeroExpected,
}

impl fmt::Display for SirError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Expected => "the interval of the expected count is undefined",
            Self::ZeroExpected => "a stratum has no expected events, so its ratio is undefined",
        })
    }
}

impl std::error::Error for SirError {}

/// The observed and the expected events of a cohort or one stratum. The
/// observed count may be fractional, as when it is a sum of weights.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObservedExpected {
    /// The events observed, $O$.
    pub observed: f64,
    /// The events expected at the reference rates, $E$.
    pub expected: f64,
}

/// The observed and the expected events of each stratum, in the same order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SirStrata<'a> {
    /// The events observed in each stratum.
    pub observed: &'a [f64],
    /// The events expected in each stratum.
    pub expected: &'a [f64],
}

impl ObservedExpected {
    /// The observed and the expected events of one cohort: the exact sums of
    /// the numeric columns `observed` and `expected` of `table`, one value per
    /// person or stratum.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, not numeric or null,
    /// for no rows, and for a value that is negative or not finite.
    pub fn from_table(table: &Table<'_>, observed: &str, expected: &str) -> Result<Self, Error> {
        let observed = Role::new("observed", observed).numeric(table)?;
        let expected = Role::new("expected", expected).numeric(table)?;
        crate::error::columns(&[
            ("observed", observed.values().len()),
            ("expected", expected.values().len()),
        ])?;
        crate::error::counts("observed", observed.values())?;
        crate::error::counts("expected", expected.values())?;
        Ok(Self {
            observed: epistat_stats::sum::exact(observed.values().iter().copied()),
            expected: epistat_stats::sum::exact(expected.values().iter().copied()),
        })
    }
}

impl<'a> SirStrata<'a> {
    /// The strata of `table`, one row each, borrowed: the `f64` columns
    /// `observed` and `expected`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, not `f64` or null.
    pub fn from_table(table: &'a Table<'_>, observed: &str, expected: &str) -> Result<Self, Error> {
        Ok(Self {
            observed: crate::tables::numbers(table, "observed", observed)?,
            expected: crate::tables::numbers(table, "expected", expected)?,
        })
    }
}

/// How the interval of an SIR is found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SirInterval {
    /// The exact Poisson limits of Garwood.
    Exact,
    /// The limits of Byar.
    Byar,
    /// The Wald limits on the log scale.
    Wald,
    /// The profile likelihood limits.
    Profile,
}

fn check_count(observed: f64, expected: f64, row: Option<usize>) -> Result<(), Error> {
    count("observed", observed, row)?;
    count("expected", expected, row)
}

/// The SIR $O / E$ of `events` with the interval `method` at
/// `level` and the exact two-sided p-value that the ratio is 1.
///
/// The estimand is the ratio of the event rate in the cohort to that of the
/// reference population over the same person-time, with the reference rates
/// taken as known. A fractional observed count has no exact p-value. With
/// [`SirInterval::Wald`] the estimate is on [`Scale::Log`] with the Poisson
/// standard error $1 / \sqrt{O}$ of $\log \mathrm{SIR}$; the other intervals
/// have no standard error. See the [module](self) for the intervals.
///
/// ```
/// use epistat_core::Level;
/// use epistat_epi::sir::{ObservedExpected, SirInterval, sir};
///
/// let events = ObservedExpected { observed: 30.0, expected: 20.0 };
/// let ratio = sir(events, Level::P95, SirInterval::Exact)?;
/// assert!((ratio.estimate - 1.5).abs() < 1e-12);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`crate::Error`] for a negative or non-finite count, and
/// [`Error::ZeroExpected`] without expected events.
pub fn sir(events: ObservedExpected, level: Level, method: SirInterval) -> Result<Estimate, Error> {
    let ObservedExpected { observed, expected } = events;
    check_count(observed, expected, None)?;
    if expected == 0.0 {
        return Err(SirError::ZeroExpected.into());
    }
    let ratio = observed / expected;
    let (lower, upper) = match method {
        SirInterval::Exact | SirInterval::Byar => {
            let method = if method == SirInterval::Exact {
                Method::Exact
            } else {
                Method::Byar
            };
            let ci = poisson::cipoisson(observed, expected, level, method)
                .map_err(|_| SirError::Expected)?;
            (ci.lower, ci.upper)
        }
        SirInterval::Wald => {
            if observed == 0.0 {
                (None, None)
            } else {
                let half = normal::two_sided_z(level) / observed.sqrt();
                let centre = math::ln(ratio);
                (
                    Some(math::exp(centre - half)),
                    Some(math::exp(centre + half)),
                )
            }
        }
        SirInterval::Profile => {
            let z = normal::two_sided_z(level);
            let c = z * z;
            (
                Some(profile_limit(observed, c, false) / expected),
                Some(profile_limit(observed, c, true) / expected),
            )
        }
    };
    let integer = (observed - observed.round()).abs() <= 1e-7;
    let p_value = integer.then(|| poisson_two_sided(observed.round(), expected));
    let estimate = Estimate::point(ratio)
        .with_interval(interval(lower, upper, level))
        .with_p_value(p_value);
    Ok(match method {
        SirInterval::Wald if observed > 0.0 => estimate
            .with_se(Some(1.0 / observed.sqrt()))
            .with_scale(Scale::Log),
        SirInterval::Wald => estimate.with_scale(Scale::Log),
        _ => estimate,
    })
}

/// The mean $\mu$ with $2 [ o \log(o / \mu) - o + \mu ] = c$ above or below $o$.
fn profile_limit(o: f64, c: f64, upper: bool) -> f64 {
    if o == 0.0 {
        return if upper { c / 2.0 } else { 0.0 };
    }
    let f = |mu: f64| 2.0 * (o * math::ln(o / mu) - o + mu) - c;
    let slope = |mu: f64| 2.0 * (1.0 - o / mu);
    let (mut lo, mut hi) = if upper {
        let mut hi = o + c.sqrt() * o.sqrt() + c;
        while f(hi) < 0.0 {
            hi *= 2.0;
        }
        (o, hi)
    } else {
        (0.0, o)
    };
    // The lower root of a small count lies near 0, so start from a start that
    // keeps the logarithm finite.
    let mut x = if upper {
        f64::midpoint(lo, hi)
    } else {
        let guess = o + 0.5 * c - (c * o + 0.25 * c * c).sqrt();
        if guess > 0.0 { guess } else { o / (1.0 + c) }
    };
    for _ in 0..500 {
        let value = f(x);
        // The function falls on the lower side and rises on the upper.
        let above = if upper { value > 0.0 } else { value < 0.0 };
        if value == 0.0 {
            return x;
        }
        if above {
            hi = x;
        } else {
            lo = x;
        }
        let step = value / slope(x);
        let mut next = if step.is_finite() { x - step } else { f64::NAN };
        if !(next > lo && next < hi) {
            next = f64::midpoint(lo, hi);
        }
        let done = (next - x).abs() <= 4.0 * f64::EPSILON * next;
        x = next;
        if done {
            return x;
        }
    }
    x
}

fn check_strata(strata: SirStrata<'_>) -> Result<(&[f64], &[f64]), Error> {
    let SirStrata { observed, expected } = strata;
    check::same_length("expected", observed.len(), expected.len())?;
    for (row, (&o, &e)) in observed.iter().zip(expected).enumerate() {
        check_count(o, e, Some(row))?;
        if e == 0.0 {
            return Err(SirError::ZeroExpected.into());
        }
    }
    if observed.len() < 2 {
        return Err(undefined(
            "the test over strata",
            "it needs at least two strata",
        ));
    }
    Ok((observed, expected))
}

/// A likelihood ratio statistic on `df` degrees of freedom with its
/// chi-square p-value, `None` for both when the statistic is not finite.
fn chi_square(statistic: f64, df: usize) -> Test {
    let df = df as f64;
    let statistic = statistic.is_finite().then_some(statistic);
    Test::chi_square(statistic, df, statistic.map(|x| chi_square_sf(x, df)))
}

/// The likelihood ratio test that the SIRs of the strata are equal, on one
/// degree of freedom less than the strata.
///
/// # Errors
///
/// [`crate::Error`] for slices of different length, a negative or non-finite
/// count, or a stratum with no expected events, and [`Error::Undefined`]
/// for fewer than two strata.
pub fn sir_homogeneity(strata: SirStrata<'_>) -> Result<Test, Error> {
    let (observed, expected) = check_strata(strata)?;
    let pooled = compensated(observed.iter().copied()) / compensated(expected.iter().copied());
    let statistic = 2.0
        * compensated(observed.iter().zip(expected).map(|(&o, &e)| {
            let fitted = e * pooled;
            let log_part = if o > 0.0 {
                o * math::ln(o / fitted)
            } else {
                0.0
            };
            log_part - (o - fitted)
        }));
    Ok(chi_square(statistic.max(0.0), observed.len() - 1))
}

/// The likelihood ratio test of a trend in the log SIR against the numeric
/// `score` of each stratum, on 1 degree of freedom.
///
/// # Errors
///
/// [`crate::Error`] for slices of different length, a negative or non-finite
/// count, a stratum with no expected events, or a score that is not finite,
/// and [`Error::Undefined`] for fewer than two strata, equal scores, or a
/// slope that has no finite maximum likelihood estimate.
#[expect(
    clippy::float_cmp,
    reason = "equal scores give a model without a slope"
)]
pub fn sir_trend(strata: SirStrata<'_>, score: &[f64]) -> Result<Test, Error> {
    let (observed, expected) = check_strata(strata)?;
    check::same_length("score", observed.len(), score.len())?;
    check::finite("score", score)?;
    let no_slope = undefined("the test of trend", "the slope has no finite estimate");
    if score.iter().all(|&s| s == score[0]) {
        return Err(undefined("the test of trend", "the scores are equal"));
    }
    let total_o = compensated(observed.iter().copied());
    let total_e = compensated(expected.iter().copied());
    if total_o == 0.0 {
        return Ok(chi_square(0.0, 1));
    }
    let weight_sum = compensated(expected.iter().copied());
    let centre = compensated(expected.iter().zip(score).map(|(&e, &s)| e * s)) / weight_sum;
    let x: Vec<f64> = score.iter().map(|&s| s - centre).collect();
    let a0 = math::ln(total_o / total_e);
    let loglik = |a: f64, b: f64| {
        compensated(
            observed
                .iter()
                .zip(expected)
                .zip(&x)
                .map(|((&o, &e), &xi)| {
                    let eta = a + b * xi;
                    o * eta - e * math::exp(eta)
                }),
        )
    };
    let (mut a, mut b) = (a0, 0.0);
    let mut current = loglik(a, b);
    let mut converged = false;
    for _ in 0..200 {
        let (mut s0, mut s1, mut s2, mut ua, mut ub) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for ((&o, &e), &xi) in observed.iter().zip(expected).zip(&x) {
            let mu = e * math::exp(a + b * xi);
            s0 += mu;
            s1 += mu * xi;
            s2 += mu * xi * xi;
            ua += o - mu;
            ub += xi * (o - mu);
        }
        let det = s0 * s2 - s1 * s1;
        if !(det > 0.0 && det.is_finite()) {
            return Err(no_slope);
        }
        let da = (s2 * ua - s1 * ub) / det;
        let db = (s0 * ub - s1 * ua) / det;
        let mut scale = 1.0;
        let mut accepted = false;
        for _ in 0..60 {
            let value = loglik(a + scale * da, b + scale * db);
            if value.is_finite() && value >= current {
                a += scale * da;
                b += scale * db;
                current = value;
                accepted = true;
                break;
            }
            scale /= 2.0;
        }
        if !accepted {
            converged = true;
            break;
        }
        let size = (scale * da)
            .abs()
            .max((scale * db).abs() * x.iter().fold(0.0_f64, |m, v| m.max(v.abs())));
        if size <= 1e-10 * (1.0 + a.abs() + b.abs()) {
            converged = true;
            break;
        }
    }
    if !converged || !b.is_finite() || b.abs() > 1e6 {
        return Err(no_slope);
    }
    let null_fit = total_o / total_e;
    let statistic = 2.0
        * compensated(
            observed
                .iter()
                .zip(expected)
                .zip(&x)
                .map(|((&o, &e), &xi)| {
                    let eta = a + b * xi;
                    o * (eta - a0) - (e * math::exp(eta) - e * null_fit)
                }),
        );
    Ok(chi_square(statistic.max(0.0), 1))
}

/// The excess absolute risk $(O - E) / \text{time}$ of `events` over
/// the person-time `time`, given in `unit`, expressed `per` person-time, as
/// per 1000 person-years.
///
/// ```
/// use epistat_core::{Per, TimeUnit};
/// use epistat_epi::sir::{ObservedExpected, excess_absolute_risk};
///
/// let events = ObservedExpected { observed: 12.0, expected: 7.0 };
/// let ear = excess_absolute_risk(events, 2_500.0, TimeUnit::Years, Per::thousand_person_years())?;
/// assert!((ear - 2.0).abs() < 1e-12);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`crate::Error`] for a negative or non-finite count or time, and
/// [`Error::Undefined`] for no person-time.
pub fn excess_absolute_risk(
    events: ObservedExpected,
    time: f64,
    unit: TimeUnit,
    per: Per,
) -> Result<f64, Error> {
    let ObservedExpected { observed, expected } = events;
    check_count(observed, expected, None)?;
    count("time", time, None)?;
    if time == 0.0 {
        return Err(undefined(
            "the excess absolute risk",
            "there is no person-time",
        ));
    }
    Ok((observed - expected) / time * per.multiplier(unit)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::{Classify, Concept};

    fn oe(observed: f64, expected: f64) -> ObservedExpected {
        ObservedExpected { observed, expected }
    }

    fn strata<'a>(observed: &'a [f64], expected: &'a [f64]) -> SirStrata<'a> {
        SirStrata { observed, expected }
    }

    #[test]
    fn profile_limits_satisfy_the_deviance_equation() {
        for (o, e) in [(0.0, 3.0), (1.0, 2.0), (7.0, 4.0), (250.0, 200.0)] {
            let level = Level::default();
            let r = sir(oe(o, e), level, SirInterval::Profile).unwrap();
            let z = normal::two_sided_z(level);
            let c = z * z;
            for t in [r.lower().unwrap(), r.upper().unwrap()] {
                let mu = e * t;
                if mu > 0.0 {
                    let dev = 2.0 * (o * math::ln(o / mu) - o + mu);
                    let dev = if o == 0.0 { 2.0 * mu } else { dev };
                    assert!((dev - c).abs() < 1e-10, "{o} {e} {dev}");
                }
            }
        }
    }

    #[test]
    fn undefined_and_edge_cases() {
        let level = Level::default();
        assert_eq!(
            sir(oe(3.0, 0.0), level, SirInterval::Exact)
                .unwrap_err()
                .code(),
            Concept::Undefined
        );
        let r = sir(oe(0.0, 2.0), level, SirInterval::Exact).unwrap();
        assert_eq!((r.estimate, r.lower()), (0.0, Some(0.0)));
        let r = sir(oe(0.0, 2.0), level, SirInterval::Wald).unwrap();
        assert_eq!((r.interval, r.se), (None, None));
        assert_eq!(
            sir(oe(-1.0, 1.0), level, SirInterval::Exact),
            Err(epistat_core::InputError::Domain {
                what: "observed",
                value: -1.0,
                domain: "[0, inf)",
                row: None
            }
            .into())
        );
        assert_eq!(
            sir(oe(1.0, f64::NAN), level, SirInterval::Exact),
            Err(epistat_core::InputError::NotFinite {
                what: "expected",
                row: 0,
                column: None
            }
            .into())
        );
        assert_eq!(
            sir_homogeneity(strata(&[1.0, 2.0], &[1.0, 0.0])),
            Err(SirError::ZeroExpected.into())
        );
    }

    #[test]
    fn equal_ratios_are_homogeneous() {
        let h = sir_homogeneity(strata(&[10.0, 20.0, 30.0], &[5.0, 10.0, 15.0])).unwrap();
        assert!(h.statistic().unwrap().abs() < 1e-12);
        assert_eq!(h.df(), Some(2.0));
        let t = sir_trend(
            strata(&[10.0, 20.0, 30.0], &[5.0, 10.0, 15.0]),
            &[1.0, 2.0, 3.0],
        )
        .unwrap();
        assert!(t.statistic().unwrap().abs() < 1e-12);
    }

    #[test]
    fn trend_finds_a_slope() {
        let o = [5.0, 9.0, 20.0, 41.0];
        let e = [10.0, 10.0, 10.0, 10.0];
        let t = sir_trend(strata(&o, &e), &[0.0, 1.0, 2.0, 3.0]).unwrap();
        assert!(t.statistic().unwrap() > 20.0 && t.p_value().unwrap() < 1e-4);
    }
}
