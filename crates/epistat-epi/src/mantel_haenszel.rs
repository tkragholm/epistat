//! Mantel-Haenszel estimators of a common odds ratio, risk ratio, rate ratio,
//! risk difference and rate difference over strata, the Mantel-Haenszel tests
//! of association, the Breslow-Day test of homogeneity with Tarone's
//! correction, and the tests of a common rate ratio:
//! [`rate_ratio_breslow_day`] with the Mantel-Haenszel ratio and
//! [`rate_ratio_homogeneity`], the likelihood ratio and Pearson tests at the
//! conditional maximum likelihood estimate, whose formulas are in their
//! documentation.
//!
//! # Algorithm
//!
//! A stratum is a 2 x 2 table $a, b, c, d$ of exposed cases, exposed
//! non-cases, unexposed cases and unexposed non-cases, or the events $x_1$,
//! $x_0$ and person-time $t_1$, $t_0$ of the exposed and the unexposed. With
//! $n = a + b + c + d$, $n_1 = a + b$, $n_0 = c + d$, $m_1 = a + c$,
//! $m_0 = b + d$ and $T = t_1 + t_0$, every sum below runs over the strata, in
//! stratum order and compensated. The odds ratio, with the variance of
//! Robins, Breslow and Greenland, is
//!
//! $$
//! \begin{aligned}
//! \mathrm{OR} &= R / S, \qquad R = \sum R_i, \quad S = \sum S_i, \qquad R_i = a d / n, \quad S_i = b c / n, \cr
//! P_i &= (a + d) / n, \qquad Q_i = (b + c) / n, \cr
//! \operatorname{Var}(\log \mathrm{OR}) &= \frac{\sum P_i R_i}{2 R^2} + \frac{\sum (P_i S_i + Q_i R_i)}{2 R S} + \frac{\sum Q_i S_i}{2 S^2}.
//! \end{aligned}
//! $$
//!
//! The risk ratio and the rate ratio are
//!
//! $$
//! \begin{aligned}
//! \mathrm{RR} &= \frac{\sum a n_0 / n}{\sum c n_1 / n}, &
//! \operatorname{Var}(\log \mathrm{RR}) &= \frac{\sum (n_1 n_0 m_1 / n^2 - a c / n)}{\bigl(\sum a n_0 / n\bigr) \bigl(\sum c n_1 / n\bigr)}, \cr
//! \mathrm{IRR} &= \frac{\sum x_1 t_0 / T}{\sum x_0 t_1 / T}, &
//! \operatorname{Var}(\log \mathrm{IRR}) &= \frac{\sum t_1 t_0 (x_1 + x_0) / T^2}{\bigl(\sum x_1 t_0 / T\bigr) \bigl(\sum x_0 t_1 / T\bigr)},
//! \end{aligned}
//! $$
//!
//! and the risk difference and the rate difference
//!
//! $$
//! \begin{aligned}
//! \mathrm{RD} &= \frac{\sum (a n_0 - c n_1) / n}{\sum n_1 n_0 / n}, \cr
//! \operatorname{Var}(\mathrm{RD}) &= \Bigl[ \mathrm{RD} \sum \Bigl( c \frac{n_1^2}{n^2} - a \frac{n_0^2}{n^2} + \frac{n_1 n_0 (n_0 - n_1)}{2 n^2} \Bigr) + \frac{1}{2} \sum \frac{a (n_0 - c) + c (n_1 - a)}{n} \Bigr] \Big/ \Bigl(\sum n_1 n_0 / n\Bigr)^2, \cr
//! \mathrm{IRD} &= \frac{\sum (x_1 t_0 - x_0 t_1) / T}{\sum t_1 t_0 / T}, \cr
//! \operatorname{Var}(\mathrm{IRD}) &= \frac{\sum (t_1 t_0 / T)^2 (x_1 / t_1^2 + x_0 / t_0^2)}{\bigl(\sum t_1 t_0 / T\bigr)^2}.
//! \end{aligned}
//! $$
//!
//! The Greenland-Robins variance of the risk difference is the one `metafor`
//! writes. The interval is $\text{estimate} \mp z\thinspace\mathrm{se}$, on the log scale for the
//! ratios, with $z$ the normal quantile at [`Level::upper_probability`], and
//! the p-value is the two-sided normal one, as [`epistat_stats::wald`] forms
//! them. No continuity
//! constant is added to a zero cell.
//!
//! The Mantel-Haenszel chi-square is
//!
//! $$
//! \frac{\bigl(\bigl\lvert \sum (a - n_1 m_1 / n) \bigr\rvert - h\bigr)^2}{\sum n_1 n_0 m_1 m_0 / \bigl(n^2 (n - 1)\bigr)}
//! $$
//!
//! and the rate version replaces the variance by $\sum x_t t_1 t_0 / T^2$,
//! with $x_t = x_1 + x_0$, and the numerator by $\sum (x_1 - x_t t_1 / T)$.
//! The continuity correction is $h = 1/2$ when the absolute numerator is at
//! least 1/2 and 0 otherwise,
//! as in `stats::mantelhaen.test`, so the corrected statistic is never smaller
//! than a half-unit shift allows. A stratum of
//! one person adds nothing to the variance.
//!
//! The Breslow-Day statistic compares each $a$ with the value $N_{11}$ it
//! would have if the odds ratio were the pooled one. $N_{11}$ is the root in
//! $(0, \min(n_1, m_1))$ of $(\mathrm{OR} - 1) N^2 - A N + \mathrm{OR}\thinspace n_1 m_1 = 0$
//! with $A = \mathrm{OR} (n_1 + m_1) + n_0 - m_1$. The root is formed as
//!
//! $$
//! N_{11} = \frac{2\thinspace \mathrm{OR}\thinspace n_1 m_1}{A + \sqrt{A^2 - 4\thinspace \mathrm{OR} (\mathrm{OR} - 1) n_1 m_1}},
//! $$
//!
//! which does not cancel when $\mathrm{OR}$ is near 1 and is $n_1 m_1 / n$ at
//! $\mathrm{OR} = 1$ without a special case. With $N_{12} = n_1 - N_{11}$,
//! $N_{21} = m_1 - N_{11}$ and $N_{22} = n - n_1 - m_1 + N_{11}$,
//!
//! $$
//! \begin{aligned}
//! \mathrm{BD} &= \sum \frac{(a - N_{11})^2}{V}, \qquad V = \Bigl(\frac{1}{N_{11}} + \frac{1}{N_{12}} + \frac{1}{N_{21}} + \frac{1}{N_{22}}\Bigr)^{-1}, \cr
//! \mathrm{TA} &= \mathrm{BD} - \frac{\bigl(\sum (a - N_{11})\bigr)^2}{\sum V}
//! \end{aligned}
//! $$
//!
//! over the strata with $N_{11} > 0$, both case and non-case margins positive and
//! both exposure arms non-empty, on one degree of freedom fewer than their
//! number. A stratum with an empty arm says nothing about homogeneity, and
//! `metafor` divides by zero in it.
//!
//! # Undefined values
//!
//! Input that leaves an estimate or a test undefined is the error
//! [`Error::Undefined`]. A pooled estimate is undefined when its numerator or
//! denominator sum is 0: all $a d / n$ or all $b c / n$ for the odds ratio,
//! no exposed or no unexposed cases for the risk and rate ratio, no stratum
//! with both groups for a difference. A test is undefined with no cases or
//! no non-cases, with zero variance, or with fewer than two strata for the
//! Breslow-Day test.
//!
//! # Accuracy
//!
//! Each estimate and variance is a ratio of sums of at most $k$ positive or
//! signed terms, so the error is of order $k \epsilon \kappa$, with $\epsilon$
//! the machine epsilon and $\kappa$ the ratio
//! of the sum of the absolute terms to the absolute sum. The tests state the
//! deviation from `metafor::rma.mh` and `stats::mantelhaen.test`.
//!
//! # References
//!
//! 1. Mantel N, Haenszel W. Statistical aspects of the analysis of data from
//!    retrospective studies of disease. J Natl Cancer Inst 1959;22:719-748.
//! 2. Greenland S, Robins JM. Estimation of a common effect parameter from
//!    sparse follow-up data. Biometrics 1985;41:55-68.
//! 3. Robins J, Breslow N, Greenland S. Estimators of the Mantel-Haenszel
//!    variance consistent in both sparse data and large-strata limiting
//!    models. Biometrics 1986;42:311-323.
//! 4. Breslow NE, Day NE. The analysis of case-control studies. IARC 1980,
//!    section 4.4.
//! 5. Tarone RE. On heterogeneity tests based on efficient scores. Biometrika
//!    1985;72:91-95.

use crate::Error;
use crate::error::{columns, count, undefined};
use std::fmt;

use epistat_core::role::Role;
use epistat_core::{CodeOrder, Estimate, InputError, Level, Scale, Table, check};
use epistat_kernels::math;
use epistat_stats::dist::chi_square::sf as chi_square_sf;
use epistat_stats::sum::{self, compensated};
use epistat_stats::{wald, wald_from_log};

use crate::tables::{Counts2x2, PersonTime2};

/// Why a Mantel-Haenszel estimate was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MhError {
    /// Events have no person-time.
    Cell,
    /// A stratum has no persons or no person-time.
    EmptyStratum,
}

impl fmt::Display for MhError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Cell => "events need person-time",
            Self::EmptyStratum => "a stratum has no persons or no person-time",
        })
    }
}

impl std::error::Error for MhError {}

/// A pooled estimate.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pooled {
    estimate: Estimate,
    n_strata_used: usize,
}

impl Pooled {
    /// The estimate, a ratio or a difference, with its Wald interval and the
    /// two-sided normal p-value of no effect. A ratio is on [`Scale::Log`]:
    /// its standard error is that of the log ratio.
    #[must_use]
    pub const fn estimate(&self) -> &Estimate {
        &self.estimate
    }

    /// The number of strata that compare the two groups, those with persons or
    /// person-time in both.
    #[must_use]
    pub const fn n_strata_used(&self) -> usize {
        self.n_strata_used
    }
}

impl fmt::Display for Pooled {
    /// The estimate as [`Estimate`] prints it, and the number of strata
    /// used.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}, {} strata", self.estimate, self.n_strata_used)
    }
}

/// The chi-square tests of the module are the shared `epistat_core::Test`,
/// with `df` the degrees of freedom of the chi-square reference.
pub use epistat_core::Test;

fn check_tables(tables: &[Counts2x2]) -> Result<(), Error> {
    check::non_empty("tables", tables.len())?;
    for (row, t) in tables.iter().enumerate() {
        for (what, value) in [
            ("exposed_cases", t.exposed_cases),
            ("exposed_noncases", t.exposed_noncases),
            ("unexposed_cases", t.unexposed_cases),
            ("unexposed_noncases", t.unexposed_noncases),
        ] {
            count(what, value, Some(row))?;
        }
        if t.exposed_cases + t.exposed_noncases + t.unexposed_cases + t.unexposed_noncases == 0.0 {
            return Err(MhError::EmptyStratum.into());
        }
    }
    Ok(())
}

fn check_strata(strata: &[PersonTime2]) -> Result<(), Error> {
    check::non_empty("strata", strata.len())?;
    for (row, s) in strata.iter().enumerate() {
        for (what, value) in [
            ("exposed_events", s.exposed_events),
            ("exposed_time", s.exposed_time),
            ("unexposed_events", s.unexposed_events),
            ("unexposed_time", s.unexposed_time),
        ] {
            count(what, value, Some(row))?;
        }
        if (s.exposed_time == 0.0 && s.exposed_events > 0.0)
            || (s.unexposed_time == 0.0 && s.unexposed_events > 0.0)
        {
            return Err(MhError::Cell.into());
        }
        if s.exposed_time + s.unexposed_time == 0.0 {
            return Err(MhError::EmptyStratum.into());
        }
    }
    Ok(())
}

fn total(values: impl Iterator<Item = f64>) -> f64 {
    compensated(values)
}

/// The error of a pooled estimate whose numerator or denominator sum is 0.
const fn no_pooled(what: &'static str) -> Error {
    undefined(what, "a sum it divides by, or divides, is 0")
}

/// The Wald estimate of a ratio from the variance of its log: the interval
/// and p-value of [`wald_from_log`], with the ratio itself as the point.
fn ratio_result(ratio: f64, variance: f64, level: Level, used: usize) -> Pooled {
    let log = wald_from_log(math::ln(ratio), Some(variance.sqrt()), level);
    Pooled {
        estimate: Estimate::point(ratio)
            .with_se(log.se)
            .with_interval(log.interval)
            .with_p_value(log.p_value)
            .with_scale(Scale::Log),
        n_strata_used: used,
    }
}

/// The Wald estimate of a difference from its variance.
fn difference_result(difference: f64, variance: f64, level: Level, used: usize) -> Pooled {
    Pooled {
        estimate: wald(difference, Some(variance.sqrt()), level),
        n_strata_used: used,
    }
}

fn used_tables(tables: &[Counts2x2]) -> usize {
    tables
        .iter()
        .filter(|t| {
            t.exposed_cases + t.exposed_noncases > 0.0
                && t.unexposed_cases + t.unexposed_noncases > 0.0
        })
        .count()
}

fn used_strata(strata: &[PersonTime2]) -> usize {
    strata
        .iter()
        .filter(|s| s.exposed_time > 0.0 && s.unexposed_time > 0.0)
        .count()
}

/// The Mantel-Haenszel common odds ratio with the variance of Robins,
/// Breslow and Greenland, at the coverage `level`.
///
/// # Errors
///
/// [`crate::Error`] for no strata, a negative or non-finite cell, or an
/// empty stratum, and [`Error::Undefined`] when the estimate is.
pub fn odds_ratio(tables: &[Counts2x2], level: Level) -> Result<Pooled, Error> {
    check_tables(tables)?;
    let used = used_tables(tables);
    let n = |t: &Counts2x2| {
        t.exposed_cases + t.exposed_noncases + t.unexposed_cases + t.unexposed_noncases
    };
    let r_i = |t: &Counts2x2| (t.exposed_cases / n(t)) * t.unexposed_noncases;
    let s_i = |t: &Counts2x2| (t.exposed_noncases / n(t)) * t.unexposed_cases;
    let p_i = |t: &Counts2x2| t.exposed_cases / n(t) + t.unexposed_noncases / n(t);
    let q_i = |t: &Counts2x2| t.exposed_noncases / n(t) + t.unexposed_cases / n(t);
    let r = total(tables.iter().map(r_i));
    let s = total(tables.iter().map(s_i));
    if r == 0.0 || s == 0.0 {
        return Err(no_pooled("the pooled odds ratio"));
    }
    let variance = 0.5
        * (total(tables.iter().map(|t| p_i(t) * r_i(t))) / (r * r)
            + total(tables.iter().map(|t| p_i(t) * s_i(t) + q_i(t) * r_i(t))) / (r * s)
            + total(tables.iter().map(|t| q_i(t) * s_i(t))) / (s * s));
    Ok(ratio_result(r / s, variance, level, used))
}

/// The Mantel-Haenszel common risk ratio with the variance of Greenland and
/// Robins, at the coverage `level`.
///
/// # Errors
///
/// As [`odds_ratio`].
pub fn risk_ratio(tables: &[Counts2x2], level: Level) -> Result<Pooled, Error> {
    check_tables(tables)?;
    let used = used_tables(tables);
    let n = |t: &Counts2x2| {
        t.exposed_cases + t.exposed_noncases + t.unexposed_cases + t.unexposed_noncases
    };
    let r = total(
        tables
            .iter()
            .map(|t| t.exposed_cases * ((t.unexposed_cases + t.unexposed_noncases) / n(t))),
    );
    let s = total(
        tables
            .iter()
            .map(|t| t.unexposed_cases * ((t.exposed_cases + t.exposed_noncases) / n(t))),
    );
    if total(tables.iter().map(|t| t.exposed_cases)) == 0.0
        || total(tables.iter().map(|t| t.unexposed_cases)) == 0.0
    {
        return Err(no_pooled("the pooled risk ratio"));
    }
    let numerator = total(tables.iter().map(|t| {
        ((t.exposed_cases + t.exposed_noncases) / n(t))
            * ((t.unexposed_cases + t.unexposed_noncases) / n(t))
            * (t.exposed_cases + t.unexposed_cases)
            - (t.exposed_cases / n(t)) * t.unexposed_cases
    }));
    Ok(ratio_result(r / s, numerator / (r * s), level, used))
}

/// The Mantel-Haenszel common rate ratio with its variance, at the coverage
/// `level`.
///
/// # Errors
///
/// As [`odds_ratio`], for strata of events and person-time.
pub fn rate_ratio(strata: &[PersonTime2], level: Level) -> Result<Pooled, Error> {
    check_strata(strata)?;
    let used = used_strata(strata);
    let tt = |s: &PersonTime2| s.exposed_time + s.unexposed_time;
    let r = total(
        strata
            .iter()
            .map(|s| s.exposed_events * (s.unexposed_time / tt(s))),
    );
    let q = total(
        strata
            .iter()
            .map(|s| s.unexposed_events * (s.exposed_time / tt(s))),
    );
    if total(strata.iter().map(|s| s.exposed_events)) == 0.0
        || total(strata.iter().map(|s| s.unexposed_events)) == 0.0
    {
        return Err(no_pooled("the pooled rate ratio"));
    }
    let numerator = total(strata.iter().map(|s| {
        (s.exposed_time / tt(s))
            * (s.unexposed_time / tt(s))
            * (s.exposed_events + s.unexposed_events)
    }));
    Ok(ratio_result(r / q, numerator / (r * q), level, used))
}

/// The Mantel-Haenszel common risk difference with the variance of Greenland
/// and Robins, at the coverage `level`.
///
/// # Errors
///
/// As [`odds_ratio`].
pub fn risk_difference(tables: &[Counts2x2], level: Level) -> Result<Pooled, Error> {
    check_tables(tables)?;
    let used = used_tables(tables);
    let n = |t: &Counts2x2| {
        t.exposed_cases + t.exposed_noncases + t.unexposed_cases + t.unexposed_noncases
    };
    let weight = total(tables.iter().map(|t| {
        (t.exposed_cases + t.exposed_noncases) * ((t.unexposed_cases + t.unexposed_noncases) / n(t))
    }));
    if weight == 0.0 {
        return Err(no_pooled("the pooled risk difference"));
    }
    let beta = total(tables.iter().map(|t| {
        t.exposed_cases * ((t.unexposed_cases + t.unexposed_noncases) / n(t))
            - t.unexposed_cases * ((t.exposed_cases + t.exposed_noncases) / n(t))
    })) / weight;
    let n1 = |t: &Counts2x2| t.exposed_cases + t.exposed_noncases;
    let n0 = |t: &Counts2x2| t.unexposed_cases + t.unexposed_noncases;
    let first = total(tables.iter().map(|t| {
        t.unexposed_cases * (n1(t) / n(t)) * (n1(t) / n(t))
            - t.exposed_cases * (n0(t) / n(t)) * (n0(t) / n(t))
            + (n1(t) / n(t)) * (n0(t) / n(t)) * (n0(t) - n1(t)) / 2.0
    }));
    let second = total(tables.iter().map(|t| {
        t.exposed_cases * (n0(t) - t.unexposed_cases) / n(t)
            + t.unexposed_cases * (n1(t) - t.exposed_cases) / n(t)
    })) / 2.0;
    let variance = (beta * first + second) / (weight * weight);
    Ok(difference_result(beta, variance, level, used))
}

/// The Mantel-Haenszel common rate difference with its variance, at the
/// coverage `level`.
///
/// # Errors
///
/// As [`odds_ratio`], for strata of events and person-time.
pub fn rate_difference(strata: &[PersonTime2], level: Level) -> Result<Pooled, Error> {
    check_strata(strata)?;
    let used = used_strata(strata);
    let tt = |s: &PersonTime2| s.exposed_time + s.unexposed_time;
    let weight = total(
        strata
            .iter()
            .map(|s| (s.exposed_time / tt(s)) * s.unexposed_time),
    );
    if weight == 0.0 {
        return Err(no_pooled("the pooled rate difference"));
    }
    let beta = total(strata.iter().map(|s| {
        (s.exposed_events * s.unexposed_time - s.unexposed_events * s.exposed_time) / tt(s)
    })) / weight;
    let spread = total(
        strata
            .iter()
            .filter(|s| s.exposed_time > 0.0 && s.unexposed_time > 0.0)
            .map(|s| {
                let w = (s.exposed_time / tt(s)) * s.unexposed_time;
                w * w
                    * (s.exposed_events / (s.exposed_time * s.exposed_time)
                        + s.unexposed_events / (s.unexposed_time * s.unexposed_time))
            }),
    );
    Ok(difference_result(
        beta,
        spread / (weight * weight),
        level,
        used,
    ))
}

/// The Breslow-Day statistic of the strata's `(e, v)`, Tarone's when asked,
/// on one degree of freedom fewer than the strata.
fn homogeneity_test(terms: &[(f64, f64)], kind: BreslowDay) -> Test {
    let mut statistic = total(terms.iter().map(|&(e, v)| e * e / v)).max(0.0);
    if kind == BreslowDay::Tarone {
        let sum_e = total(terms.iter().map(|&(e, _)| e));
        let sum_v = total(terms.iter().map(|&(_, v)| v));
        statistic = (statistic - sum_e * sum_e / sum_v).max(0.0);
    }
    chi_square_test(statistic, terms.len() - 1)
}

/// The error of a test over fewer than two informative strata.
const fn too_few_strata() -> Error {
    undefined("the test", "fewer than two strata carry information")
}

/// The error of a test statistic whose variance is 0.
const fn no_variance() -> Error {
    undefined("the test", "the variance of the statistic is 0")
}

fn chi_square_test(statistic: f64, df: usize) -> Test {
    let df = df as f64;
    let statistic = statistic.is_finite().then_some(statistic);
    Test::chi_square(statistic, df, statistic.map(|x| chi_square_sf(x, df)))
}

/// Whether a Mantel-Haenszel test corrects for continuity, R's `correct`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Continuity {
    /// Yates's correction, $h = 1/2$ when the absolute numerator is at least 1/2, as
    /// `stats::mantelhaen.test(correct = TRUE)`.
    Yates,
    /// No correction, `correct = FALSE`.
    None,
}

/// Which statistic a test of homogeneity of the odds or rate ratio reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum BreslowDay {
    /// The Breslow-Day statistic as it is.
    Plain,
    /// Tarone's corrected statistic, $\mathrm{BD} - (\sum e)^2 / \sum v$.
    Tarone,
}

fn continuity_shift(delta: f64, continuity: Continuity) -> f64 {
    if continuity == Continuity::Yates && delta.abs() >= 0.5 {
        0.5
    } else {
        0.0
    }
}

/// The Cochran-Mantel-Haenszel test of no association over the 2 x 2 tables,
/// on 1 degree of freedom, with the continuity correction of
/// `stats::mantelhaen.test` when `continuity` is [`Continuity::Yates`].
///
/// # Errors
///
/// [`crate::Error`] for no strata, a negative or non-finite cell, or an empty
/// stratum, and [`Error::Undefined`] without cases or without non-cases, or
/// with zero variance.
pub fn cmh_test(tables: &[Counts2x2], continuity: Continuity) -> Result<Test, Error> {
    check_tables(tables)?;
    let n = |t: &Counts2x2| {
        t.exposed_cases + t.exposed_noncases + t.unexposed_cases + t.unexposed_noncases
    };
    let cases = total(tables.iter().map(|t| t.exposed_cases + t.unexposed_cases));
    let non_cases = total(
        tables
            .iter()
            .map(|t| t.exposed_noncases + t.unexposed_noncases),
    );
    if cases == 0.0 || non_cases == 0.0 {
        return Err(undefined("the test", "it needs cases and non-cases"));
    }
    let delta = total(tables.iter().map(|t| {
        t.exposed_cases
            - ((t.exposed_cases + t.exposed_noncases) / n(t))
                * (t.exposed_cases + t.unexposed_cases)
    }));
    let variance = total(tables.iter().filter(|t| n(t) > 1.0).map(|t| {
        let (n1, n0) = (
            t.exposed_cases + t.exposed_noncases,
            t.unexposed_cases + t.unexposed_noncases,
        );
        let (m1, m0) = (
            t.exposed_cases + t.unexposed_cases,
            t.exposed_noncases + t.unexposed_noncases,
        );
        (n1 / n(t)) * (n0 / n(t)) * (m1 * (m0 / (n(t) - 1.0)))
    }));
    if variance == 0.0 {
        return Err(no_variance());
    }
    let shifted = delta.abs() - continuity_shift(delta, continuity);
    Ok(chi_square_test(shifted * shifted / variance, 1))
}

/// The Mantel-Haenszel test that the rate ratio is 1 over strata of events
/// and person-time, on 1 degree of freedom, with the continuity correction
/// of [`cmh_test`] when `continuity` is [`Continuity::Yates`].
///
/// # Errors
///
/// [`crate::Error`] for no strata, a negative or non-finite value, or an empty
/// stratum, and [`Error::Undefined`] without events or with zero variance.
pub fn rate_ratio_test(strata: &[PersonTime2], continuity: Continuity) -> Result<Test, Error> {
    check_strata(strata)?;
    let tt = |s: &PersonTime2| s.exposed_time + s.unexposed_time;
    if total(strata.iter().map(|s| s.exposed_events + s.unexposed_events)) == 0.0 {
        return Err(undefined("the test", "there are no events"));
    }
    let delta = total(strata.iter().map(|s| {
        s.exposed_events - (s.exposed_events + s.unexposed_events) * (s.exposed_time / tt(s))
    }));
    let variance = total(strata.iter().map(|s| {
        (s.exposed_events + s.unexposed_events)
            * (s.exposed_time / tt(s))
            * (s.unexposed_time / tt(s))
    }));
    if variance == 0.0 {
        return Err(no_variance());
    }
    let shifted = delta.abs() - continuity_shift(delta, continuity);
    Ok(chi_square_test(shifted * shifted / variance, 1))
}

/// The Breslow-Day test that the odds ratio is the same in every stratum, or
/// Tarone's corrected statistic when `statistic` is [`BreslowDay::Tarone`]. Only the strata with
/// positive expected count, both margins positive and both arms non-empty enter, and the degrees of
/// freedom are their number less one.
///
/// # Errors
///
/// [`crate::Error`] for no strata, a negative or non-finite cell, or an empty
/// stratum, and [`Error::Undefined`] when the pooled odds ratio is undefined
/// or fewer than two strata enter.
pub fn breslow_day(tables: &[Counts2x2], statistic: BreslowDay) -> Result<Test, Error> {
    check_tables(tables)?;
    let n = |t: &Counts2x2| {
        t.exposed_cases + t.exposed_noncases + t.unexposed_cases + t.unexposed_noncases
    };
    let r = total(
        tables
            .iter()
            .map(|t| (t.exposed_cases / n(t)) * t.unexposed_noncases),
    );
    let s = total(
        tables
            .iter()
            .map(|t| (t.exposed_noncases / n(t)) * t.unexposed_cases),
    );
    if r == 0.0 || s == 0.0 {
        return Err(no_pooled("the pooled odds ratio"));
    }
    let or = r / s;
    let mut terms = Vec::new();
    for t in tables {
        let (n1, n0, m1, m0) = (
            t.exposed_cases + t.exposed_noncases,
            t.unexposed_cases + t.unexposed_noncases,
            t.exposed_cases + t.unexposed_cases,
            t.exposed_noncases + t.unexposed_noncases,
        );
        let nn = n(t);
        let a_coef = or * (n1 + m1) + (n0 - m1);
        let root = (a_coef * a_coef - 4.0 * or * (or - 1.0) * n1 * m1).sqrt();
        let n11 = 2.0 * or * n1 * m1 / (a_coef + root);
        if !(n1 > 0.0 && n0 > 0.0 && n11 > 0.0 && m1 > 0.0 && m0 > 0.0) {
            continue;
        }
        let n12 = n1 - n11;
        let n21 = m1 - n11;
        let n22 = n11 - n1 - m1 + nn;
        let variance = 1.0 / (1.0 / n11 + 1.0 / n12 + 1.0 / n21 + 1.0 / n22);
        terms.push((t.exposed_cases - n11, variance));
    }
    if terms.len() < 2 {
        return Err(too_few_strata());
    }
    Ok(homogeneity_test(&terms, statistic))
}

/// The strata that say something about a common rate ratio, as
/// $(x_1, n, \log(t_1 / t_0))$ with $n = x_1 + x_0$: both arms have person-time and
/// there is at least one event.
fn informative(strata: &[PersonTime2]) -> Vec<(f64, f64, f64)> {
    strata
        .iter()
        .filter(|s| {
            s.exposed_time > 0.0
                && s.unexposed_time > 0.0
                && s.exposed_events + s.unexposed_events > 0.0
        })
        .map(|s| {
            (
                s.exposed_events,
                s.exposed_events + s.unexposed_events,
                math::ln(s.exposed_time) - math::ln(s.unexposed_time),
            )
        })
        .collect()
}

/// The probability $p = 1 / (1 + \exp(-\eta))$ that an event of a stratum is
/// in the exposed arm, and $1 - p$, each formed without subtracting.
fn arm_probabilities(eta: f64) -> (f64, f64) {
    (
        epistat_stats::logistic::expit(eta),
        epistat_stats::logistic::expit(-eta),
    )
}

/// The analogue of the Breslow-Day test for rate ratios: that the rate ratio
/// is the same in every stratum, with the Mantel-Haenszel rate ratio $\psi$
/// in place of the common one, or Tarone's corrected statistic when
/// `statistic` is [`BreslowDay::Tarone`].
///
/// Given the $n = x_1 + x_0$ events of a stratum, $x_1$ is binomial with
/// probability $p = \psi t_1 / (\psi t_1 + t_0)$ under a common ratio, so
///
/// $$
/// \begin{aligned}
/// \mathrm{BD} &= \sum \frac{(x_1 - n p)^2}{n p (1 - p)}, \cr
/// \mathrm{TA} &= \mathrm{BD} - \frac{\bigl(\sum (x_1 - n p)\bigr)^2}{\sum n p (1 - p)}
/// \end{aligned}
/// $$
///
/// over the strata with person-time in both arms and at least one event, on
/// one degree of freedom fewer than their number. Tarone's correction makes
/// the statistic the score test at the conditional maximum likelihood
/// estimate to first order, as it does for odds ratios.
///
/// # Errors
///
/// [`crate::Error`] for no strata, a negative or non-finite value, events without
/// person-time, or an empty stratum, and [`Error::Undefined`] when the
/// Mantel-Haenszel ratio is 0 or undefined, or fewer than two strata enter.
pub fn rate_ratio_breslow_day(
    strata: &[PersonTime2],
    statistic: BreslowDay,
) -> Result<Test, Error> {
    check_strata(strata)?;
    let psi = rate_ratio(strata, Level::default())?.estimate.estimate;
    if !(psi > 0.0 && psi.is_finite()) {
        return Err(undefined("the test", "the pooled rate ratio is 0"));
    }
    let ln_psi = math::ln(psi);
    let terms: Vec<(f64, f64)> = informative(strata)
        .into_iter()
        .map(|(x1, n, offset)| {
            let (p, q) = arm_probabilities(ln_psi + offset);
            (x1 - n * p, n * p * q)
        })
        .collect();
    if terms.len() < 2 {
        return Err(too_few_strata());
    }
    Ok(homogeneity_test(&terms, statistic))
}

/// The likelihood ratio and Pearson tests that the rate ratio is the same in
/// every stratum, at the conditional maximum likelihood estimate of the
/// common ratio. See [`rate_ratio_homogeneity`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateHomogeneity {
    /// The conditional maximum likelihood estimate of the common rate ratio.
    pub ratio: f64,
    /// The likelihood ratio test, the deviance of the model with one common
    /// ratio.
    pub likelihood_ratio: Test,
    /// The Pearson chi-square of the same model, the score test.
    pub pearson: Test,
    /// The Newton iterations taken.
    pub iterations: usize,
}

/// The likelihood ratio and Pearson tests of a common rate ratio over strata.
///
/// Given the $n_s = x_1 + x_0$ events of stratum $s$, $x_1$ is binomial with
/// $\operatorname{logit} p_s = \beta + \log(t_1 / t_0)$, and a common rate
/// ratio is $\psi = \exp(\beta)$. The conditional maximum likelihood estimate
/// solves $\sum (x_1 - n_s p_s) = 0$ by Newton's method from the log of the
/// Mantel-Haenszel ratio, with step halving when the log likelihood would
/// fall, and stops when a step is at most
/// $4 \epsilon \max(1, \lvert \beta \rvert)$, with $\epsilon$ the machine
/// epsilon. Then
///
/// $$
/// \begin{aligned}
/// G^2 &= 2 \sum \Bigl[x_1 \log\frac{x_1}{n_s p_s} + x_0 \log\frac{x_0}{n_s (1 - p_s)}\Bigr], \cr
/// X^2 &= \sum \frac{(x_1 - n_s p_s)^2}{n_s p_s (1 - p_s)},
/// \end{aligned}
/// $$
///
/// where a term with a zero count is 0, on one degree of freedom fewer than
/// the strata with person-time in both arms and at least one event. $G^2$ is
/// the likelihood ratio test of the
/// interaction of exposure and stratum in a Poisson regression of the counts
/// with the log person-time as offset, since that model and the binomial one
/// have the same likelihood ratio, and $X^2$ is the Pearson statistic of
/// `glm(cbind(x1, x0) ~ 1, offset = log(t1 / t0), family = binomial)`.
///
/// # Errors
///
/// [`crate::Error`] for no strata, a negative or non-finite value, events without
/// person-time, or an empty stratum, and [`Error::Undefined`] when fewer
/// than two strata enter, or when all their events are in one arm, so that
/// the common ratio is 0 or infinite.
pub fn rate_ratio_homogeneity(strata: &[PersonTime2]) -> Result<RateHomogeneity, Error> {
    check_strata(strata)?;
    let cells = informative(strata);
    if cells.len() < 2 {
        return Err(too_few_strata());
    }
    let exposed = total(cells.iter().map(|c| c.0));
    let unexposed = total(cells.iter().map(|c| c.1 - c.0));
    let one_arm = undefined("the tests", "all events are in one arm");
    if exposed == 0.0 || unexposed == 0.0 {
        return Err(one_arm);
    }
    let psi = rate_ratio(strata, Level::default())?.estimate.estimate;
    if psi.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater) {
        return Err(one_arm);
    }
    let log_likelihood = |beta: f64| {
        total(cells.iter().map(|&(x1, n, offset)| {
            let (p, q) = arm_probabilities(beta + offset);
            let x0 = n - x1;
            let mut l = 0.0;
            if x1 > 0.0 {
                l += x1 * math::ln(p);
            }
            if x0 > 0.0 {
                l += x0 * math::ln(q);
            }
            l
        }))
    };
    let mut beta = math::ln(psi);
    let mut current = log_likelihood(beta);
    let mut iterations = 0;
    while iterations < 100 {
        iterations += 1;
        let (score, information) = cells.iter().fold((0.0, 0.0), |(u, i), &(x1, n, offset)| {
            let (p, q) = arm_probabilities(beta + offset);
            (u + (x1 - n * p), i + n * p * q)
        });
        let mut step = score / information;
        let mut next = beta + step;
        let mut value = log_likelihood(next);
        let mut halvings = 0;
        while value < current && halvings < 60 {
            step /= 2.0;
            next = beta + step;
            value = log_likelihood(next);
            halvings += 1;
        }
        beta = next;
        current = value;
        if step.abs() <= 4.0 * f64::EPSILON * beta.abs().max(1.0) {
            break;
        }
    }
    let df = cells.len() - 1;
    let mut deviance = Vec::with_capacity(cells.len());
    let mut pearson = Vec::with_capacity(cells.len());
    for &(x1, n, offset) in &cells {
        let (p, q) = arm_probabilities(beta + offset);
        let x0 = n - x1;
        let mut d = 0.0;
        if x1 > 0.0 {
            d += x1 * math::ln(x1 / (n * p));
        }
        if x0 > 0.0 {
            d += x0 * math::ln(x0 / (n * q));
        }
        deviance.push(2.0 * d);
        let e = x1 - n * p;
        pearson.push(e * e / (n * p * q));
    }
    Ok(RateHomogeneity {
        ratio: math::exp(beta),
        likelihood_ratio: chi_square_test(total(deviance.into_iter()).max(0.0), df),
        pearson: chi_square_test(total(pearson.into_iter()), df),
        iterations,
    })
}

/// Builds the 2 x 2 tables of strata from one record per person: the stratum
/// code, whether the person is exposed, and whether the person is a case.
/// Strata are numbered from 0 and a stratum without a person stays an empty
/// table, which the estimators refuse, so give consecutive codes.
///
/// # Errors
///
/// [`Error::Input`] for slices of different length and for no records.
pub fn tables_from_records(
    stratum: &[u32],
    exposed: &[bool],
    case: &[bool],
) -> Result<Vec<Counts2x2>, Error> {
    columns(&[
        ("stratum", stratum.len()),
        ("exposed", exposed.len()),
        ("case", case.len()),
    ])?;
    let Some(&top) = stratum.iter().max() else {
        return Err(InputError::Empty { what: "stratum" }.into());
    };
    let mut tables = vec![Counts2x2::empty(); top as usize + 1];
    for ((&s, &e), &c) in stratum.iter().zip(exposed).zip(case) {
        tables[s as usize].add(e, c);
    }
    Ok(tables)
}

/// The 2 x 2 tables of the strata of `table`, one row per person: the
/// strata from the column `stratum` (integers, text, a factor or bool),
/// coded in natural order, so the tables follow the order of the stratum
/// labels; the binary columns `exposure` and `case`, each a bool column or
/// 0 and 1.
///
/// ```
/// use epistat_core::{Level, Table};
/// use epistat_epi::mantel_haenszel::{odds_ratio, tables_from_table};
///
/// let data = Table::builder()
///     .col("sex", &["F", "F", "F", "F", "M", "M", "M", "M"])
///     .col("treated", &[true, true, false, false, true, true, false, false])
///     .col("admitted", &[true, false, true, false, true, false, false, true])
///     .build()?;
/// let tables = tables_from_table(&data, "sex", "treated", "admitted")?;
/// assert_eq!(tables.len(), 2);
/// let pooled = odds_ratio(&tables, Level::P95)?;
/// assert_eq!(pooled.n_strata_used(), 2);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for a column that is missing, of the wrong kind or
/// null, and for a table without rows.
pub fn tables_from_table(
    table: &Table<'_>,
    stratum: &str,
    exposure: &str,
    case: &str,
) -> Result<Vec<Counts2x2>, Error> {
    let strata = Role::new("stratum", stratum).code(table, CodeOrder::Natural)?;
    let exposed = Role::new("exposure", exposure).binary(table)?;
    let case = Role::new("case", case).binary(table)?;
    tables_from_records(strata.codes().values(), exposed.values(), case.values())
}

/// The events and person-time of the exposed and the unexposed in each
/// stratum, from one record per person: the stratum code, whether the person
/// is exposed, and the person's events and person-time, summed exactly.
/// Strata are numbered from 0, as in [`tables_from_records`].
///
/// # Errors
///
/// [`Error::Input`] for slices of different length, no records, or events
/// or time that are negative or not finite.
pub fn person_time_from_records(
    stratum: &[u32],
    exposed: &[bool],
    events: &[f64],
    time: &[f64],
) -> Result<Vec<PersonTime2>, Error> {
    columns(&[
        ("stratum", stratum.len()),
        ("exposed", exposed.len()),
        ("events", events.len()),
        ("time", time.len()),
    ])?;
    crate::error::counts("events", events)?;
    crate::error::counts("time", time)?;
    let Some(&top) = stratum.iter().max() else {
        return Err(InputError::Empty { what: "stratum" }.into());
    };
    // The rows of each stratum and arm, in row order, so each sum is exact
    // over the same values whatever the order of the rows.
    let cells = 2 * (top as usize + 1);
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); cells];
    for (row, (&s, &e)) in stratum.iter().zip(exposed).enumerate() {
        rows[2 * s as usize + usize::from(e)].push(row);
    }
    let total = |cell: usize, values: &[f64]| sum::exact(rows[cell].iter().map(|&row| values[row]));
    Ok((0..=top as usize)
        .map(|s| PersonTime2 {
            exposed_events: total(2 * s + 1, events),
            exposed_time: total(2 * s + 1, time),
            unexposed_events: total(2 * s, events),
            unexposed_time: total(2 * s, time),
        })
        .collect())
}

/// [`person_time_from_records`] of `table`: the strata from the column
/// `stratum`, coded in natural order as in [`tables_from_table`]; the
/// binary column `exposure`; and the numeric columns `events` and `time`.
///
/// # Errors
///
/// As [`person_time_from_records`], and [`Error::Input`] for a column that
/// is missing, of the wrong kind or null.
pub fn person_time_from_table(
    table: &Table<'_>,
    stratum: &str,
    exposure: &str,
    events: &str,
    time: &str,
) -> Result<Vec<PersonTime2>, Error> {
    let strata = Role::new("stratum", stratum).code(table, CodeOrder::Natural)?;
    let exposed = Role::new("exposure", exposure).binary(table)?;
    let events = Role::new("events", events).numeric(table)?;
    let time = Role::new("time", time).numeric(table)?;
    person_time_from_records(
        strata.codes().values(),
        exposed.values(),
        events.values(),
        time.values(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::{Classify, Concept};

    fn tab(a: f64, b: f64, c: f64, d: f64) -> Counts2x2 {
        Counts2x2 {
            exposed_cases: a,
            exposed_noncases: b,
            unexposed_cases: c,
            unexposed_noncases: d,
        }
    }

    #[test]
    fn one_stratum_is_the_cross_product_ratio() {
        let p = odds_ratio(&[tab(10.0, 20.0, 5.0, 40.0)], Level::default()).unwrap();
        assert!((p.estimate().estimate - 4.0).abs() < 1e-14);
        let p = risk_ratio(&[tab(10.0, 20.0, 5.0, 40.0)], Level::default()).unwrap();
        assert!((p.estimate().estimate - (10.0 / 30.0) / (5.0 / 45.0)).abs() < 1e-14);
    }

    #[test]
    fn undefined_cases_are_refused() {
        let undefined = |error: Error| assert_eq!(error.code(), Concept::Undefined, "{error}");
        undefined(odds_ratio(&[tab(0.0, 5.0, 3.0, 4.0)], Level::default()).unwrap_err());
        undefined(
            rate_ratio(
                &[PersonTime2 {
                    exposed_events: 0.0,
                    exposed_time: 4.0,
                    unexposed_events: 2.0,
                    unexposed_time: 3.0,
                }],
                Level::default(),
            )
            .unwrap_err(),
        );
        undefined(cmh_test(&[tab(1.0, 0.0, 2.0, 0.0)], Continuity::None).unwrap_err());
    }

    #[test]
    fn refuses_bad_input() {
        assert_eq!(
            odds_ratio(&[], Level::default()),
            Err(InputError::Empty { what: "tables" }.into())
        );
        assert_eq!(
            odds_ratio(&[tab(0.0, 0.0, 0.0, 0.0)], Level::default()),
            Err(MhError::EmptyStratum.into())
        );
        assert_eq!(
            odds_ratio(&[tab(-1.0, 1.0, 1.0, 1.0)], Level::default()),
            Err(InputError::Domain {
                what: "exposed_cases",
                value: -1.0,
                domain: "[0, inf)",
                row: Some(0)
            }
            .into())
        );
    }

    #[test]
    fn identical_tables_are_homogeneous() {
        let t = tab(12.0, 30.0, 8.0, 50.0);
        let bd = breslow_day(&[t, t, t], BreslowDay::Plain).unwrap();
        let statistic = bd.statistic().unwrap();
        assert!(statistic < 1e-20, "{statistic}");
        assert_eq!(bd.df(), Some(2.0));
    }

    #[test]
    fn builds_tables_from_records() {
        let t = tables_from_records(
            &[0, 0, 1, 1, 1],
            &[true, false, true, true, false],
            &[true, true, false, true, false],
        )
        .unwrap();
        assert_eq!(t[0], tab(1.0, 0.0, 1.0, 0.0));
        assert_eq!(t[1], tab(1.0, 1.0, 0.0, 1.0));
    }
}
