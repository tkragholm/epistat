//! Age-period-cohort models for rates, as `Epi::apc.fit` with natural spline
//! effects (Carstensen \[1\]).
//!
//! # The model
//!
//! Cells of a Lexis diagram, each with an age `a`, a period `p`, events `d`
//! and person-time `y`, have the birth cohort `c = p - a`. The rate model is
//! the Poisson regression
//!
//! ```text
//! ln E(d) = ln y + f(a) + g(p) + h(c)
//! ```
//!
//! with `f`, `g` and `h` natural cubic splines. Since `c = p - a`, any linear
//! function `t a` can be moved into `g` as `t p` and out of `h` as `-t c`
//! without changing the fitted rates: the model has one direction that the
//! data cannot identify \[2, 3\]. What the data do identify is the curvature
//! of each effect, what is left after removing a linear trend, and the drift,
//! the sum of the linear trends of period and cohort, a common annual change
//! of the rates \[2\].
//!
//! # Identification
//!
//! The effects are reported under a stated parametrisation \[1\]. The period
//! and cohort curvatures are the spline functions of period and cohort made
//! orthogonal to a constant and a linear trend, under the inner product with
//! weights `w` over the cells ([`DriftWeights`]):
//!
//! ```text
//! g~ = g - X (X' W X)^-1 X' W g,     X = (1, p),  W = diag(w)
//! ```
//!
//! and the same for cohort with `X = (1, c)`. Each curvature therefore has
//! zero weighted mean and zero weighted slope. With a reference period `p0`
//! given, `g~(p0)` is subtracted, so the curvature is 0 at `p0`; without one
//! it is not, and the period default `p0`, the median period of the events,
//! is used only for the drift term. The same holds for the cohort and `c0`.
//! The linear trend is the drift term `delta (p - p0)` or `delta (c - c0)`,
//! and the parametrisation says where it is reported:
//!
//! - [`Parametrisation::Acp`]: the age effect is the rate in the reference
//!   cohort `c0`, the cohort effect is the rate ratio
//!   `exp(delta (c - c0) + h~(c))` and carries the drift, and the period
//!   effect is the rate ratio `exp(g~(p))`, with no trend.
//! - [`Parametrisation::Apc`]: as `Acp` with period and cohort exchanged:
//!   the age effect is the rate in period `p0`, and the period effect carries
//!   the drift.
//! - [`Parametrisation::AdCp`]: the drift `delta (c - c0)` is part of the age
//!   effect, which is the longitudinal rate of the cohort `c0`, and both
//!   rate ratios are curvatures.
//! - [`Parametrisation::AdPc`]: the drift `delta (p - p0)` is part of the age
//!   effect, which is the cross-sectional rate in period `p0`.
//!
//! The four share one fitted model and differ only in how its predictions
//! are reported. The age effect is a rate per unit of person-time.
//!
//! # Fitting
//!
//! The knots of each spline are at the quantiles `(1:k - 0.5) / k` of the
//! variable over the events, the variable repeated `d` times per cell
//! (R's `quantile` of type 7), the outer two as boundary knots. The spline
//! bases are those of `splines::ns` without intercept, so
//! `1 + k_A - 1` columns for age. After the projection, one column of each of
//! the period and cohort bases is a combination of the others (the linear
//! function the projection removes) and is dropped, so the design is of full
//! rank. The fit is [`crate::lexis::rates::fit_rates`], and the intervals are
//! Wald intervals on the log scale, as `Epi::ci.exp`.
//!
//! The sub-models of the table of deviances are fitted with the same columns:
//! age alone, age and drift, age-cohort, age-period and the full model, and
//! the tests are those of `apc.fit`: the drift given age, the cohort effect
//! given the drift, the period effect given the cohort, the cohort effect
//! given the period and the period effect given the drift, as likelihood
//! ratio tests against the chi-square distribution. The five fits run in two
//! lanes on the rayon pool, the full and the age-drift model in one and the
//! other three in the other, so that at most two hold their copies of the
//! design at once; a fit's numbers do not depend on the threads it runs on.
//!
//! # Not covered
//!
//! The sequential parametrisations of `apc.fit` (`Ad-P-C`, `Ad-C-P`, `AC-P`,
//! `AP-C`), which fit effects one after the other rather than jointly, the
//! binomial model, and bases other than natural splines.
//!
//! # References
//!
//! 1. Carstensen B. Age-period-cohort models for the Lexis diagram. Stat Med.
//!    2007;26(15):3018-45.
//! 2. Clayton D, Schifflers E. Models for temporal variation in cancer rates.
//!    II: age-period-cohort models. Stat Med. 1987;6(4):469-81.
//! 3. Holford TR. The estimation of age, period and cohort effects for vital
//!    rates. Biometrics. 1983;39(2):311-24.

use epistat_core::{Estimate, Extensible, Interval, Level, check};
use epistat_linalg::Mat;
use epistat_linalg::basis::{Basis, NaturalSpline};
use epistat_linalg::design::independent_columns;
use epistat_stats::dist::chi_square;
use epistat_stats::quantile::type7_counts;

use crate::error::{Error, Result};
use crate::lexis::rates::{RateOptions, Rates, fit_rates};

/// Where the drift is reported; see the module documentation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Parametrisation {
    /// Age at the reference cohort, cohort with the drift, period curvature:
    /// `apc.fit`'s `"ACP"`.
    #[default]
    Acp,
    /// Age at the reference period, period with the drift, cohort curvature:
    /// `"APC"`.
    Apc,
    /// The longitudinal age effect with the drift along cohorts, both
    /// curvatures: `"AdCP"`.
    AdCp,
    /// The cross-sectional age effect with the drift along periods, both
    /// curvatures: `"AdPC"`.
    AdPc,
}

/// The weights of the inner product that defines the curvatures, `dr.extr`
/// of `apc.fit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DriftWeights {
    /// Person-time, `"Y"`.
    #[default]
    PersonTime,
    /// Events, `"D"`.
    Events,
    /// `y^2 / d`, the inverse variance of the rate, `"R"`. Every cell needs an
    /// event.
    InverseVariance,
    /// The same weight for every cell.
    Equal,
}

/// Options of [`apc_fit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ApcOptions {
    /// The number of knots of the age, period and cohort splines, `npar`;
    /// each at least 2.
    pub knots: [usize; 3],
    /// The reference period `p0`; the median period of the events when
    /// `None`.
    pub reference_period: Option<f64>,
    /// The reference cohort `c0`; the median cohort of the events when
    /// `None`.
    pub reference_cohort: Option<f64>,
    /// The inner product of the curvatures.
    pub drift_weights: DriftWeights,
    /// Where the drift is reported.
    pub parametrisation: Parametrisation,
    /// The controls of the Poisson fits.
    pub fit: RateOptions,
    #[doc(hidden)]
    pub _extensible: Extensible,
}

impl Default for ApcOptions {
    /// Five knots on each scale, references at the medians, person-time
    /// weights and [`Parametrisation::Acp`], as `apc.fit`.
    fn default() -> Self {
        Self {
            knots: [5, 5, 5],
            reference_period: None,
            reference_cohort: None,
            drift_weights: DriftWeights::PersonTime,
            parametrisation: Parametrisation::Acp,
            fit: RateOptions::default(),
            _extensible: Extensible::NEW,
        }
    }
}

/// An effect at the distinct values of its variable in the data.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Curve {
    /// The distinct values, ascending.
    pub at: Vec<f64>,
    /// The rate or rate ratio at each, with its interval; `None` when the
    /// fit leaves it not estimable.
    pub values: Vec<Option<Estimate>>,
}

/// The deviance of one model and its residual degrees of freedom.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ModelDeviance {
    /// The deviance.
    pub deviance: f64,
    /// The cells used less the parameters.
    pub residual_df: usize,
}

/// A likelihood ratio test of two nested models.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct DevianceTest {
    /// The difference of the residual degrees of freedom.
    pub df: usize,
    /// The difference of the deviances, not negative.
    pub deviance: f64,
    /// The upper tail of the chi-square distribution at `deviance`.
    pub p_value: f64,
}

/// The analysis of deviance of the sub-models, as the table of `apc.fit`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Deviances {
    /// Age alone.
    pub age: ModelDeviance,
    /// Age and drift.
    pub age_drift: ModelDeviance,
    /// Age and cohort.
    pub age_cohort: ModelDeviance,
    /// Age and period.
    pub age_period: ModelDeviance,
    /// Age, period and cohort.
    pub age_period_cohort: ModelDeviance,
    /// The drift, age and drift against age.
    pub drift: DevianceTest,
    /// The cohort given the drift, age-cohort against age and drift.
    pub cohort_given_drift: DevianceTest,
    /// The period given the cohort, the full model against age-cohort.
    pub period_given_cohort: DevianceTest,
    /// The cohort given the period, the full model against age-period.
    pub cohort_given_period: DevianceTest,
    /// The period given the drift, age-period against age and drift.
    pub period_given_drift: DevianceTest,
}

/// A fitted age-period-cohort model.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ApcFit {
    /// The parametrisation of the effects.
    pub parametrisation: Parametrisation,
    /// The age effect, a rate per unit of person-time.
    pub age: Curve,
    /// The period effect, a rate ratio.
    pub period: Curve,
    /// The cohort effect, a rate ratio.
    pub cohort: Curve,
    /// The drift of the full model, the rate ratio per unit of period, with
    /// its interval.
    pub drift: Option<Estimate>,
    /// The drift of the age-drift model.
    pub age_drift: Option<Estimate>,
    /// The reference period used.
    pub reference_period: f64,
    /// The reference cohort used.
    pub reference_cohort: f64,
    /// The knots of the age, period and cohort splines, boundary knots
    /// included, ascending.
    pub knots: [Vec<f64>; 3],
    /// The table of deviances.
    pub deviances: Deviances,
}

/// Fit the age-period-cohort model to cells with ages, periods, events and
/// person-time.
///
/// The method, its identification and the parametrisations are in the
/// [module documentation](self).
///
/// # Errors
///
/// An input error when the columns differ in length or are empty, an age or
/// period is not finite, an event count is not a whole number, a knot count
/// is below 2, the events give fewer than two distinct knots on a scale, the
/// weights are `y^2 / d` and a cell has no events, the periods or cohorts do
/// not vary under the weights, or [`fit_rates`] refuses the cells.
pub fn apc_fit(
    age: &[f64],
    period: &[f64],
    events: &[f64],
    time: &[f64],
    options: &ApcOptions,
    level: Level,
) -> Result<ApcFit> {
    let n = age.len();
    check::non_empty("age", n)?;
    check::same_length("period", n, period.len())?;
    check::same_length("events", n, events.len())?;
    check::same_length("time", n, time.len())?;
    check::finite("age", age)?;
    check::finite("period", period)?;
    if let Some(i) = events
        .iter()
        .position(|d| !(d.is_finite() && *d >= 0.0 && d.fract() == 0.0))
    {
        return Err(Error::value(format!(
            "events must be whole numbers not below 0, and cell {i} has {}",
            events[i]
        )));
    }
    if options.knots.iter().any(|&k| k < 2) {
        return Err(Error::options("each spline needs at least 2 knots"));
    }
    let cohort: Vec<f64> = period.iter().zip(age).map(|(p, a)| p - a).collect();
    let (age_order, period_order, cohort_order) =
        (ascending(age), ascending(period), ascending(&cohort));
    let p0 = match options.reference_period {
        Some(v) => v,
        None => event_median(period, events, &period_order)?,
    };
    let c0 = match options.reference_cohort {
        Some(v) => v,
        None => event_median(&cohort, events, &cohort_order)?,
    };
    let weights: Vec<f64> = match options.drift_weights {
        DriftWeights::PersonTime => time.to_vec(),
        DriftWeights::Events => events.to_vec(),
        DriftWeights::Equal => vec![1.0; n],
        DriftWeights::InverseVariance => {
            if let Some(i) = events.iter().position(|&d| d == 0.0) {
                return Err(Error::value(format!(
                    "the weights y^2 / d need an event in every cell, and cell {i} has none"
                )));
            }
            time.iter().zip(events).map(|(y, d)| y * y / d).collect()
        }
    };

    let [ka, kp, kc] = options.knots;
    let age_knots = event_knots(age, events, &age_order, ka)?;
    let period_knots = event_knots(period, events, &period_order, kp)?;
    let cohort_knots = event_knots(&cohort, events, &cohort_order, kc)?;
    let age_basis = spline(&age_knots)?;
    let period_basis = spline(&period_knots)?;
    let cohort_basis = spline(&cohort_knots)?;

    let age_columns = evaluate(&age_basis, age);
    let period_curvature = curvature(
        &period_basis,
        period,
        &weights,
        p0,
        options.reference_period.is_some(),
    )?;
    let cohort_curvature = curvature(
        &cohort_basis,
        &cohort,
        &weights,
        c0,
        options.reference_cohort.is_some(),
    )?;
    let period_trend: Vec<f64> = period.iter().map(|p| p - p0).collect();
    let cohort_trend: Vec<f64> = cohort.iter().map(|c| c - c0).collect();
    let ones = vec![1.0; n];

    // Columns: the intercept, the age spline, the drift, the period and the
    // cohort curvatures, each block only where the model has it.
    let model = |drift: Option<&[f64]>, per: bool, coh: bool| -> Result<Rates> {
        let mut columns: Vec<&[f64]> = vec![&ones];
        columns.extend(age_columns.iter().map(Vec::as_slice));
        columns.extend(drift);
        if per {
            columns.extend(period_curvature.iter().map(Vec::as_slice));
        }
        if coh {
            columns.extend(cohort_curvature.iter().map(Vec::as_slice));
        }
        fit_rates(time, events, &columns, &options.fit)
    };
    let along_cohorts = matches!(
        options.parametrisation,
        Parametrisation::Acp | Parametrisation::AdCp
    );
    let drift_column: &[f64] = if along_cohorts {
        &cohort_trend
    } else {
        &period_trend
    };
    // Two lanes of fits on the rayon pool, the full model with the
    // age-drift model and the other three, so that at most two fits hold
    // their working copies of the design at once.
    let ((full, age_drift), (age_cohort, age_period, age_alone)) = rayon::join(
        || {
            (
                model(Some(drift_column), true, true),
                model(Some(&period_trend), false, false),
            )
        },
        || {
            (
                model(Some(&period_trend), false, true),
                model(Some(&period_trend), true, false),
                model(None, false, false),
            )
        },
    );
    let (full, age_alone, age_drift, age_cohort, age_period) =
        (full?, age_alone?, age_drift?, age_cohort?, age_period?);

    let width = full.fit.coefficients.len();
    let drift_at = 1 + age_columns.len();
    let period_at = drift_at + 1;
    let cohort_at = period_at + period_curvature.len();
    let unit = |at: usize, len: usize| {
        let mut row = vec![0.0; len];
        row[at] = 1.0;
        row
    };
    let drift = estimates(&full, &[unit(drift_at, width)], level)?.remove(0);
    let age_drift_estimate = estimates(
        &age_drift,
        &[unit(drift_at, age_drift.fit.coefficients.len())],
        level,
    )?
    .remove(0);

    let (age_at, age_rows) = distinct_rows(age, age_order, |i| {
        let mut row = vec![0.0; width];
        row[0] = 1.0;
        for (j, column) in age_columns.iter().enumerate() {
            row[1 + j] = column[i];
        }
        row
    });
    let carries = |own: Parametrisation| options.parametrisation == own;
    let (period_at_values, period_rows) = distinct_rows(period, period_order, |i| {
        let mut row = vec![0.0; width];
        if carries(Parametrisation::Apc) {
            row[drift_at] = period_trend[i];
        }
        for (j, column) in period_curvature.iter().enumerate() {
            row[period_at + j] = column[i];
        }
        row
    });
    let (cohort_at_values, cohort_rows) = distinct_rows(&cohort, cohort_order, |i| {
        let mut row = vec![0.0; width];
        if carries(Parametrisation::Acp) {
            row[drift_at] = cohort_trend[i];
        }
        for (j, column) in cohort_curvature.iter().enumerate() {
            row[cohort_at + j] = column[i];
        }
        row
    });

    let deviance = |r: &Rates| ModelDeviance {
        deviance: r.fit.deviance,
        residual_df: r.fit.residual_df,
    };
    let (a, ad, ac, ap, apc) = (
        deviance(&age_alone),
        deviance(&age_drift),
        deviance(&age_cohort),
        deviance(&age_period),
        deviance(&full),
    );
    Ok(ApcFit {
        parametrisation: options.parametrisation,
        age: Curve {
            at: age_at,
            values: estimates(&full, &age_rows, level)?,
        },
        period: Curve {
            at: period_at_values,
            values: estimates(&full, &period_rows, level)?,
        },
        cohort: Curve {
            at: cohort_at_values,
            values: estimates(&full, &cohort_rows, level)?,
        },
        drift,
        age_drift: age_drift_estimate,
        reference_period: p0,
        reference_cohort: c0,
        knots: [age_knots, period_knots, cohort_knots],
        deviances: Deviances {
            age: a,
            age_drift: ad,
            age_cohort: ac,
            age_period: ap,
            age_period_cohort: apc,
            drift: test(&ad, &a),
            cohort_given_drift: test(&ac, &ad),
            period_given_cohort: test(&apc, &ac),
            cohort_given_period: test(&apc, &ap),
            period_given_drift: test(&ap, &ad),
        },
    })
}

/// The likelihood ratio test of `smaller` within `larger`.
fn test(larger: &ModelDeviance, smaller: &ModelDeviance) -> DevianceTest {
    let df = smaller.residual_df.abs_diff(larger.residual_df);
    let deviance = (smaller.deviance - larger.deviance).abs();
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count of parameters, far below 2^53"
    )]
    let p_value = chi_square::sf(deviance, df as f64);
    DevianceTest {
        df,
        deviance,
        p_value,
    }
}

/// The exponentiated contrasts of a fit with their intervals.
fn estimates(fit: &Rates, rows: &[Vec<f64>], level: Level) -> Result<Vec<Option<Estimate>>> {
    let rows: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    Ok(fit
        .ci_exp(&rows, level)?
        .into_iter()
        .map(|c| {
            c.estimate.map(|e| {
                Estimate::point(e).with_interval(Some(Interval::new(c.lower, c.upper, level)))
            })
        })
        .collect())
}

/// The cells in ascending order of `x`, cells of equal `x` in cell order.
/// The medians, the knots and the distinct values of a scale all read this
/// one order.
fn ascending(x: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
    order
}

/// The distinct values of `x`, ascending, and the contrast row of the first
/// cell with each; `order` is [`ascending`] of `x`.
fn distinct_rows(
    x: &[f64],
    mut order: Vec<usize>,
    row: impl Fn(usize) -> Vec<f64>,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    order.dedup_by(|j, i| x[*i].total_cmp(&x[*j]).is_eq());
    (
        order.iter().map(|&i| x[i]).collect(),
        order.into_iter().map(row).collect(),
    )
}

/// The first value of `x`, in ascending order, at which the share of the
/// events at or below it exceeds one half; `order` is [`ascending`] of `x`.
fn event_median(x: &[f64], events: &[f64], order: &[usize]) -> Result<f64> {
    let total: f64 = events.iter().sum();
    if total == 0.0 {
        return Err(Error::no_information(
            "no cell has an event, so no rate has an estimate",
        ));
    }
    let mut sum = 0.0;
    for &i in order {
        sum += events[i];
        if sum / total > 0.5 {
            return Ok(x[i]);
        }
    }
    Err(Error::internal("the shares of the events end at 1"))
}

/// The sorted distinct quantiles `(1:k - 0.5) / k` of `x` repeated `events`
/// times, of type 7; `order` is [`ascending`] of `x`.
fn event_knots(x: &[f64], events: &[f64], order: &[usize], k: usize) -> Result<Vec<f64>> {
    let order: Vec<usize> = order.iter().copied().filter(|&i| events[i] > 0.0).collect();
    let sorted: Vec<f64> = order.iter().map(|&i| x[i]).collect();
    let counts: Vec<f64> = order.iter().map(|&i| events[i]).collect();
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count of knots, far below 2^53"
    )]
    let probabilities: Vec<f64> = (1..=k).map(|j| (j as f64 - 0.5) / k as f64).collect();
    let mut knots = type7_counts(&sorted, &counts, &probabilities)
        .ok_or_else(|| Error::value("the events give no sample to place the knots in"))?;
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    if knots.len() < 2 {
        return Err(Error::value(
            "the events give fewer than two distinct knots on a scale",
        ));
    }
    Ok(knots)
}

/// The natural spline without intercept on the knots, the outer two as
/// boundary.
fn spline(knots: &[f64]) -> Result<NaturalSpline> {
    let last = knots.len() - 1;
    Ok(NaturalSpline::new(
        &knots[1..last],
        (knots[0], knots[last]),
        false,
    )?)
}

/// The columns of `basis` at `x`.
fn evaluate(basis: &NaturalSpline, x: &[f64]) -> Vec<Vec<f64>> {
    let mut columns = vec![vec![0.0; x.len()]; basis.len()];
    let mut row = vec![0.0; basis.len()];
    for (i, &v) in x.iter().enumerate() {
        basis.values_into(v, &mut row);
        for (column, &value) in columns.iter_mut().zip(&row) {
            column[i] = value;
        }
    }
    columns
}

/// The columns of `basis` at `x` made orthogonal to `(1, x)` under the
/// weights, less their value at `reference` when `anchored`, with the column
/// that the projection makes dependent dropped.
fn curvature(
    basis: &NaturalSpline,
    x: &[f64],
    weights: &[f64],
    reference: f64,
    anchored: bool,
) -> Result<Vec<Vec<f64>>> {
    let total: f64 = weights.iter().sum();
    let mean = weights.iter().zip(x).map(|(w, v)| w * v).sum::<f64>() / total;
    let centred: Vec<f64> = x.iter().map(|v| v - mean).collect();
    let spread: f64 = weights.iter().zip(&centred).map(|(w, s)| w * s * s).sum();
    if !(total > 0.0 && spread > 0.0) {
        return Err(Error::value(
            "the periods and the cohorts must vary over cells with weight",
        ));
    }
    let at_reference = basis.values(reference);
    let mut columns = evaluate(basis, x);
    for (column, at) in columns.iter_mut().zip(at_reference) {
        let level = weights
            .iter()
            .zip(column.iter())
            .map(|(w, m)| w * m)
            .sum::<f64>()
            / total;
        let slope = weights
            .iter()
            .zip(&centred)
            .zip(column.iter())
            .map(|((w, s), m)| w * s * m)
            .sum::<f64>()
            / spread;
        let shift = if anchored {
            at - level - slope * (reference - mean)
        } else {
            0.0
        };
        for (m, s) in column.iter_mut().zip(&centred) {
            *m -= level + slope * s + shift;
        }
    }
    let design = Mat::from_fn(x.len(), columns.len() + 1, |i, j| {
        if j == 0 { 1.0 } else { columns[j - 1][i] }
    });
    let keep = independent_columns(design.as_ref(), weights, None, 1e-8)?;
    Ok(columns
        .into_iter()
        .zip(&keep[1..])
        .filter_map(|(column, &kept)| kept.then_some(column))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knots_and_medians_follow_the_events() {
        // x repeated by events: 1, 2, 2, 3, 3, 3, 4.
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let d = [1.0, 2.0, 3.0, 1.0, 0.0];
        let order = ascending(&x);
        assert_eq!(event_median(&x, &d, &order).unwrap(), 3.0);
        // Type 7 at 0.25 and 0.75 of 7 values: ranks 2.5 and 5.5.
        assert_eq!(event_knots(&x, &d, &order, 2).unwrap(), vec![2.0, 3.0]);
        assert!(event_knots(&[1.0, 2.0], &[3.0, 0.0], &[0, 1], 3).is_err());
    }

    #[test]
    fn refusals() {
        let cells = [1.0, 2.0];
        let bad = |events: &[f64], options: &ApcOptions| {
            apc_fit(&cells, &cells, events, &cells, options, Level::P95).is_err()
        };
        assert!(bad(&[1.5, 1.0], &ApcOptions::default()));
        assert!(bad(
            &[1.0, 1.0],
            &ApcOptions {
                knots: [1, 5, 5],
                ..ApcOptions::default()
            }
        ));
        assert!(bad(
            &[0.0, 1.0],
            &ApcOptions {
                drift_weights: DriftWeights::InverseVariance,
                ..ApcOptions::default()
            }
        ));
    }
}
