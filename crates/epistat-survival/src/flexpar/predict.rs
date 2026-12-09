//! Predictions and contrasts with delta-method intervals.

use epistat_core::{Covariance, InputError, Level, Prediction, Table, Tidy, VarianceKind};
use epistat_linalg::MatRef;
use epistat_stats::dist::normal;

use super::link;
use super::{FlexParFit, FlexparScale};
use crate::check::{refuse_non_finite, refuse_non_finite_matrix};
use crate::error::{Error, Result};
use crate::fitted::prediction_table;

/// What [`predict`] returns for a covariate row at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Predict {
    /// The survivor function.
    Survival,
    /// The cumulative hazard `-ln S`.
    CumulativeHazard,
    /// The hazard.
    Hazard,
}

/// What [`contrast`] returns for a covariate row against a reference row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FlexparContrast {
    /// The ratio of the hazards, a function of time where the model has
    /// time-varying effects or is not on the hazard scale.
    HazardRatio,
    /// The difference of the hazards.
    HazardDifference,
    /// The difference of the survivor functions.
    SurvivalDifference,
}

/// Settings of a prediction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlexparPredictOptions {
    /// The level of the limits.
    pub level: Level,
    /// Use the cluster-robust covariance, which the fit must have.
    pub robust: bool,
    /// Predict from a fit whose derivative in log time is not positive
    /// everywhere on the data.
    pub allow_non_monotone: bool,
}

/// An estimate at a time with its delta-method standard error and limits.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FlexparPrediction {
    /// The time.
    pub time: f64,
    /// The estimate, `None` where it is undefined, as a hazard ratio at a
    /// time where a hazard is not positive.
    pub estimate: Option<f64>,
    /// The standard error of the estimate by the delta method, `None` where
    /// it is undefined.
    pub se: Option<f64>,
    /// The lower limit, `None` where the hazard is not positive and its
    /// logarithm is undefined.
    pub lower: Option<f64>,
    /// The upper limit.
    pub upper: Option<f64>,
}

struct Point {
    z: Vec<f64>,
    w: Vec<f64>,
    eta: f64,
    slope: f64,
}

fn covariance<'a>(fit: &'a FlexParFit, opts: &FlexparPredictOptions) -> Result<&'a [Option<f64>]> {
    if !fit.monotone_on_data && !opts.allow_non_monotone {
        return Err(Error::fit(
            "the fitted spline is not increasing on the data, so its curves are not survivor functions: set allow_non_monotone to predict anyway",
        ));
    }
    let c = if opts.robust {
        fit.robust_covariance.as_ref()
    } else {
        fit.covariance.as_ref()
    };
    c.map(Covariance::as_slice).ok_or_else(|| {
        Error::fit(if opts.robust {
            "the fit has no robust covariance: it needs clusters and a positive definite information"
        } else {
            "the information of the fit is not positive definite, so it has no covariance"
        })
    })
}

/// Refuse times that are not finite and positive.
fn check_times(times: &[f64]) -> Result<()> {
    refuse_non_finite(times, "times")?;
    match times.iter().position(|&t| t <= 0.0) {
        Some(row) => Err(Error::from(InputError::Domain {
            what: "times",
            value: times[row],
            domain: "(0, inf)",
            row: Some(row),
        })),
        None => Ok(()),
    }
}

/// The design row of `row` of `x` at `time`, which is finite and positive.
fn point(fit: &FlexParFit, x: MatRef<'_, f64>, row: usize, time: f64) -> Point {
    let q = fit.design.dim();
    let (mut z, mut w) = (vec![0.0; q], vec![0.0; q]);
    fit.design.fill(x, row, time.ln(), &mut z, Some(&mut w));
    let eta = z.iter().zip(&fit.theta).map(|(a, b)| a * b).sum();
    let slope = w.iter().zip(&fit.theta).map(|(a, b)| a * b).sum();
    Point { z, w, eta, slope }
}

fn variance(fit: &FlexParFit, cov: &[Option<f64>], g: &[f64]) -> f64 {
    let q = g.len();
    let d = fit.dimension();
    let mut total = 0.0;
    for a in 0..q {
        let ia = fit.full_index(a);
        for b in 0..q {
            total += g[a] * g[b] * cov[ia * d + fit.full_index(b)].unwrap_or(f64::NAN);
        }
    }
    total
}

/// Refuse a covariate argument `name` without the columns of the fit or with
/// a value that is not finite.
fn check_columns(fit: &FlexParFit, x: MatRef<'_, f64>, name: &'static str) -> Result<()> {
    if x.ncols() != fit.n_covariates() {
        return Err(Error::mismatch(format!(
            "the covariates have {} columns and the fit {}",
            x.ncols(),
            fit.n_covariates()
        )));
    }
    refuse_non_finite_matrix(x, name)
}

/// The log hazard and its gradient in the estimated parameters, `None` where
/// the derivative in log time is not positive.
fn log_hazard(scale: FlexparScale, p: &Point, time: f64) -> Option<(f64, Vec<f64>)> {
    if p.slope <= 0.0 {
        return None;
    }
    let (g, g1, _) = link::log_hazard_factor(scale, p.eta);
    let value = g + p.slope.ln() - time.ln();
    let grad =
        p.z.iter()
            .zip(&p.w)
            .map(|(z, w)| g1 * z + w / p.slope)
            .collect();
    Some((value, grad))
}

/// The hazard, its gradient, and the value of `m(eta) eta'(u) / t`.
fn hazard(scale: FlexparScale, p: &Point, time: f64) -> (f64, Vec<f64>) {
    // The hazard factor is m = H' and its derivative in eta is H''.
    let (_, m, dm) = link::cumulative(scale, p.eta);
    let value = m * p.slope / time;
    let grad =
        p.z.iter()
            .zip(&p.w)
            .map(|(z, w)| (dm * z * p.slope + m * w) / time)
            .collect();
    (value, grad)
}

fn survival_gradient(scale: FlexparScale, p: &Point) -> (f64, Vec<f64>) {
    let s = link::survival(scale, p.eta);
    let (_, h1, _) = link::cumulative(scale, p.eta);
    (s, p.z.iter().map(|z| -s * h1 * z).collect())
}

/// Predictions for each row of `x_new` at each of `times`, as one vector of
/// predictions per row.
///
/// # Errors
///
/// An input error for a time that is not positive and finite, covariates that do not have the columns of the fit, a
/// fit without the covariance asked for, and a fit that is not monotone on the
/// data unless allowed. At a time where the derivative in log time is not
/// positive the hazard is not positive either, and its limits are `None`.
pub fn predict(
    fit: &FlexParFit,
    x_new: MatRef<'_, f64>,
    times: &[f64],
    what: Predict,
    options: &FlexparPredictOptions,
) -> Result<Vec<Vec<FlexparPrediction>>> {
    let cov = covariance(fit, options)?;
    check_columns(fit, x_new, "x_new")?;
    check_times(times)?;
    let z = normal::quantile(1.0 - (1.0 - options.level.confidence_value()) / 2.0);
    let scale = fit.scale;
    let mut out = Vec::with_capacity(x_new.nrows());
    for row in 0..x_new.nrows() {
        let mut curve = Vec::with_capacity(times.len());
        for &time in times {
            let p = point(fit, x_new, row, time);
            let eta_se = variance(fit, cov, &p.z).sqrt();
            curve.push(match what {
                Predict::Survival => {
                    let (s, grad) = survival_gradient(scale, &p);
                    let (h, h1, _) = link::cumulative(scale, p.eta);
                    let factor = (z * h1 / h * eta_se).exp();
                    FlexparPrediction {
                        time,
                        estimate: Some(s),
                        se: defined(variance(fit, cov, &grad).sqrt()),
                        lower: defined((-h * factor).exp()),
                        upper: defined((-h / factor).exp()),
                    }
                }
                Predict::CumulativeHazard => {
                    let (h, h1, _) = link::cumulative(scale, p.eta);
                    let grad: Vec<f64> = p.z.iter().map(|v| h1 * v).collect();
                    let factor = (z * h1 / h * eta_se).exp();
                    FlexparPrediction {
                        time,
                        estimate: Some(h),
                        se: defined(variance(fit, cov, &grad).sqrt()),
                        lower: defined(h / factor),
                        upper: defined(h * factor),
                    }
                }
                Predict::Hazard => {
                    let (h, grad) = hazard(scale, &p, time);
                    let se = variance(fit, cov, &grad).sqrt();
                    let limits = log_hazard(scale, &p, time).map(|(_, lg)| {
                        let s = variance(fit, cov, &lg).sqrt();
                        (h * (-z * s).exp(), h * (z * s).exp())
                    });
                    FlexparPrediction {
                        time,
                        estimate: Some(h),
                        se: defined(se),
                        lower: limits.and_then(|l| defined(l.0)),
                        upper: limits.and_then(|l| defined(l.1)),
                    }
                }
            });
        }
        out.push(curve);
    }
    Ok(out)
}

/// Contrasts of each row of `x_new` against the reference row `x_ref` (one row,
/// or as many rows as `x_new`) at each of `times`.
///
/// The limits of the hazard ratio are normal on the log scale, and those of the
/// differences are normal on their own scale. A hazard ratio at a time where a
/// hazard is not positive has no estimate, standard error or limits,
/// whatever the options.
///
/// # Errors
///
/// As [`predict`], and an input error for a reference of another number of
/// rows.
pub fn contrast(
    fit: &FlexParFit,
    x_new: MatRef<'_, f64>,
    x_ref: MatRef<'_, f64>,
    times: &[f64],
    what: FlexparContrast,
    options: &FlexparPredictOptions,
) -> Result<Vec<Vec<FlexparPrediction>>> {
    let cov = covariance(fit, options)?;
    check_columns(fit, x_new, "x_new")?;
    check_columns(fit, x_ref, "x_ref")?;
    if x_ref.nrows() != 1 && x_ref.nrows() != x_new.nrows() {
        return Err(Error::mismatch(
            "the reference has one row or as many as the rows to compare",
        ));
    }
    check_times(times)?;
    let z = normal::quantile(1.0 - (1.0 - options.level.confidence_value()) / 2.0);
    let scale = fit.scale;
    let mut out = Vec::with_capacity(x_new.nrows());
    for row in 0..x_new.nrows() {
        let ref_row = if x_ref.nrows() == 1 { 0 } else { row };
        let mut curve = Vec::with_capacity(times.len());
        for &time in times {
            let a = point(fit, x_new, row, time);
            let b = point(fit, x_ref, ref_row, time);
            let none = FlexparPrediction {
                time,
                estimate: None,
                se: None,
                lower: None,
                upper: None,
            };
            curve.push(match what {
                FlexparContrast::HazardRatio => {
                    match (log_hazard(scale, &a, time), log_hazard(scale, &b, time)) {
                        (Some((la, ga)), Some((lb, gb))) => {
                            let diff: Vec<f64> = ga.iter().zip(&gb).map(|(x, y)| x - y).collect();
                            let se_log = variance(fit, cov, &diff).sqrt();
                            let ratio = (la - lb).exp();
                            FlexparPrediction {
                                time,
                                estimate: Some(ratio),
                                se: defined(ratio * se_log),
                                lower: defined(ratio * (-z * se_log).exp()),
                                upper: defined(ratio * (z * se_log).exp()),
                            }
                        }
                        _ => none,
                    }
                }
                FlexparContrast::HazardDifference => {
                    let (ha, ga) = hazard(scale, &a, time);
                    let (hb, gb) = hazard(scale, &b, time);
                    let diff: Vec<f64> = ga.iter().zip(&gb).map(|(x, y)| x - y).collect();
                    wald(time, ha - hb, variance(fit, cov, &diff).sqrt(), z)
                }
                FlexparContrast::SurvivalDifference => {
                    let (sa, ga) = survival_gradient(scale, &a);
                    let (sb, gb) = survival_gradient(scale, &b);
                    let diff: Vec<f64> = ga.iter().zip(&gb).map(|(x, y)| x - y).collect();
                    wald(time, sa - sb, variance(fit, cov, &diff).sqrt(), z)
                }
            });
        }
        out.push(curve);
    }
    Ok(out)
}

fn wald(time: f64, estimate: f64, se: f64, z: f64) -> FlexparPrediction {
    FlexparPrediction {
        time,
        estimate: Some(estimate),
        se: defined(se),
        lower: defined(estimate - z * se),
        upper: defined(estimate + z * se),
    }
}

/// `value`, or `None` where it is NaN.
fn defined(value: f64) -> Option<f64> {
    Some(value).filter(|v| !v.is_nan())
}

impl epistat_core::Predict for FlexParFit {
    /// The probability of being event-free ([`Prediction::Survival`]) or of
    /// the event ([`Prediction::Risk`]) by a horizon, of each row of `new`,
    /// with its standard error and interval at the fit's level from the
    /// fit's default covariance, as [`predict`] gives them for
    /// [`Predict::Survival`]: the interval is normal on the scale of the
    /// linear predictor, so it stays in $[0, 1]$. The design is rebuilt with
    /// the fit's coding, and the offset is read from `new` when the model has
    /// one. The risk is one less the survival. For an excess hazard model
    /// these are of the relative survival.
    ///
    /// A row with a null in a column the model reads is null; standard
    /// errors and intervals are null where the covariance is not defined.
    /// The columns are `estimate`, `se`, `lower` and `upper`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table and for a
    /// prediction other than these two, which need a time; an error for a
    /// fit whose spline is not increasing on the data, whose curves are not
    /// survivor functions; an input error for a horizon that is not
    /// positive; [`Error::Linalg`] for a column that is missing or of
    /// another kind, or a level the fit did not see; [`Error::Missing`] for
    /// a horizon in a unit when the fit's time has none.
    fn predict(&self, new: &Table<'_>, what: Prediction) -> Result<Table<'static>> {
        let basis = self.basis.as_deref().ok_or_else(|| {
            Error::unsupported(
                "predict",
                "predict: a prediction from a table needs a fit made from a table",
            )
        })?;
        let time = match what {
            Prediction::Risk(h) | Prediction::Survival(h) => {
                crate::check::horizon_time(h, basis.unit)?
            }
            _ => {
                return Err(Error::unsupported(
                    "predict",
                    "predict: a flexible parametric model gives the risk and survival at a \
                     horizon",
                ));
            }
        };
        check_times(&[time])?;
        if !self.monotone_on_data {
            return Err(Error::fit(
                "the fitted spline is not increasing on the data, so its curves are not \
                 survivor functions",
            ));
        }
        let cov = match self.default_variance() {
            VarianceKind::Robust => self.robust_covariance.as_ref(),
            _ => self.covariance.as_ref(),
        }
        .map(Covariance::as_slice);
        let (x, offset, complete) = basis.rows(new)?;
        let z = normal::quantile(self.level.upper_probability());
        let risk = matches!(what, Prediction::Risk(_));
        let n = new.n_rows();
        let mut estimate = Vec::with_capacity(n);
        let mut se = Vec::with_capacity(n);
        let mut lower = Vec::with_capacity(n);
        let mut upper = Vec::with_capacity(n);
        for i in 0..n {
            if !complete[i] {
                estimate.push(None);
                se.push(None);
                lower.push(None);
                upper.push(None);
                continue;
            }
            let mut p = point(self, x.as_ref(), i, time);
            p.eta += offset[i];
            let (s, grad) = survival_gradient(self.scale, &p);
            let (h, h1, _) = link::cumulative(self.scale, p.eta);
            let (s_se, limits) = match cov {
                Some(cov) => {
                    let eta_se = variance(self, cov, &p.z).sqrt();
                    let factor = (z * h1 / h * eta_se).exp();
                    (
                        defined(variance(self, cov, &grad).sqrt()),
                        defined((-h * factor).exp()).zip(defined((-h / factor).exp())),
                    )
                }
                None => (None, None),
            };
            estimate.push(Some(if risk { 1.0 - s } else { s }));
            se.push(s_se);
            lower.push(limits.map(|(lo, hi)| if risk { 1.0 - hi } else { lo }));
            upper.push(limits.map(|(lo, hi)| if risk { 1.0 - lo } else { hi }));
        }
        prediction_table(&estimate, &se, &lower, &upper)
    }
}
