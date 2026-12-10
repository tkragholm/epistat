//! The engine forms of [`predict`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;
use epistat_kernels::math;

/// Settings of a prediction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexparPredictOptions {
    /// The level of the limits.
    pub level: Level,
    /// The covariance of the limits: the fit's cluster-robust one, which the
    /// fit must have, for [`Vcov::Robust`] and [`Vcov::Cluster`], and the
    /// model-based one for [`Vcov::ModelBased`].
    pub vcov: Vcov,
    /// Predict from a fit whose derivative in log time is not positive
    /// everywhere on the data.
    pub allow_non_monotone: bool,
}

impl Default for FlexparPredictOptions {
    /// Limits at 95% from the model-based covariance, which every fit with
    /// a positive definite information has, and a fit that is not monotone
    /// on the data refused. A fit with clusters reports the robust
    /// covariance by default; ask for it with `vcov: Vcov::Cluster`.
    fn default() -> Self {
        Self {
            level: Level::P95,
            vcov: Vcov::ModelBased,
            allow_non_monotone: false,
        }
    }
}

/// Predictions for each row of the new covariates at each of `times`, as one vector of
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
    what: FlexparPredictType,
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
                FlexparPredictType::Survival => {
                    let (s, grad) = survival_gradient(scale, &p);
                    let (h, h1, _) = link::cumulative(scale, p.eta);
                    let factor = math::exp(z * h1 / h * eta_se);
                    FlexparPrediction {
                        time,
                        estimate: Some(s),
                        se: defined(variance(fit, cov, &grad).sqrt()),
                        lower: defined(math::exp(-h * factor)),
                        upper: defined(math::exp(-h / factor)),
                    }
                }
                FlexparPredictType::CumulativeHazard => {
                    let (h, h1, _) = link::cumulative(scale, p.eta);
                    let grad: Vec<f64> = p.z.iter().map(|v| h1 * v).collect();
                    let factor = math::exp(z * h1 / h * eta_se);
                    FlexparPrediction {
                        time,
                        estimate: Some(h),
                        se: defined(variance(fit, cov, &grad).sqrt()),
                        lower: defined(h / factor),
                        upper: defined(h * factor),
                    }
                }
                FlexparPredictType::Hazard => {
                    let (h, grad) = hazard(scale, &p, time);
                    let se = variance(fit, cov, &grad).sqrt();
                    let limits = log_hazard(scale, &p, time).map(|(_, lg)| {
                        let s = variance(fit, cov, &lg).sqrt();
                        (h * math::exp(-z * s), h * math::exp(z * s))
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

/// Contrasts of each row of the new covariates against the reference row (one row,
/// or as many rows as the new covariates) at each of `times`.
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
                            let ratio = math::exp(la - lb);
                            FlexparPrediction {
                                time,
                                estimate: Some(ratio),
                                se: defined(ratio * se_log),
                                lower: defined(ratio * math::exp(-z * se_log)),
                                upper: defined(ratio * math::exp(z * se_log)),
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
