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

/// The fit with the data and the design it was fitted on.
///
/// Built by [`FittedModel::new`], which checks that the data and the design
/// are those the fit was made on, and takes the event code, the tie rule for
/// the times and the ties from the fit, so that a prediction cannot pair a
/// fit with other data or other options.
#[derive(Debug, Clone)]
pub struct FittedModel<'a> {
    pub(crate) data: &'a SurvData<'a>,
    pub(crate) x: MatRef<'a, f64>,
    pub(crate) fit: &'a CoxModelFit,
    pub(crate) options: Cox,
}

/// New rows to predict for. The columns follow the design of the fit.
#[derive(Debug, Clone, Copy)]
pub struct NewData<'a> {
    /// The covariates, one row per new row.
    pub x: MatRef<'a, f64>,
    /// The caller's stratum code of each row, required when the data of the
    /// fit has strata, and not read otherwise.
    pub stratum: Option<&'a [u32]>,
    /// The start of the interval of each row, for `Expected` and `Survival`.
    /// Required when the fit has entry times, and refused otherwise.
    pub start: Option<&'a [f64]>,
    /// The stop of each row, for `Expected` and `Survival`.
    pub stop: Option<&'a [f64]>,
    /// The offset of each row, zero by default.
    pub offset: Option<&'a [f64]>,
}

/// The options of [`basehaz`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BaselineOptions {
    /// The reference the hazard is for.
    pub centring: Centring,
    /// The form of the hazard. `None` follows the ties of the fit: Efron for
    /// Efron ties and Breslow otherwise.
    pub hazard: Option<CoxHazardType>,
    /// The covariance used for the variance parts.
    pub variance: CoxVariance,
}

/// The options of [`predict`] and [`predict_terms`].
#[derive(Debug, Clone, PartialEq)]
pub struct CoxPredictOptions {
    /// The reference. `None` is the default of `predict.coxph`: `Strata` for
    /// the linear predictor and the risk and for terms `Sample`; the expected
    /// number and the survival are always from `Sample`.
    pub reference: Option<PredictReference>,
    /// The means.
    pub centring: Centring,
    /// The covariance of the standard errors.
    pub variance: CoxVariance,
    /// Whether to give standard errors, `se.fit`.
    pub se: StandardErrors,
    /// The hazard form of the expected number, `None` as in [`BaselineOptions`].
    pub hazard: Option<CoxHazardType>,
}

/// The options of [`survfit`].
#[derive(Debug, Clone, PartialEq)]
pub struct CoxSurvfitOptions {
    /// The means the baseline is formed with. The curves do not depend on it.
    pub centring: Centring,
    /// The form of the hazard, as in [`BaselineOptions`], `ctype` of `survfit`.
    pub hazard: Option<CoxHazardType>,
    /// The covariance of the standard error.
    pub variance: CoxVariance,
    /// Whether to give the standard error, `se.fit`. Without it there are no
    /// confidence limits.
    pub se: StandardErrors,
    /// The kind of confidence limit.
    pub conf_type: ConfType,
    /// The confidence level, `conf.int`.
    pub level: Level,
    /// The survival estimate, `stype`.
    pub curve_type: CurveType,
    /// Curves conditional on survival to this time, `start.time`: the rows
    /// that leave before it are not used, so the curves start at 1 at this time.
    /// An error when no event is at or after it. Rows that leave at the time
    /// itself are kept.
    pub start_time: Option<f64>,
    /// Whether the curves are given at every distinct exit time of the
    /// stratum, `censor = TRUE` of `survfit` and its default, with `n_censor`
    /// at the times without an event. Otherwise at the event times only.
    pub censor_times: bool,
}

/// The means of the covariates a baseline and a prediction are measured from,
/// for the rule `centring`.
///
/// A curve of "the average subject" is [`survfit`] at these values.
///
/// # Errors
///
/// An input error as for [`basehaz`].
pub fn reference_means(model: &FittedModel<'_>, centring: &Centring) -> Result<Vec<f64>> {
    Model::new(model, CoxVariance::Auto)?.means(centring)
}

/// The weighted mean of the offsets of the fit, 0 without an offset.
///
/// The curve of the average subject is [`survfit`] at [`reference_means`] with
/// this offset, as `survfit.coxph` without `newdata` gives it.
///
/// # Errors
///
/// An input error as for [`basehaz`].
pub fn reference_offset(model: &FittedModel<'_>) -> Result<f64> {
    Ok(Model::new(model, CoxVariance::Auto)?.weighted_offset_mean())
}

/// The baseline cumulative hazard of every stratum, as `basehaz` of
/// `survival`. See the module documentation for the definition and for how
/// it differs from `survival`.
///
/// # Errors
///
/// An input error when `x` has another number of rows than the data or a
/// value that is not finite, when the fit has no estimate or a covariance of
/// another size, when `variance` is `Robust` and the fit has no robust
/// covariance, when the offset has another length than the data, when the
/// event code is missing for a status with several codes or outside the
/// codes, when `Centring::Given` has another length than `x` has columns, and
/// when a risk score or a risk set sum is not finite or not positive.
pub fn basehaz(model: &FittedModel<'_>, opts: &BaselineOptions) -> Result<BaselineHazard> {
    let m = Model::new(model, opts.variance)?;
    baseline_of(&m, &opts.centring, opts.hazard)
}

/// Predictions for the rows of the fitted data (`newdata` `None`) or for new
/// rows. See the module documentation for the definitions, the standard errors
/// and where they differ from `predict.coxph`.
///
/// The result has one value for every row, including rows of weight zero.
///
/// # Errors
///
/// An input error as for [`basehaz`], and when `newdata` has another number
/// of columns than the fit or a value that is not finite, a stratum that is not
/// one of the fit or missing for a fit with strata, a start or stop of another
/// length, a start for a fit without entry times or a missing start for a fit
/// with them, a missing stop for `Expected` and `Survival`, or a stop not after
/// its start. Also when the reference is `Strata` and a stratum carries no
/// weight.
pub fn predict(
    model: &FittedModel<'_>,
    kind: CoxPredictType,
    newdata: Option<&NewData<'_>>,
    opts: &CoxPredictOptions,
) -> Result<CoxPrediction> {
    let m = Model::new(model, opts.variance)?;
    let p = m.p;
    let expected = matches!(kind, CoxPredictType::Expected | CoxPredictType::Survival);
    let reference = if expected {
        PredictReference::Sample
    } else {
        opts.reference.unwrap_or(PredictReference::Strata)
    };
    let (xm, rows, strata, offset): (MatRef<'_, f64>, usize, Vec<usize>, Option<&[f64]>) =
        match newdata {
            None => (
                m.x,
                m.rows,
                m.stratum.iter().map(|&s| s as usize).collect(),
                m.offset,
            ),
            Some(new) => {
                m.check_new(new)?;
                (new.x, new.x.nrows(), m.new_strata(new)?, new.offset)
            }
        };
    let means = m.means(&opts.centring)?;
    let stratum_means = if reference == PredictReference::Strata && m.has_strata() {
        Some(m.stratum_means()?)
    } else {
        None
    };
    let reference_of = |i: usize, out: &mut [f64]| match reference {
        PredictReference::Zero => out.fill(0.0),
        PredictReference::Sample => out.copy_from_slice(&means),
        PredictReference::Strata => match &stratum_means {
            Some(all) => out.copy_from_slice(&all[strata[i] * p..(strata[i] + 1) * p]),
            None => out.copy_from_slice(&means),
        },
    };
    let mut fit = Vec::with_capacity(rows);
    let mut se = opts.se.computed().then(|| Vec::with_capacity(rows));
    let mut centre = vec![0.0; p];
    let mut z = vec![0.0; p];
    match kind {
        CoxPredictType::LinearPredictor | CoxPredictType::Risk => {
            let mean_offset = m.plain_offset_mean();
            for i in 0..rows {
                reference_of(i, &mut centre);
                centred_row(xm, i, &centre, &mut z);
                let lp = m.dot_beta(&z) + (offset.map_or(0.0, |o| o[i]) - mean_offset);
                let value = if kind == CoxPredictType::Risk {
                    math::exp(lp)
                } else {
                    lp
                };
                fit.push(value);
                if let Some(se) = se.as_mut() {
                    let s = quad(&m.variance, p, &z).sqrt();
                    se.push(if kind == CoxPredictType::Risk {
                        s * value
                    } else {
                        s
                    });
                }
            }
        }
        CoxPredictType::Expected | CoxPredictType::Survival => {
            let (starts, stops) = match newdata {
                None => (m.start().map(<[f64]>::to_vec), m.stop().to_vec()),
                Some(new) => {
                    let Some(stop) = new.stop else {
                        return Err(Error::missing("newdata: the stop is required"));
                    };
                    check_lengths(&[("newdata x", rows), ("newdata stop", stop.len())])?;
                    refuse_non_finite(stop, "newdata stop")?;
                    match (m.has_start, new.start) {
                        (true, None) => {
                            return Err(Error::missing(
                                "newdata: the fit has entry times, so the start is required",
                            ));
                        }
                        (false, Some(_)) => {
                            return Err(Error::not_applicable(
                                "newdata: the fit has no entry times, so the start is refused",
                            ));
                        }
                        _ => {}
                    }
                    if let Some(start) = new.start {
                        check_lengths(&[("newdata x", rows), ("newdata start", start.len())])?;
                        refuse_non_finite(start, "newdata start")?;
                        if start.iter().zip(stop).any(|(a, b)| a >= b) {
                            return Err(Error::value("newdata: a start is not before its stop"));
                        }
                    }
                    (new.start.map(<[f64]>::to_vec), stop.to_vec())
                }
            };
            let baseline = baseline_of(&m, &opts.centring, opts.hazard)?;
            for i in 0..rows {
                centred_row(xm, i, &baseline.centre, &mut z);
                let eta = m.dot_beta(&z) + offset.map_or(0.0, |o| o[i] - baseline.offset_centre);
                let theta = math::exp(eta);
                if !theta.is_finite() {
                    return Err(Error::undefined(
                        "risk score",
                        "the risk score of a row is not finite",
                    ));
                }
                let begin = starts.as_ref().map_or(f64::NEG_INFINITY, |s| s[i]);
                let (increment, variance, k1, k2) =
                    expected_parts(&baseline, strata[i], begin, stops[i]);
                let value = increment * theta;
                let survival = math::exp(-value);
                fit.push(if kind == CoxPredictType::Survival {
                    survival
                } else {
                    value
                });
                if let Some(se) = se.as_mut() {
                    let s = &baseline.strata[strata[i]];
                    let mut g = vec![0.0; p];
                    for a in 0..p {
                        let upto = |k: usize| {
                            if k == 0 {
                                0.0
                            } else {
                                s.cumulative_xbar[(k - 1) * p + a]
                            }
                        };
                        g[a] = increment * z[a] - (upto(k2) - upto(k1));
                    }
                    let var = variance + quad(&m.variance, p, &g);
                    let s = theta * var.sqrt();
                    se.push(if kind == CoxPredictType::Survival {
                        s * survival
                    } else {
                        s
                    });
                }
            }
        }
    }
    Ok(CoxPrediction { fit, se })
}

/// The part of the linear predictor from each group of columns, as
/// `predict(type = "terms")`.
///
/// `groups` lists the column indices of each term. Aliased columns are left
/// out of a group. The default reference is `Sample`, and the offset is not
/// part of a term.
///
/// # Errors
///
/// An input error as for [`predict`], and when an index is not a column.
pub fn predict_terms(
    model: &FittedModel<'_>,
    groups: &[&[usize]],
    newdata: Option<&NewData<'_>>,
    opts: &CoxPredictOptions,
) -> Result<TermsPrediction> {
    let m = Model::new(model, opts.variance)?;
    let p = m.p;
    if groups.iter().flat_map(|g| g.iter()).any(|&a| a >= p) {
        return Err(Error::out_of_range("groups: an index is not a column of x"));
    }
    let aliased: Vec<bool> = model.fit.coefficients.iter().map(Option::is_none).collect();
    let reference = opts.reference.unwrap_or(PredictReference::Sample);
    let (xm, rows, strata): (MatRef<'_, f64>, usize, Vec<usize>) = match newdata {
        None => (m.x, m.rows, m.stratum.iter().map(|&s| s as usize).collect()),
        Some(new) => {
            m.check_new(new)?;
            (new.x, new.x.nrows(), m.new_strata(new)?)
        }
    };
    let means = m.means(&opts.centring)?;
    let stratum_means = if reference == PredictReference::Strata && m.has_strata() {
        Some(m.stratum_means()?)
    } else {
        None
    };
    let k = groups.len();
    let mut fit = Vec::with_capacity(rows * k);
    let mut se = opts.se.computed().then(|| Vec::with_capacity(rows * k));
    let mut centre = vec![0.0; p];
    let mut z = vec![0.0; p];
    for i in 0..rows {
        match reference {
            PredictReference::Zero => centre.fill(0.0),
            PredictReference::Sample => centre.copy_from_slice(&means),
            PredictReference::Strata => match &stratum_means {
                Some(all) => centre.copy_from_slice(&all[strata[i] * p..(strata[i] + 1) * p]),
                None => centre.copy_from_slice(&means),
            },
        }
        centred_row(xm, i, &centre, &mut z);
        for group in groups {
            let columns: Vec<usize> = group.iter().copied().filter(|&a| !aliased[a]).collect();
            let mut value = 0.0;
            for &a in &columns {
                value += z[a] * m.beta[a];
            }
            fit.push(value);
            if let Some(se) = se.as_mut() {
                let mut total = 0.0;
                for &a in &columns {
                    let mut row = 0.0;
                    for &b in &columns {
                        row += m.variance[a * p + b] * z[b];
                    }
                    total += z[a] * row;
                }
                se.push(total.sqrt());
            }
        }
    }
    let constant = (0..p)
        .filter(|&a| !aliased[a])
        .fold(0.0, |acc, a| acc + m.beta[a] * means[a]);
    Ok(TermsPrediction {
        fit,
        se,
        n_terms: k,
        constant,
    })
}

/// Predicted survival curves for new covariate rows, as `survfit.coxph` with
/// `newdata`, at the event times of the stratum of each row.
///
/// `newdata.stratum` is required when the fit has strata, and the curve is
/// that of the row's stratum. For the curve of the average subject, pass the
/// row [`reference_means`] returns and the offset [`reference_offset`] returns.
/// `newdata.start` and `stop` are not read. The curve type, the start time and
/// the times of the curves are chosen in [`CoxSurvfitOptions`].
///
/// # Errors
///
/// An input error as for [`predict`], and when `start_time` is not finite or leaves no event, or `hazard` is
/// set for the Kalbfleisch-Prentice curve.
pub fn survfit(
    model: &FittedModel<'_>,
    newdata: &NewData<'_>,
    opts: &CoxSurvfitOptions,
) -> Result<SurvCurves> {
    let m = Model::new(model, opts.variance)?;
    m.check_new(newdata)?;
    let strata = m.new_strata(newdata)?;
    let baseline = curve_baseline(&m, opts)?;
    let product_limit = opts.curve_type == CurveType::KalbfleischPrentice;
    let p = m.p;
    let z_value = normal::quantile(opts.level.upper_probability());
    let mut z = vec![0.0; p];
    let mut g = vec![0.0; p];
    let mut curves = Vec::with_capacity(newdata.x.nrows());
    for (i, &s) in strata.iter().enumerate() {
        centred_row(newdata.x, i, &baseline.centre, &mut z);
        let eta = m.dot_beta(&z) + newdata.offset.map_or(0.0, |o| o[i]) - baseline.offset_centre;
        let theta = math::exp(eta);
        if !theta.is_finite() {
            return Err(Error::undefined(
                "risk score",
                "the risk score of a row is not finite",
            ));
        }
        let base = &baseline.strata[s];
        let n = base.time.len();
        let cumulative_hazard: Vec<f64> =
            base.cumulative_hazard.iter().map(|h| h * theta).collect();
        let survival: Vec<f64> = if product_limit {
            base.cumulative_log_km
                .iter()
                .map(|l| math::exp(theta * l))
                .collect()
        } else {
            cumulative_hazard.iter().map(|h| math::exp(-h)).collect()
        };
        let std_err = opts.se.computed().then(|| {
            (0..n)
                .map(|k| {
                    for a in 0..p {
                        g[a] = base.cumulative_hazard[k] * z[a] - base.cumulative_xbar[k * p + a];
                    }
                    ((base.cumulative_variance[k] + quad(&m.variance, p, &g)) * theta * theta)
                        .sqrt()
                })
                .collect::<Vec<f64>>()
        });
        let (lower, upper) = bands(opts.conf_type, &survival, std_err.as_deref(), z_value);
        curves.push(RowCurve {
            stratum: base.code,
            slot: s,
            cumulative_hazard,
            survival,
            se: std_err,
            lower,
            upper,
        });
    }
    Ok(SurvCurves {
        strata: baseline
            .strata
            .into_iter()
            .map(|s| CurveTimes {
                code: s.code,
                time: s.time,
                n_risk: s.n_risk,
                n_event: s.n_events,
                n_censor: s.n_censor,
            })
            .collect(),
        curves,
    })
}

/// The expected number of events of the fitted data in the form of
/// `predict.coxph(type = "expected")`: the status less the martingale residual.
///
/// [`predict`] gives $(H(\text{stop}) - H(\text{start})) \theta$ for the fitted data, as it
/// does for new data, so that a row's expected number does not depend on
/// whether it is predicted as fitted or as new. For an event at a time shared
/// with other events under Efron ties the martingale form is the hazard before
/// the time plus the part `1 - j / d` of the hazard at it for the `j`-th of `d`
/// tied events, and the two forms differ there. They agree for every other row
/// and for Breslow ties. Choose this function when the numbers must be those
/// of `survival`, for instance to form `observed - expected` as
/// `residuals(type = "martingale")` does.
///
/// Rows of weight zero are not in the fit and have no martingale residual, so
/// they have the value [`predict`] gives. The case weights do not enter, as
/// they do not in `residuals.coxph`.
///
/// # Errors
///
/// An input error as for [`predict`] and [`residuals`](super::super::residuals::residuals).
pub fn predict_expected_martingale(model: &FittedModel<'_>) -> Result<Vec<f64>> {
    use super::super::residuals::{CoxResidualKind, ResidualOptions};
    let defined = predict(
        model,
        CoxPredictType::Expected,
        None,
        &CoxPredictOptions::default(),
    )?;
    let m = super::super::residuals::residuals_trusted(
        model.data,
        model.x,
        model.fit,
        &model.options,
        &ResidualOptions::new(CoxResidualKind::Martingale),
    )?;
    let data = model
        .data
        .clone()
        .with_timefix(*model.options.get_timefix())?;
    let code = match (
        model.options.get_cause().copied(),
        data.followup().n_codes(),
    ) {
        (None, 1) => 1,
        (Some(code), _) => code,
        (None, _) => {
            return Err(Error::missing(
                "cause: the status has several codes, so the event code is required",
            ));
        }
    };
    let is_event: Vec<bool> = data.cause(code)?.iter().collect();
    let column = m.columns[0]
        .as_ref()
        .ok_or_else(|| Error::fit("the fit has no estimate"))?;
    let mut out = defined.fit;
    for (value, &row) in column.iter().zip(&m.rows) {
        let i = row as usize;
        let weight = model.data.weight().map_or(1.0, |w| w[i]);
        if weight > 0.0 {
            out[i] = f64::from(u8::from(is_event[i])) - value;
        }
    }
    Ok(out)
}
