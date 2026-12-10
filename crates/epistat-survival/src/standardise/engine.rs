//! The engine forms of [`standardise`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The options of [`cox`](fn@cox) and [`cause_specific`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StandardiseOptions {
    /// Whether to give standard errors and limits. It is an error for a
    /// covariance of a model that is not defined.
    pub se: StandardErrors,
    /// The confidence level of the limits.
    pub level: Level,
    /// Whether the event-free survival of cause-specific models is the product
    /// limit, as `product.limit` of `predict.CauseSpecificCox`, or the
    /// exponential of minus the cumulative hazard. Not read for one Cox model.
    pub product_limit: EventFree,
    /// How the standard error takes the derivative of the product limit of
    /// cause-specific models, see [`InfluenceForm`]. Not read for one Cox model
    /// or without `product_limit`.
    pub influence: InfluenceForm,
}

/// The standardised risk of the event of one Cox model, $1 - S(t)$ averaged
/// over the persons, with `ate` of riskRegression as the reference.
///
/// `data`, `design`, `fit` and `options` are those of
/// [`Cox::fit`](crate::cox::Cox::fit). `levels` have one model. See the module
/// documentation for the estimate and the standard error.
///
/// # Errors
///
/// An input error for no level, a level that does not match the design, a
/// value that is not finite, a time that is not finite, a coefficient that is
/// `None`, a risk score that is not finite, no
/// row of positive weight, and with `se` for a covariance that is not
/// defined.
pub fn cox<'a>(
    data: &SurvData<'a>,
    design: MatRef<'a, f64>,
    fit: &'a CoxModelFit,
    options: &Cox,
    levels: &[ExposureLevel<'_>],
    times: &[f64],
    opts: &StandardiseOptions,
) -> Result<Standardised> {
    fit.check_input(data, design, Some(options))?;
    let fixed = data.clone().with_timefix(*options.get_timefix())?;
    let models = vec![ModelInput {
        data: fixed,
        x: design,
        fit,
        options: options.clone(),
    }];
    run(&models, None, levels, times, opts)
}

/// The restricted mean survival time of each level up to `tau` from one Cox
/// model, the exact area under the standardised survival curve $1 - F_a$,
/// as `adjusted_rmst` of adjustedCurves with `method = "direct"`.
///
/// The arguments are those of [`cox`](fn@cox) with `horizon` for the times. The
/// curve changes at the event times of the model, so the area is the sum of
/// its steps over the event times up to the horizon. With `opts.se` its covariance
/// is that of the integrated influence function; see [`area`] for the
/// formulas and the contrasts.
///
/// # Errors
///
/// The errors of [`cox`](fn@cox), and an input error for a horizon that is
/// not positive, is given in a unit, or is after the last follow-up time of
/// a stratum.
pub fn cox_rmst<'a>(
    data: &SurvData<'a>,
    design: MatRef<'a, f64>,
    fit: &'a CoxModelFit,
    options: &Cox,
    levels: &[ExposureLevel<'_>],
    horizon: impl Into<Horizon>,
    opts: &StandardiseOptions,
) -> Result<StandardisedRmst> {
    let tau = crate::check::horizon_time(horizon.into(), None)?;
    fit.check_input(data, design, Some(options))?;
    let fixed = data.clone().with_timefix(*options.get_timefix())?;
    let models = vec![ModelInput {
        data: fixed,
        x: design,
        fit,
        options: options.clone(),
    }];
    let s = setup(&models, levels, &[tau], opts)?;
    let (_, widths) = area::widths(&s.base.grid, tau)?;
    let t_max = s.t_max();
    if tau > t_max {
        return Err(Error::options(format!(
            "tau: {tau} is after the last follow-up time {t_max} of a stratum"
        )));
    }
    let needed: Vec<usize> = (1..=widths.len()).collect();
    let n_levels = levels.len();
    let mut rmst = vec![tau; n_levels];
    let mut gram = None;
    if !needed.is_empty() {
        let evaluated = cox::CoxEval {
            model: &models[0],
            base: &s.base,
            rows: &s.rows,
            stratum: &s.stratum,
            weight: &s.weight,
        }
        .evaluate(&s.rows_of_levels, s.infl.as_ref(), &needed, Some(&widths))?;
        for (l, r) in rmst.iter_mut().enumerate() {
            for (u, w) in widths.iter().enumerate() {
                let f = evaluated.risk[l * needed.len() + u]
                    .ok_or_else(|| Error::internal("a risk of the area is not defined"))?;
                *r -= w * f;
            }
        }
        gram = evaluated.gram;
    }
    let covariance = if opts.se.computed() {
        let values = gram.unwrap_or_else(|| vec![0.0; n_levels * n_levels]);
        Some(covariance::from_values(n_levels, &values)?)
    } else {
        None
    };
    Ok(StandardisedRmst {
        tau,
        rmst,
        covariance,
        level: opts.level,
    })
}

/// The standardised absolute risk of `cause` from cause-specific Cox models,
/// the average over the persons of the risk of
/// [`CauseSpecificCox::predict`](crate::absrisk::CauseSpecificCox::predict).
///
/// `data`, `designs`, `fits` and `csc` are those of
/// [`CauseSpecificCox::from_fits`](crate::absrisk::CauseSpecificCox::from_fits).
/// With `SurvType::Survival` the designs and fits are those of the cause and
/// of the time to any event, and `cause` is the cause of the fit.
///
/// # Errors
///
/// An input error as for [`cox`](fn@cox), for designs and fits that do
/// not match the event codes of the data, and for a cause outside the codes or,
/// with `SurvType::Survival`, not the cause of the fit.
#[expect(
    clippy::too_many_arguments,
    reason = "the models, the levels and the options of one estimate"
)]
pub fn cause_specific<'a>(
    data: &SurvData<'a>,
    designs: &[MatRef<'a, f64>],
    fits: &'a [CoxModelFit],
    cause: u32,
    csc: &CscOptions,
    levels: &[ExposureLevel<'_>],
    times: &[f64],
    opts: &StandardiseOptions,
) -> Result<Standardised> {
    let fixed = data.clone().with_timefix(csc.timefix)?;
    let n_codes = fixed.followup().n_codes();
    if n_codes < 2 {
        return Err(Error::not_applicable(
            "data: absolute risk needs competing causes, so the status needs at least two codes",
        ));
    }
    if cause == 0 || cause > n_codes {
        return Err(Error::out_of_range(format!(
            "cause {cause} is outside 1..={n_codes}"
        )));
    }
    let base = Cox::engine().ties(csc.ties).timefix(csc.timefix);
    match csc.surv_type {
        SurvType::Hazard => {
            check_lengths(&[
                ("models", n_codes as usize),
                ("designs", designs.len()),
                ("fits", fits.len()),
            ])?;
            let models: Vec<ModelInput<'a>> = (1..=n_codes)
                .map(|code| ModelInput {
                    data: fixed.clone(),
                    x: designs[code as usize - 1],
                    fit: &fits[code as usize - 1],
                    options: (base.clone()).with_cause(Some(code)),
                })
                .collect();
            check_models(data, &models)?;
            let survival: Vec<usize> = (0..models.len()).collect();
            run(
                &models,
                Some((cause as usize - 1, &survival)),
                levels,
                times,
                opts,
            )
        }
        SurvType::Survival { cause: fitted } => {
            if cause != fitted {
                return Err(Error::out_of_range(format!(
                    "cause {cause}: the models were fitted for cause {fitted}"
                )));
            }
            check_lengths(&[
                ("models", 2),
                ("designs", designs.len()),
                ("fits", fits.len()),
            ])?;
            // The model of the time to any event reads the data with every
            // event as the event; its times are fixed already.
            let overall = overall_data(&fixed)?;
            let models = [
                ModelInput {
                    data: fixed.clone(),
                    x: designs[0],
                    fit: &fits[0],
                    options: (base.clone()).with_cause(Some(fitted)),
                },
                ModelInput {
                    data: overall.as_data(),
                    x: designs[1],
                    fit: &fits[1],
                    options: (base).with_cause(None).timefix(TimeFix::Exact),
                },
            ];
            check_models(data, &models)?;
            run(&models, Some((0, &[1])), levels, times, opts)
        }
    }
}
