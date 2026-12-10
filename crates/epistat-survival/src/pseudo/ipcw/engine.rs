//! The engine forms of [`ipcw`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`pseudo_ipcw`] does besides the data, the censoring covariates and the
/// times.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PseudoIpcwOptions {
    /// What is estimated. It has no default. [`Target::CumulativeHazard`] and
    /// [`Target::CauseHazard`] are not outcomes of a subject and are refused.
    pub target: Target,
    /// How the weighted outcome becomes a pseudo-observation. `Binder`, as
    /// `eventglm`.
    pub method: IpcwMethod,
    /// How near-equal times are treated, `survival`'s rule by default.
    pub timefix: TimeFix,
}

/// The pseudo-observations of every row of `data` at `times`, by inverse
/// probability of censoring weighting with a Cox model of the censoring on the
/// columns of `censoring`.
///
/// Every row is a subject, so the data have no delayed entry, case weights,
/// strata, clusters or ids. `censoring` has one row per row of `data` and may
/// have no column, which models the censoring without covariates. The result is
/// in the form of [`estimate`](crate::engine::pseudo::estimate) with one group, and
/// [`PseudoValues::subject`] the row numbers. See [inverse probability of censoring
/// weighting](crate::pseudo#inverse-probability-of-censoring-weighting).
///
/// # Errors
///
/// An input error when `times` is empty, not finite or not strictly
/// ascending, the data have a start, weights, a stratum, cluster or id column, or
/// no row, `censoring` has another number of rows than the data or a value that
/// is not finite, the target is a hazard or needs a single event code and the data
/// have several, the cause is outside `1..=n_codes`, the tie rule fails, the
/// Cox model of the censoring cannot be fitted, has an aliased coefficient or did
/// not converge, or a subject that is observed has a probability of not being
/// censored of 0.
pub fn pseudo_ipcw(
    data: &SurvData<'_>,
    censoring: MatRef<'_, f64>,
    times: &[f64],
    opts: &PseudoIpcwOptions,
) -> Result<PseudoValues> {
    if times.is_empty() {
        return Err(Error::from(InputError::Empty { what: "times" }));
    }
    check_ascending(times, "times", true)?;
    if data.weight().is_some()
        || data.stratum().is_some()
        || data.cluster().is_some()
        || data.id().is_some()
        || data.followup().start().is_some()
    {
        return Err(Error::not_applicable(
            "inverse probability of censoring weighting takes each row as a subject, \
             without delayed entry, weights, strata, clusters or ids",
        ));
    }
    let n = data.n_rows();
    if n == 0 {
        return Err(Error::no_information("no row has positive weight"));
    }
    if censoring.nrows() != n {
        if censoring.nrows() == 0 {
            return Err(Error::from(InputError::Empty { what: "censoring" }));
        }
        return Err(Error::from(InputError::Length {
            what: "censoring",
            expected: n,
            found: censoring.nrows(),
        }));
    }
    let data = data.clone().with_timefix(opts.timefix)?;
    let surv = data.followup();
    let (stop, status) = (surv.stop(), surv.status());
    let n_codes = surv.n_codes();
    let outcome = match opts.target {
        Target::Survival | Target::RestrictedMean if n_codes != 1 => {
            return Err(Error::not_applicable(
                "the survival and the restricted mean need a single event code",
            ));
        }
        Target::Survival => Outcome::EventFree,
        Target::CumulativeIncidence { .. } => Outcome::Incidence,
        Target::RestrictedMean => Outcome::RestrictedMean,
        Target::RestrictedTimeLost { .. } => Outcome::TimeLost,
        _ => {
            return Err(Error::options(
                "a cumulative hazard is not the outcome of a subject",
            ));
        }
    };
    let cause = opts
        .target
        .cause()
        .map_or(1, |c| i32::try_from(c).unwrap_or(0));
    if let Some(c) = opts.target.cause() {
        data.cause(c)?;
    }

    // The model of the censoring: the censoring is the event.
    let censored: Vec<i32> = status.iter().map(|&s| i32::from(s == 0)).collect();
    let cdata = SurvData::builder(stop, &censored).build()?;
    let copts = Cox::engine().timefix(TimeFix::Exact);
    refuse_non_finite_matrix(censoring, "censoring")?;
    let model = fit(&cdata, censoring, &copts)?;
    if model.coefficients.iter().any(Option::is_none) {
        return Err(Error::no_information(
            "the model of the censoring has a column that is a combination of the others",
        ));
    }
    if !model.converged {
        return Err(Error::IterationFailed {
            iterations: model.iterations as usize,
        });
    }
    let fitted = FittedModel::trusted(&cdata, censoring, &model, copts.clone());
    let last_time = stop.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let k = times.len();
    let mut values = vec![0.0f64; n * k];
    let mut estimate = vec![0.0f64; k];
    let mut at = vec![0.0f64; n];
    #[expect(clippy::cast_precision_loss, reason = "a row count is far below 2^53")]
    let (n_f, n_less) = (n as f64, (n - 1) as f64);
    for (slot, &t) in times.iter().enumerate() {
        for (a, &s) in at.iter_mut().zip(stop) {
            *a = s.min(t);
        }
        let prediction = predict(
            &fitted,
            CoxPredictType::Survival,
            Some(&NewData {
                x: censoring,
                stratum: None,
                start: None,
                stop: Some(&at),
                offset: None,
            }),
            &CoxPredictOptions::default(),
        )?;
        let g = prediction.fit;
        // The weighted outcome, and whether the row is observed.
        let mut weighted = vec![0.0f64; n];
        let mut observed = vec![0.0f64; n];
        for i in 0..n {
            let (ti, di) = (stop[i], status[i]);
            let v = match outcome {
                Outcome::EventFree => 1.0 - f64::from(u8::from(ti < t && di > 0)),
                Outcome::Incidence => f64::from(u8::from(ti < t && di == cause)),
                Outcome::RestrictedMean => ti.min(t),
                Outcome::TimeLost => (t - ti.min(t)) * f64::from(u8::from(di == cause)),
            };
            if ti >= t || di > 0 {
                if g[i].is_nan() || g[i] <= 0.0 {
                    return Err(Error::value(format!(
                        "row {i} is observed and has a probability of 0 of not being censored"
                    )));
                }
                weighted[i] = v / g[i];
                observed[i] = 1.0 / g[i];
            }
        }
        match opts.method {
            IpcwMethod::Binder => {
                estimate[slot] = epistat_stats::sum::compensated(weighted.iter().copied()) / n_f;
                for i in 0..n {
                    values[i * k + slot] = weighted[i];
                }
            }
            IpcwMethod::Hajek => {
                let (sum_x, sum_i) = (
                    epistat_stats::sum::compensated(weighted.iter().copied()),
                    epistat_stats::sum::compensated(observed.iter().copied()),
                );
                let theta = sum_x / sum_i;
                estimate[slot] = theta;
                for i in 0..n {
                    let rest = (sum_x - weighted[i]) / (sum_i - observed[i]);
                    values[i * k + slot] = n_f * theta - n_less * rest;
                }
            }
        }
    }
    Ok(PseudoValues {
        times: times.to_vec(),
        group: vec![0; n],
        subject: (0..n)
            .map(|i| {
                u32::try_from(i).map_err(|_| {
                    Error::from(InputError::TooLarge {
                        what: "rows",
                        limit: u64::from(u32::MAX),
                        found: n as u64,
                    })
                })
            })
            .collect::<Result<_>>()?,
        values,
        groups: vec![GroupEstimate {
            group: 0,
            n_subjects: n,
            estimate,
            beyond: times.iter().map(|&t| t > last_time).collect(),
        }],
        n_rows: n,
        n_used: n,
        labels: None,
    })
}
