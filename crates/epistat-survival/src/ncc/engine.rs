//! The engine forms of [`ncc`](super): the functions on bound data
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

/// The cohort and the sampling of an analysis of nested case-control data.
#[derive(Debug, Clone, Copy)]
pub struct NccDesign<'a> {
    /// The entry time of each person of the whole cohort, `None` when everyone
    /// is at risk from the start. A person is at risk at $t$ when
    /// $\text{entry} < t \le \text{exit}$.
    pub entry: Option<&'a [f64]>,
    /// The exit time of each person: the failure time of a case, the
    /// censoring time of the others.
    pub exit: &'a [f64],
    /// Whether each person is a case.
    pub case: &'a [bool],
    /// The number of controls sampled at each case time.
    pub controls_per_case: usize,
    /// The matching stratum of each person, `None` without matching. Controls
    /// are sampled from the case's stratum, and the risk set and the
    /// probabilities are those of the stratum.
    pub stratum: Option<&'a [u32]>,
}

/// The risk-set sizes and the inclusion probabilities of Samuelsen's
/// weights. See the module documentation for the formula and the algorithm.
///
/// # Errors
///
/// An input error for columns of different lengths, an exit time that is not
/// finite, an entry time that is not finite or is not before the exit, no case,
/// `controls_per_case` of 0, and a case whose risk set has fewer than
/// `controls_per_case + 1` people.
pub fn inclusion_probabilities(design: &NccDesign<'_>) -> Result<InclusionProbabilities> {
    let n = design.exit.len();
    check_lengths(&[("exit", n), ("case", design.case.len())])?;
    if let Some(entry) = design.entry {
        check_lengths(&[("exit", n), ("entry", entry.len())])?;
        refuse_non_finite(entry, "entry")?;
        if entry.iter().zip(design.exit).any(|(a, b)| a >= b) {
            return Err(Error::value(
                "entry: a person enters at or after their exit",
            ));
        }
    }
    if let Some(stratum) = design.stratum {
        check_lengths(&[("exit", n), ("stratum", stratum.len())])?;
    }
    refuse_non_finite(design.exit, "exit")?;
    if u32::try_from(n).is_err() {
        return Err(InputError::TooLarge {
            what: "exit",
            limit: u64::from(u32::MAX),
            found: n as u64,
        }
        .into());
    }
    let m = design.controls_per_case;
    if m == 0 {
        return Err(Error::options("controls_per_case: must be at least 1"));
    }
    if !design.case.iter().any(|&c| c) {
        return Err(Error::no_information("case: there is no case"));
    }

    // The rows of each stratum, in the order of the stratum codes.
    let mut order: Vec<u32> = (0..n as u32).collect();
    if let Some(stratum) = design.stratum {
        order.sort_by_key(|&i| stratum[i as usize]);
    }
    let mut probability = vec![0.0_f64; n];
    let mut case_info: Vec<(u32, usize, f64)> = Vec::new();
    let mut from = 0;
    while from < n {
        let mut to = from + 1;
        if let Some(stratum) = design.stratum {
            let code = stratum[order[from] as usize];
            while to < n && stratum[order[to] as usize] == code {
                to += 1;
            }
        } else {
            to = n;
        }
        stratum_probabilities(design, &order[from..to], &mut probability, &mut case_info)?;
        from = to;
    }
    case_info.sort_by_key(|c| c.0);
    Ok(InclusionProbabilities {
        probability,
        case_rows: case_info.iter().map(|c| c.0).collect(),
        risk_set_size: case_info.iter().map(|c| c.1).collect(),
        sampling_probability: case_info.iter().map(|c| c.2).collect(),
    })
}

/// The weight of each person of the cohort: 1 for a case, $1 / p$ for a
/// sampled control and 0 for a control that was not sampled.
///
/// # Errors
///
/// An input error for columns of different lengths, and for a sampled control
/// whose inclusion probability is 0, which means no case time falls in their
/// follow-up and they cannot have been sampled.
pub fn weights(
    probabilities: &InclusionProbabilities,
    sampled: &[bool],
    case: &[bool],
) -> Result<Vec<f64>> {
    let n = probabilities.probability.len();
    check_lengths(&[
        ("probabilities", n),
        ("sampled", sampled.len()),
        ("case", case.len()),
    ])?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(if case[i] {
            1.0
        } else if sampled[i] {
            let p = probabilities.probability[i];
            if p <= 0.0 {
                return Err(Error::inconsistent(format!(
                    "sampled: row {i} is a sampled control with inclusion probability 0"
                )));
            }
            1.0 / p
        } else {
            0.0
        });
    }
    Ok(out)
}

/// The weighted Cox model of the cases and the sampled controls, with a robust
/// variance for each person, as `multipleNCC::wpl`.
///
/// `data` has one row per case and sampled control with their whole follow-up
/// `(entry, exit]` and the status, `x` their covariates and `weights` the
/// weights of [`weights`] for those rows. `data` may have strata, which are
/// strata of the Cox model, but no weights or clusters. A row of weight 0 is
/// left out. The result is that of [`Cox::fit_data`] with
/// `robust_covariance` and `robust_se` set, one cluster per row; `opts`
/// gives the ties, controls, policy and level.
///
/// # Errors
///
/// [`FitError::Refused`] with the fit when it did not converge or the
/// likelihood is monotone in a column, unless the policy of `opts` accepts
/// it. [`FitError::Failed`] with an input error for the invalid input of the
/// Cox fit, for `data` with weights or clusters, and for weights of another
/// length than the data or that are not finite.
pub fn fit(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    weights: &[f64],
    opts: &Cox,
) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
    let clusters: Vec<u32> = (0..data.n_rows() as u32).collect();
    let weighted = weighted_data(data, weights, &clusters)?;
    opts.fit_data(&weighted, x)
}

/// The baseline hazard of the weighted fit of [`fit`], at the
/// covariates 0 and the offset 0.
///
/// `fit`, `data`, `x`, `weights` and `opts` are those of the fit.
///
/// # Errors
///
/// An input error as for [`cox::basehaz`](crate::cox::basehaz), for `data`
/// with weights or clusters, and for data with strata.
pub fn baseline(
    fit: &CoxModelFit,
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    weights: &[f64],
    opts: &Cox,
) -> Result<NccBaseline> {
    if data.stratum().is_some() {
        return Err(Error::not_applicable(
            "data: the baseline of a stratified fit is not provided",
        ));
    }
    let clusters: Vec<u32> = (0..data.n_rows() as u32).collect();
    let weighted = weighted_data(data, weights, &clusters)?;
    fit.check_input(&weighted, x, Some(opts))?;
    let zeros = vec![0.0; x.ncols()];
    let model = FittedModel::trusted(&weighted, x, fit, opts.clone());
    let result = basehaz(
        &model,
        &BaselineOptions {
            centring: Centring::Given(zeros.clone()),
            ..BaselineOptions::default()
        },
    )?;
    let stratum = result
        .strata
        .first()
        .ok_or_else(|| Error::no_information("fit: the baseline has no stratum"))?;
    let last_time = weighted
        .followup()
        .stop()
        .iter()
        .zip(weights)
        .filter(|&(_, &w)| w > 0.0)
        .map(|(&t, _)| t)
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(NccBaseline {
        times: stratum.time.clone(),
        cumulative_hazard: stratum
            .cumulative_hazard
            .iter()
            .map(|h| h * result.uncentring_factor)
            .collect(),
        last_time,
    })
}

/// The absolute risk $1 - \exp(-\Lambda_0(t) \exp(x^\top \hat\beta))$ of each covariate
/// profile at each time.
///
/// `new_x` has one profile per row on the design of the fit, and `times` are the
/// times to evaluate at, in any order. The result has one vector per profile.
/// A coefficient that is `None` counts as 0. The risk before the first event
/// time is 0, and it is `None` for a time after the last exit time of the fit,
/// where the baseline is not known.
///
/// # Errors
///
/// An input error for profiles of another width than the coefficients, a
/// profile value or a time that is not finite.
pub fn absolute_risk(
    baseline: &NccBaseline,
    coefficients: &[Option<f64>],
    new_x: MatRef<'_, f64>,
    times: &[f64],
) -> Result<Vec<Vec<Option<f64>>>> {
    check_lengths(&[
        ("coefficients", coefficients.len()),
        ("new_x columns", new_x.ncols()),
    ])?;
    refuse_non_finite_matrix(new_x, "new_x")?;
    refuse_non_finite(times, "times")?;
    let hazard: Vec<Option<f64>> = times
        .iter()
        .map(|&t| {
            if t > baseline.last_time {
                return None;
            }
            let k = baseline.times.partition_point(|&s| s <= t);
            Some(if k == 0 {
                0.0
            } else {
                baseline.cumulative_hazard[k - 1]
            })
        })
        .collect();
    Ok((0..new_x.nrows())
        .map(|i| {
            let mut eta = 0.0;
            for (j, c) in coefficients.iter().enumerate() {
                eta += c.unwrap_or(0.0) * new_x[(i, j)];
            }
            let risk = math::exp(eta);
            hazard
                .iter()
                .map(|h| h.map(|h| -math::exp_m1(-h * risk)))
                .collect()
        })
        .collect())
}
