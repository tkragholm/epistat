//! The engine forms of [`mod`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The rows of a person-period data set, ordered by person and then period.
#[derive(Debug, Clone, Copy)]
pub struct PersonPeriod<'a> {
    /// The person (the unit) and the period of each row, sorted by person and
    /// then period, each pair once.
    pub panel: Panel<'a>,
    /// The treatment in the period.
    pub treatment: &'a [bool],
    /// The treatment in the period before, `false` in the first row of a person.
    pub previous: &'a [bool],
}

/// The designs of the numerator and denominator models of a weight.
#[derive(Debug, Clone, Copy)]
pub struct WeightModel<'a> {
    /// The design of the numerator model, with an intercept column.
    pub numerator: MatRef<'a, f64>,
    /// The design of the denominator model, with an intercept column.
    pub denominator: MatRef<'a, f64>,
}

/// Which rows the models of a weight are fitted on, and with which case
/// weights.
#[derive(Debug, Clone, Copy, Default)]
pub struct WeightRows<'a> {
    /// Whether each row is in the fits, all rows when `None`. A row that is not
    /// has the weight 1 and probabilities of NaN, so that it leaves the
    /// cumulative products of [`trial_weights`] as they are. [`protocol_rows`]
    /// gives the rows of `TrialEmulation`.
    pub fitted: Option<&'a [bool]>,
    /// The case weight of each row in the fits, 1 for every row when `None`. A
    /// row of weight 0 does not count towards the two values of the response a
    /// fit needs. The counts of a resample of persons (see [`bootstrap_trials`](crate::engine::weighting::trials::bootstrap_trials))
    /// give the fits of the resample.
    pub case_weight: Option<&'a [f64]>,
    /// What the models accept of a fit that did not converge: refused, as
    /// the failure of the model, by the default [`FitPolicy::strict`].
    pub policy: FitPolicy,
}

/// The weights of the treatment switches of each row: the logistic models of the
/// treatment among the rows of each previous treatment, $p_n / p_d$ for a
/// treated row and $(1 - p_n) / (1 - p_d)$ for an untreated one.
///
/// The models are fitted on the rows of `rows` with its case weights;
/// [`WeightRows::default`] fits them on every row with weight 1. The designs
/// have one row for every row of `data`.
///
/// # Errors
///
/// An input error for slices or designs of another length than the panel, a design with no column or
/// a value that is not finite, a group of the previous treatment without rows or
/// without both treated and untreated rows, `rows` of another length than the
/// data or a case weight that is negative or not finite, a model that has an
/// aliased column, and a model that does not converge when
/// [`WeightRows::policy`] does not accept it.
pub fn switch_weights(
    data: &PersonPeriod<'_>,
    model: &WeightModel<'_>,
    rows: &WeightRows<'_>,
) -> Result<RowWeights> {
    data.check()?;
    ratio_weights(
        data.previous,
        data.treatment,
        model,
        TrialWeightFit::ByPreviousTreatment,
        true,
        rows,
        "switch",
    )
}

/// The weights of censoring of each row, $p_n / p_d$ with the probability of
/// remaining uncensored from the models of the numerator and the denominator,
/// fitted by the previous treatment or on all rows.
///
/// `censored` marks the rows of persons who are censored in the period. The
/// models are fitted on the rows of `rows` with its case weights. With
/// [`WeightRows::default`] every row is in the fit, so that a data set from
/// which the rows after a deviation have been removed gives the weights of
/// `TrialEmulation`.
///
/// # Errors
///
/// As [`switch_weights`], with `censored` of another length than the rows.
pub fn censoring_weights(
    data: &PersonPeriod<'_>,
    censored: &[bool],
    model: &WeightModel<'_>,
    fit: TrialWeightFit,
    rows: &WeightRows<'_>,
) -> Result<RowWeights> {
    let n = data.check()?;
    if censored.len() != n {
        return Err(Error::from(InputError::Length {
            what: "censored",
            expected: n,
            found: censored.len(),
        }));
    }
    let uncensored: Vec<bool> = censored.iter().map(|&c| !c).collect();
    ratio_weights(
        data.previous,
        &uncensored,
        model,
        fit,
        false,
        rows,
        "censoring",
    )
}

/// The rows of the stacked trials: the person, the period the trial started and
/// the follow-up time of each row.
#[derive(Debug, Clone, Copy)]
pub struct TrialRows<'a> {
    /// The person of each row, a unit code of the [`PersonPeriod`] panel.
    pub unit: &'a [u32],
    /// The period in which the trial of the row started.
    pub trial_period: &'a [i64],
    /// The periods since the start of the trial, 0 in the first row.
    pub follow_up: &'a [i64],
}

/// The weight of every row of the trials, the product of the weights of the
/// periods after the start of the trial up to the row, as the ratio of the
/// cumulative product of the person to that at the start of the trial.
///
/// `row_weight` has the weight of each row of `data`, for instance the product
/// of [`switch_weights`] and [`censoring_weights`].
///
/// # Errors
///
/// An input error for rows or weights that do not match, and for a row of a
/// trial whose person has no row in the period of the start of the trial or of
/// the row.
pub fn trial_weights(
    data: &PersonPeriod<'_>,
    row_weight: &[f64],
    rows: &TrialRows<'_>,
) -> Result<Vec<f64>> {
    let n = data.check()?;
    if row_weight.len() != n {
        return Err(Error::from(InputError::Length {
            what: "row_weight",
            expected: n,
            found: row_weight.len(),
        }));
    }
    let m = rows.unit.len();
    check_lengths(&[
        ("unit", m),
        ("trial_period", rows.trial_period.len()),
        ("follow_up", rows.follow_up.len()),
    ])?;
    let mut cumulative = vec![0.0; n];
    for i in 0..n {
        cumulative[i] = if i > 0 && data.panel.unit()[i] == data.panel.unit()[i - 1] {
            cumulative[i - 1] * row_weight[i]
        } else {
            row_weight[i]
        };
    }
    // The first row of every person.
    let mut starts: Vec<(u32, usize, usize)> = Vec::new();
    for i in 0..n {
        if i == 0 || data.panel.unit()[i] != data.panel.unit()[i - 1] {
            starts.push((data.panel.unit()[i], i, i + 1));
        } else if let Some(last) = starts.last_mut() {
            last.2 = i + 1;
        }
    }
    let find = |id: u32, period: i64| -> Option<usize> {
        let k = starts.binary_search_by_key(&id, |s| s.0).ok()?;
        let (_, a, b) = starts[k];
        let at = data.panel.period()[a..b].binary_search(&period).ok()?;
        Some(a + at)
    };
    (0..m)
        .map(|r| {
            let (id, s) = (rows.unit[r], rows.trial_period[r]);
            let t = s + rows.follow_up[r];
            let (Some(a), Some(b)) = (find(id, s), find(id, t)) else {
                return Err(Error::out_of_range(format!(
                    "trial row {r}: person {id} has no row in period {s} or {t}"
                )));
            };
            Ok(cumulative[b] / cumulative[a])
        })
        .collect()
}

/// The data of the outcome model: one row for each row of the trials.
#[derive(Debug, Clone, Copy)]
pub struct MsmInput<'a> {
    /// The design: an intercept, the assigned treatment, the follow-up time and
    /// the covariates of the model.
    pub design: MatRef<'a, f64>,
    /// Whether the event happened in the row.
    pub outcome: &'a [bool],
    /// The weight of the row.
    pub weight: &'a [f64],
    /// The person of the row, a unit code, the cluster of the covariance.
    pub unit: &'a [u32],
}

/// The rows of the outcome model of [`fit_msm`], in one of three forms.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum MsmRows<'a> {
    /// The rows of the trials or of the clones built in full.
    Design(MsmInput<'a>),
    /// The stacked trials as spans of the person-period rows, formed block by
    /// block while the model is fitted.
    Trials(TrialDesign<'a>),
    /// The clone rows that are not a deviation, formed block by block while the
    /// model is fitted.
    Clones(CloneDesign<'a>),
}

/// Fit the weighted logistic outcome model of the stacked trials, or of the
/// clones of a clone-censor-weight analysis, with the covariance clustered by
/// person.
///
/// Every form of `rows` is fitted by
/// [`Glm::fit_rows`](epistat_glm::Glm::fit_rows), which forms the rows block by
/// block, and its `Cr1` sandwich clustered by person. A design built in full
/// ([`MsmRows::Design`]) has its rows read from the matrix; the trials
/// ([`MsmRows::Trials`]) and the clones ([`MsmRows::Clones`]) have theirs
/// formed from the person-period data or the clones as the fit needs them,
/// with the bits of building the same rows and fitting them as a design, and
/// the memory of the data. The fit reads its rows about $2 i + p^2$ times for
/// $i$ iterations and $p$ columns. See [`epistat_glm::rows`].
///
/// # Errors
///
/// [`FitError::Refused`], with the model, when it did not converge and
/// `policy` does not accept it. [`FitError::Failed`] for inputs of different
/// lengths, a weight that is negative or not finite, a design value that is
/// not finite, a design with no columns, a model that has an aliased column,
/// and fewer than two persons; for [`MsmRows::Trials`] also the errors of
/// [`TrialDesign`], and for [`MsmRows::Clones`] those of [`CloneDesign`].
pub fn fit_msm<'a>(
    rows: impl Into<MsmRows<'a>>,
    policy: FitPolicy,
) -> core::result::Result<Msm, FitError<Msm, Error>> {
    match rows.into() {
        MsmRows::Design(input) => fit_design(&input, policy),
        MsmRows::Trials(trials) => fit_trials(&trials, policy),
        MsmRows::Clones(clones) => super::super::clone::fit_clones(&clones, policy),
    }
}

/// The population whose cumulative incidence [`cumulative_incidence`] gives:
/// the design of each of its rows at each follow-up time, with the assigned
/// treatment and the time set.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum Population<'a> {
    /// `designs[t]` has the design of every row at follow-up time `t`, the same
    /// rows in the same order for every time.
    Designs(&'a [MatRef<'a, f64>]),
    /// `design(row, time, out)` writes into `out` the design of row `row` of
    /// the population at follow-up time `time` (from 0 to `times - 1`), so no
    /// matrix per time is held: the memory is one design row and the sums of
    /// each time.
    Rows {
        /// The number of rows of the population.
        rows: usize,
        /// The number of follow-up times.
        times: usize,
        /// Writes the design of a row at a time into its third argument.
        design: &'a (dyn Fn(usize, usize, &mut [f64]) + Sync),
    },
}

/// The cumulative incidence under one treatment from the model, for a
/// population of rows.
///
/// The risk at time $t$ is
///
/// $$
/// 1 - \underset{r}{\operatorname{mean}} S_r(t), \qquad S_r(t) = \prod_{s \le t} (1 - p_r(s)),
/// $$
///
/// over the rows $r$, with the delta-method standard error of the module
/// documentation. The sum over rows is taken in the order of the rows, so the
/// result does not depend on the number of threads, and the two forms of
/// [`Population`] give the same bits on the same designs.
///
/// # Errors
///
/// An input error for no time, no row, designs with another number of columns
/// than the model or of different numbers of rows, a design value that is not
/// finite, and a covariance that is not $p$ by $p$ or has an undefined entry.
pub fn cumulative_incidence(msm: &Msm, population: &Population<'_>) -> Result<CumulativeIncidence> {
    let (rows, times, design) = population.rows(msm.coefficients.len())?;
    let p = msm.coefficients.len();
    if times == 0 {
        return Err(Error::no_information("designs: no times"));
    }
    if rows == 0 {
        return Err(Error::from(InputError::Empty { what: "designs" }));
    }
    if msm.covariance.dim() != p {
        return Err(Error::mismatch("msm: the covariance is not p by p"));
    }
    let covariance = dense(&msm.covariance, "msm")?;
    let mut mean = vec![0.0; times];
    let mut grad = vec![0.0; times * p];
    let mut x = vec![0.0; p];
    let mut dlog = vec![0.0; p];
    for r in 0..rows {
        // The running product of survival and the running sum of p_s x_s of
        // the row.
        let mut surv = 1.0;
        dlog.fill(0.0);
        for t in 0..times {
            design(r, t, &mut x);
            if x.iter().any(|v| !v.is_finite()) {
                return Err(Error::value(format!(
                    "design: a value of row {r} at time {t} is not finite"
                )));
            }
            let eta: f64 = (0..p).map(|j| x[j] * msm.coefficients[j]).sum();
            let prob = Link::Logit.inverse(eta);
            surv *= 1.0 - prob;
            for j in 0..p {
                dlog[j] += prob * x[j];
            }
            mean[t] += surv;
            for j in 0..p {
                grad[t * p + j] += surv * dlog[j];
            }
        }
    }
    let nf = rows as f64;
    let mut risk = Vec::with_capacity(times);
    let mut std_err = Vec::with_capacity(times);
    for t in 0..times {
        risk.push(1.0 - mean[t] / nf);
        // The risk is 1 - mean S, so its derivative is + mean(S dlog).
        let g: Vec<f64> = grad[t * p..(t + 1) * p].iter().map(|v| v / nf).collect();
        std_err.push(root(quadratic_form(&g, &covariance)));
    }
    Ok(CumulativeIncidence { risk, se: std_err })
}
