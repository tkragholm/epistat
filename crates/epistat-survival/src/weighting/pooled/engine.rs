//! The engine forms of [`pooled`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What the rows of a pooled logistic model are events of.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum PooledEvent<'a> {
    /// The rows are intervals at risk of censoring. `censored`
    /// marks the censoring events, `None` takes the last row of each subject
    /// when its status is 0.
    Censoring {
        /// The censoring events.
        censored: Option<&'a [bool]>,
    },
    /// The binary treatment of each row. The weight uses the probability of the
    /// value observed.
    Treatment {
        /// The treatment in each row.
        treated: &'a [bool],
        /// Which rows are in the fit and the product.
        history: TreatmentHistory,
    },
}

/// The rows of a subject that treatment weights use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TreatmentHistory {
    /// From the first row up to and including the first treated one:
    /// `type = "first"`, for an absorbing treatment.
    First,
    /// Every row: `type = "all"`.
    All,
}

/// What [`fit`] does besides the data and the designs.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PooledOptions {
    /// The truncation of the weights, `trunc` of `ipwtm`: two probabilities
    /// with `0 <= lower < upper <= 1`, at whose type 7 quantiles the weights
    /// are truncated; `ipwtm(trunc = t)` is `ProbabilityBounds::new(t, 1 - t)`.
    /// The default, `None`, does not truncate.
    pub truncation: Option<ProbabilityBounds>,
}

/// Fit the pooled logistic model of `event` on `design` and weight the rows of
/// `data`.
///
/// `design` has one row per row of `data` and includes the intercept column, as
/// the design of `glm`; it may hold the interval, the covariates at the start of
/// the interval and anything else the model uses. `numerator` is the design of
/// the numerator model of stabilised weights, `None` for unstabilised weights.
/// For censoring, `censored` marks the censoring events; `None` takes the last
/// row of each subject when its status is 0. For treatment, `design` holds the
/// covariates that change over time and `numerator` those of the stabilising
/// model. The data needs an `id` for subjects with several rows, and carries
/// the stop that orders them.
///
/// # Errors
///
/// An input error for interval-censored data, for a design, `censored` or
/// `treated` of another length than the data, a design without columns or with
/// a value that is not finite, when two rows of a subject have the same stop,
/// when the rows of the fit are all events or none are, for limits of
/// truncation that are not ordered probabilities, and when a fitted
/// probability is exactly 0 or 1; [`Error::Model`] when a model has an aliased
/// column or does not converge.
pub fn fit(
    data: &SurvData<'_>,
    event: PooledEvent<'_>,
    design: MatRef<'_, f64>,
    numerator: Option<MatRef<'_, f64>>,
    options: &PooledOptions,
) -> Result<PooledIpcw> {
    let trunc = options.truncation.map(|b| (b.lower(), b.upper()));
    let surv = data.followup();
    let n = data.n_rows();
    if let Some((lo, hi)) = trunc
        && !(0.0 <= lo && lo < hi && hi <= 1.0)
    {
        return Err(Error::options(format!(
            "trunc: ({lo}, {hi}) are not probabilities in increasing order"
        )));
    }
    let censored = match event {
        PooledEvent::Censoring { censored } => censored,
        PooledEvent::Treatment { .. } => None,
    };
    let treated = match event {
        PooledEvent::Treatment { treated, .. } => Some(treated),
        PooledEvent::Censoring { .. } => None,
    };
    if let Some(t) = treated
        && t.len() != n
    {
        return Err(Error::from(InputError::Length {
            what: "treated",
            expected: n,
            found: t.len(),
        }));
    }
    for (name, m) in [("design", Some(design)), ("numerator", numerator)] {
        let Some(m) = m else { continue };
        epistat_core::check::same_length(name, n, m.nrows())?;
        if m.ncols() == 0 {
            return Err(Error::no_information(format!("{name}: no columns")));
        }
        refuse_non_finite_matrix(m, name)?;
    }
    if let Some(c) = censored
        && c.len() != n
    {
        return Err(Error::from(InputError::Length {
            what: "censored",
            expected: n,
            found: c.len(),
        }));
    }
    let stop = surv.stop();
    let subject: Vec<u32> = data
        .id()
        .map_or_else(|| (0..n as u32).collect(), <[u32]>::to_vec);
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.sort_by(|&a, &b| {
        subject[a as usize]
            .cmp(&subject[b as usize])
            .then(stop[a as usize].total_cmp(&stop[b as usize]))
    });
    for w in order.windows(2) {
        let (a, b) = (w[0] as usize, w[1] as usize);
        if subject[a] == subject[b] && stop[a].total_cmp(&stop[b]).is_eq() {
            return Err(Error::inconsistent(format!(
                "id: rows {a} and {b} of one subject have the same stop"
            )));
        }
    }
    // The censoring events, and the rows up to the first of each subject.
    let mut event_rows = vec![false; n];
    match censored {
        _ if treated.is_some() => {}
        Some(c) => event_rows.copy_from_slice(c),
        None => {
            for (k, &r) in order.iter().enumerate() {
                let r = r as usize;
                let last = order
                    .get(k + 1)
                    .is_none_or(|&s| subject[s as usize] != subject[r]);
                event_rows[r] = last && surv.status()[r] == 0;
            }
        }
    }
    // The rows after which a subject leaves the fit.
    let ends: Vec<bool> = match event {
        PooledEvent::Censoring { .. } => event_rows.clone(),
        PooledEvent::Treatment {
            treated,
            history: TreatmentHistory::First,
        } => treated.to_vec(),
        PooledEvent::Treatment {
            history: TreatmentHistory::All,
            ..
        } => vec![false; n],
    };
    let mut active = vec![true; n];
    let mut seen = false;
    for (k, &r) in order.iter().enumerate() {
        let r = r as usize;
        if k == 0 || subject[order[k - 1] as usize] != subject[r] {
            seen = false;
        }
        active[r] = !seen;
        seen |= ends[r];
    }
    let response: &[bool] = treated.unwrap_or(&event_rows);
    let y: Vec<f64> = response.iter().map(|&e| f64::from(u8::from(e))).collect();
    let n_positive = (0..n).filter(|&r| active[r] && response[r]).count();
    let n_active = active.iter().filter(|&&a| a).count();
    if n_positive == 0 || n_positive == n_active {
        return Err(Error::no_information(if treated.is_some() {
            "treated: the rows of the fit need both treated and untreated rows"
        } else {
            "censored: the rows of the fit need both censoring events and rows that are not"
        }));
    }
    let what = if treated.is_some() {
        "treatment"
    } else {
        "censoring"
    };
    let (coefficients, probability) = fit_model(design, &y, &active, what)?;
    let numerator_fit = numerator
        .map(|m| fit_model(m, &y, &active, "numerator"))
        .transpose()?;
    let factor = |p: f64, row: usize| {
        if treated.is_some_and(|t| t[row]) {
            p
        } else {
            1.0 - p
        }
    };
    let products = running_products(&subject, order.iter().map(|&r| r as usize), |r| {
        active[r].then(|| {
            let num = numerator_fit
                .as_ref()
                .map_or(1.0, |(_, pn)| factor(pn[r], r));
            num / factor(probability[r], r)
        })
    });
    let (mut weight, mut weight_before) = (products.through, products.before);
    let mut untruncated = None;
    let mut clamped = None;
    let mut limits = None;
    if let Some(bounds) = options.truncation {
        let [lo, hi] = quantile_limits(&weight, bounds)
            .ok_or_else(|| Error::no_information("trunc: there are no weights"))?;
        let outside = |w: &[f64]| {
            w.iter()
                .map(|&v| v < lo.value || v > hi.value)
                .collect::<Vec<_>>()
        };
        clamped = Some((outside(&weight), outside(&weight_before)));
        untruncated = Some(weight.clone());
        for w in weight.iter_mut().chain(weight_before.iter_mut()) {
            *w = w.clamp(lo.value, hi.value);
        }
        limits = Some([lo, hi]);
    }
    let summary = WeightSummary::new((0..n).filter(|&r| active[r]).map(|r| weight[r]));
    let (numerator_coefficients, numerator_probability) = match numerator_fit {
        Some((c, p)) => (Some(c), Some(p)),
        None => (None, None),
    };
    Ok(PooledIpcw {
        weight,
        weight_before,
        censored: event_rows,
        treated: treated.map(<[bool]>::to_vec),
        untruncated,
        clamped,
        limits,
        active,
        probability,
        coefficients,
        numerator_coefficients,
        summary,
        numerator_probability,
        subject,
        order,
        design: design.to_owned(),
        numerator_design: numerator.map(|m| m.to_owned()),
        rows: None,
    })
}
