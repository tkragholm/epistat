//! The engine forms of [`apc`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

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
}

/// Fit the age-period-cohort model to cells with ages, periods, events and
/// person-time.
///
/// The method, its identification and the parametrisations are in the
/// [module documentation](crate::apc).
///
/// # Errors
///
/// An input error when the columns differ in length or are empty, an age or
/// period is not finite, an event count is not a whole number, a knot count
/// is below 2, the events give fewer than two distinct knots on a scale, the
/// weights are $y^2 / d$ and a cell has no events, the periods or cohorts do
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
    let converged = [&full, &age_alone, &age_drift, &age_cohort, &age_period]
        .iter()
        .all(|r| r.fit.diagnostics().converged() != Some(false));
    let iterations = full
        .fit
        .diagnostics()
        .convergence()
        .map_or(0, |c| c.iterations);
    let n_cells = n;
    let n_used = full.n_used;
    let n_events = full.events;

    let width = full.fit.estimates().len();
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
        &[unit(drift_at, age_drift.fit.estimates().len())],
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
        deviance: r.fit.deviance(),
        residual_df: r.fit.residual_df(),
    };
    let (a, ad, ac, ap, apc) = (
        deviance(&age_alone),
        deviance(&age_drift),
        deviance(&age_cohort),
        deviance(&age_period),
        deviance(&full),
    );
    Ok(ApcFit {
        diagnostics: Diagnostics::default().with_convergence(converged, iterations),
        n_cells,
        n_used,
        n_events,
        parametrisation: options.parametrisation,
        age: ApcCurve {
            at: age_at,
            values: estimates(&full, &age_rows, level)?,
        },
        period: ApcCurve {
            at: period_at_values,
            values: estimates(&full, &period_rows, level)?,
        },
        cohort: ApcCurve {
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
