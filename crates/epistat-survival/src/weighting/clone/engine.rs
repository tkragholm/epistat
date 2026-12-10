//! The engine forms of [`clone`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// A person-period data set. The rows of a person are next to each other, in
/// order, and start at period 0.
#[derive(Debug, Clone, Copy)]
pub struct CloneInput<'a> {
    /// The person (the unit) and the period of each row, sorted by person and
    /// then period; the periods of a person are 0, 1, 2, ...
    pub panel: Panel<'a>,
    /// Whether the person is treated at the start of the period.
    pub treatment: &'a [bool],
    /// Whether the outcome happens in the period.
    pub outcome: &'a [bool],
    /// The time-varying covariates that the triggers of dynamic strategies
    /// read, one slice of rows each, measured at the start of the period.
    /// Empty when no strategy has a trigger.
    pub covariates: &'a [&'a [f64]],
}

/// Clone every person under every strategy and censor each clone at its first
/// deviation.
///
/// # Errors
///
/// An input error for columns of another length than the panel, no strategy,
/// a person whose periods are not 0, 1, 2, ..., and a
/// grace period or `until` beyond the longest follow-up, which no person can
/// reach.
pub fn clone_censor(input: &CloneInput<'_>, strategies: &[Strategy]) -> Result<Cloned> {
    let n = input.panel.len();
    let (unit, period) = (input.panel.unit(), input.panel.period());
    check_lengths(&[
        ("panel", n),
        ("treatment", input.treatment.len()),
        ("outcome", input.outcome.len()),
    ])?;
    check::non_empty("strategies", strategies.len())?;
    if u32::try_from(n).is_err() {
        return Err(Error::from(epistat_core::InputError::TooLarge {
            what: "panel",
            limit: u64::from(u32::MAX),
            found: n as u64,
        }));
    }
    let mut n_persons = 0usize;
    let mut starts = Vec::new();
    let mut ids = Vec::new();
    for i in 0..n {
        if i == 0 || unit[i] != unit[i - 1] {
            if period[i] != 0 {
                return Err(Error::order(format!(
                    "period: person {} does not start at period 0 in row {i}",
                    unit[i]
                )));
            }
            starts.push(i);
            ids.push(unit[i]);
            n_persons += 1;
        } else if period[i] != period[i - 1] + 1 {
            return Err(Error::order(format!(
                "period: row {i} does not follow the row before it"
            )));
        }
    }
    starts.push(n);
    let longest = starts.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    for s in strategies {
        let reach = match *s {
            Strategy::InitiateWithin { grace, .. } => Some(grace),
            Strategy::InitiateBetween { first, last, .. } => {
                if first > last {
                    return Err(Error::options(format!(
                        "strategy {s:?}: the first period of starting is after the last"
                    )));
                }
                Some(last)
            }
            Strategy::NeverInitiate { until } => until,
            Strategy::InitiateWhen { trigger, .. } => {
                let k = trigger.covariate();
                let Some(column) = input.covariates.get(k) else {
                    return Err(Error::out_of_range(format!(
                        "strategy {s:?}: covariate {k} is not among the {} covariates",
                        input.covariates.len()
                    )));
                };
                if column.len() != n {
                    return Err(InputError::Length {
                        what: "covariates",
                        expected: n,
                        found: column.len(),
                    }
                    .into());
                }
                check::finite_column("covariates", k, column)?;
                None
            }
        };
        if let Some(r) = reach
            && r as usize >= longest
        {
            return Err(Error::options(format!(
                "strategy {s:?}: period {r} is beyond the longest follow-up of {longest} periods"
            )));
        }
        if let Strategy::InitiateWithin { adherence, .. }
        | Strategy::InitiateBetween { adherence, .. }
        | Strategy::InitiateWhen { adherence, .. } = *s
            && adherence == Adherence::For(0)
        {
            return Err(Error::options(format!(
                "strategy {s:?}: treatment must go on for at least one period"
            )));
        }
    }
    // The clone rows are counted first, so that each column is allocated once
    // at its length.
    let mut rows = 0_usize;
    let mut without = 0_usize;
    for_each_clone_row(input, strategies, &starts, &mut |_| rows += 1, &mut || {
        without += 1;
    });
    let mut out = Cloned {
        row: Vec::with_capacity(rows),
        arm: Vec::with_capacity(rows),
        person: Vec::with_capacity(rows),
        ids,
        deviation: Vec::with_capacity(rows),
        at_risk: Vec::with_capacity(rows),
        outcome: Vec::with_capacity(rows),
        n_persons,
        n_without_follow_up: without,
    };
    for_each_clone_row(
        input,
        strategies,
        &starts,
        &mut |c| {
            #[expect(clippy::cast_possible_truncation, reason = "checked against u32::MAX")]
            out.row.push(c.row as u32);
            out.arm.push(c.arm);
            out.person.push(c.person);
            out.deviation.push(c.deviation);
            out.at_risk.push(c.at_risk);
            out.outcome.push(c.outcome);
        },
        &mut || {},
    );
    Ok(out)
}

/// The weights of the clone rows from pooled logistic models of the deviation,
/// one for each strategy fitted on its rows at risk.
///
/// `models` has one entry for each strategy, with designs of one row per clone
/// row, held as matrices or formed row by row ([`DeviationDesign`]); the two
/// give the same weights, probabilities and coefficients, bit for bit. The
/// models are fitted by [`Glm::fit_rows`], which forms the rows at risk block
/// by block, and the numerator probabilities are formed where the weights are,
/// so the memory beyond the clones and the designs is the weights and the
/// probabilities. The fits read their rows about $p^2$ times for $p$ columns.
/// `case_weight` weights the rows in the fits, for the resamples of a
/// bootstrap, and is `None` otherwise.
///
/// # Errors
///
/// An input error for models or designs that do not match the clones, a
/// design with no column or a value that is not finite in any clone row, a
/// strategy without rows at risk or whose rows at risk are all deviations or
/// none, a model that has an aliased column, a model that does not converge
/// when `policy` does not accept it, and a case weight of the wrong length,
/// negative or not finite.
pub fn deviation_weights(
    cloned: &Cloned,
    models: &[DeviationModel<'_>],
    case_weight: Option<&[f64]>,
    policy: FitPolicy,
) -> Result<DeviationWeights> {
    check_columns(cloned)?;
    let n = cloned.len();
    let n_arms = cloned.arm.iter().copied().max().map_or(0, |a| a + 1);
    if models.len() < n_arms {
        return Err(Error::mismatch(format!(
            "models: {} for {n_arms} strategies",
            models.len()
        )));
    }
    if let Some(c) = case_weight {
        check::same_length("case_weight", n, c.len())?;
        check::weights("case_weight", c)?;
    }
    let mut p_d = vec![0.0; n];
    let mut coefficients = Vec::new();
    let mut numerators: Vec<Option<(DeviationDesign<'_>, Vec<f64>)>> = Vec::new();
    for (k, model) in models.iter().enumerate().take(n_arms) {
        for (name, m) in [
            ("denominator", Some(model.denominator)),
            ("numerator", model.numerator),
        ] {
            if let Some(m) = m {
                m.check(n, &format!("strategy {k} {name}"))?;
            }
        }
        let at_risk = AtRisk::new(cloned, k, case_weight);
        let coef = fit_deviation_rows(
            &at_risk,
            model.denominator,
            &format!("strategy {k} denominator"),
            policy,
        )?;
        fill_probabilities(cloned, k, model.denominator, &coef, &mut p_d);
        coefficients.push(coef);
        let numerator = match model.numerator {
            Some(num) => {
                let c =
                    fit_deviation_rows(&at_risk, num, &format!("strategy {k} numerator"), policy)?;
                Some((num, c))
            }
            None => None,
        };
        numerators.push(numerator);
    }
    // The factor of each row at risk, formed in parallel, then multiplied in
    // order within each clone.
    let mut weight = vec![1.0; n];
    weight
        .par_chunks_mut(ROW_BLOCK)
        .enumerate()
        .for_each(|(b, chunk)| {
            let mut values = Vec::new();
            for (i, w) in chunk.iter_mut().enumerate() {
                let r = b * ROW_BLOCK + i;
                if !cloned.at_risk[r] {
                    continue;
                }
                let p_n = match &numerators[cloned.arm[r]] {
                    Some((design, coef)) => {
                        values.resize(design.columns(), 0.0);
                        design.fill(r, &mut values);
                        probability_of(&values, coef)
                    }
                    None => 0.0,
                };
                *w = (1.0 - p_n) / (1.0 - p_d[r]);
            }
        });
    let mut cum = 1.0;
    for (r, w) in weight.iter_mut().enumerate() {
        if r == 0 || cloned.person[r] != cloned.person[r - 1] || cloned.arm[r] != cloned.arm[r - 1]
        {
            cum = 1.0;
        }
        if cloned.at_risk[r] {
            cum *= *w;
        }
        *w = cum;
    }
    Ok(DeviationWeights {
        weight,
        probability: p_d,
        coefficients,
    })
}
