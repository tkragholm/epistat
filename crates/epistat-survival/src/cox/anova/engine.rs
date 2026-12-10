//! The engine forms of [`anova`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The likelihood-ratio tests of each model against the one before it, as
/// `anova(fit1, fit2, ...)`.
///
/// The fits must come from the smallest model to the largest. See the module
/// documentation for what is checked and what is left to the caller.
///
/// # Errors
///
/// An input error when fewer than two fits are given, when the fits differ in
/// `n_rows`, `n_used` or `n_events`, when a fit has no log likelihood or has not
/// converged, when the ranks do not strictly increase, or when a log likelihood
/// falls below that of the previous model by more than the tolerance.
#[expect(
    clippy::float_cmp,
    reason = "fits of the same rows sum the same weights in the same order, so the totals are equal bit for bit"
)]
pub fn anova(fits: &[&CoxModelFit]) -> Result<AnovaTable> {
    if fits.len() < 2 {
        return Err(Error::no_information("anova needs at least two fits"));
    }
    let first = fits[0];
    for (k, f) in fits.iter().enumerate() {
        if f.n_rows != first.n_rows || f.n_used != first.n_used || f.n_events != first.n_events {
            return Err(Error::fit(format!(
                "fit {k} has another number of rows or events than fit 0, so it was not fitted to \
                 the same data"
            )));
        }
        if f.log_partial_likelihood.is_none() {
            return Err(Error::fit(format!("fit {k} has no log likelihood")));
        }
        if !f.converged {
            return Err(Error::IterationFailed {
                iterations: f.iterations,
            });
        }
    }
    let mut rows = Vec::with_capacity(fits.len());
    for (k, f) in fits.iter().enumerate() {
        let l = f.log_partial_likelihood.unwrap_or(f64::NAN);
        let mut row = AnovaRow {
            log_likelihood: Some(l),
            rank: f.rank,
            chisq: None,
            df: None,
            p_value: None,
        };
        if k > 0 {
            let before = fits[k - 1];
            if f.rank <= before.rank {
                return Err(Error::order(format!(
                    "fit {k} does not have a larger rank than fit {}: give the models from the \
                     smallest to the largest",
                    k - 1
                )));
            }
            let (chisq, df, p) = compare(
                (
                    before.log_partial_likelihood.unwrap_or(f64::NAN),
                    before.rank,
                ),
                (l, f.rank),
            )?;
            row.chisq = Some(chisq);
            row.df = Some(df);
            row.p_value = p;
        }
        rows.push(row);
    }
    Ok(AnovaTable {
        rows,
        n_rows: first.n_rows,
        n_used: first.n_used,
        n_events: first.n_events,
    })
}

/// The sequential tests of one model, as `anova(fit)`: the null model, then the
/// model with the first group of columns, with the first two, and so on.
///
/// `groups` lists the columns of each term, in the order they are added, and
/// every column of `x` that is in no group is left out. Each model is fitted
/// with [`Cox::fit`](crate::cox::Cox::fit) on the data and `opts`. The log likelihood of the first row is
/// that of the null model, taken from the fit of the first group, and so
/// includes the offset of `opts`. A group whose columns are all aliased adds no
/// degrees of freedom and has no p-value.
///
/// # Errors
///
/// An input error when there are no groups, a group is empty, a column is not
/// in `x` or is in two groups, when `opts.start` is given (starting values of
/// the full model do not apply to its sub-models), when a fit has no log
/// likelihood or has not converged, and as [`Cox::fit`](crate::cox::Cox::fit) does.
pub fn anova_terms(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    groups: &[&[usize]],
    opts: &Cox,
) -> Result<AnovaTable> {
    if groups.is_empty() {
        return Err(InputError::Empty { what: "groups" }.into());
    }
    if opts.get_start().is_some() {
        return Err(Error::options(
            "start gives starting values for the full design and does not apply to its prefixes",
        ));
    }
    let mut seen = vec![false; x.ncols()];
    let mut columns: Vec<usize> = Vec::new();
    let mut fits: Vec<CoxModelFit> = Vec::with_capacity(groups.len());
    for (g, group) in groups.iter().enumerate() {
        if group.is_empty() {
            return Err(Error::no_information(format!("term {g} has no columns")));
        }
        for &c in *group {
            if c >= x.ncols() {
                return Err(Error::out_of_range(format!(
                    "term {g}: column {c} is not in x"
                )));
            }
            if std::mem::replace(&mut seen[c], true) {
                return Err(Error::inconsistent(format!(
                    "column {c} is in more than one term"
                )));
            }
            columns.push(c);
        }
        let sub = Mat::from_fn(x.nrows(), columns.len(), |i, j| x[(i, columns[j])]);
        let f = fit(data, sub.as_ref(), opts)?;
        if f.log_partial_likelihood.is_none() || !f.converged {
            return Err(Error::fit(format!(
                "the model with terms 0 to {g} has no log likelihood or did not converge"
            )));
        }
        fits.push(f);
    }
    let first = &fits[0];
    let mut rows = vec![AnovaRow {
        log_likelihood: first.null_log_partial_likelihood,
        rank: 0,
        chisq: None,
        df: None,
        p_value: None,
    }];
    let mut before = first.null_log_partial_likelihood.map(|l| (l, 0usize));
    for f in &fits {
        let l = f.log_partial_likelihood.unwrap_or(f64::NAN);
        let mut row = AnovaRow {
            log_likelihood: Some(l),
            rank: f.rank,
            chisq: None,
            df: None,
            p_value: None,
        };
        if let Some(b) = before {
            let (chisq, df, p) = compare(b, (l, f.rank))?;
            row.chisq = Some(chisq);
            row.df = Some(df);
            row.p_value = p;
        } else {
            row.df = Some(f.rank - rows.last().map_or(0, |r| r.rank));
        }
        before = Some((l, f.rank));
        rows.push(row);
    }
    Ok(AnovaTable {
        rows,
        n_rows: first.n_rows,
        n_used: first.n_used,
        n_events: first.n_events,
    })
}
