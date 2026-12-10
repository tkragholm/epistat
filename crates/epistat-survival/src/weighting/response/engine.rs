//! The engine forms of [`response`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Fit the Cox model of `data` on `x` weighted by the inverse probability of
/// response weights of `response`, and give the variance that accounts for
/// the response model being estimated; see the [module](crate::weighting::response).
///
/// `subject` is the person of each row, a position in `response`, or `None`
/// when the rows are the persons. The rows of incomplete persons have weight
/// 0 and their covariates are not read. Without clusters they may be left
/// out of `data`. With clusters they are kept, so that their persons count
/// in their clusters: a person without rows is a unit of its own. `data` must carry
/// no case weights: the sample weights are those of `response`.
/// [`EstimatedCox::weight_covariance`] is `None`.
///
/// # Errors
///
/// [`FitError::Refused`] with the fit when it did not converge and the
/// policy of `opts` does not accept it. [`FitError::Failed`] for the
/// invalid input of [`Cox::fit`](crate::cox::Cox::fit), for data with case weights, for
/// `subject` of the wrong length or naming an unknown person, or `None`
/// when the rows are not the persons, for rows of one person in several
/// clusters, and for exact ties; [`crate::Error::IterationFailed`] and
/// [`crate::Error::Aliased`] for a fit that breaks down or has an aliased
/// column, and the errors of a solve that fails.
pub fn cox_fit(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    response: &ResponseModel,
    subject: Option<&[u32]>,
    opts: &Cox,
) -> core::result::Result<EstimatedCox, FitError<EstimatedCox, Error>> {
    let n = data.n_rows();
    let n_subjects = response.len();
    check_subjects(n, n_subjects, subject)?;
    let subject_of_row: Vec<usize> = (0..n)
        .map(|row| subject.map_or(row, |s| s[row] as usize))
        .collect();
    let subj = |row: usize| subject_of_row[row];
    let (unit_of_subject, n_units) = units(n_subjects, &subj, data.cluster(), data.n_clusters())?;
    let unit_of_row: Vec<usize> = (0..n).map(|row| unit_of_subject[subj(row)]).collect();
    let (s, w) = (response.sample_weight(), response.weights());
    let weight: Vec<f64> = subject_of_row.iter().map(|&i| s[i] * w[i]).collect();
    let nuisance = ResponseNuisance {
        model: response,
        subject_of_row,
        unit_of_subject,
    };
    let fit = fit_prepared(
        data,
        x,
        opts,
        &Prepared {
            weight,
            unit_of_row,
            n_units,
            nuisances: vec![Box::new(nuisance)],
        },
    )?;
    crate::bind::settle(fit, |e| &mut e.fit.diagnostics, *opts.get_policy())
}
