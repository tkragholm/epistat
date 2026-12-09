//! Standardisation over any fit that predicts.
//!
//! An [`Intervention`] sets one column of a table to one value for every
//! row, by the column's name: a treatment set to `true`, an exposure set to
//! a level. [`standardise`] predicts from a fit for every row of the table
//! under an intervention and averages the predictions, the plug-in estimate
//! of g-computation (Robins 1986; Snowden, Rose and Mortimer 2011):
//!
//! $$\hat\theta_a = \frac{\sum_i w_i \thinspace \hat\mu(x_i^{(a)})}{\sum_i w_i},$$
//!
//! with $x_i^{(a)}$ row $i$ with the intervened column set to $a$ and $w_i$
//! the case weights, 1 when there are none. The fit rebuilds its design
//! from the counterfactual table with its own coding, so a product of the
//! treatment and a covariate moves with it. The standard error of a
//! standardised mean comes from resampling the specification that made the
//! fit, as [`bootstrap`](crate::bootstrap()) does over any estimator.
//!
//! # References
//!
//! 1. Robins J. A new approach to causal inference in mortality studies with
//!    a sustained exposure period. Math Model. 1986;7(9-12):1393-512.
//! 2. Snowden JM, Rose S, Mortimer KM. Implementation of G-computation on a
//!    simulated data set: demonstration of a causal inference technique. Am
//!    J Epidemiol. 2011;173(7):731-8.

use epistat_core::role::Role;
use epistat_core::{InputError, Intervention, Predict, Prediction, Table};
use epistat_stats::sum::compensated;

/// The weighted mean of the predictions of `fit` for every row of `data`
/// under `intervention`, the predictions of kind `what` read from the
/// `estimate` column of [`Predict::predict`]. `weights`, one per row, are
/// the case weights; every row counts once when `None`.
///
/// `epistat_causal`'s `counterfactual` module has an example with a
/// logistic model.
///
/// # Errors
///
/// The errors of [`Intervention::apply`] and of the fit's prediction, a
/// prediction table without an `estimate` column of numbers, `weights`
/// without one per row, and a row whose prediction is null, which is
/// [`InputError::Missing`].
pub fn standardise<F>(
    fit: &F,
    data: &Table<'_>,
    intervention: &Intervention,
    what: Prediction,
    weights: Option<&[f64]>,
) -> Result<f64, F::Error>
where
    F: Predict,
    F::Error: From<InputError>,
{
    if let Some(weights) = weights {
        epistat_core::check::same_length("weights", data.n_rows(), weights.len())?;
    }
    let counterfactual = intervention.apply(data)?;
    let predicted = fit.predict(&counterfactual, what)?;
    let estimate = Role::new("prediction", "estimate")
        .keep_nulls()
        .numeric(&predicted)?;
    if let Some(row) = estimate.first_null() {
        return Err(InputError::Missing {
            role: "prediction",
            name: "estimate".to_owned(),
            row,
        }
        .into());
    }
    let values = estimate.values();
    let (total, weight) = match weights {
        Some(w) => (
            compensated(values.iter().zip(w).map(|(&v, &w)| v * w)),
            compensated(w.iter().copied()),
        ),
        None => (
            compensated(values.iter().copied()),
            values.len() as f64,
        ),
    };
    Ok(total / weight)
}
