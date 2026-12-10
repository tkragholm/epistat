//! The engine forms of [`rates`](super): the functions on bound data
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

/// The fitting controls of [`fit_rates`], as `glm.control`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateOptions {
    /// R's `epsilon`, the relative change of the deviance that stops the
    /// iterations. Positive and finite.
    pub tolerance: f64,
    /// R's `maxit`.
    pub max_iterations: usize,
}

/// Fit the rate model of the events on the columns of the design, with the
/// log of `length` as offset.
///
/// `columns` are the columns of the design, each as long as `length`. A
/// column that is 0 on every piece with events and of one sign on the others
/// is reported in [`Rates::separated`] and the other coefficients are fitted
/// without the pieces on which it is not 0, see the module documentation.
///
/// # Errors
///
/// An input error when a column or `events` has the wrong length, a value is
/// not finite, a length or event count is negative, a piece with length 0 has
/// events, there is no column, no piece has exposure, no piece has an event,
/// or the fit fails, see [`GlmError`](crate::GlmError).
pub fn fit_rates(
    length: &[f64],
    events: &[f64],
    columns: &[&[f64]],
    options: &RateOptions,
) -> Result<Rates> {
    let n = length.len();
    check::same_length("events", n, events.len())?;
    check::non_empty("columns", columns.len())?;
    for (j, c) in columns.iter().enumerate() {
        if c.len() != n {
            return Err(InputError::Length {
                what: "columns",
                expected: n,
                found: c.len(),
            }
            .into());
        }
        check::finite_column("columns", j, c)?;
    }
    let mut keep = Vec::with_capacity(n);
    for i in 0..n {
        let (y, d) = (length[i], events[i]);
        if !(y.is_finite() && y >= 0.0) {
            return Err(not_a_count("length", y, i).into());
        }
        if !(d.is_finite() && d >= 0.0) {
            return Err(not_a_count("events", d, i).into());
        }
        if y > 0.0 {
            keep.push(i);
        } else if d > 0.0 {
            return Err(Error::value(format!(
                "piece {i} has events and no exposure, so its rate is not defined"
            )));
        }
    }
    if keep.is_empty() {
        return Err(Error::no_information("no piece has exposure"));
    }
    let n_exposed = keep.len();
    let separated = separate(columns, events, &mut keep);
    if keep.is_empty() {
        return Err(Error::no_information(
            "no piece has an event, so no rate has an estimate",
        ));
    }
    let x = Mat::from_fn(keep.len(), columns.len(), |r, j| columns[j][keep[r]]);
    let y: Vec<f64> = keep.iter().map(|&i| events[i]).collect();
    let offset: Vec<f64> = keep.iter().map(|&i| math::ln(length[i])).collect();
    let glm = crate::logistic::accept_all(
        Glm::new(Family::Poisson, Link::Log)
            .tolerance(options.tolerance)
            .max_iterations(options.max_iterations),
    );
    let fit = glm
        .fit_data(&crate::logistic::data(
            x.as_ref(),
            &y,
            None,
            Some(&offset),
            None,
        )?)
        .map_err(Error::model("the Poisson model"))?;
    // A separated column is 0 on every piece used, and glm aliases a column
    // of zeros, so its coefficient and covariance are None.
    Ok(Rates {
        fit,
        n_input: n,
        n_used: keep.len(),
        n_zero_length: n - n_exposed,
        n_separated: n_exposed - keep.len(),
        separated,
        events: y.iter().sum(),
        person_time: keep.iter().map(|&i| length[i]).sum(),
    })
}
