//! The engine form of the response weights: slices in, weights out.

use epistat_core::{Acceptances, CaseWeights, Diagnostics, InputError, Level, Stabilisation};
use epistat_glm::response::{POSITIVITY, ResponseModel};
use epistat_linalg::MatRef;

use super::ResponseWeights;
use crate::balancing::summarise;
use crate::error::{Error, Model, Result, empty};
use crate::shared::{check_design, check_intercept, check_len};

/// The data of [`response_weights`].
#[derive(Debug, Clone, Copy)]
pub struct ResponseInput<'a> {
    /// Whether each person's data are complete.
    pub complete: &'a [bool],
    /// The design of the response model, observed on everyone, with an
    /// intercept column.
    pub design: MatRef<'a, f64>,
    /// Sample weights, 1 for each person when `None`.
    pub weight: Option<CaseWeights<'a>>,
}

/// What [`response_weights`] does besides the data.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ResponseOptions {
    /// Whether the weights are multiplied by the weighted proportion of
    /// complete persons.
    pub stabilisation: Stabilisation,
    /// The level of the intervals of the outcome models fitted with the
    /// weights, by default 95%.
    pub level: Level,
}

/// Inverse probability of response weights from a logistic model of being
/// complete, as the module documentation describes.
///
/// ```
/// use epistat_causal::balancing::WeightVariance;
/// use epistat_causal::engine::{ResponseInput, ResponseOptions, response_weights};
/// use epistat_linalg::Mat;
///
/// let n = 200;
/// let z: Vec<f64> = (0..n).map(|i| ((i * 37) % 100) as f64 / 50.0 - 1.0).collect();
/// let complete: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 6 + usize::from(z[i] > 0.0) * 2).collect();
/// let design = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { z[i] });
/// let input = ResponseInput { complete: &complete, design: design.as_ref(), weight: None };
/// let w = response_weights(&input, &ResponseOptions::default())?;
/// let y: Vec<f64> = (0..n).map(|i| 1.0 + z[i] + ((i * 13) % 7) as f64 / 7.0).collect();
/// let x = Mat::from_fn(n, 1, |_, _| 1.0);
/// let mean = w.weighted_regression_data(&y, x.as_ref(), None, WeightVariance::Estimated)?;
/// assert!(mean.se(0).is_some());
/// # Ok::<(), epistat_causal::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons and a value
/// that is not finite; [`Error::Invalid`] for no complete or no incomplete
/// person of positive weight and a design without an intercept;
/// [`Error::Separation`] for a complete person whose fitted probability is
/// numerically 0; [`Error::Aliased`], [`Error::SearchFailed`] and
/// [`Error::Fit`] for a response model that has an aliased column, does not
/// converge or does not fit.
pub fn response_weights(
    input: &ResponseInput<'_>,
    opts: &ResponseOptions,
) -> Result<ResponseWeights> {
    let n = input.complete.len();
    if n == 0 {
        return Err(empty("complete"));
    }
    check_design("design", input.design, n)?;
    check_intercept("design", input.design)?;
    if let Some(w) = input.weight {
        check_len("weight", w.len(), n)?;
    }
    let model = Model::Response;
    let options = epistat_glm::response::ResponseOptions {
        stabilisation: opts.stabilisation,
        ..Default::default()
    };
    let fitted =
        ResponseModel::fit(input.complete, input.design, input.weight, &options).map_err(|e| {
            match e {
                epistat_glm::Error::Input(InputError::Domain {
                    what: POSITIVITY,
                    row: Some(row),
                    ..
                }) => Error::Separation { model, row },
                epistat_glm::Error::Invalid(_) => Error::invalid(
                    "complete",
                    "needs complete and incomplete persons of positive weight",
                ),
                e => Error::fit(model, e),
            }
        })?;
    let complete = summarise(
        true,
        true,
        input.complete,
        fitted.sample_weight(),
        fitted.weights(),
    );
    Ok(ResponseWeights {
        model: fitted,
        complete,
        level: opts.level,
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
    })
}
