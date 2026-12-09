//! The engine form of the response weights: slices in, weights out.

use epistat_core::{
    Acceptances, CaseWeights, Diagnostics, FitError, FitPolicy, InputError, Level, Stabilisation,
};
use epistat_glm::response::{POSITIVITY, ResponseModel};
use epistat_linalg::MatRef;

use super::ResponseWeights;
use crate::balancing::summarise;
use crate::error::{Error, Model, empty};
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
    /// What the logistic model of being complete accepts: non-convergence
    /// and separation are refused by default.
    pub nuisance_policy: FitPolicy,
    /// What the outcome models fitted with the weights accept:
    /// non-convergence and separation are refused by default.
    pub policy: FitPolicy,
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
/// numerically 0; [`Error::Fit`] for a response model that has an aliased
/// column or does not fit. A response model that did not converge or is
/// separated and that [`ResponseOptions::nuisance_policy`] does not accept
/// is [`FitError::Refused`] with the weights inside.
pub fn response_weights(
    input: &ResponseInput<'_>,
    opts: &ResponseOptions,
) -> core::result::Result<ResponseWeights, FitError<ResponseWeights, Error>> {
    let n = input.complete.len();
    if n == 0 {
        return Err(empty("complete").into());
    }
    check_design("design", input.design, n)?;
    check_intercept("design", input.design)?;
    if let Some(w) = input.weight {
        check_len("weight", w.len(), n)?;
    }
    let model = Model::Response;
    let options = epistat_glm::response::ResponseOptions {
        stabilisation: opts.stabilisation,
        policy: opts.nuisance_policy,
    };
    let weights = |fitted: ResponseModel| {
        let complete = summarise(
            true,
            true,
            input.complete,
            fitted.sample_weight(),
            fitted.weights(),
        );
        ResponseWeights {
            model: fitted,
            complete,
            level: opts.level,
            policy: opts.policy,
            diagnostics: Diagnostics::new(Acceptances::none().with_policy(opts.nuisance_policy)),
            rows: None,
            spec: None,
        }
    };
    match ResponseModel::fit(input.complete, input.design, input.weight, &options) {
        Ok(fitted) => Ok(weights(fitted)),
        Err(FitError::Refused(refused)) => {
            let (fitted, refusal) = refused.into_parts();
            Err(FitError::refused(weights(fitted), refusal))
        }
        Err(FitError::Failed(e)) => Err(FitError::Failed(match e {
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
        })),
    }
}
