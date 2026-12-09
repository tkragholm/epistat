//! The data view of the models the estimators fit with `epistat-glm`, from
//! the columns an estimator holds.

use epistat_core::{CaseWeights, FitPolicy};
use epistat_glm::Glm;
use epistat_glm::engine::GlmData;
use epistat_glm::rows::RowsFit;
use epistat_linalg::MatRef;

use crate::error::{Error, Result};

/// `glm` with non-convergence and separation accepted, for a model whose
/// caller checks what it needs of the fit itself, as [`full_rank`] and
/// `GlmFit::full_rank` do.
pub(crate) fn accept_all(glm: Glm) -> Glm {
    glm.policy(
        FitPolicy::strict()
            .accept_non_convergence()
            .accept_separation(),
    )
}

/// The data of a model fitted to `x` and `y`, with optional prior weights,
/// offset and starting coefficients, checked as `GlmData` checks them.
pub(crate) fn data<'a>(
    x: MatRef<'a, f64>,
    y: &'a [f64],
    weights: Option<&'a [f64]>,
    offset: Option<&'a [f64]>,
    start: Option<&'a [f64]>,
) -> Result<GlmData<'a>> {
    let mut builder = GlmData::builder(x, y);
    if let Some(w) = weights {
        let w = CaseWeights::new(w).map_err(epistat_glm::Error::from)?;
        builder = builder.weights(w);
    }
    if let Some(o) = offset {
        builder = builder.offset(o);
    }
    if let Some(s) = start {
        builder = builder.start(s);
    }
    Ok(builder.build()?)
}

/// Every coefficient of a fit over rows, as `RowsFit::full_rank` gives them,
/// as the failure of `model`: a refusal coded `fit.not_converged` for a fit
/// that did not converge and [`epistat_glm::Error::Aliased`] at the first
/// aliased column.
pub(crate) fn full_rank(fit: &RowsFit, model: impl Into<String>) -> Result<Vec<f64>> {
    fit.full_rank().map_err(Error::model(model))
}
