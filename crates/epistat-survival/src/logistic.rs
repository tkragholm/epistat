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

/// Every coefficient of a fit over rows that its policy returned, as the
/// failure of `model`: [`epistat_glm::Error::Aliased`] at the first aliased
/// column. Whether the fit converged was decided by the policy.
pub(crate) fn estimates(fit: &RowsFit, model: impl Into<String>) -> Result<Vec<f64>> {
    fit.estimates()
        .iter()
        .enumerate()
        .map(|(column, c)| c.ok_or(epistat_glm::Error::Aliased { column }))
        .collect::<core::result::Result<Vec<f64>, _>>()
        .map_err(Error::model(model))
}
