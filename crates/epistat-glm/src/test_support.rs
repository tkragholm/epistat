//! The models fitted from separate arguments, for the unit tests.

use epistat_core::FitError;
use epistat_linalg::MatRef;

use crate::{ElasticNet, ElasticNetFit, Error, Glm, GlmData, GlmFit};

impl Glm {
    /// [`Glm::fit_data`] on the view of the parts, a refusal as the crate's
    /// error.
    pub(crate) fn fit5(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        start: Option<&[f64]>,
    ) -> Result<GlmFit, Error> {
        self.fit_data(&GlmData::from_parts(x, y, weights, offset, start)?)
            .map_err(FitError::into_error)
    }
}

impl ElasticNet {
    /// [`ElasticNet::fit_data`] on the view of the parts, with the penalty
    /// factors, a refusal as the crate's error.
    pub(crate) fn fit6(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        penalty_factor: Option<&[f64]>,
        start: Option<&[f64]>,
    ) -> Result<ElasticNetFit, Error> {
        let mut model = self.clone();
        if let Some(factors) = penalty_factor {
            model = model.penalty_factor(factors.to_vec());
        }
        model
            .fit_data(&GlmData::from_parts(x, y, weights, offset, start)?)
            .map_err(FitError::into_error)
    }
}
