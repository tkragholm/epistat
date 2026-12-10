//! The models fitted from separate arguments: the data views built from
//! optional columns, so that a test can pass `None` where a model has no
//! weights, offset or start.
#![allow(dead_code, reason = "each test file uses part of this module")]

use epistat_core::CaseWeights;
use epistat_glm::engine::{GeeData, GlmData, MultinomData, OrdinalData};
use epistat_glm::{
    ElasticNet, ElasticNetFit, Error, Gee, GeeFit, Glm, GlmFit, Multinom, MultinomFit, NegBin,
    NegBinFit, Ordinal, OrdinalFit,
};
use epistat_linalg::MatRef;

/// The view of the parts.
pub fn glm_data<'a>(
    x: MatRef<'a, f64>,
    y: &'a [f64],
    weights: Option<&'a [f64]>,
    offset: Option<&'a [f64]>,
    start: Option<&'a [f64]>,
) -> Result<GlmData<'a>, Error> {
    let mut builder = GlmData::builder(x, y);
    if let Some(w) = weights {
        builder = builder.weights(CaseWeights::new(w)?);
    }
    if let Some(o) = offset {
        builder = builder.offset(o);
    }
    if let Some(s) = start {
        builder = builder.start(s);
    }
    builder.build()
}

pub trait GlmParts {
    fn fit5(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        start: Option<&[f64]>,
    ) -> Result<GlmFit, Error>;
}

impl GlmParts for Glm {
    fn fit5(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        start: Option<&[f64]>,
    ) -> Result<GlmFit, Error> {
        Ok(self.fit_data(&glm_data(x, y, weights, offset, start)?)?)
    }
}

pub trait NegBinParts {
    fn fit4(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
    ) -> Result<NegBinFit, Error>;
    fn fit_from(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        start: Option<&[f64]>,
    ) -> Result<NegBinFit, Error>;
}

impl NegBinParts for NegBin {
    fn fit4(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
    ) -> Result<NegBinFit, Error> {
        Ok(self.fit_data(&glm_data(x, y, weights, offset, None)?)?)
    }
    fn fit_from(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        start: Option<&[f64]>,
    ) -> Result<NegBinFit, Error> {
        Ok(self.fit_data(&glm_data(x, y, weights, offset, start)?)?)
    }
}

pub trait ElasticNetParts {
    fn fit6(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        penalty_factor: Option<&[f64]>,
        start: Option<&[f64]>,
    ) -> Result<ElasticNetFit, Error>;
}

impl ElasticNetParts for ElasticNet {
    fn fit6(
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
        Ok(model.fit_data(&glm_data(x, y, weights, offset, start)?)?)
    }
}

pub trait MultinomParts {
    fn fit4(
        &self,
        x: MatRef<'_, f64>,
        y: &[usize],
        classes: usize,
        weights: Option<&[f64]>,
    ) -> Result<MultinomFit, Error>;
}

impl MultinomParts for Multinom {
    fn fit4(
        &self,
        x: MatRef<'_, f64>,
        y: &[usize],
        classes: usize,
        weights: Option<&[f64]>,
    ) -> Result<MultinomFit, Error> {
        let mut builder = MultinomData::builder(x, y, classes);
        if let Some(w) = weights {
            builder = builder.weights(CaseWeights::new(w)?);
        }
        Ok(self.fit_data(&builder.build()?)?)
    }
}

pub trait GeeParts {
    fn fit6(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        cluster: &[u32],
        wave: Option<&[u32]>,
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
    ) -> Result<GeeFit, Error>;
}

impl GeeParts for Gee {
    fn fit6(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        cluster: &[u32],
        wave: Option<&[u32]>,
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
    ) -> Result<GeeFit, Error> {
        let mut builder = GeeData::builder(x, y, cluster);
        if let Some(w) = wave {
            builder = builder.periods(w);
        }
        if let Some(w) = weights {
            builder = builder.weights(CaseWeights::new(w)?);
        }
        if let Some(o) = offset {
            builder = builder.offset(o);
        }
        Ok(self.fit_data(&builder.build()?)?)
    }
}

/// The ordinal view of the parts.
pub fn ordinal_data<'a>(
    x: MatRef<'a, f64>,
    nominal: Option<MatRef<'a, f64>>,
    y: &'a [u32],
    weights: Option<&'a [f64]>,
    offset: Option<&'a [f64]>,
    cluster: Option<&'a [u32]>,
) -> Result<OrdinalData<'a>, Error> {
    let mut builder = OrdinalData::builder(x, y);
    if let Some(m) = nominal {
        builder = builder.nominal(m);
    }
    if let Some(w) = weights {
        builder = builder.weights(CaseWeights::new(w)?);
    }
    if let Some(o) = offset {
        builder = builder.offset(o);
    }
    if let Some(c) = cluster {
        builder = builder.cluster(c);
    }
    builder.build()
}

pub trait OrdinalParts {
    fn fit5(
        &self,
        x: MatRef<'_, f64>,
        y: &[u32],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        cluster: Option<&[u32]>,
    ) -> Result<OrdinalFit, Error>;
    fn fit_partial(
        &self,
        x: MatRef<'_, f64>,
        nominal: MatRef<'_, f64>,
        y: &[u32],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        cluster: Option<&[u32]>,
    ) -> Result<OrdinalFit, Error>;
}

impl OrdinalParts for Ordinal {
    fn fit5(
        &self,
        x: MatRef<'_, f64>,
        y: &[u32],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        cluster: Option<&[u32]>,
    ) -> Result<OrdinalFit, Error> {
        Ok(self.fit_data(&ordinal_data(x, None, y, weights, offset, cluster)?)?)
    }
    fn fit_partial(
        &self,
        x: MatRef<'_, f64>,
        nominal: MatRef<'_, f64>,
        y: &[u32],
        weights: Option<&[f64]>,
        offset: Option<&[f64]>,
        cluster: Option<&[u32]>,
    ) -> Result<OrdinalFit, Error> {
        Ok(self.fit_data(&ordinal_data(
            x,
            Some(nominal),
            y,
            weights,
            offset,
            cluster,
        )?)?)
    }
}

/// The name of the variant of a glm error, `glm.` and the variant in snake
/// case, for the crate's own variants, and the code of the core concept for
/// a wrapped error or a refusal: a check of the variant, finer than the
/// concept that several variants share.
pub fn variant(error: &Error) -> String {
    use epistat_core::Classify;
    let own = match error {
        Error::OtherData => "other_data",
        Error::Response { .. } => "response",
        Error::Invalid(_) => "invalid",
        Error::DuplicateWave { .. } => "duplicate_wave",
        Error::Intercept { .. } => "intercept",
        Error::NotIntercept { .. } => "not_intercept",
        Error::EmptyClass { .. } => "empty_class",
        Error::ConstantResponse => "constant_response",
        Error::Unsupported { .. } => "unsupported",
        Error::NoValidStart => "no_valid_start",
        Error::StepHalving => "step_halving",
        Error::NotConverged { .. } => "not_converged",
        Error::Aliased { .. } => "aliased",
        Error::Singular => "singular",
        Error::NotPositiveDefinite => "not_positive_definite",
        Error::CorrelationRange(_) => "correlation_range",
        Error::Undefined(_) => "undefined",
        _ => return error.code().as_str().to_owned(),
    };
    format!("glm.{own}")
}

/// The quantiles `values`, each strictly between 0 and 1.
pub fn taus(values: &[f64]) -> Vec<epistat_core::OpenProbability> {
    values
        .iter()
        .map(|&tau| epistat_core::OpenProbability::new(tau).unwrap())
        .collect()
}

/// Whether `error` is the refusal of a separated fit.
pub fn is_separation(error: &Error) -> bool {
    matches!(error, Error::Refused(r) if r.concern() == epistat_core::Concern::Separation)
}
