//! The specifications the tests fit bound data with, every result accepted,
//! shared by the test targets.

use epistat_core::FitPolicy;
use epistat_survival::engine::clogit::MatchedSets;
use epistat_survival::engine::{MatRef, SurvData};
use epistat_survival::{
    Clogit, Cox, CoxModelFit, Error, FineGray, FlexParFit, Flexpar, Followup, Frailty, FrailtyFit,
    LogNormalFit, LogNormalFrailty, OutcomeKind, Surv, Survreg, SurvregFit,
};

/// The policy of the tests on bound data: a fit that did not converge, or
/// whose likelihood is monotone in a column, comes back as computed, so a
/// test can read what the fit did.
pub fn accept_all() -> FitPolicy {
    FitPolicy::strict()
        .accept_non_convergence()
        .accept_separation()
}

/// A Cox model of bound data with the defaults of `coxph`, every result
/// accepted.
#[allow(dead_code, reason = "not every test target uses every specification")]
pub fn cox() -> Cox {
    Cox::new(Surv::engine()).policy(accept_all())
}

/// The fit of `x` on `data` under `opts`, with a refusal as its error.
#[allow(dead_code, reason = "not every test target uses every specification")]
pub fn fit(data: &SurvData<'_>, x: MatRef<'_, f64>, opts: &Cox) -> Result<CoxModelFit, Error> {
    opts.fit_data(data, x).map_err(Error::from)
}

/// `opts` with the starting coefficients `start`, if any.
#[allow(dead_code, reason = "not every test target uses every specification")]
pub fn with_start(opts: Cox, start: Option<Vec<f64>>) -> Cox {
    match start {
        Some(start) => opts.start(start),
        None => opts,
    }
}

/// `opts` with the event code `cause`, if any.
#[allow(dead_code, reason = "not every test target uses every specification")]
pub fn with_cause(opts: Cox, cause: Option<u32>) -> Cox {
    match cause {
        Some(cause) => opts.cause(cause),
        None => opts,
    }
}

/// A conditional logistic regression with the defaults of `clogit`, every
/// result accepted.
#[allow(dead_code, reason = "not every test target uses every specification")]
pub fn clogit() -> Clogit {
    Clogit::new().policy(accept_all())
}

/// The conditional logistic fit of `x` on the matched sets `sets` under
/// `opts`, with a refusal as its error.
#[allow(dead_code, reason = "not every test target uses every specification")]
pub fn clogit_fit(
    sets: &MatchedSets<'_>,
    x: MatRef<'_, f64>,
    opts: &Clogit,
) -> Result<CoxModelFit, Error> {
    opts.fit_data(sets, x).map_err(Error::from)
}

/// A Fine-Gray model of `cause` with the defaults of `crr`, every result
/// accepted.
#[allow(dead_code, reason = "not every test target uses every specification")]
pub fn fine_gray(cause: u32) -> FineGray {
    FineGray::new(Surv::engine(), cause).policy(accept_all())
}

/// The Fine-Gray fit of `x` on `data` under `opts`, with a refusal as its
/// error.
#[allow(dead_code, reason = "not every test target uses every specification")]
pub fn fine_gray_fit(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    opts: &FineGray,
) -> Result<CoxModelFit, Error> {
    opts.fit_data(data, x).map_err(Error::from)
}

/// An accelerated failure time model with the defaults of `survreg`, every
/// result accepted.
#[allow(dead_code, reason = "not every test target uses every specification")]
pub fn survreg() -> Survreg {
    Survreg::new(Surv::<Followup>::engine()).policy(accept_all())
}

/// The accelerated failure time fit of `x` on `data`, right or interval
/// censored, under `opts`, with a refusal as its error.
#[allow(dead_code, reason = "not every test target uses every specification")]
pub fn survreg_fit<K: OutcomeKind>(
    data: &SurvData<'_, K>,
    x: MatRef<'_, f64>,
    opts: &Survreg,
) -> Result<SurvregFit, Error> {
    opts.fit_data(data, x).map_err(Error::from)
}

/// A shared gamma frailty fitted to the data's clusters, accepting what the
/// engine accepted.
#[allow(dead_code, reason = "not every test target fits a frailty")]
pub fn frailty() -> Frailty {
    Frailty::new(Surv::engine(), "cluster").policy(accept_all())
}

#[allow(dead_code, reason = "not every test target fits a frailty")]
pub fn frailty_fit(data: &SurvData<'_>, x: MatRef<'_, f64>, opts: &Frailty) -> Result<FrailtyFit, Error> {
    opts.fit_data(data, x).map_err(Error::from)
}

/// A log-normal frailty fitted to the data's clusters, accepting what the
/// engine accepted.
#[allow(dead_code, reason = "not every test target fits a frailty")]
pub fn lognormal() -> LogNormalFrailty {
    LogNormalFrailty::new(Surv::engine(), "cluster").policy(accept_all())
}

#[allow(dead_code, reason = "not every test target fits a frailty")]
pub fn lognormal_fit(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    opts: &LogNormalFrailty,
) -> Result<LogNormalFit, Error> {
    opts.fit_data(data, x).map_err(Error::from)
}

/// A flexible parametric model on `scale` with `df` degrees of freedom,
/// accepting what the engine accepted.
#[allow(dead_code, reason = "not every test target fits a flexible model")]
pub fn flexpar(scale: epistat_survival::flexpar::FlexparScale, df: usize) -> Flexpar {
    Flexpar::new(Surv::engine()).scale(scale).df(df).policy(accept_all())
}

#[allow(dead_code, reason = "not every test target fits a flexible model")]
pub fn flexpar_fit(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    bhazard: Option<&[f64]>,
    opts: &Flexpar,
) -> Result<FlexParFit, Error> {
    opts.fit_data(data, x, bhazard).map_err(Error::from)
}

/// The restricted mean survival time of two arms of bound data up to the
/// largest horizon both curves determine.
#[allow(dead_code, reason = "not every test target compares restricted means")]
pub fn rmst() -> epistat_survival::Rmst {
    epistat_survival::Rmst::new(Surv::engine())
}

/// A contrast as optional parts, every part `None` for a contrast that is
/// undefined.
#[allow(dead_code, reason = "not every test target compares restricted means")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContrastParts {
    pub estimate: Option<f64>,
    pub se: Option<f64>,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub p_value: Option<f64>,
}

/// The parts of `estimate`, or `None` throughout when there is none.
#[allow(dead_code, reason = "not every test target compares restricted means")]
pub fn parts(estimate: Option<&epistat_core::Estimate>) -> ContrastParts {
    ContrastParts {
        estimate: estimate.map(|e| e.estimate),
        se: estimate.and_then(|e| e.se),
        lower: estimate.and_then(|e| e.interval).and_then(|i| i.lower),
        upper: estimate.and_then(|e| e.interval).and_then(|i| i.upper),
        p_value: estimate.and_then(|e| e.p_value),
    }
}

/// A regression on pseudo-observations with `link`, for data stacked by the
/// caller, every result accepted.
#[allow(dead_code, reason = "not every test target regresses pseudo-observations")]
pub fn pseudo_glm(link: epistat_survival::Link) -> epistat_survival::PseudoGlm {
    epistat_survival::PseudoGlm::new(
        Surv::engine(),
        epistat_survival::pseudo::Target::Survival,
        link,
        Vec::<epistat_core::Horizon>::new(),
    )
    .policy(accept_all())
}

#[allow(dead_code, reason = "not every test target regresses pseudo-observations")]
pub fn pseudo_glm_fit(
    data: &epistat_survival::pseudo::PseudoData<'_>,
    opts: &epistat_survival::PseudoGlm,
) -> Result<epistat_survival::PseudoRegression, Error> {
    opts.fit_data(data).map_err(Error::from)
}
