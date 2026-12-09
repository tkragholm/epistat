//! The guard of epistat's shapes: one shape per kind of method, checked by
//! type where a type can say it and through `Specification::SETTERS` where
//! a setter does.
//!
//! - An estimator's specification implements `Estimator`, so its fit is
//!   `Fitted`, and takes `missing`.
//! - An iterative model takes `policy`, and a method that fits models
//!   inside it takes `nuisance_policy`.
//! - A test result is a core `Test` or holds one, through `AsRef<Test>`, and
//!   prints.
//! - A curve is a core `Curve` or a fit that holds one, through
//!   `AsRef<Curve>`.
//!
//! A list here that names a type the crates do not have, or a type without
//! the bound, does not compile: that is the failure.
#![cfg(feature = "all")]

use core::fmt::Display;

use epistat::core::spec::{Setter, Specification};
use epistat::core::{Curve, Estimator, Fitted, Test};

/// The name of a type without its path and generic arguments.
fn short<T: ?Sized>() -> &'static str {
    let full = std::any::type_name::<T>();
    let head = full.split('<').next().unwrap_or(full);
    head.rsplit("::").next().unwrap_or(head)
}

fn has(setters: &[Setter], name: &str, ty: &str) -> bool {
    setters
        .iter()
        .any(|setter| setter.name == name && setter.type_name() == ty)
}

/// `S` is an estimator whose fit is `Fitted`; its name and setters.
fn estimator<S>() -> (&'static str, &'static [Setter])
where
    S: Estimator + Specification,
    S::Fit: Fitted,
{
    (short::<S>(), S::SETTERS)
}

fn specification<S: Specification>() -> (&'static str, &'static [Setter]) {
    (short::<S>(), S::SETTERS)
}

const fn test_result<T: AsRef<Test> + Display>() {}

const fn curve<T: AsRef<Curve> + Display>() {}

const fn fitted<T: Fitted>() {}

macro_rules! each {
    ($f:ident: $($path:ty),* $(,)?) => {
        vec![$($f::<$path>()),*]
    };
}

/// Every specification that fits a table into a result.
fn estimators() -> Vec<(&'static str, &'static [Setter])> {
    each![estimator:
        epistat::causal::Aipw,
        epistat::causal::AndersonRubin,
        epistat::causal::Cbps,
        epistat::causal::Clr,
        epistat::causal::EntropyBalance,
        epistat::causal::GEstimation,
        epistat::causal::Gcomputation,
        epistat::causal::Gps,
        epistat::causal::Ipw,
        epistat::causal::MediateInterventional,
        epistat::causal::MediateRegression,
        epistat::causal::MediateWeighting,
        epistat::causal::MsmWeights,
        epistat::causal::Tmle,
        epistat::causal::TmleSurvival,
        epistat::causal::Tsri,
        epistat::causal::TwoSls,
        epistat::causal::WaldIv,
        epistat::causal::gformula::GFormula,
        epistat::causal::positivity::EmptyCells,
        epistat::causal::positivity::PropensityOverlap,
        epistat::did::AttGt,
        epistat::did::Bacon,
        epistat::did::ContDid,
        epistat::did::Dcdh,
        epistat::did::DidCc,
        epistat::did::Etwfe,
        epistat::did::Imputation,
        epistat::did::MissingDid,
        epistat::did::Sunab,
        epistat::did::SynthDid,
        epistat::did::TripleDid,
        epistat::did::Twfe,
        epistat::did::TwoPeriod,
        epistat::did::TwoStage,
        epistat::epi::exact_logistic::ExactLogistic,
        epistat::glm::ConditionalPoisson,
        epistat::glm::ElasticNet,
        epistat::glm::Feols,
        epistat::glm::Gee,
        epistat::glm::Glm,
        epistat::glm::Hurdle,
        epistat::glm::LogBinomial,
        epistat::glm::Multinom,
        epistat::glm::NegBin,
        epistat::glm::Ordinal,
        epistat::glm::Propensity,
        epistat::glm::QuantReg,
        epistat::glm::RiskRegression,
        epistat::glm::Within,
        epistat::glm::ZeroInfl,
        epistat::glm::firth::Firth,
        epistat::matching::MatchGroups,
        epistat::matching::RiskSet,
        epistat::mixed::Glmm,
        epistat::mixed::Lmm,
        epistat::register::wtd::Wtd,
        epistat::semicontinuous::LogNormal,
        epistat::semicontinuous::Tweedie,
        epistat::semicontinuous::TwoPart,
        epistat::semicontinuous::mtp::Mtp,
        epistat::survival::AalenJohansen,
        epistat::survival::CaseCohort,
        epistat::survival::Clogit,
        epistat::survival::Cox,
        epistat::survival::FineGray,
        epistat::survival::Flexpar,
        epistat::survival::Frailty,
        epistat::survival::LogNormalFrailty,
        epistat::survival::Multistate,
        epistat::survival::PseudoGlm,
        epistat::survival::Rmst,
        epistat::survival::Sccs,
        epistat::survival::Standardise,
        epistat::survival::Survfit,
        epistat::survival::Survreg,
    ]
}

/// Every specification that reads a table without fitting a model: tests,
/// data operations and second stages.
fn table_readers() -> Vec<(&'static str, &'static [Setter])> {
    each![specification:
        epistat::causal::GpsOutcome,
        epistat::causal::MsmOutcome,
        epistat::matching::MatchOutcome,
        epistat::register::Age,
        epistat::register::AsOf,
        epistat::register::Cases,
        epistat::register::Comorbidity,
        epistat::register::ExposurePeriods,
        epistat::register::Lexis,
        epistat::register::MergeSpans,
        epistat::register::YearOverlaps,
        epistat::semicontinuous::compare::Compare,
        epistat::semicontinuous::compare::CrossValidate,
        epistat::stats::TTest,
        epistat::survival::Survdiff,
        epistat::impute::Impute,
    ]
}

/// The iterative models: each takes `policy`.
fn iterative() -> Vec<(&'static str, &'static [Setter])> {
    each![specification:
        epistat::causal::Cbps,
        epistat::causal::EntropyBalance,
        epistat::did::Etwfe,
        epistat::did::SynthDid,
        epistat::glm::ConditionalPoisson,
        epistat::glm::ElasticNet,
        epistat::glm::Gee,
        epistat::glm::Glm,
        epistat::glm::Hurdle,
        epistat::glm::LogBinomial,
        epistat::glm::Multinom,
        epistat::glm::NegBin,
        epistat::glm::Ordinal,
        epistat::glm::Propensity,
        epistat::glm::QuantReg,
        epistat::glm::RiskRegression,
        epistat::glm::ZeroInfl,
        epistat::glm::firth::Firth,
        epistat::mixed::Glmm,
        epistat::mixed::Lmm,
        epistat::optim::Bfgs,
        epistat::optim::Bisection,
        epistat::optim::Brent,
        epistat::optim::FrankWolfe,
        epistat::optim::Itp,
        epistat::optim::NelderMead,
        epistat::register::wtd::Wtd,
        epistat::semicontinuous::LogNormal,
        epistat::semicontinuous::Tweedie,
        epistat::semicontinuous::TwoPart,
        epistat::sequences::KMedoids,
        epistat::survival::CaseCohort,
        epistat::survival::Clogit,
        epistat::survival::Cox,
        epistat::survival::FineGray,
        epistat::survival::Flexpar,
        epistat::survival::Frailty,
        epistat::survival::LogNormalFrailty,
        epistat::survival::PseudoGlm,
        epistat::survival::Sccs,
        epistat::survival::Survreg,
    ]
}

/// The methods that fit models inside them: each takes `nuisance_policy`.
fn with_nuisance_models() -> Vec<(&'static str, &'static [Setter])> {
    each![specification:
        epistat::causal::Aipw,
        epistat::causal::GEstimation,
        epistat::causal::Gcomputation,
        epistat::causal::Gps,
        epistat::causal::Ipw,
        epistat::causal::MediateInterventional,
        epistat::causal::MediateRegression,
        epistat::causal::MediateWeighting,
        epistat::causal::MsmWeights,
        epistat::causal::Tmle,
        epistat::causal::TmleSurvival,
        epistat::causal::gformula::GFormula,
        epistat::did::AttGt,
        epistat::did::DidCc,
        epistat::did::MissingDid,
        epistat::did::TripleDid,
        epistat::did::TwoPeriod,
        epistat::matching::MatchGroups,
    ]
}

#[test]
fn every_specification_that_reads_a_table_takes_missing() {
    let mut failures = Vec::new();
    for (name, setters) in estimators().into_iter().chain(table_readers()) {
        if !has(setters, "missing", "Missing") {
            failures.push(name);
        }
    }
    assert!(failures.is_empty(), "no missing: Missing on {failures:?}");
}

#[test]
fn every_iterative_model_takes_a_policy() {
    let failures: Vec<&str> = iterative()
        .into_iter()
        .filter(|(_, setters)| !has(setters, "policy", "FitPolicy"))
        .map(|(name, _)| name)
        .collect();
    assert!(failures.is_empty(), "no policy: FitPolicy on {failures:?}");
}

#[test]
fn every_method_with_nuisance_models_takes_a_nuisance_policy() {
    let failures: Vec<&str> = with_nuisance_models()
        .into_iter()
        .filter(|(_, setters)| !has(setters, "nuisance_policy", "FitPolicy"))
        .map(|(name, _)| name)
        .collect();
    assert!(
        failures.is_empty(),
        "no nuisance_policy: FitPolicy on {failures:?}"
    );
}

#[test]
fn weights_carry_their_kind() {
    let mut failures = Vec::new();
    for (name, setters) in estimators().into_iter().chain(table_readers()) {
        for setter in setters.iter().filter(|s| s.name == "weights") {
            if setter.type_name() != "Weights" {
                failures.push(format!("{name}.weights: {}", setter.ty));
            }
        }
    }
    assert!(failures.is_empty(), "weights without a kind: {failures:?}");
}

#[test]
fn tests_hold_a_core_test() {
    test_result::<epistat::core::Test>();
    test_result::<epistat::stats::TTestResult>();
    test_result::<epistat::epi::fisher::FisherTest>();
    test_result::<epistat::survival::SurvdiffTest>();
    test_result::<epistat::did::DidCcTest>();
    test_result::<epistat::inference::pooling::MultiTest>();
}

#[test]
fn curves_are_core_curves() {
    curve::<epistat::core::Curve>();
    curve::<epistat::survival::SurvfitFit>();
    curve::<epistat::survival::AalenJohansenFit>();
    curve::<epistat::survival::MultistateFit>();
}

#[test]
fn results_outside_an_estimator_are_fitted() {
    fitted::<epistat::sequences::KMedoidsFit>();
    fitted::<epistat::did::Aggte>();
    fitted::<epistat::matching::EffectEstimates>();
    fitted::<epistat::impute::PooledFit>();
}
