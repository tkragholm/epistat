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
//! - A data operation turns a table into rows with `apply`, and its output
//!   has `to_table` and prints. A null in a column it reads is refused, so
//!   it takes no `missing`.
//! - A second stage runs over a first stage given as its `model` and reads
//!   rows by that model's `missing`, so it takes no `missing` of its own.
//!
//! Every specification written in the crates' sources stands in a list here
//! or in [`EXEMPT`] with the reason it has none of these shapes, so a new one
//! that does neither fails.
//!
//! A list here that names a type the crates do not have, or a type without
//! the bound, does not compile: that is the failure.
#![cfg(feature = "all")]

mod common;

use core::fmt::Display;
use std::collections::BTreeSet;

use epistat::core::spec::{Setter, Specification};
use epistat::core::{Curve, Estimator, Fitted, Table, Test};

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

/// `$spec` is a specification and `$output`, what its `apply` gives, has
/// `to_table` and prints.
macro_rules! data_operation {
    ($spec:ty => $output:ty) => {{
        let _: fn(&$output) -> Table<'static> = <$output>::to_table;
        let _ = <$output as Display>::fmt;
        specification::<$spec>()
    }};
}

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
        epistat::causal::missing_data::ResponseWeighting,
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
        epistat::did::TwoByTwo,
        epistat::did::TwoPeriod,
        epistat::did::TwoStage,
        epistat::epi::decomposition::KitagawaContrast,
        epistat::epi::exact_logistic::ExactLogistic,
        epistat::epi::excess_contrast::ExcessContrast,
        epistat::epi::standardisation::StandardisedExcess,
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
        epistat::inference::bootstrap::arms::ArmContrast,
        epistat::inference::bootstrap::arms::TwoPartContrast,
        epistat::matching::MatchGroups,
        epistat::matching::abadie_imbens::AbadieImbens,
        epistat::matching::RiskSet,
        epistat::mixed::Glmm,
        epistat::mixed::Lmm,
        epistat::register::wtd::Wtd,
        epistat::semicontinuous::LogNormal,
        epistat::semicontinuous::Tweedie,
        epistat::semicontinuous::TwoPart,
        epistat::semicontinuous::contrast::CostContrast,
        epistat::semicontinuous::mtp::Mtp,
        epistat::survival::AalenJohansen,
        epistat::survival::AipwSurvival,
        epistat::survival::ArmIncidence,
        epistat::survival::CaseCohort,
        epistat::survival::CaseMixContrast,
        epistat::survival::Clogit,
        epistat::survival::Cox,
        epistat::survival::FineGray,
        epistat::survival::Flexpar,
        epistat::survival::Frailty,
        epistat::survival::LexisRates,
        epistat::survival::LogNormalFrailty,
        epistat::survival::Multistate,
        epistat::survival::PseudoGlm,
        epistat::survival::Sccs,
        epistat::survival::Survfit,
        epistat::survival::Survreg,
        epistat::survival::aalen_johansen::StratumWeightContrast,
    ]
}

/// Every specification that reads a table without fitting a model and is
/// not a data operation: tests, weights and summaries.
fn table_readers() -> Vec<(&'static str, &'static [Setter])> {
    each![specification:
        epistat::causal::CrossFit,
        epistat::causal::GpsOutcome,
        epistat::causal::MsmOutcome,
        epistat::epi::balance::BalanceTable,
        epistat::epi::balance::KolmogorovSmirnov,
        epistat::glm::BetweenWithin,
        epistat::glm::Brant,
        epistat::glm::ClassicPark,
        epistat::glm::Park,
        epistat::matching::MatchOutcome,
        epistat::register::Pre2dup,
        epistat::semicontinuous::compare::Compare,
        epistat::semicontinuous::compare::CrossValidate,
        epistat::stats::TTest,
        epistat::survival::Apc,
        epistat::survival::Brier,
        epistat::survival::Calibration,
        epistat::survival::CloneCensorWeight,
        epistat::survival::CmpRel,
        epistat::survival::Concordance,
        epistat::survival::CoxphResponse,
        epistat::survival::CoxphWeightit,
        epistat::survival::Csc,
        epistat::survival::Informative,
        epistat::survival::Initiators,
        epistat::survival::Ipcw,
        epistat::survival::IptwKm,
        epistat::survival::Ipwtm,
        epistat::survival::Markov,
        epistat::survival::Msreg,
        epistat::survival::Pseudo,
        epistat::survival::Pyears,
        epistat::survival::Rmst,
        epistat::survival::Royston,
        epistat::survival::RsDiff,
        epistat::survival::RsSurv,
        epistat::survival::Rsadd,
        epistat::survival::Rttright,
        epistat::survival::Score,
        epistat::survival::Survcheck,
        epistat::survival::Survdiff,
        epistat::survival::Survexp,
    ]
}

/// The data operations, each with the type of its output.
fn data_operations() -> Vec<(&'static str, &'static [Setter])> {
    vec![
        data_operation!(epistat::register::Age => epistat::register::Ages),
        data_operation!(epistat::register::AsOf => epistat::register::asof::AsOfRows),
        data_operation!(epistat::register::Cases => epistat::register::events::CaseOutcomes),
        data_operation!(
            epistat::register::Comorbidity => epistat::register::comorbidity::ComorbidityScores
        ),
        data_operation!(
            epistat::register::ExposurePeriods => epistat::register::exposure::Episodes
        ),
        data_operation!(epistat::register::Lexis => epistat::register::lexis::Pieces),
        data_operation!(epistat::register::MergeSpans => epistat::register::Spans),
        data_operation!(epistat::register::YearOverlaps => epistat::register::person_time::Years),
        data_operation!(
            epistat::register::YearsOfLife => epistat::register::years_of_life::LifeYears
        ),
        data_operation!(epistat::survival::Condense => epistat::survival::Condensed),
        data_operation!(epistat::survival::Crossover => epistat::survival::crossover::Windows),
        data_operation!(epistat::survival::SplitTimes => epistat::survival::Split),
        data_operation!(epistat::survival::Surv2 => epistat::survival::surv2::Counting),
        data_operation!(epistat::survival::Tmerge => epistat::survival::TmergeRows),
    ]
}

/// The second stages, which run over the first stage they hold as `model`.
fn second_stages() -> Vec<(&'static str, &'static [Setter])> {
    each![specification:
        epistat::survival::Ncc,
        epistat::survival::Standardise,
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
        epistat::survival::Apc,
        epistat::survival::CaseCohort,
        epistat::survival::Clogit,
        epistat::survival::CloneCensorWeight,
        epistat::survival::Cox,
        epistat::survival::CoxphResponse,
        epistat::survival::CoxphWeightit,
        epistat::survival::Csc,
        epistat::survival::FineGray,
        epistat::survival::Flexpar,
        epistat::survival::Frailty,
        epistat::survival::Initiators,
        epistat::survival::Ipcw,
        epistat::survival::LexisRates,
        epistat::survival::LogNormalFrailty,
        epistat::survival::Msreg,
        epistat::survival::PseudoGlm,
        epistat::survival::Rsadd,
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
        epistat::causal::missing_data::ResponseWeighting,
        epistat::did::AttGt,
        epistat::did::DidCc,
        epistat::did::MissingDid,
        epistat::did::TripleDid,
        epistat::did::TwoPeriod,
        epistat::matching::MatchGroups,
        epistat::survival::CloneCensorWeight,
        epistat::survival::Initiators,
        epistat::survival::IptwKm,
    ]
}

/// The reasons of [`EXEMPT`].
const OPTIONS: &str = "options that another specification or a function takes";
const OF_A_FIT: &str = "reads a fit, an event study or counts in place of a table";
const SELECTION: &str = "chooses terms, and the models it fits read the nulls";
const TWO_TABLES: &str = "joins two tables of its own roles";
const NO_PRINTED_ROWS: &str = "a data operation whose rows do not print";

/// The specifications with none of the shapes, each with the reason.
const EXEMPT: &[(&str, &str)] = &[
    ("Aggregation", OF_A_FIT),
    ("Anova", "compares fits, with the table they were fitted to"),
    ("AsOfRule", OPTIONS),
    (
        "BranchAndBound",
        "an exact search with limits of its own, so it takes no `policy`",
    ),
    ("ClassMarks", NO_PRINTED_ROWS),
    ("CumulativeDose", TWO_TABLES),
    ("Elimination", SELECTION),
    ("ExposedOn", "joins exposure periods with a table of days"),
    ("Fisher", OF_A_FIT),
    (
        "FixedBaseline",
        "a panel estimator whose fit is its own and not a `Fitted`",
    ),
    (
        "Impute",
        "its nulls are the cells it fills in, so it takes no `missing`",
    ),
    ("IncomeBefore", TWO_TABLES),
    ("JointPath", OF_A_FIT),
    ("ListedDiagnoses", NO_PRINTED_ROWS),
    ("MScore", OPTIONS),
    ("MoreThuente", OPTIONS),
    ("Msfit", OF_A_FIT),
    ("NuisanceOptions", OPTIONS),
    (
        "Overdispersion",
        "tests a fit, with the table it was fitted to",
    ),
    ("Pretrends", OF_A_FIT),
    ("ProbOptions", OPTIONS),
    ("Probtrans", OF_A_FIT),
    ("PupilYears", NO_PRINTED_ROWS),
    ("RealIncome", NO_PRINTED_ROWS),
    ("ResidentAt", TWO_TABLES),
    ("Rule", OPTIONS),
    ("Sensitivity", OF_A_FIT),
    ("SolveOptions", OPTIONS),
    ("SpellColumns", "the column roles of a second table"),
    ("StayColumns", "the column roles of the records it reads"),
    ("Step", SELECTION),
    (
        "TermScreen",
        "chooses covariates of a panel and returns their names",
    ),
    ("ValidationOptions", OPTIONS),
    ("YearOverlapOptions", OPTIONS),
];

#[test]
fn every_specification_has_a_shape_or_a_reason() {
    let listed: BTreeSet<&str> = [
        estimators(),
        table_readers(),
        data_operations(),
        second_stages(),
        iterative(),
        with_nuisance_models(),
    ]
    .into_iter()
    .flatten()
    .map(|(name, _)| name)
    .collect();
    let exempt: BTreeSet<&str> = EXEMPT.iter().map(|(name, _)| *name).collect();
    assert_eq!(exempt.len(), EXEMPT.len(), "a name is in EXEMPT twice");
    let both: Vec<&&str> = exempt.intersection(&listed).collect();
    assert!(both.is_empty(), "exempt and in a list: {both:?}");
    let written = common::written_specifications();
    let neither: Vec<&String> = written
        .iter()
        .filter(|name| !listed.contains(name.as_str()) && !exempt.contains(name.as_str()))
        .collect();
    assert!(
        neither.is_empty(),
        "no shape and no reason for none: {neither:?}"
    );
    let gone: Vec<&&str> = exempt
        .iter()
        .filter(|name| !written.contains(**name))
        .collect();
    assert!(
        gone.is_empty(),
        "exempt, but no such specification: {gone:?}"
    );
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
fn data_operations_refuse_nulls_rather_than_take_missing() {
    let failures: Vec<&str> = data_operations()
        .into_iter()
        .filter(|(_, setters)| setters.iter().any(|s| s.name == "missing"))
        .map(|(name, _)| name)
        .collect();
    assert!(
        failures.is_empty(),
        "missing on a data operation: {failures:?}"
    );
}

#[test]
fn second_stages_read_rows_through_their_first_stage() {
    let mut failures = Vec::new();
    for (name, setters) in second_stages() {
        if !setters.iter().any(|s| s.name == "model") {
            failures.push(format!("{name}: no model"));
        }
        if setters.iter().any(|s| s.name == "missing") {
            failures.push(format!("{name}: missing of its own"));
        }
    }
    assert!(failures.is_empty(), "second stages: {failures:?}");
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
    for (name, setters) in estimators()
        .into_iter()
        .chain(table_readers())
        .chain(data_operations())
    {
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
    test_result::<epistat::did::att_gt::PretrendWald>();
    test_result::<epistat::inference::pooling::MultiTest>();
    test_result::<epistat::glm::AnovaTest>();
    test_result::<epistat::glm::BrantTest>();
    test_result::<epistat::glm::ParkTest>();
    test_result::<epistat::glm::ClassicParkTest>();
    test_result::<epistat::glm::DispersionTest>();
    test_result::<epistat::glm::wild::WildTest>();
    test_result::<epistat::epi::balance::KsTest>();
    test_result::<epistat::survival::relsurv::NetSurvivalTest>();
}

#[test]
fn curves_are_core_curves() {
    curve::<epistat::core::Curve>();
    curve::<epistat::survival::SurvfitFit>();
    curve::<epistat::survival::AalenJohansenFit>();
    curve::<epistat::survival::AipwSurvivalFit>();
    curve::<epistat::survival::MultistateFit>();
    curve::<epistat::survival::IptwKmFit>();
    curve::<epistat::survival::RsSurvFit>();
    curve::<epistat::survival::SurvexpFit>();
    curve::<epistat::survival::CmpRelFit>();
}

#[test]
fn results_outside_an_estimator_are_fitted() {
    fitted::<epistat::sequences::KMedoidsFit>();
    fitted::<epistat::did::Aggte>();
    fitted::<epistat::matching::EffectEstimates>();
    fitted::<epistat::impute::PooledFit>();
    fitted::<epistat::survival::ApcFit>();
    fitted::<epistat::survival::BrierScore>();
    fitted::<epistat::survival::CalibrationGroups>();
    fitted::<epistat::survival::CscFit>();
    fitted::<epistat::survival::IpcwWeights>();
    fitted::<epistat::survival::MsregFit>();
    fitted::<epistat::survival::ScoreFit>();
    fitted::<epistat::survival::CloneCensorWeightFit>();
    fitted::<epistat::survival::InitiatorsFit>();
    fitted::<epistat::survival::weighting::cox::EstimatedCox>();
    fitted::<epistat::survival::relsurv::ExcessFit>();
}
