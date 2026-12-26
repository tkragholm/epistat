//! The guard of epistat's vocabulary: every specification's setters, read
//! through `Specification::SETTERS`, against one list of names.
//!
//! A setter passes when
//!
//! - its name is in [`CANONICAL`] and its type is one the entry allows;
//! - its name is in [`ALLOWED`], with the reason written there;
//! - its name is the R argument it follows, with dots as underscores; or
//! - its name matches a pattern of [`PATTERNS`] and its type is one the
//!   pattern allows.
//!
//! A name in [`REPLACED`] fails wherever it appears, and so does a name of
//! [`REPLACED_BOOL`] that is a `bool` and a pair of [`REPLACED_IN`] in its
//! specification, each with the name that replaces it. A new setter that is
//! none of these fails, so every new name is a decision written here.
//!
//! [`every_specification_is_checked`] reads the crates' sources for
//! `spec!` and `panel_spec!` invocations and hand-written
//! `Specification` impls, so a specification left out of [`checked`]
//! fails too.
#![cfg(all(feature = "all", feature = "denmark"))]

use std::collections::BTreeSet;
use std::path::Path;

use epistat::core::spec::{Setter, Specification};

/// A canonical name and the types it may have: a type name, or `*Suffix`
/// for any type whose name ends so. An empty list allows any type.
const CANONICAL: &[(&str, &[&str])] = &[
    ("level", &["Level"]),
    ("weights", &["Weights"]),
    ("cluster", &["String"]),
    ("strata", &["String"]),
    ("group", &["String"]),
    ("by", &["String"]),
    ("id", &["String"]),
    ("period", &["String"]),
    ("entry", &["String"]),
    ("time", &["String"]),
    ("event", &["String"]),
    ("outcome", &["String"]),
    ("treatment", &["String"]),
    ("treated", &["String"]),
    ("exposure", &["String"]),
    ("offset", &["String"]),
    ("surv", &[]),
    ("terms", &["Terms"]),
    ("intercept", &[]),
    ("family", &["*Family"]),
    ("link", &["*Link"]),
    ("horizon", &["Horizon", "RmstHorizon"]),
    ("horizons", &["Vec"]),
    ("cause", &["u32"]),
    ("max_iterations", &["usize", "u32"]),
    ("tolerance", &["f64"]),
    ("start", &[]),
    ("seed", &["Seed"]),
    ("bootstrap", &["Bootstrap"]),
    ("missing", &["Missing"]),
    ("policy", &["FitPolicy"]),
    ("nuisance_policy", &["FitPolicy"]),
    ("cells", &["CellFailure"]),
    ("solver", &["Solver"]),
    ("estimand", &["*Estimand"]),
    ("comparison", &[]),
    ("se", &["StandardErrors"]),
    ("vcov", &["Vcov"]),
    ("sandwich", &["SandwichType"]),
    ("propensity_rule", &["PropensityRule"]),
    ("stabilisation", &["Stabilisation"]),
    ("code_order", &["CodeOrder"]),
    ("folds", &["usize", "u32", "CrossFitting", "FoldAssignment"]),
    ("mixing", &["f64"]),
    ("ties", &[]),
    ("influence", &[]),
    ("control_reuse", &["ControlReuse"]),
    ("node_limit", &["u64"]),
    ("time_limit", &["Duration"]),
];

/// Patterns of canonical names: a `prefix*` or `*suffix`, and the types it
/// may have, as in [`CANONICAL`].
const PATTERNS: &[(&str, &[&str])] = &[
    ("*_terms", &["Terms"]),
    ("*_tolerance", &["f64"]),
    ("*_order", &["CodeOrder"]),
    ("*_date", &["String"]),
    ("*_days", &["u32", "u64", "i64", "usize"]),
    ("*_offset", &["String"]),
    ("*_model", &[]),
    ("max_*", &["usize", "u32", "u64"]),
    ("keep_*", &["bool"]),
];

/// Names that a canonical name replaced, and that name.
const REPLACED: &[(&str, &str)] = &[
    ("unit", "id"),
    ("person", "id"),
    ("wave", "period"),
    ("waves", "period"),
    ("stratum", "strata"),
    ("subgroups", "by"),
    ("times", "horizons"),
    ("target", "horizons, or estimand for the population"),
    ("max_iter", "max_iterations"),
    ("toler_chol", "tolerance, or <quantity>_tolerance"),
    ("min_decrease", "tolerance"),
    ("covariates", "terms"),
    ("nominal", "nominal_terms"),
    ("binary_terms", "zero_terms"),
    ("het_covariates", "het_terms"),
    ("events", "event"),
    ("se_fit", "se"),
    ("covariance", "se, or sandwich for the small-sample form"),
    ("heteroskedastic", "vcov"),
    ("robust", "vcov"),
    ("adjustment", "sandwich"),
    ("propensity_bound", "propensity_rule"),
    ("truncation", "propensity_rule"),
    ("propensity_ceiling", "propensity_rule"),
    ("stabilise", "stabilisation"),
    ("nfolds", "folds"),
    ("cross_fitting", "folds"),
    ("alpha", "mixing"),
    ("controls", "control_reuse"),
    (
        "nodes",
        "node_limit, or a name of its own for a count of quadrature nodes",
    ),
    ("sampling_weights", "weights, with Weights::sampling"),
    ("case_weights", "weights"),
    ("propensity_policy", "nuisance_policy"),
    ("strategy", "policy"),
    ("non_convergence", "policy"),
    (
        "refuse_small_never_treated",
        "policy or an acceptance of its own",
    ),
    ("refuse_poor_overlap", "policy or an acceptance of its own"),
    ("id_order", "code_order, or <role>_order"),
    ("clusters", "cluster"),
    ("shares", "bootstrap"),
    ("shifts", "bootstrap"),
    ("inference", "bootstrap"),
    ("control", "comparison"),
    ("standardize", "standardise"),
    ("regularization", "regularisation"),
    ("n_neighbors", "n_neighbours"),
    ("birth", "birth_date"),
    ("death", "death_date"),
    ("emigration", "emigration_date"),
    ("confirm_within", "confirm_within_days"),
    ("max_gap", "max_gap_days"),
    ("fix_scale", "scale"),
    ("entry_inclusive", "an enum such as IndexDay"),
    ("avg_time_periods", "a name without abbreviation"),
];

/// Names that are replaced only as a `bool`, and their replacement.
const REPLACED_BOOL: &[(&str, &str)] = &[
    ("variance", "se: StandardErrors"),
    ("ties", "an enum of tie methods"),
    ("influence", "keep_influence"),
    ("stabilisation", "Stabilisation"),
];

/// Names replaced in one specification only, where the name is canonical
/// elsewhere with another meaning.
const REPLACED_IN: &[(&str, &str, &str)] = &[
    (
        "TripleDid",
        "group",
        "treated: group names a random-effect grouping factor",
    ),
    (
        "ConditionalPoisson",
        "group",
        "strata: the conditioning stratum",
    ),
    ("MatchOutcome", "column", "outcome"),
    ("Survfit", "groups", "strata"),
    ("AalenJohansen", "groups", "strata"),
    ("Multistate", "groups", "strata"),
    (
        "WaldIv",
        "exposure",
        "endogenous, as the other IV specifications",
    ),
    (
        "Mtp",
        "family",
        "a role name such as family_id: family is the GLM family",
    ),
];

/// The reasons of [`ALLOWED`].
const ALGORITHM: &str = "a control of the algorithm, named for what it sets";
const ROLE: &str = "a column role of this method alone";
const CHOICE: &str = "a choice of this method alone, named for what it chooses";
const PART: &str = "a part of a composite method: one of its models or their settings";

/// Names that are neither canonical nor R's, each with its reason.
const ALLOWED: &[(&str, &str)] = &[
    ("absorb", CHOICE),
    ("adapt_during_burn_in", ALGORITHM),
    ("adherence", CHOICE),
    ("age", ROLE),
    ("age_limit", CHOICE),
    ("ages", CHOICE),
    ("aggregation", CHOICE),
    ("alive", CHOICE),
    ("amount", ROLE),
    ("amounts", ROLE),
    ("always_keep", ALGORITHM),
    ("association", CHOICE),
    ("assumption", CHOICE),
    ("assumptions", CHOICE),
    ("at", ROLE),
    (
        "average_time_periods",
        "R's name in DIDmultiplegtDYN, whose abbreviation avg_time_periods is replaced",
    ),
    ("at_level", CHOICE),
    ("available", CHOICE),
    ("base_weights", ROLE),
    ("baseline", CHOICE),
    ("baseline_lags", CHOICE),
    ("basis", CHOICE),
    ("bias_adjust", CHOICE),
    ("bins", CHOICE),
    ("burn_in", ALGORITHM),
    ("c1", ALGORITHM),
    ("c2", ALGORITHM),
    ("calibration", CHOICE),
    ("can_be_case", ROLE),
    ("candidates", CHOICE),
    ("cap", CHOICE),
    ("category", ROLE),
    ("category_levels", CHOICE),
    ("cell_weights", CHOICE),
    ("censored", ROLE),
    ("censoring_strata", ROLE),
    ("centre", ALGORITHM),
    ("change", ROLE),
    ("class_level", ROLE),
    ("clip", CHOICE),
    ("clustering", CHOICE),
    ("code", ROLE),
    ("coefficient_covariance", CHOICE),
    ("coefficients", CHOICE),
    ("columns", ROLE),
    ("common_support", CHOICE),
    ("comparator_until", ROLE),
    ("comparison_cohort", ROLE),
    ("confirm_by", CHOICE),
    ("confounder", ROLE),
    ("constraints", CHOICE),
    ("contact", ROLE),
    ("contraction", ALGORITHM),
    ("controls_per_case", CHOICE),
    ("convergence", ALGORITHM),
    ("correlation", CHOICE),
    ("count", CHOICE),
    ("covariances", CHOICE),
    ("covariate_models", PART),
    ("covariates_at", CHOICE),
    ("criterion", CHOICE),
    ("critical", CHOICE),
    ("crop", CHOICE),
    ("cuts", CHOICE),
    ("date_of_case", CHOICE),
    ("day", ROLE),
    ("day_counts", ROLE),
    ("ddd", ROLE),
    ("decimals", ALGORITHM),
    ("definitions", CHOICE),
    ("destination", CHOICE),
    ("df", CHOICE),
    ("direction", CHOICE),
    ("directions", CHOICE),
    ("dispensings", PART),
    ("distance", CHOICE),
    ("distances", CHOICE),
    ("distribution", CHOICE),
    ("dose", ROLE),
    ("dose_rule", CHOICE),
    ("doubly_robust", CHOICE),
    ("draw", CHOICE),
    ("dvar", CHOICE),
    ("effects", CHOICE),
    ("empty_years", CHOICE),
    ("end", ROLE),
    ("endogenous", ROLE),
    ("entry_day", CHOICE),
    ("estimator", CHOICE),
    ("event_time", ROLE),
    ("event_times", CHOICE),
    ("exit", ROLE),
    ("expansion", ALGORITHM),
    ("expected_survival", ROLE),
    ("family_id", ROLE),
    ("family_random_effects", CHOICE),
    ("first_stage", CHOICE),
    ("first_treated", ROLE),
    ("fitted", ROLE),
    ("fixed_effects", ROLE),
    ("floor", CHOICE),
    ("fluctuation", CHOICE),
    ("fold_rule", CHOICE),
    ("form", CHOICE),
    ("frailty", ROLE),
    ("from", ROLE),
    ("gamma_floor", CHOICE),
    ("gonen_heller", CHOICE),
    ("granularity", CHOICE),
    ("grade", ROLE),
    ("grades", CHOICE),
    ("grid", CHOICE),
    ("group_parameters", CHOICE),
    (
        "groups",
        "Survdiff's factor whose groups the test compares, beside the strata it is stratified \
         by; strata elsewhere",
    ),
    ("hazard", CHOICE),
    ("history", CHOICE),
    ("history_start", ROLE),
    (
        "horizon_index",
        "the interval number of the horizon, R's t0 in survtmle, not a Horizon",
    ),
    ("identification", CHOICE),
    (
        "include_followup_time",
        "how the follow-up time enters the outcome model, R's name in TrialEmulation",
    ),
    ("include", ROLE),
    ("incomplete_history", CHOICE),
    ("index", CHOICE),
    ("index_day", CHOICE),
    ("index_year", ROLE),
    ("initial", CHOICE),
    ("instrument", ROLE),
    ("instruments", ROLE),
    ("interaction", CHOICE),
    ("interactions", CHOICE),
    (
        "intercept_only_when_sparse",
        "a modelling rule of the two-part model for sparse cells, not an acceptance",
    ),
    ("interval", CHOICE),
    ("interventions", CHOICE),
    ("iterations", ALGORITHM),
    ("k", CHOICE),
    ("kappa1", ALGORITHM),
    ("kappa2", ALGORITHM),
    ("key", ROLE),
    ("kind", CHOICE),
    ("kinds", CHOICE),
    ("kroner_per_unit", CHOICE),
    ("lag_days", CHOICE),
    ("lambda", CHOICE),
    ("landmarks", CHOICE),
    ("leap_birthday", CHOICE),
    ("length", ROLE),
    ("levels", CHOICE),
    ("limits", CHOICE),
    ("line_search", ALGORITHM),
    ("log_determinant", ALGORITHM),
    ("lognormal", PART),
    ("lookback", CHOICE),
    (
        "lower",
        "the smallest model of a stepwise search, R's scope$lower",
    ),
    ("mark", ROLE),
    ("matching", ROLE),
    ("mediator", ROLE),
    ("mediator_level", CHOICE),
    ("method", CHOICE),
    ("methods", CHOICE),
    ("min_draws", ALGORITHM),
    ("min_group_treated", CHOICE),
    ("min_level_treated", CHOICE),
    ("min_prevalence", CHOICE),
    ("min_treated", CHOICE),
    ("mix", ROLE),
    ("model", PART),
    ("models", PART),
    ("month", ROLE),
    ("n0", ALGORITHM),
    ("neighbourhood_search", ALGORITHM),
    ("nested_outcome", CHOICE),
    ("nuisance", PART),
    ("null", CHOICE),
    ("null_odds_ratio", CHOICE),
    ("omega", CHOICE),
    ("optimal_subset", CHOICE),
    ("other_people", CHOICE),
    ("outcome_bound", CHOICE),
    ("outcomes", ROLE),
    ("overlap_design", CHOICE),
    ("p_threshold", CHOICE),
    ("packages", ROLE),
    ("paired", ROLE),
    ("partition", ROLE),
    ("pass_seeds", CHOICE),
    ("passes", CHOICE),
    ("pause_end", ROLE),
    ("pause_start", ROLE),
    ("penalty_scaling", CHOICE),
    ("periods", CHOICE),
    ("phase_one", CHOICE),
    ("poor_overlap", CHOICE),
    ("positive_part", CHOICE),
    ("potential", ROLE),
    ("power", CHOICE),
    ("predictions", CHOICE),
    ("predictor", ROLE),
    ("predictors", CHOICE),
    ("present", ROLE),
    ("price_year", CHOICE),
    ("priors", CHOICE),
    ("probabilities", CHOICE),
    ("probability_clip", ALGORITHM),
    ("propensity", ROLE),
    ("propensity_fallback", CHOICE),
    ("proposal", ALGORITHM),
    ("quadrature", CHOICE),
    ("quadrature_nodes", CHOICE),
    ("qualifying", CHOICE),
    ("quantile_search", ALGORITHM),
    ("quantity", ROLE),
    ("query_day", ROLE),
    ("query_key", ROLE),
    ("random_effects", CHOICE),
    ("random_error", CHOICE),
    ("range", CHOICE),
    ("ratio", CHOICE),
    ("reference", CHOICE),
    ("references", CHOICE),
    ("referent", CHOICE),
    ("reflection", ALGORITHM),
    ("regimes", CHOICE),
    ("regularisation", ALGORITHM),
    (
        "repeated_cross_section",
        "the estimator for repeated cross-sections, DrdidRc1 or Legacy",
    ),
    ("replicate_model", PART),
    ("replicate_seeds", ALGORITHM),
    ("require", CHOICE),
    ("resident", CHOICE),
    ("restarts", ALGORITHM),
    ("restriction", CHOICE),
    ("retry", ALGORITHM),
    ("ridge", ALGORITHM),
    ("rows", CHOICE),
    ("rule", CHOICE),
    ("sampled", ROLE),
    ("scale", CHOICE),
    ("scales", ROLE),
    ("scaling", ALGORITHM),
    ("school", ROLE),
    ("school_year", ROLE),
    ("score", ROLE),
    ("screen", CHOICE),
    ("second_cluster", ROLE),
    ("shape", CHOICE),
    ("shrink", ALGORITHM),
    ("simulated", CHOICE),
    ("singletons", CHOICE),
    ("slope", ROLE),
    ("small_never_treated", CHOICE),
    ("spell_id", ROLE),
    ("spells", PART),
    ("stability", CHOICE),
    ("stability_types", CHOICE),
    ("stages", PART),
    ("standardise", ALGORITHM),
    ("standardised_within", ROLE),
    ("states", CHOICE),
    ("statistics", CHOICE),
    ("step", ALGORITHM),
    ("step_halving", ALGORITHM),
    ("step_max", ALGORITHM),
    ("step_min", ALGORITHM),
    ("stock", CHOICE),
    ("stop", ROLE),
    ("strategies", CHOICE),
    (
        "strategy_terms",
        "the terms of each strategy's model of the deviation, a list where *_terms is one Terms",
    ),
    ("subcohort", ROLE),
    ("sum_decimals", ALGORITHM),
    ("support", CHOICE),
    ("survival", CHOICE),
    ("target_weights", CHOICE),
    ("theta_interval", CHOICE),
    ("theta_rule", CHOICE),
    ("tie_break", ROLE),
    ("time_effects", CHOICE),
    ("time_weight", CHOICE),
    ("timefix", CHOICE),
    ("to", ROLE),
    ("transitions", CHOICE),
    ("trials", ROLE),
    ("triggers", ROLE),
    ("truncate", CHOICE),
    ("tweedie", PART),
    ("tweedie_powers", CHOICE),
    ("two_part", PART),
    ("two_part_elastic_net", PART),
    ("typical_refill", ROLE),
    ("unbalanced", CHOICE),
    ("undated", CHOICE),
    ("upper_ddd_per_day", CHOICE),
    (
        "variance",
        "the variance estimator of this method, whose choices are not Vcov's",
    ),
    ("variance_interval", CHOICE),
    ("violation", CHOICE),
    (
        "visit_order",
        "the order in which chained equations visit the columns, not a code order",
    ),
    (
        "weight_truncation",
        "the quantile truncation of the weights, as ipwtm's trunc, which is not a rule on the propensities",
    ),
    ("windows", CHOICE),
    ("within", ROLE),
    ("year", ROLE),
    ("years_before", CHOICE),
];

/// A specification's name and setters.
struct Checked {
    name: &'static str,
    setters: &'static [Setter],
}

fn spec<S: Specification>() -> Checked {
    let full = std::any::type_name::<S>();
    let head = full.split('<').next().unwrap_or(full);
    Checked {
        name: head.rsplit("::").next().unwrap_or(head),
        setters: S::SETTERS,
    }
}

macro_rules! specifications {
    ($($path:ty),* $(,)?) => {
        vec![$(spec::<$path>()),*]
    };
}

/// Every public specification of the workspace.
fn checked() -> Vec<Checked> {
    specifications![
        // causal
        epistat::causal::Aipw,
        epistat::causal::AndersonRubin,
        epistat::causal::Cbps,
        epistat::causal::Clr,
        epistat::causal::CrossFit,
        epistat::causal::EntropyBalance,
        epistat::causal::GEstimation,
        epistat::causal::Gcomputation,
        epistat::causal::Gps,
        epistat::causal::GpsOutcome,
        epistat::causal::Ipw,
        epistat::causal::MediateInterventional,
        epistat::causal::MediateRegression,
        epistat::causal::MediateWeighting,
        epistat::causal::MsmOutcome,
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
        // did
        epistat::did::Aggregation,
        epistat::did::AttGt,
        epistat::did::Bacon,
        epistat::did::ContDid,
        epistat::did::Dcdh,
        epistat::did::DidCc,
        epistat::did::Etwfe,
        epistat::did::FixedBaseline,
        epistat::did::Imputation,
        epistat::did::MissingDid,
        epistat::did::Sunab,
        epistat::did::SynthDid,
        epistat::did::TermScreen,
        epistat::did::TripleDid,
        epistat::did::Twfe,
        epistat::did::TwoByTwo,
        epistat::did::TwoPeriod,
        epistat::did::TwoStage,
        epistat::did::two_period::NuisanceOptions,
        // epi
        epistat::epi::balance::BalanceTable,
        epistat::epi::balance::KolmogorovSmirnov,
        epistat::epi::bias::ProbOptions,
        epistat::epi::exact_logistic::ExactLogistic,
        epistat::epi::excess_contrast::ExcessContrast,
        epistat::epi::fisher::Fisher,
        epistat::epi::decomposition::KitagawaContrast,
        epistat::epi::rosenbaum::MScore,
        epistat::epi::standardisation::StandardisedExcess,
        // glm
        epistat::glm::Anova,
        epistat::glm::BetweenWithin,
        epistat::glm::Brant,
        epistat::glm::ClassicPark,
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
        epistat::glm::Overdispersion,
        epistat::glm::Park,
        epistat::glm::Propensity,
        epistat::glm::QuantReg,
        epistat::glm::RiskRegression,
        epistat::glm::Within,
        epistat::glm::ZeroInfl,
        epistat::glm::firth::Firth,
        epistat::glm::stepwise::Elimination,
        epistat::glm::stepwise::Step,
        // honestdid
        epistat::honestdid::JointPath,
        epistat::honestdid::Pretrends,
        epistat::honestdid::Sensitivity,
        // impute
        epistat::impute::Impute,
        // inference
        epistat::inference::bootstrap::arms::ArmContrast,
        epistat::inference::bootstrap::arms::TwoPartContrast,
        // linalg
        epistat::linalg::SolveOptions,
        // matching
        epistat::matching::MatchGroups,
        epistat::matching::abadie_imbens::AbadieImbens,
        epistat::matching::MatchOutcome,
        epistat::matching::RiskSet,
        epistat::matching::risk_set::SpellColumns,
        // mixed
        epistat::mixed::Glmm,
        epistat::mixed::Lmm,
        // optim
        epistat::optim::Bfgs,
        epistat::optim::Bisection,
        epistat::optim::BranchAndBound,
        epistat::optim::Brent,
        epistat::optim::FrankWolfe,
        epistat::optim::Itp,
        epistat::optim::MoreThuente,
        epistat::optim::NelderMead,
        // register
        epistat::register::Age,
        epistat::register::AsOf,
        epistat::register::Cases,
        epistat::register::Comorbidity,
        epistat::register::CumulativeDose,
        epistat::register::ExposedOn,
        epistat::register::ExposurePeriods,
        epistat::register::Lexis,
        epistat::register::MergeSpans,
        epistat::register::Pre2dup,
        epistat::register::ResidentAt,
        epistat::register::income::IncomeBefore,
        epistat::register::income::RealIncome,
        epistat::register::phenotype::severe_chronic_disease::ListedDiagnoses,
        epistat::register::school::ClassMarks,
        epistat::register::school::PupilYears,
        epistat::register::YearOverlaps,
        epistat::register::YearsOfLife,
        epistat::register::asof::AsOfRule,
        epistat::register::events::Rule,
        epistat::register::person_time::YearOverlapOptions,
        epistat::register::wtd::Wtd,
        // semicontinuous
        epistat::semicontinuous::LogNormal,
        epistat::semicontinuous::Tweedie,
        epistat::semicontinuous::TwoPart,
        epistat::semicontinuous::compare::Compare,
        epistat::semicontinuous::compare::CrossValidate,
        epistat::semicontinuous::contrast::CostContrast,
        epistat::semicontinuous::mtp::Mtp,
        // sequences
        epistat::sequences::KMedoids,
        epistat::sequences::ValidationOptions,
        // stats
        epistat::stats::TTest,
        // survival
        epistat::survival::AalenJohansen,
        epistat::survival::AipwSurvival,
        epistat::survival::ArmIncidence,
        epistat::survival::Apc,
        epistat::survival::Brier,
        epistat::survival::Calibration,
        epistat::survival::CaseCohort,
        epistat::survival::CaseMixContrast,
        epistat::survival::aalen_johansen::StratumWeightContrast,
        epistat::survival::Clogit,
        epistat::survival::CloneCensorWeight,
        epistat::survival::CmpRel,
        epistat::survival::Concordance,
        epistat::survival::Condense,
        epistat::survival::Cox,
        epistat::survival::CoxphResponse,
        epistat::survival::CoxphWeightit,
        epistat::survival::Crossover,
        epistat::survival::Csc,
        epistat::survival::FineGray,
        epistat::survival::Flexpar,
        epistat::survival::Frailty,
        epistat::survival::Informative,
        epistat::survival::Initiators,
        epistat::survival::Ipcw,
        epistat::survival::IptwKm,
        epistat::survival::Ipwtm,
        epistat::survival::LexisRates,
        epistat::survival::LogNormalFrailty,
        epistat::survival::Markov,
        epistat::survival::Msfit,
        epistat::survival::Msreg,
        epistat::survival::Multistate,
        epistat::survival::multistate::StayColumns,
        epistat::survival::Ncc,
        epistat::survival::Probtrans,
        epistat::survival::Pseudo,
        epistat::survival::PseudoGlm,
        epistat::survival::Pyears,
        epistat::survival::Rmst,
        epistat::survival::Royston,
        epistat::survival::RsDiff,
        epistat::survival::RsSurv,
        epistat::survival::Rsadd,
        epistat::survival::Rttright,
        epistat::survival::Sccs,
        epistat::survival::Score,
        epistat::survival::SplitTimes,
        epistat::survival::Standardise,
        epistat::survival::Surv2,
        epistat::survival::Survcheck,
        epistat::survival::Survdiff,
        epistat::survival::Survexp,
        epistat::survival::Survfit,
        epistat::survival::Survreg,
        epistat::survival::Tmerge,
    ]
}

/// The type names a canonical entry allows contain `ty`.
fn type_allowed(allowed: &[&str], ty: &str) -> bool {
    allowed.is_empty()
        || allowed.iter().any(|a| match a.strip_prefix('*') {
            Some(suffix) => ty.ends_with(suffix),
            None => *a == ty,
        })
}

fn pattern_matches(pattern: &str, name: &str) -> bool {
    if let Some(suffix) = pattern.strip_prefix('*') {
        name.len() > suffix.len() && name.ends_with(suffix)
    } else if let Some(prefix) = pattern.strip_suffix('*') {
        name.len() > prefix.len() && name.starts_with(prefix)
    } else {
        pattern == name
    }
}

fn follows_r(setter: &Setter) -> bool {
    setter
        .r
        .is_some_and(|r| r.to_ascii_lowercase().replace('.', "_") == setter.name)
}

/// Why `setter` of `spec` is not in the vocabulary, or `None` when it is.
fn verdict(spec: &str, setter: &Setter) -> Option<String> {
    let name = setter.name;
    let ty = setter.type_name();
    if let Some((_, by)) = REPLACED.iter().find(|(n, _)| *n == name) {
        return Some(format!("{name} is replaced by {by}"));
    }
    if ty == "bool"
        && let Some((_, by)) = REPLACED_BOOL.iter().find(|(n, _)| *n == name)
    {
        return Some(format!("{name}: bool is replaced by {by}"));
    }
    if let Some((_, _, by)) = REPLACED_IN
        .iter()
        .find(|(s, n, _)| *s == spec && *n == name)
    {
        return Some(format!("{name} is replaced here by {by}"));
    }
    if let Some((_, types)) = CANONICAL.iter().find(|(n, _)| *n == name) {
        return (!type_allowed(types, ty)).then(|| {
            format!(
                "{name} is canonical with type {}, not {}",
                types.join(" or "),
                setter.ty
            )
        });
    }
    if ALLOWED.iter().any(|(n, _)| *n == name) || follows_r(setter) {
        return None;
    }
    if let Some((pattern, types)) = PATTERNS.iter().find(|(p, _)| pattern_matches(p, name)) {
        return (!type_allowed(types, ty)).then(|| {
            format!(
                "{name} matches {pattern}, whose type is {}, not {}",
                types.join(" or "),
                setter.ty
            )
        });
    }
    Some(format!(
        "{name} is not in the vocabulary: use a canonical name or add it to ALLOWED with its reason"
    ))
}

#[test]
fn every_setter_is_in_the_vocabulary() {
    let mut failures = Vec::new();
    for spec in checked() {
        for setter in spec.setters {
            if let Some(why) = verdict(spec.name, setter) {
                failures.push(format!("{}.{}: {why}", spec.name, setter.name));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} setters off the vocabulary:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn every_allowed_name_is_used_and_listed_once() {
    let used: BTreeSet<&str> = checked()
        .iter()
        .flat_map(|spec| spec.setters.iter().map(|s| s.name))
        .collect();
    let mut seen = BTreeSet::new();
    for (name, _) in ALLOWED {
        assert!(seen.insert(*name), "{name} is in ALLOWED twice");
        assert!(
            used.contains(name),
            "{name} is in ALLOWED but no specification has it"
        );
        assert!(
            !CANONICAL.iter().any(|(n, _)| n == name) && !REPLACED.iter().any(|(n, _)| n == name),
            "{name} is in ALLOWED and in CANONICAL or REPLACED"
        );
    }
}

#[test]
fn every_specification_is_checked() {
    let listed: BTreeSet<&str> = checked().iter().map(|spec| spec.name).collect();
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut found = BTreeSet::new();
    for entry in std::fs::read_dir(&crates).expect("the crates folder") {
        let dir = entry.expect("a folder entry").path();
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
        // core's only specifications are the examples of its documentation.
        if !name.starts_with("epistat-") || name == "epistat-core" {
            continue;
        }
        collect_specifications(&dir.join("src"), &mut found);
    }
    let missing: Vec<&String> = found
        .iter()
        .filter(|name| !listed.contains(name.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "specifications the guard does not check: {missing:?}"
    );
}

/// The names of the public specifications written under `dir`: by `spec!`
/// or `panel_spec!`, or by hand with `impl Specification for`. Comment
/// lines are skipped, so documentation examples do not count.
fn collect_specifications(dir: &Path, found: &mut BTreeSet<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries {
        let path = entry.expect("a folder entry").path();
        if path.is_dir() {
            collect_specifications(&path, found);
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        let source = std::fs::read_to_string(&path).expect("a source file");
        let code: Vec<&str> = source
            .lines()
            .map(str::trim_start)
            .filter(|line| !line.starts_with("//"))
            .collect();
        let mut in_spec = false;
        for line in &code {
            if line.contains("spec! {") && !line.contains("macro_rules!") {
                in_spec = true;
            }
            if in_spec && let Some(rest) = line.strip_prefix("pub struct ") {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                // A macro's `pub struct $name` gives no name.
                if !name.is_empty() {
                    found.insert(name);
                }
                in_spec = false;
            }
            if in_spec && line.starts_with("pub(") {
                in_spec = false;
            }
            if let Some(at) = line.find("Specification for ") {
                let rest = &line[at + "Specification for ".len()..];
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() && !name.starts_with('$') {
                    found.insert(name);
                }
            }
        }
    }
}
