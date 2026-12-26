//! The names of the workspace: every public specification with the R
//! function it follows, every error code, and the names the crates export
//! from their roots.
//!
//! `vocabulary.rs` checks the setters of the specifications and that its
//! list holds every one of them; `shapes.rs` checks what each kind of
//! specification takes and returns. This file checks the names around them.
#![cfg(all(feature = "all", feature = "denmark"))]
#![deny(ambiguous_glob_reexports)]

use std::collections::BTreeSet;

use epistat::core::spec::Specification;
use epistat::core::{Concept, ErrorKind};

/// A public specification, by its path under the umbrella, and the R
/// function it follows, if any.
struct Listed {
    path: String,
    r: Option<&'static str>,
}

fn listed<S: Specification>(path: &str, r: Option<&'static str>) -> Listed {
    // The type must be a specification; its setters are vocabulary.rs's.
    let _ = S::SETTERS;
    Listed {
        path: path
            .replace(' ', "")
            .trim_start_matches("epistat::")
            .to_owned(),
        r,
    }
}

macro_rules! specifications {
    ($($path:ty => $r:expr),* $(,)?) => {
        vec![$(listed::<$path>(stringify!($path), $r)),*]
    };
}

/// Every public specification and the R function it follows. `None` for a
/// method of epistat's own, an options value or a register rule with no R
/// function behind it.
fn specifications() -> Vec<Listed> {
    specifications![
        // causal
        epistat::causal::Aipw => Some("riskRegression::ate"),
        epistat::causal::AndersonRubin => Some("ivmodel::AR.test"),
        epistat::causal::Cbps => Some("CBPS::CBPS"),
        epistat::causal::Clr => Some("ivmodel::CLR"),
        epistat::causal::CrossFit => None,
        epistat::causal::EntropyBalance => Some("WeightIt::weightit"),
        epistat::causal::GEstimation => Some("DTRreg::DTRreg"),
        epistat::causal::Gcomputation => Some("stdReg::stdGlm"),
        epistat::causal::Gps => Some("WeightIt::weightit"),
        epistat::causal::GpsOutcome => Some("WeightIt::glm_weightit"),
        epistat::causal::Ipw => Some("WeightIt::weightit"),
        epistat::causal::MediateInterventional => Some("CMAverse::cmest"),
        epistat::causal::MediateRegression => Some("regmedint::regmedint"),
        epistat::causal::MediateWeighting => Some("CMAverse::cmest"),
        epistat::causal::MsmOutcome => Some("WeightIt::weightitMSM"),
        epistat::causal::MsmWeights => Some("ipw::ipwtm"),
        epistat::causal::Tmle => Some("tmle::tmle"),
        epistat::causal::TmleSurvival => Some("survtmle::survtmle"),
        epistat::causal::Tsri => None,
        epistat::causal::TwoSls => Some("AER::ivreg"),
        epistat::causal::WaldIv => Some("AER::ivreg"),
        epistat::causal::gformula::GFormula => Some("gfoRmula::gformula"),
        epistat::causal::missing_data::ResponseWeighting => None,
        epistat::causal::positivity::EmptyCells => Some("table"),
        epistat::causal::positivity::PropensityOverlap => None,

        // did
        epistat::did::Aggregation => Some("did::aggte"),
        epistat::did::AttGt => Some("did::att_gt"),
        epistat::did::Bacon => Some("bacondecomp::bacon"),
        epistat::did::ContDid => Some("contdid::cont_did"),
        epistat::did::Dcdh => Some("DIDmultiplegtDYN::did_multiplegt_dyn"),
        epistat::did::DidCc => None,
        epistat::did::Etwfe => Some("etwfe::etwfe"),
        epistat::did::Imputation => Some("didimputation::did_imputation"),
        epistat::did::MissingDid => None,
        epistat::did::Sunab => Some("fixest::sunab"),
        epistat::did::SynthDid => Some("synthdid::synthdid_estimate"),
        epistat::did::TripleDid => Some("triplediff::ddd"),
        epistat::did::Twfe => Some("fixest::feols"),
        epistat::did::TwoByTwo => None,
        epistat::did::TwoPeriod => Some("DRDID::drdid_panel"),
        epistat::did::TwoStage => Some("did2s::did2s"),
        epistat::did::two_period::NuisanceOptions => None,

        // epi
        epistat::epi::balance::BalanceTable => Some("cobalt::bal.tab"),
        epistat::epi::balance::KolmogorovSmirnov => Some("ks.test"),
        epistat::epi::bias::ProbOptions => None,
        epistat::epi::exact_logistic::ExactLogistic => None,
        epistat::epi::excess_contrast::ExcessContrast => None,
        epistat::epi::fisher::Fisher => Some("fisher.test"),
        epistat::epi::decomposition::KitagawaContrast => None,
        epistat::epi::rosenbaum::MScore => None,
        epistat::epi::standardisation::StandardisedExcess => None,

        // glm
        epistat::glm::Anova => Some("anova"),
        epistat::glm::BetweenWithin => None,
        epistat::glm::Brant => Some("brant::brant"),
        epistat::glm::ClassicPark => None,
        epistat::glm::ConditionalPoisson => Some("gnm::gnm"),
        epistat::glm::ElasticNet => Some("glmnet::glmnet"),
        epistat::glm::Feols => Some("fixest::feols"),
        epistat::glm::Gee => Some("geepack::geeglm"),
        epistat::glm::Glm => Some("glm"),
        epistat::glm::Hurdle => Some("pscl::hurdle"),
        epistat::glm::LogBinomial => Some("glm"),
        epistat::glm::Multinom => Some("nnet::multinom"),
        epistat::glm::NegBin => Some("MASS::glm.nb"),
        epistat::glm::Ordinal => Some("MASS::polr"),
        epistat::glm::Overdispersion => Some("AER::dispersiontest"),
        epistat::glm::Park => None,
        epistat::glm::Propensity => None,
        epistat::glm::QuantReg => Some("quantreg::rq"),
        epistat::glm::RiskRegression => None,
        epistat::glm::Within => None,
        epistat::glm::ZeroInfl => Some("pscl::zeroinfl"),
        epistat::glm::firth::Firth => Some("logistf::logistf"),
        epistat::glm::stepwise::Elimination => None,
        epistat::glm::stepwise::Step => Some("step"),

        // honestdid
        epistat::honestdid::JointPath => None,
        epistat::honestdid::Pretrends => Some("pretrends::pretrends"),
        epistat::honestdid::Sensitivity => Some("HonestDiD::createSensitivityResults"),

        // impute
        epistat::impute::Impute => Some("mice::mice"),

        // linalg
        epistat::linalg::SolveOptions => None,

        // matching
        epistat::matching::MatchGroups => Some("matchit"),
        epistat::matching::abadie_imbens::AbadieImbens => Some("Matching::Match"),
        epistat::matching::MatchOutcome => Some("marginaleffects::avg_comparisons"),
        epistat::matching::RiskSet => Some("Epi::ccwc"),
        epistat::matching::risk_set::SpellColumns => None,

        // mixed
        epistat::mixed::Glmm => Some("lme4::glmer"),
        epistat::mixed::Lmm => Some("lme4::lmer"),

        // optim
        epistat::optim::Bfgs => Some("optim"),
        epistat::optim::Bisection => None,
        epistat::optim::BranchAndBound => None,
        epistat::optim::Brent => Some("optimize"),
        epistat::optim::FrankWolfe => None,
        epistat::optim::Itp => Some("uniroot"),
        epistat::optim::MoreThuente => None,
        epistat::optim::NelderMead => Some("optim"),

        // register
        epistat::register::Age => None,
        epistat::register::AsOf => None,
        epistat::register::Cases => None,
        epistat::register::Comorbidity => None,
        epistat::register::CumulativeDose => None,
        epistat::register::ExposedOn => None,
        epistat::register::ExposurePeriods => Some("AdhereR::compute.treatment.episodes"),
        epistat::register::Lexis => Some("Epi::splitLexis"),
        epistat::register::MergeSpans => None,
        epistat::register::Pre2dup => None,
        epistat::register::ResidentAt => None,
        epistat::register::income::IncomeBefore => None,
        epistat::register::income::RealIncome => None,
        epistat::register::phenotype::severe_chronic_disease::ListedDiagnoses => None,
        epistat::register::school::ClassMarks => None,
        epistat::register::school::PupilYears => None,
        epistat::register::YearOverlaps => None,
        epistat::register::YearsOfLife => None,
        epistat::register::asof::AsOfRule => None,
        epistat::register::events::Rule => None,
        epistat::register::person_time::YearOverlapOptions => None,
        epistat::register::wtd::Wtd => None,

        // semicontinuous
        epistat::semicontinuous::LogNormal => Some("lm"),
        epistat::semicontinuous::Tweedie => Some("glm"),
        epistat::semicontinuous::TwoPart => Some("glm"),
        epistat::semicontinuous::compare::Compare => None,
        epistat::semicontinuous::compare::CrossValidate => None,
        epistat::semicontinuous::contrast::CostContrast => None,
        epistat::semicontinuous::mtp::Mtp => Some("brms::brm"),

        // sequences
        epistat::sequences::KMedoids => Some("WeightedCluster::wcKMedoids"),
        epistat::sequences::ValidationOptions => None,

        // stats
        epistat::stats::TTest => Some("t.test"),

        // survival
        epistat::survival::AalenJohansen => Some("survfit"),
        epistat::survival::AipwSurvival => Some("riskRegression::ate"),
        epistat::survival::ArmIncidence => None,
        epistat::survival::Apc => Some("Epi::apc.fit"),
        epistat::survival::Brier => Some("riskRegression::Score"),
        epistat::survival::Calibration => Some("riskRegression::Score"),
        epistat::survival::CaseCohort => Some("cch"),
        epistat::survival::CaseMixContrast => None,
        epistat::survival::aalen_johansen::StratumWeightContrast => None,
        epistat::survival::Clogit => Some("clogit"),
        epistat::survival::CloneCensorWeight => None,
        epistat::survival::CmpRel => Some("relsurv::cmp.rel"),
        epistat::survival::Concordance => Some("concordance"),
        epistat::survival::Condense => Some("survcondense"),
        epistat::survival::Cox => Some("coxph"),
        epistat::survival::CoxphResponse => None,
        epistat::survival::CoxphWeightit => Some("WeightIt::coxph_weightit"),
        epistat::survival::Crossover => None,
        epistat::survival::Csc => Some("riskRegression::CSC"),
        epistat::survival::FineGray => Some("cmprsk::crr"),
        epistat::survival::Flexpar => Some("rstpm2::stpm2"),
        epistat::survival::Frailty => Some("coxph"),
        epistat::survival::Informative => None,
        epistat::survival::Initiators => Some("TrialEmulation::initiators"),
        epistat::survival::Ipcw => Some("riskRegression::ipcw"),
        epistat::survival::IptwKm => Some("adjustedCurves::adjustedsurv"),
        epistat::survival::Ipwtm => Some("ipw::ipwtm"),
        epistat::survival::LexisRates => Some("Epi::glm.Lexis"),
        epistat::survival::LogNormalFrailty => Some("coxme::coxme"),
        epistat::survival::Markov => None,
        epistat::survival::Msfit => Some("mstate::msfit"),
        epistat::survival::Msreg => Some("coxph"),
        epistat::survival::Multistate => Some("survfit"),
        epistat::survival::multistate::StayColumns => None,
        epistat::survival::Ncc => Some("multipleNCC::wpl"),
        epistat::survival::Probtrans => Some("mstate::probtrans"),
        epistat::survival::Pseudo => Some("pseudo"),
        epistat::survival::PseudoGlm => None,
        epistat::survival::Pyears => Some("pyears"),
        epistat::survival::Rmst => Some("survRM2::rmst2"),
        epistat::survival::Royston => Some("royston"),
        epistat::survival::RsDiff => Some("relsurv::rs.diff"),
        epistat::survival::RsSurv => Some("relsurv::rs.surv"),
        epistat::survival::Rsadd => Some("relsurv::rsadd"),
        epistat::survival::Rttright => Some("rttright"),
        epistat::survival::Sccs => Some("SCCS::standardsccs"),
        epistat::survival::Score => Some("riskRegression::Score"),
        epistat::survival::SplitTimes => Some("survSplit"),
        epistat::survival::Standardise => Some("riskRegression::ate"),
        epistat::survival::Surv2 => Some("Surv2"),
        epistat::survival::Survcheck => Some("survcheck"),
        epistat::survival::Survdiff => Some("survdiff"),
        epistat::survival::Survexp => Some("survexp"),
        epistat::survival::Survfit => Some("survfit"),
        epistat::survival::Survreg => Some("survreg"),
        epistat::survival::Tmerge => Some("tmerge"),
    ]
}

/// The rows of the umbrella's table from R: the R function and the
/// specifications on each.
fn table_from_r() -> Vec<(String, Vec<String>)> {
    let source = include_str!("../src/lib.rs");
    let mut rows = Vec::new();
    let mut inside = false;
    for line in source.lines() {
        if line == "//! # From R" {
            inside = true;
            continue;
        }
        if inside && line.starts_with("//! #") {
            break;
        }
        let Some(row) = line.strip_prefix("//! | `") else {
            continue;
        };
        if !inside {
            continue;
        }
        let (r, rest) = row.split_once("` | ").expect("a row of two cells");
        let specs = rest
            .trim_end_matches(" |")
            .split(", ")
            .map(|cell| cell.trim_matches('`').to_owned())
            .collect();
        rows.push((r.to_owned(), specs));
    }
    rows
}

#[test]
fn every_specification_has_its_own_name() {
    let list = specifications();
    let mut names = BTreeSet::new();
    let repeated: Vec<&str> = list
        .iter()
        .map(|spec| spec.path.rsplit("::").next().unwrap_or(&spec.path))
        .filter(|name| !names.insert(*name))
        .collect();
    assert!(
        repeated.is_empty(),
        "names of two specifications: {repeated:?}"
    );
}

#[test]
fn the_table_from_r_names_every_r_function_on_the_list() {
    let rows = table_from_r();
    assert!(!rows.is_empty(), "the umbrella has a table from R");
    let in_table: BTreeSet<(String, String)> = rows
        .iter()
        .flat_map(|(r, specs)| specs.iter().map(move |spec| (r.clone(), spec.clone())))
        .collect();
    let on_list: BTreeSet<(String, String)> = specifications()
        .into_iter()
        .filter_map(|spec| spec.r.map(|r| (r.to_owned(), spec.path)))
        .collect();
    let not_in_table: Vec<_> = on_list.difference(&in_table).collect();
    let not_on_list: Vec<_> = in_table.difference(&on_list).collect();
    assert!(
        not_in_table.is_empty(),
        "R functions the table from R leaves out: {not_in_table:?}"
    );
    assert!(
        not_on_list.is_empty(),
        "rows of the table from R that the list does not have: {not_on_list:?}"
    );
}

/// Every error code, with its kind.
const CODES: [(&str, ErrorKind); 23] = [
    ("input.length", ErrorKind::Input),
    ("input.empty", ErrorKind::Input),
    ("input.missing", ErrorKind::Input),
    ("input.not_finite", ErrorKind::Input),
    ("input.domain", ErrorKind::Input),
    ("input.unsorted", ErrorKind::Input),
    ("input.duplicate", ErrorKind::Input),
    ("input.not_constant", ErrorKind::Input),
    ("input.no_column", ErrorKind::Input),
    ("input.column_kind", ErrorKind::Input),
    ("input.role", ErrorKind::Input),
    ("fit.not_converged", ErrorKind::Refused),
    ("fit.separation", ErrorKind::Refused),
    ("fit.cells_failed", ErrorKind::Refused),
    ("fit.almost_solved", ErrorKind::Refused),
    ("fit.limit_reached", ErrorKind::Refused),
    ("fit.off_table", ErrorKind::Refused),
    ("fit.undefined", ErrorKind::Undefined),
    ("fit.singular", ErrorKind::Numerical),
    ("fit.infeasible", ErrorKind::Numerical),
    ("fit.numerical", ErrorKind::Numerical),
    ("unsupported.option", ErrorKind::Unsupported),
    ("unsupported.combination", ErrorKind::Unsupported),
];

#[test]
fn every_concept_has_one_code_and_kind() {
    let codes: Vec<(&str, ErrorKind)> = Concept::ALL
        .iter()
        .map(|concept| (concept.as_str(), concept.kind()))
        .collect();
    assert_eq!(codes, CODES, "a code was added, removed or changed");
    for concept in Concept::ALL {
        let code = concept.as_str();
        assert_eq!(code.parse::<Concept>().ok(), Some(concept), "{code}");
        assert_eq!(concept.to_string(), code);
        let (area, name) = code.split_once('.').expect("an area and a name");
        assert!(
            ["input", "fit", "unsupported"].contains(&area),
            "{code}: an area of its own"
        );
        assert!(
            name.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
            "{code}: a name in snake case"
        );
    }
}

/// The roots of every crate in one module. Two crates that export one name
/// for different items make the glob imports ambiguous, which
/// `ambiguous_glob_reexports` turns into an error, so this file does not
/// compile. The same item through two crates is not ambiguous. The names
/// below are written out and so shadow the globs: every crate's own `Error`
/// and `Result`, and the modules several crates have, which a program
/// reaches by path and never imports together.
pub mod roots {
    pub use epistat::arrow::*;
    pub use epistat::causal::*;
    pub use epistat::core::*;
    pub use epistat::did::*;
    pub use epistat::epi::*;
    #[cfg(feature = "frame")]
    pub use epistat::frame::*;
    pub use epistat::glm::*;
    pub use epistat::honestdid::*;
    pub use epistat::impute::*;
    pub use epistat::inference::*;
    pub use epistat::linalg::*;
    pub use epistat::matching::*;
    pub use epistat::mixed::*;
    pub use epistat::optim::*;
    pub use epistat::register::*;
    pub use epistat::rng::*;
    pub use epistat::semicontinuous::*;
    pub use epistat::sequences::*;
    pub use epistat::stats::*;
    pub use epistat::survival::*;

    pub use epistat::Error;
    pub use std::result::Result;

    pub mod aipw {}
    pub mod bootstrap {}
    pub mod codes {}
    pub mod counterfactual {}
    pub mod curve {}
    pub mod diagnostics {}
    pub mod engine {}
    pub mod expr {}
    pub mod files {}
    pub mod imputation {}
    pub mod lexis {}
    pub mod prelude {}
    pub mod propensity {}
    pub mod tidy {}
}

#[test]
fn no_two_crates_export_one_name_for_different_items() {
    // The check is the compilation of `roots`; one name read through it
    // keeps the module in use.
    let none: Option<roots::Concept> = None;
    assert!(none.is_none());
}
