//! The errors of the crate.
//!
//! [`Error`] is the error of the data views and of the estimators that take
//! them. A [`StaggeredPanel`] that does not build returns [`Error::Input`]
//! with the shared [`InputError`], as every epistat crate reports invalid
//! input. The other variants say why accepted data do not support an
//! estimate, which option cannot be used with them, or which lower step
//! failed, with that crate's error as the source. [`Classify`] gives a
//! binding the concept and the crate that raised it.
//!
//! [`StaggeredPanel`]: crate::engine::StaggeredPanel

use std::fmt;

use epistat_core::{
    Classify, CoefficientError, Concept, FitError, InputError, Refusal, SkippedCell, WeightKind,
};

/// Why the input of an estimator could not be used.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// A column of the wrong length, a value that is not finite, a negative
    /// weight, rows out of order, or a unit-level column that changes within
    /// a unit.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `input.empty`: no row carries a treatment indicator, so the
    /// regression has no treatment term.
    #[error("no row carries a treatment indicator")]
    NoTreatment,
    /// `input.empty`: never-treated comparators were asked for and no
    /// unit is never treated, before or after `did`'s pre-processing.
    #[error("no unit is never treated in the panel")]
    NoNeverTreated,
    /// `input.domain`: the periods span more than $2^{32}$ values, or a period
    /// relative to treatment does not fit in 64 bits.
    #[error("the periods span more than 2^32 values")]
    Periods,
    /// `input.domain`: the bins of an event study are empty, leave out the
    /// reference period, or have a width that is not positive.
    #[error("the bins need lo <= hi, the reference inside them, or a positive width")]
    Bins,
    /// `input.domain`: a requested horizon is negative.
    #[error("horizon {0} is negative")]
    Horizon(i64),
    /// `input.domain`: a requested pre-trend period is not negative.
    #[error("pre-trend period {0} is not negative")]
    Pretrend(i64),
    /// `input.domain`: a requested reference period is not negative.
    #[error("reference period {0} is not negative")]
    Reference(i64),
    /// `input.domain`: a column of target weights is not zero on an
    /// untreated row.
    #[error("target weight column {column} is not zero on the untreated row {row}")]
    TargetOnUntreated {
        /// The column.
        column: usize,
        /// The row.
        row: usize,
    },
    /// `input.domain`: some unit lacks a period where the method needs a
    /// balanced panel.
    #[error("the panel is not balanced")]
    Unbalanced,
    /// `input.domain`: fewer than two timing groups.
    #[error("the decomposition needs at least two timing groups")]
    Groups,
    /// `unsupported.option`: the estimator does not do what the options or the
    /// data ask for, such as prior weights in the Goodman-Bacon decomposition.
    #[error("not available: {what}")]
    Unsupported {
        /// What was asked for.
        what: &'static str,
    },
    /// `unsupported.option`: weights of a kind the estimator does not
    /// take, such as frequency weights where the method's variance treats
    /// them as sampling weights.
    #[error("{method} takes {} weights, and the weights given are {}", kind_name(*accepted), kind_name(*found))]
    WeightKind {
        /// The estimator.
        method: &'static str,
        /// The kind the estimator takes.
        accepted: WeightKind,
        /// The kind given.
        found: WeightKind,
    },
    /// `fit.undefined`: no ATT(g,t) cell could be estimated. `failed` holds
    /// each cell that was attempted, with why it failed; it is empty when
    /// the pre-processing left no cell to attempt.
    #[error("no ATT(g,t) cell could be estimated{}", failed_cells(failed))]
    NoEstimableCells {
        /// The cells attempted, keyed `cohort(g):period(t)`, and the
        /// baseline pairs of efficient cells, keyed
        /// `cohort(g):period(t):base(b)`, each with its failure.
        failed: Vec<SkippedCell>,
    },
    /// `input.domain`: the never-treated comparison group has fewer
    /// rows per period than the number of covariates plus 5, which
    /// `did::att_gt` refuses.
    #[error(
        "the never-treated group is too small to serve as a reliable comparison \
         ({per_period} rows per period, fewer than {required}, the number of covariates \
         plus 5); the not-yet-treated comparison group adds the units not yet treated"
    )]
    SmallNeverTreatedGroup {
        /// Never-treated rows divided by the number of periods.
        per_period: f64,
        /// The number of covariates plus 5.
        required: usize,
    },
    /// `input.empty`: the efficient estimator found a cohort without
    /// pre-treatment periods.
    #[error("cohort {group} has no pre-treatment period")]
    NoPrePeriods {
        /// The cohort.
        group: i64,
    },
    /// `input.empty`: the efficient estimator found a cohort without
    /// post-treatment periods.
    #[error("cohort {group} has no post-treatment period")]
    NoPostPeriods {
        /// The cohort.
        group: i64,
    },
    /// `unsupported.combination`: an aggregation, band, pre-test or event study was
    /// asked of an ATT(g,t) whose influence function was not kept.
    #[error("the ATT(g,t) influence function was not kept, so it cannot be aggregated")]
    NoInfluence,
    /// `input.empty`: no post-treatment cell, or for a
    /// fixed-weight event study no cell, survives the restrictions of a
    /// summary.
    #[error("no post-treatment cell survives the requested aggregation")]
    NoPostTreatmentCells,
    /// `input.empty`: no pre-treatment cell has a standard error
    /// to test.
    #[error("no pre-treatment cell with a standard error to test")]
    NoPreTreatmentCells,
    /// `fit.singular`: a system to solve was singular.
    #[error("a system to solve is singular")]
    Singular,
    /// `fit.numerical`: a result was not finite.
    #[error("a result is not finite")]
    NotFinite,
    /// A regression, an absorption of fixed effects or a covariance of the
    /// fit failed.
    #[error(transparent)]
    Glm(#[from] epistat_glm::Error),
    /// An influence function could not be formed.
    #[error(transparent)]
    Inference(Box<epistat_inference::Error>),
    /// A coefficient table could not be formed.
    #[error(transparent)]
    Stats(#[from] epistat_stats::Error),
    /// `fit.undefined`: after the sample rules of dCDH no period has both
    /// switchers and controls (Design Restriction 1 of de Chaisemartin and
    /// D'Haultfoeuille fails), so no effect can be estimated.
    #[error("no treatment effect can be estimated")]
    NoEffect,
    /// `input.empty`: after the sample rules of dCDH a period inside the
    /// panel has no rows.
    #[error("a period inside the panel has no rows after the sample rules")]
    EmptyPeriod,
    /// `input.domain`: the controls of dCDH cannot be used for a baseline
    /// treatment.
    #[error("controls at baseline treatment {baseline}: {reason}")]
    Controls {
        /// The baseline treatment.
        baseline: f64,
        /// What is wrong.
        reason: &'static str,
    },
    /// `fit.singular`: the regressors of a regression are collinear, as the
    /// covariates of dCDH's heterogeneity regression with its cells.
    #[error("collinear: {what}")]
    Collinear {
        /// The regression.
        what: &'static str,
    },
    /// `input.domain`: the default noise level of synthdid needs at least
    /// two first differences of the controls before adoption; give the noise
    /// level instead.
    #[error("the noise level needs two first differences before adoption; give it explicitly")]
    NoiseLevel,
    /// `input.domain`: the placebo standard error of synthdid needs
    /// more controls than treated units.
    #[error("the placebo method needs more controls than treated units")]
    PlaceboControls,
    /// `input.domain`: a given draw of synthdid's placebo or bootstrap is not a
    /// permutation of the controls (placebo), or holds an index outside the
    /// panel, no control or no treated unit (bootstrap).
    #[error("draw {replicate} is not a valid draw for this method")]
    Draw {
        /// The replicate, from 0.
        replicate: usize,
    },
    /// `input.domain`: a unit is first treated in the first period of the
    /// panel, or in a period that is not one of the panel's, so synthdid has no
    /// pre-period or no column for its adoption.
    #[error("unit {unit} is not first treated in a period of the panel after the first")]
    Adoption {
        /// The unit, as its code.
        unit: u32,
    },
    /// A solver refused its problem, as the Frank-Wolfe steps of synthdid.
    #[error(transparent)]
    Optim(Box<epistat_optim::Error>),
    /// Covariates that cannot be written as a design matrix.
    #[error(transparent)]
    Design(#[from] epistat_linalg::Error),
    /// An error of `epistat-rng`, such as a fold count the rows cannot fill.
    #[error(transparent)]
    Rng(#[from] epistat_rng::Error),
    /// `input.empty`: a two-period sample has no treated row, or none the
    /// trim leaves with weight; or MissingDiD has no treated unit.
    #[error("no treated row of positive weight")]
    NoTreated,
    /// `input.empty`: a two-period sample has no comparison row, or none
    /// the trim leaves with weight; or MissingDiD has no control.
    #[error("no comparison row of positive weight")]
    NoComparison,
    /// `input.empty`: no unit of an arm of MissingDiD has the
    /// pre-treatment outcome observed, so its missingness and outcome models
    /// cannot be fitted.
    #[error("no {} has the pre-treatment outcome observed", arm(*treated))]
    NoObservedPre {
        /// Whether the arm is the treated one.
        treated: bool,
    },
    /// `input.domain`: a covariate of a MissingDiD model, or the
    /// post-treatment outcome where it is a covariate, has the same value for
    /// every unit, which the intercept already is.
    #[error("{} is constant", covariate(*column))]
    ConstantCovariate {
        /// The covariate column, `None` for the post-treatment outcome.
        column: Option<usize>,
    },
    /// `unsupported.combination`: the nested regression of MissingDiD is given
    /// under `MarX` or missing under `MarXY1`.
    #[error("the nested regression is required under MarXY1 and not used under MarX")]
    NestedRegression,
    /// `fit.numerical`: a propensity of MissingDiD is outside `(0, 1)` for
    /// a control under [`PropensityRule::None`](epistat_core::PropensityRule::None).
    #[error("the propensity of control {unit} is {value}, outside (0, 1)")]
    PropensityRange {
        /// The unit.
        unit: usize,
        /// The propensity.
        value: f64,
    },
    /// `fit.numerical`: a probability $\gamma$ that the pre-treatment
    /// outcome is observed is outside $(\gamma_{\text{floor}}, 1]$ for a unit
    /// of MissingDiD whose outcome is observed, with $\gamma_{\text{floor}}$
    /// the option [`crate::MissingDid::gamma_floor`].
    #[error("gamma of unit {unit} is {value}, outside ({floor}, 1]")]
    MissingnessRange {
        /// The unit.
        unit: usize,
        /// The probability.
        value: f64,
        /// [`crate::MissingDid::gamma_floor`].
        floor: f64,
    },
    /// `fit.numerical`: a nuisance model of MissingDiD, or the local-linear
    /// outcome model of `did_cc`, could not be fitted.
    #[error("the {model} model: {reason}")]
    NuisanceFit {
        /// The model.
        model: &'static str,
        /// What went wrong.
        reason: &'static str,
    },
    /// `input.empty`: a repeated cross-section has no row in one arm and
    /// period.
    #[error("no row with treated = {treated} and post = {post}")]
    EmptyCell {
        /// The arm of the empty cell.
        treated: bool,
        /// The period of the empty cell.
        post: bool,
    },
    /// `input.domain`: an arm and period of a repeated cross-section has
    /// fewer rows than the cross-fitting folds.
    #[error("{folds} folds need {folds} rows with treated = {treated} and post = {post}")]
    CrossFitCell {
        /// The number of folds.
        folds: usize,
        /// The arm of the cell.
        treated: bool,
        /// The period of the cell.
        post: bool,
    },
    /// `fit.undefined`: the variance of a difference of two estimates
    /// is not positive, so it cannot be tested.
    #[error("the variance of the difference is not positive")]
    DegenerateVariance,
    /// `fit.numerical`: a propensity logit could not be fitted on the
    /// covariates, or its iterations did not reach the maximum of the
    /// likelihood. `did_cc` can fall back instead, as
    /// [`crate::DidCc::propensity_fallback`] allows.
    #[error("the propensity logit could not be fitted on the covariates{}", fold_suffix(*fold))]
    PropensityFit {
        /// The cross-fitting fold whose model failed, `None` for the model
        /// fitted on every row.
        fold: Option<usize>,
    },
    /// The covariates separate the treated from the comparison rows of a
    /// propensity fit, and the nuisance policy refuses a separated fit.
    #[error(
        "the covariates separate the treated from the comparison rows of the propensity fit; \
         accept it with a nuisance policy that accepts separation"
    )]
    Separation,
    /// A result the estimator refuses to return as trusted, such as a fit
    /// with failed cells or a nuisance model that did not converge; the
    /// [`FitError`] the call returned holds it.
    #[error(transparent)]
    Refused(Box<Refusal>),
    /// A coefficient asked for by name that the table does not have or
    /// cannot give.
    #[error(transparent)]
    Coefficient(#[from] CoefficientError),
}

impl From<epistat_inference::Error> for Error {
    fn from(error: epistat_inference::Error) -> Self {
        Self::Inference(Box::new(error))
    }
}

impl From<epistat_optim::Error> for Error {
    fn from(error: epistat_optim::Error) -> Self {
        Self::Optim(Box::new(error))
    }
}

impl From<Refusal> for Error {
    fn from(error: Refusal) -> Self {
        Self::Refused(Box::new(error))
    }
}

/// `": "` and the failed cells separated by `"; "`, or nothing.
fn failed_cells(failed: &[SkippedCell]) -> String {
    if failed.is_empty() {
        return String::new();
    }
    let cells: Vec<String> = failed.iter().map(ToString::to_string).collect();
    format!(": {}", cells.join("; "))
}

fn kind_name(kind: WeightKind) -> &'static str {
    match kind {
        WeightKind::Prior => "prior",
        WeightKind::Frequency => "frequency",
        WeightKind::Sampling => "sampling",
        _ => "other",
    }
}

fn arm(treated: bool) -> &'static str {
    if treated { "treated unit" } else { "control" }
}

fn covariate(column: Option<usize>) -> String {
    column.map_or_else(
        || "the post-treatment outcome".to_string(),
        |column| format!("covariate column {column}"),
    )
}

fn fold_suffix(fold: Option<usize>) -> String {
    fold.map_or_else(String::new, |fold| format!(" in cross-fitting fold {fold}"))
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::Glm(error) => error.code(),
            Self::Inference(error) => error.code(),
            Self::Stats(error) => error.code(),
            Self::Optim(error) => error.code(),
            Self::Rng(error) => error.code(),
            Self::Design(error) => error.code(),
            Self::Refused(refusal) => refusal.code(),
            Self::Coefficient(error) => error.code(),
            Self::NoTreatment
            | Self::NoNeverTreated
            | Self::NoPrePeriods { .. }
            | Self::NoPostPeriods { .. }
            | Self::NoPostTreatmentCells
            | Self::NoPreTreatmentCells
            | Self::EmptyPeriod
            | Self::NoTreated
            | Self::NoComparison
            | Self::EmptyCell { .. }
            | Self::NoObservedPre { .. } => Concept::Empty,
            Self::Periods
            | Self::Bins
            | Self::Horizon(_)
            | Self::Pretrend(_)
            | Self::Reference(_)
            | Self::TargetOnUntreated { .. }
            | Self::Unbalanced
            | Self::Groups
            | Self::SmallNeverTreatedGroup { .. }
            | Self::Controls { .. }
            | Self::NoiseLevel
            | Self::PlaceboControls
            | Self::Draw { .. }
            | Self::Adoption { .. }
            | Self::CrossFitCell { .. }
            | Self::ConstantCovariate { .. } => Concept::Domain,
            Self::Unsupported { .. } | Self::WeightKind { .. } => Concept::UnsupportedOption,
            Self::NoEstimableCells { .. } | Self::NoEffect | Self::DegenerateVariance => {
                Concept::Undefined
            }
            Self::NoInfluence | Self::NestedRegression => Concept::UnsupportedCombination,
            Self::Singular | Self::Collinear { .. } => Concept::Singular,
            Self::Separation => Concept::Separation,
            Self::NotFinite
            | Self::PropensityFit { .. }
            | Self::PropensityRange { .. }
            | Self::MissingnessRange { .. }
            | Self::NuisanceFit { .. } => Concept::Numerical,
        }
    }

    fn origin(&self) -> &'static str {
        match self {
            Self::Input(error) => error.origin(),
            Self::Glm(error) => error.origin(),
            Self::Inference(error) => error.origin(),
            Self::Stats(error) => error.origin(),
            Self::Optim(error) => error.origin(),
            Self::Rng(error) => error.origin(),
            Self::Design(error) => error.origin(),
            Self::Refused(refusal) => refusal.origin(),
            Self::Coefficient(error) => error.origin(),
            _ => ORIGIN,
        }
    }
}

impl<F> From<FitError<F, Self>> for Error {
    fn from(error: FitError<F, Self>) -> Self {
        error.into_error()
    }
}

/// The crate's name, the origin of its own errors.
pub(crate) const ORIGIN: &str = "epistat-did";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InternalDidError {
    /// An estimation step failed, with a description.
    Estimation(String),
    /// An iterative procedure did not converge, with a description.
    Convergence(String),
}

impl fmt::Display for InternalDidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Estimation(message) => write!(f, "Estimation failed: {message}"),
            Self::Convergence(message) => write!(f, "Convergence error: {message}"),
        }
    }
}

impl std::error::Error for InternalDidError {}

#[cfg(test)]
mod tests {
    use super::*;

    /// Results that carry the error stay small enough to pass by value:
    /// the large payloads are boxed.
    #[test]
    fn the_error_is_small() {
        assert!(
            std::mem::size_of::<Error>() <= 80,
            "{}",
            std::mem::size_of::<Error>()
        );
    }

    #[test]
    fn each_variant_has_its_concept_and_origin() {
        let own = [
            (Error::NoTreatment, Concept::Empty),
            (Error::NoNeverTreated, Concept::Empty),
            (Error::Periods, Concept::Domain),
            (Error::Bins, Concept::Domain),
            (Error::Horizon(-1), Concept::Domain),
            (Error::Pretrend(0), Concept::Domain),
            (Error::Reference(1), Concept::Domain),
            (
                Error::TargetOnUntreated { column: 0, row: 3 },
                Concept::Domain,
            ),
            (Error::Unbalanced, Concept::Domain),
            (Error::Groups, Concept::Domain),
            (
                Error::Unsupported { what: "weights" },
                Concept::UnsupportedOption,
            ),
            (
                Error::NoEstimableCells {
                    failed: vec![SkippedCell::new(
                        "cohort(2):period(3)",
                        Concept::Separation,
                        "fit.separation",
                    )],
                },
                Concept::Undefined,
            ),
            (
                Error::SmallNeverTreatedGroup {
                    per_period: 1.0,
                    required: 6,
                },
                Concept::Domain,
            ),
            (Error::NoPrePeriods { group: 2 }, Concept::Empty),
            (Error::NoPostPeriods { group: 2 }, Concept::Empty),
            (Error::NoInfluence, Concept::UnsupportedCombination),
            (Error::NoPostTreatmentCells, Concept::Empty),
            (Error::NoPreTreatmentCells, Concept::Empty),
            (Error::Singular, Concept::Singular),
            (Error::NotFinite, Concept::Numerical),
            (Error::NoEffect, Concept::Undefined),
            (Error::EmptyPeriod, Concept::Empty),
            (
                Error::Controls {
                    baseline: 0.0,
                    reason: "collinear",
                },
                Concept::Domain,
            ),
            (Error::Collinear { what: "covariates" }, Concept::Singular),
            (Error::NoiseLevel, Concept::Domain),
            (Error::PlaceboControls, Concept::Domain),
            (Error::Draw { replicate: 1 }, Concept::Domain),
            (Error::Adoption { unit: 2 }, Concept::Domain),
            (Error::NoTreated, Concept::Empty),
            (Error::NoComparison, Concept::Empty),
            (
                Error::EmptyCell {
                    treated: true,
                    post: false,
                },
                Concept::Empty,
            ),
            (
                Error::CrossFitCell {
                    folds: 2,
                    treated: false,
                    post: true,
                },
                Concept::Domain,
            ),
            (Error::DegenerateVariance, Concept::Undefined),
            (Error::PropensityFit { fold: Some(1) }, Concept::Numerical),
            (Error::NoObservedPre { treated: true }, Concept::Empty),
            (Error::ConstantCovariate { column: None }, Concept::Domain),
            (Error::NestedRegression, Concept::UnsupportedCombination),
            (
                Error::PropensityRange {
                    unit: 0,
                    value: 1.0,
                },
                Concept::Numerical,
            ),
            (
                Error::MissingnessRange {
                    unit: 0,
                    value: 0.0,
                    floor: 0.0,
                },
                Concept::Numerical,
            ),
            (
                Error::NuisanceFit {
                    model: "propensity",
                    reason: "separation",
                },
                Concept::Numerical,
            ),
        ];
        for (error, concept) in &own {
            assert_eq!(error.code(), *concept, "{error:?}");
            assert_eq!(error.origin(), ORIGIN, "{error:?}");
        }
        let errors: Vec<Error> = own.into_iter().map(|(error, _)| error).collect();
        epistat_testkit::assert_concepts_documented(include_str!("error.rs"), &errors);
        assert_eq!(Error::Bins.kind(), epistat_core::ErrorKind::Input);
        assert_eq!(
            Error::Unsupported { what: "weights" }.kind(),
            epistat_core::ErrorKind::Unsupported
        );
        let glm = Error::from(epistat_glm::Error::Singular);
        assert_eq!(
            (glm.kind(), glm.code(), glm.origin()),
            (
                epistat_core::ErrorKind::Numerical,
                Concept::Singular,
                epistat_glm::Error::Singular.origin()
            )
        );
    }
}
