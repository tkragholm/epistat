//! The error type of the crate.
//!
//! Every check runs before the estimate it guards, so an error means nothing
//! was estimated. An argument whose length or value is wrong is
//! [`Error::Input`] with the shared [`InputError`], as in every epistat crate;
//! a rule that involves several arguments, or no single value, is
//! [`Error::Invalid`]. The other variants are failures of the computation on
//! input that was accepted, named by the [`Model`] or step that failed. An
//! error of a crate below keeps its type, concept and origin. [`Classify`]
//! gives a binding the concept and the crate that raised the error.

use core::fmt;

use epistat_core::{Classify, CoefficientError, Concept, FitError, InputError, Refusal};

/// The model or step of an estimator that an error names.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Model {
    /// The propensity model of the treatment.
    Propensity,
    /// The outcome model.
    Outcome,
    /// The censoring model.
    Censoring,
    /// The model of the event's hazard.
    Hazard,
    /// The model of a competing event.
    Competing,
    /// The fluctuation of a targeted estimator.
    Fluctuation,
    /// The one-step path of a targeted estimator.
    OneStep,
    /// The model of the g-formula's time-varying variable with this index.
    Variable(usize),
    /// The balancing weights of CBPS or entropy balancing.
    Balance,
    /// The weighted regression of the outcome on the treatment.
    Regression,
    /// The first-stage regression of an instrumental variable estimator.
    FirstStage,
    /// The model of the mediator.
    Mediator,
    /// The model of the exposure given the mediator and the covariates.
    MediatorPropensity,
    /// The model of a confounder of the mediator and the outcome that the
    /// exposure affects.
    Confounder,
    /// The model of the probability that a person's data are complete.
    Response,
    /// The numerator model of stabilised weights.
    Numerator,
    /// The model of the confounder of the mediator and the outcome given the
    /// mediator.
    ConfounderGivenMediator,
    /// The regression of the outcome model integrated over the mediator.
    MediatorIntegral,
    /// The regression of the outcome model integrated over the confounder
    /// and the mediator.
    NestedIntegral,
}

impl fmt::Display for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Propensity => f.write_str("the propensity model"),
            Self::Outcome => f.write_str("the outcome model"),
            Self::Censoring => f.write_str("the censoring model"),
            Self::Hazard => f.write_str("the hazard model"),
            Self::Competing => f.write_str("the competing-event model"),
            Self::Fluctuation => f.write_str("the fluctuation"),
            Self::OneStep => f.write_str("the one-step path"),
            Self::Variable(j) => write!(f, "the model of variable {j}"),
            Self::Balance => f.write_str("the balancing weights"),
            Self::Regression => f.write_str("the weighted regression"),
            Self::FirstStage => f.write_str("the first stage"),
            Self::Mediator => f.write_str("the mediator model"),
            Self::MediatorPropensity => f.write_str("the propensity model given the mediator"),
            Self::Confounder => f.write_str("the confounder model"),
            Self::Response => f.write_str("the response model"),
            Self::Numerator => f.write_str("the numerator model"),
            Self::ConfounderGivenMediator => f.write_str("the confounder model given the mediator"),
            Self::MediatorIntegral => f.write_str("the outcome model integrated over the mediator"),
            Self::NestedIntegral => {
                f.write_str("the outcome model integrated over the confounder and the mediator")
            }
        }
    }
}

/// Why an estimator refused its input or could not finish.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// An argument cannot be used: a wrong length, an empty argument, a value
    /// that is not finite or outside its domain. Nothing was estimated.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `input.domain`: the input breaks a rule of the method that involves
    /// several arguments or no single value, such as a treatment arm without
    /// persons or two rules for one variable. `index` is the row, variable or
    /// intervention the rule concerns, where there is one. Nothing was
    /// estimated.
    #[error("{what}{}: {rule}", index.map_or_default(|i| format!(" {i}")))]
    Invalid {
        /// The argument, or what `index` counts.
        what: &'static str,
        /// The row, variable or intervention concerned.
        index: Option<usize>,
        /// The rule it breaks.
        rule: &'static str,
    },
    /// `input.domain`: a term of a model's formula names a variable that does
    /// not exist, a lag of 0, a current value simulated after the modelled
    /// variable, or an indicator of a value that is not finite; or the formula
    /// has no terms.
    #[error("{model}: {rule}{}", variable.map_or_default(|v| format!(" (variable {v})")))]
    Term {
        /// The model whose formula holds the term.
        model: Model,
        /// The variable the term names, where it names one.
        variable: Option<usize>,
        /// What is wrong with the term.
        rule: &'static str,
    },
    /// `input.empty`: the data leave a model no rows to fit, as when every
    /// person has an event before the periods it models.
    #[error("{model}: no rows to fit")]
    NoRows {
        /// The model.
        model: Model,
    },
    /// `fit.separation`: a fitted probability of person `row` is numerically
    /// 0 or 1, as under separation, or in a finite fit with an extreme linear
    /// predictor.
    #[error("{model}: person {row} has a fitted probability numerically 0 or 1")]
    Separation {
        /// The model.
        model: Model,
        /// The person, as its row.
        row: usize,
    },
    /// `fit.singular`: a column of a model's design is a linear combination
    /// of the others.
    #[error("{model}: design column {column} is aliased")]
    Aliased {
        /// The model.
        model: Model,
        /// The column.
        column: usize,
    },
    /// `fit.singular`: a linear system of a model or step is singular.
    #[error("{model}: a linear system is singular")]
    Singular {
        /// The model or step.
        model: Model,
    },
    /// `fit.infeasible`: no weights meet the conditions the method asks of
    /// them, for example target moments outside the range of the group.
    #[error("{model}: {why}")]
    Infeasible {
        /// The model or step.
        model: Model,
        /// Why the conditions cannot be met.
        why: &'static str,
    },
    /// `fit.numerical`: a search inside a step of the method, such as a root
    /// finder or a line search, did not reach its tolerance, where the
    /// caller has no acceptance to give. A nuisance model or a weighting fit
    /// that does not converge is a refusal with the fit inside, not this.
    #[error("{model}: the search did not converge{}", iterations.map_or_default(|n| format!(" in {n} iterations")))]
    SearchFailed {
        /// The model or step.
        model: Model,
        /// The iterations run, where the iteration counts them.
        iterations: Option<usize>,
    },
    /// The fit of a model failed in epistat-glm.
    #[error("{model}: {source}")]
    Fit {
        /// The model.
        model: Model,
        /// The error of the fit.
        source: epistat_glm::Error,
    },
    /// A matrix product or factorisation of a model failed in epistat-linalg.
    #[error("{model}: {source}")]
    Linalg {
        /// The model or step.
        model: Model,
        /// The error of the algebra.
        source: epistat_linalg::Error,
    },
    /// An influence function or a variance was refused by epistat-inference.
    #[error(transparent)]
    Inference(#[from] epistat_inference::Error),
    /// A learner of a super learner or of cross-fitting failed: learner
    /// `learner` of the library (0 for a single learner) in fold `fold`, or
    /// fitted to every row when `fold` is `None`. The kind and code are those
    /// of `source`.
    #[error("learner {learner}{}: {source}", fold.map_or_default(|f| format!(" in fold {f}")))]
    Learner {
        /// The learner's position in the library.
        learner: usize,
        /// The fold whose training rows it was fitted to.
        fold: Option<usize>,
        /// Why it failed.
        source: Box<Error>,
    },
    /// `unsupported.option`: an option or input the method does not offer,
    /// such as frequency weights where each row is one person.
    #[error("not available: {what}")]
    Unsupported {
        /// What is not available.
        what: &'static str,
    },
    /// A result the estimator flagged and its specification did not
    /// accept, such as a nuisance model that did not converge. The
    /// concept is that of the concern.
    #[error(transparent)]
    Refused(#[from] Refusal),
    /// A coefficient asked for by name that the result does not have.
    #[error(transparent)]
    Coefficient(#[from] CoefficientError),
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(e) => e.code(),
            Self::Fit { source, .. } => source.code(),
            Self::Linalg { source, .. } => source.code(),
            Self::Inference(e) => e.code(),
            Self::Learner { source, .. } => source.code(),
            Self::Refused(refusal) => refusal.code(),
            Self::Coefficient(e) => e.code(),
            Self::Invalid { .. } | Self::Term { .. } => Concept::Domain,
            Self::NoRows { .. } => Concept::Empty,
            Self::Separation { .. } => Concept::Separation,
            Self::Aliased { .. } | Self::Singular { .. } => Concept::Singular,
            Self::Infeasible { .. } => Concept::Infeasible,
            Self::SearchFailed { .. } => Concept::Numerical,
            Self::Unsupported { .. } => Concept::UnsupportedOption,
        }
    }

    fn origin(&self) -> &'static str {
        match self {
            Self::Fit { source, .. } => source.origin(),
            Self::Linalg { source, .. } => source.origin(),
            Self::Inference(e) => e.origin(),
            Self::Learner { source, .. } => source.origin(),
            Self::Refused(refusal) => refusal.origin(),
            Self::Coefficient(e) => e.origin(),
            _ => ORIGIN,
        }
    }
}

impl<F> From<FitError<F, Self>> for Error {
    fn from(error: FitError<F, Self>) -> Self {
        error.into_error()
    }
}

/// The crate named as the origin of its own errors.
pub(crate) const ORIGIN: &str = "epistat-causal";

impl Error {
    /// The error of a rule `rule` broken by `what`.
    pub(crate) const fn invalid(what: &'static str, rule: &'static str) -> Self {
        Self::Invalid {
            what,
            index: None,
            rule,
        }
    }

    /// The error of a rule `rule` broken by `what` number `index`.
    pub(crate) const fn invalid_at(what: &'static str, index: usize, rule: &'static str) -> Self {
        Self::Invalid {
            what,
            index: Some(index),
            rule,
        }
    }

    /// The error of `model` whose fit failed with `source`, with its
    /// aliased columns as this crate's variant.
    pub(crate) fn fit(model: Model, source: epistat_glm::Error) -> Self {
        match source {
            epistat_glm::Error::Aliased { column } => Self::Aliased { model, column },
            source => Self::Fit { model, source },
        }
    }

    /// The error of `model` whose algebra failed with `source`.
    pub(crate) const fn linalg(model: Model, source: epistat_linalg::Error) -> Self {
        Self::Linalg { model, source }
    }

    /// The error `source` of learner `learner` in fold `fold`.
    pub(crate) fn learner(learner: usize, fold: Option<usize>, source: Self) -> Self {
        Self::Learner {
            learner,
            fold,
            source: Box::new(source),
        }
    }

    /// The error with the model it names replaced by `model`, for a step
    /// that reports its errors under the model of its caller.
    pub(crate) fn with_model(self, model: Model) -> Self {
        match self {
            Self::Infeasible { why, .. } => Self::Infeasible { model, why },
            Self::SearchFailed { iterations, .. } => Self::SearchFailed { model, iterations },
            Self::Linalg { source, .. } => Self::Linalg { model, source },
            other => other,
        }
    }
}

/// An argument `what` whose value lies outside `domain`.
pub(crate) const fn domain(what: &'static str, value: f64, domain: &'static str) -> Error {
    Error::Input(InputError::Domain {
        what,
        value,
        domain,
        row: None,
    })
}

/// An argument `what` whose value at `row` lies outside `domain`.
pub(crate) const fn domain_at(
    what: &'static str,
    value: f64,
    domain: &'static str,
    row: usize,
) -> Error {
    Error::Input(InputError::Domain {
        what,
        value,
        domain,
        row: Some(row),
    })
}

/// An argument `what` with no rows where at least one is needed.
pub(crate) const fn empty(what: &'static str) -> Error {
    Error::Input(InputError::Empty { what })
}

/// The result of an estimator.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concepts_follow_the_variant() {
        let own = [
            Error::invalid("treatment", "both groups need persons"),
            Error::NoRows {
                model: Model::Outcome,
            },
            Error::Term {
                model: Model::Outcome,
                variable: Some(1),
                rule: "a lag must be at least 1",
            },
            Error::Separation {
                model: Model::Propensity,
                row: 3,
            },
            Error::Aliased {
                model: Model::Outcome,
                column: 1,
            },
            Error::Singular {
                model: Model::Balance,
            },
            Error::Infeasible {
                model: Model::Balance,
                why: "the target lies outside the group",
            },
            Error::SearchFailed {
                model: Model::Fluctuation,
                iterations: Some(25),
            },
        ];
        epistat_testkit::assert_concepts_documented(include_str!("error.rs"), &own);
        epistat_testkit::assert_origin(ORIGIN, &own);
        let concepts: Vec<Concept> = own.iter().map(Classify::code).collect();
        assert_eq!(
            concepts,
            [
                Concept::Domain,
                Concept::Empty,
                Concept::Domain,
                Concept::Separation,
                Concept::Singular,
                Concept::Singular,
                Concept::Infeasible,
                Concept::Numerical,
            ]
        );
        assert_eq!(empty("treatment").code(), Concept::Empty);
        assert_eq!(
            Error::invalid_at("variable", 2, "needs two classes").to_string(),
            "variable 2: needs two classes"
        );
        assert_eq!(
            Error::SearchFailed {
                model: Model::Variable(1),
                iterations: None
            }
            .to_string(),
            "the model of variable 1: the search did not converge"
        );
    }

    #[test]
    fn a_fit_keeps_its_convergence_and_aliasing_typed() {
        let aliased = Error::fit(Model::Outcome, epistat_glm::Error::Aliased { column: 2 });
        assert_eq!(aliased.code(), Concept::Singular);
    }
}
