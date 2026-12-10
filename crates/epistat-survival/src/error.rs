//! The one error of the crate.
//!
//! Every estimator returns [`Error`]. A caller matches on its variants, and a
//! binding reads the concept, kind and origin that [`Classify`] gives. The
//! concept is one of core's list (see [`epistat_core::error`]), the same in
//! every epistat crate.
//!
//! [`Error::Input`] carries the shared [`InputError`] of the checks every
//! epistat crate makes: a column of the wrong length, a value that is not
//! finite, an empty or unsorted column, a role not set or a column the
//! table does not have. The refusals the shared checks have no variant for
//! are grouped by what is wrong, each with a sentence that names the
//! argument:
//!
//! | variant | concept | the input |
//! |---|---|---|
//! | [`Error::Mismatch`] | `input.length` | arguments that disagree in size or shape |
//! | [`Error::OutOfRange`] | `input.domain` | a code, index or cause outside its range |
//! | [`Error::Missing`] | `input.role` | a column or argument the call needs is not given |
//! | [`Error::Options`] | `input.domain` | an option outside its range, or options that do not go together |
//! | [`Error::Value`] | `input.domain` | a value outside its domain |
//! | [`Error::Order`] | `input.unsorted` | rows, intervals or cut points not in the order or layout needed |
//! | [`Error::Inconsistent`] | `input.not_constant` | data that contradict themselves |
//! | [`Error::NoInformation`] | `fit.undefined` | data that leave nothing to estimate |
//! | [`Error::Fit`] | `input.domain` | a fit that lacks what the call needs or is not of these data |
//! | [`Error::NotApplicable`] | `input.domain` | data of a form the method does not take |
//!
//! The other variants are failures of the computation on accepted input, an
//! option the method does not offer, a fit refused for a concern its
//! specification does not accept, and the errors of the crates survival
//! builds on, kept with their source and origin. Those of survival's own
//! are:
//!
//! | variant | concept |
//! |---|---|
//! | [`Error::Unsupported`] | `unsupported.option` |
//! | [`Error::IterationFailed`] | `fit.numerical` |
//! | [`Error::Aliased`] | `fit.singular` |
//! | [`Error::Singular`] | `fit.singular` |
//! | [`Error::Undefined`] | `fit.numerical` |
//! | [`Error::NotPositiveDefinite`] | `fit.numerical` |
//! | [`Error::NotIdentified`] | `fit.undefined` |
//! | [`Error::Internal`] | `fit.numerical` |

use epistat_core::{
    Classify, CoefficientError, Concept, CurveError, FitError, InputError, Refusal,
};

/// Why an estimator refused its input or could not finish.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// An argument failed one of the shared checks: a wrong length, a value
    /// that is not finite, no rows, an order that is not ascending.
    #[error(transparent)]
    Input(#[from] InputError),
    /// One of the shared checks failed on `count` rows of a column, the first
    /// of them named by `error`. The kind and the code are those of `error`,
    /// and the message gives the count, so a caller sees how much of the
    /// column to repair.
    #[error("{}", counted(error, *count))]
    Counted {
        /// The failure at the first offending row.
        error: InputError,
        /// The number of offending rows.
        count: usize,
    },
    /// Arguments that must agree in size or shape do not,
    /// in a way a single length does not describe: a design with another number
    /// of columns than the fit, a matrix of predictions that is not rows by
    /// times.
    #[error("{0}")]
    Mismatch(String),
    /// A code, an index or a cause lies outside the
    /// range the data, the fit or the options define, or names something that
    /// is not there: a cause above the number of event codes, a column outside
    /// the design, an id not among the subjects.
    #[error("{0}")]
    OutOfRange(String),
    /// A column or an argument the call needs is not given,
    /// such as the start times of a multi-state estimate or the cause when the
    /// status has several codes.
    #[error("{0}")]
    Missing(String),
    /// An option lies outside its range, or two options do
    /// not go together, such as an iteration limit of 0 or a degree of freedom
    /// for a distribution without one.
    #[error("{0}")]
    Options(String),
    /// A value of the data lies outside its domain where the
    /// shared checks cannot name it, such as a stop time not above its start or
    /// a weight other than 0 and 1 where only those select rows.
    #[error("{0}")]
    Value(String),
    /// Rows, intervals or cut points are not in the order or
    /// the layout the method needs: the rows of a subject apart, intervals that
    /// overlap, knots that do not increase.
    #[error("{0}")]
    Order(String),
    /// The data contradict themselves, such as a
    /// subject with two observations at one time or a cluster that changes
    /// within a subject.
    #[error("{0}")]
    Inconsistent(String),
    /// The data are well formed and leave the method
    /// nothing to estimate: no event, no row with a positive weight, a group
    /// without subjects.
    #[error("{0}")]
    NoInformation(String),
    /// A fit passed to a later call lacks what the call needs,
    /// such as a robust covariance or an estimate, or is not a fit of the data
    /// given.
    #[error("{0}")]
    Fit(String),
    /// The data have a form the method does not
    /// take, such as delayed entry for the Ederer I estimator or several event
    /// codes where the method needs a binary status.
    #[error("{0}")]
    NotApplicable(String),
    /// The options or the data ask for something the
    /// method does not do, such as a robust variance of the exact partial
    /// likelihood.
    #[error("not available: {message}")]
    Unsupported {
        /// The option or the column that asks for it, such as `"ties"`.
        what: &'static str,
        /// What is not available.
        message: String,
    },
    /// An inner iteration that the method needs did not meet its
    /// criterion within its limit, and no fit holds a result to refuse.
    #[error("an inner iteration did not converge in {iterations} iterations")]
    IterationFailed {
        /// The iterations run.
        iterations: usize,
    },
    /// Column `column` of a design is a combination of the
    /// columns before it, where the method needs every coefficient.
    #[error("design column {column} is aliased")]
    Aliased {
        /// The first aliased column.
        column: usize,
    },
    /// An information or covariance matrix that must be
    /// inverted is singular.
    #[error("the information matrix is singular")]
    Singular,
    /// A quantity the computation needs is not defined on
    /// this input, such as a risk score that overflows or a risk set whose
    /// weights sum to 0.
    #[error("undefined: {message}")]
    Undefined {
        /// The quantity, such as `"risk score"`.
        what: &'static str,
        /// Where and why it is not defined.
        message: String,
    },
    /// A matrix the computation factorises or
    /// inverts, an information or a covariance, is not positive definite where
    /// the method needs it to be.
    #[error("undefined: {message}")]
    NotPositiveDefinite {
        /// The matrix, such as `"information"`.
        matrix: &'static str,
        /// Where it is not positive definite.
        message: String,
    },
    /// The data do not identify a parameter of the
    /// model, such as a frailty variance when every cluster has one row.
    #[error("undefined: {message}")]
    NotIdentified {
        /// The parameter, such as `"theta"`.
        what: &'static str,
        /// Why the data do not identify it.
        message: String,
    },
    /// A step of the computation broke an invariant it
    /// relies on. This is a fault of the crate, not of the input, and is worth
    /// reporting.
    #[error("internal: {0}")]
    Internal(String),
    /// A nuisance model that the estimator fits, named by `model`, could not
    /// be fitted as the estimator needs it.
    #[error("{model}: {source}")]
    Model {
        /// The model, such as `"propensity model"`.
        model: String,
        /// Why it failed.
        source: epistat_glm::Error,
    },
    /// A generalised linear model could not be fitted.
    #[error(transparent)]
    Glm(#[from] epistat_glm::Error),
    /// A linear system could not be solved or a matrix not formed.
    #[error(transparent)]
    Linalg(#[from] epistat_linalg::Error),
    /// A sandwich, an influence variance or a cluster sum could not be formed.
    #[error(transparent)]
    Inference(#[from] epistat_inference::Error),
    /// An error of `epistat-stats`, which builds the coefficient tables;
    /// its code is that error's.
    #[error(transparent)]
    Stats(#[from] epistat_stats::Error),
    /// The fit at a trial value of the frailty variance, tried by the search
    /// for theta, failed.
    #[error("the frailty fit at theta = {theta} failed: {source}")]
    Frailty {
        /// The trial variance.
        theta: f64,
        /// Why the fit failed.
        source: Box<Error>,
    },
    /// A root or a minimum could not be found.
    #[error(transparent)]
    Optim(#[from] epistat_optim::Error),
    /// A coefficient asked for by name is not in the fit's table, or has no
    /// estimate or ratio.
    #[error(transparent)]
    Coefficient(#[from] CoefficientError),
    /// A fit was refused for a concern its specification does not accept,
    /// such as non-convergence or a monotone likelihood; the refused fit
    /// itself is in the [`FitError`] the fit returned.
    #[error(transparent)]
    Refused(#[from] Refusal),
    /// A curve could not be built, or was read outside its follow-up.
    #[error(transparent)]
    Curve(#[from] CurveError),
}

impl Error {
    /// An [`Error::Mismatch`] with `message`.
    pub(crate) fn mismatch(message: impl Into<String>) -> Self {
        Self::Mismatch(message.into())
    }

    /// An [`Error::OutOfRange`] with `message`.
    pub(crate) fn out_of_range(message: impl Into<String>) -> Self {
        Self::OutOfRange(message.into())
    }

    /// An [`Error::Missing`] with `message`.
    pub(crate) fn missing(message: impl Into<String>) -> Self {
        Self::Missing(message.into())
    }

    /// An [`Error::Options`] with `message`.
    pub(crate) fn options(message: impl Into<String>) -> Self {
        Self::Options(message.into())
    }

    /// An [`Error::Value`] with `message`.
    pub(crate) fn value(message: impl Into<String>) -> Self {
        Self::Value(message.into())
    }

    /// An [`Error::Order`] with `message`.
    pub(crate) fn order(message: impl Into<String>) -> Self {
        Self::Order(message.into())
    }

    /// An [`Error::Inconsistent`] with `message`.
    pub(crate) fn inconsistent(message: impl Into<String>) -> Self {
        Self::Inconsistent(message.into())
    }

    /// An [`Error::NoInformation`] with `message`.
    pub(crate) fn no_information(message: impl Into<String>) -> Self {
        Self::NoInformation(message.into())
    }

    /// An [`Error::Fit`] with `message`.
    pub(crate) fn fit(message: impl Into<String>) -> Self {
        Self::Fit(message.into())
    }

    /// An [`Error::NotApplicable`] with `message`.
    pub(crate) fn not_applicable(message: impl Into<String>) -> Self {
        Self::NotApplicable(message.into())
    }

    /// An [`Error::Internal`] with `message`.
    pub(crate) fn internal(message: impl Into<String>) -> Self {
        Self::Internal(message.into())
    }

    /// An [`Error::Unsupported`] of `what` with `message`.
    pub(crate) fn unsupported(what: &'static str, message: impl Into<String>) -> Self {
        Self::Unsupported {
            what,
            message: message.into(),
        }
    }

    /// An [`Error::Undefined`] of `what` with `message`.
    pub(crate) fn undefined(what: &'static str, message: impl Into<String>) -> Self {
        Self::Undefined {
            what,
            message: message.into(),
        }
    }

    /// An [`Error::NotPositiveDefinite`] of `matrix` with `message`.
    pub(crate) fn not_positive_definite(matrix: &'static str, message: impl Into<String>) -> Self {
        Self::NotPositiveDefinite {
            matrix,
            message: message.into(),
        }
    }

    /// An [`Error::NotIdentified`] of `what` with `message`.
    pub(crate) fn not_identified(what: &'static str, message: impl Into<String>) -> Self {
        Self::NotIdentified {
            what,
            message: message.into(),
        }
    }

    /// A closure that wraps a glm error, or a refused or failed glm fit, as
    /// the failure of `model`.
    pub(crate) fn model<E: Into<epistat_glm::Error>>(
        model: impl Into<String>,
    ) -> impl FnOnce(E) -> Self {
        let model = model.into();
        move |source| Self::Model {
            model,
            source: source.into(),
        }
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) | Self::Counted { error, .. } => error.code(),
            Self::Mismatch(_) => Concept::Length,
            Self::OutOfRange(_)
            | Self::Options(_)
            | Self::Value(_)
            | Self::Fit(_)
            | Self::NotApplicable(_) => Concept::Domain,
            Self::Missing(_) => Concept::Role,
            Self::Order(_) => Concept::Unsorted,
            Self::Inconsistent(_) => Concept::NotConstant,
            Self::NoInformation(_) | Self::NotIdentified { .. } => Concept::Undefined,
            Self::Unsupported { .. } => Concept::UnsupportedOption,
            Self::Aliased { .. } | Self::Singular => Concept::Singular,
            Self::Undefined { .. }
            | Self::NotPositiveDefinite { .. }
            | Self::IterationFailed { .. }
            | Self::Internal(_) => Concept::Numerical,
            Self::Model { source, .. } | Self::Glm(source) => source.code(),
            Self::Linalg(error) => error.code(),
            Self::Inference(error) => error.code(),
            Self::Stats(error) => error.code(),
            Self::Frailty { source, .. } => source.code(),
            Self::Optim(error) => error.code(),
            Self::Coefficient(error) => error.code(),
            Self::Refused(refusal) => refusal.code(),
            Self::Curve(error) => error.code(),
        }
    }

    /// `"epistat-survival"`, or for a wrapped error of another crate, or a
    /// refusal, the crate that raised it.
    fn origin(&self) -> &'static str {
        match self {
            Self::Input(error) | Self::Counted { error, .. } => error.origin(),
            Self::Model { source, .. } | Self::Glm(source) => source.origin(),
            Self::Linalg(error) => error.origin(),
            Self::Inference(error) => error.origin(),
            Self::Stats(error) => error.origin(),
            Self::Frailty { source, .. } => source.origin(),
            Self::Optim(error) => error.origin(),
            Self::Coefficient(error) => error.origin(),
            Self::Refused(refusal) => refusal.origin(),
            Self::Curve(error) => error.origin(),
            _ => ORIGIN,
        }
    }
}

impl<F> From<FitError<F, Self>> for Error {
    fn from(error: FitError<F, Self>) -> Self {
        error.into_error()
    }
}

impl<F> From<FitError<F, epistat_glm::Error>> for Error {
    /// A refused or failed glm fit, as the glm error it converts into.
    fn from(error: FitError<F, epistat_glm::Error>) -> Self {
        Self::Glm(error.into_error())
    }
}

/// The crate name every error raised here reports as its origin.
pub(crate) const ORIGIN: &str = "epistat-survival";

/// The message of [`Error::Counted`]: the column, the number of its rows that
/// fail and the first of them.
fn counted(error: &InputError, count: usize) -> String {
    match *error {
        InputError::NotFinite { what, row, .. } => format!(
            "{what}: {count} values are not finite; drop or resolve them before building, \
             first at row {row}"
        ),
        InputError::Domain {
            what,
            row: Some(row),
            ..
        } => format!("{what}: {count} values are negative, first at row {row}"),
        ref other => format!("{other} ({count} rows)"),
    }
}

/// The result of an estimator.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use epistat_core::ErrorKind;

    use super::*;

    #[test]
    fn own_errors_name_their_concept() {
        let own = [
            Error::mismatch("x"),
            Error::out_of_range("x"),
            Error::missing("x"),
            Error::options("x"),
            Error::value("x"),
            Error::order("x"),
            Error::inconsistent("x"),
            Error::no_information("x"),
            Error::fit("x"),
            Error::not_applicable("x"),
            Error::internal("x"),
            Error::unsupported("x", "x"),
            Error::IterationFailed { iterations: 1 },
            Error::Aliased { column: 0 },
            Error::Singular,
            Error::undefined("x", "x"),
            Error::not_positive_definite("x", "x"),
            Error::not_identified("x", "x"),
        ];
        let want = [
            Concept::Length,
            Concept::Domain,
            Concept::Role,
            Concept::Domain,
            Concept::Domain,
            Concept::Unsorted,
            Concept::NotConstant,
            Concept::Undefined,
            Concept::Domain,
            Concept::Domain,
            Concept::Numerical,
            Concept::UnsupportedOption,
            Concept::Numerical,
            Concept::Singular,
            Concept::Singular,
            Concept::Numerical,
            Concept::Numerical,
            Concept::Undefined,
        ];
        assert_eq!(own.len(), want.len());
        for (error, concept) in own.iter().zip(want) {
            assert_eq!(error.code(), concept, "{error:?}");
        }
        // The codes are written in the documentation, of the module or the
        // variant.
        let table: Vec<&str> = include_str!("error.rs")
            .lines()
            .filter_map(|line| {
                let line = line.trim_start();
                line.strip_prefix("//!")
                    .or_else(|| line.strip_prefix("///"))
            })
            .collect();
        for error in &own {
            let quoted = format!("`{}`", error.code());
            assert!(
                table.iter().any(|line| line.contains(&quoted)),
                "{quoted} is not in the documentation"
            );
        }
    }

    #[test]
    fn wrapped_errors_keep_their_kind_and_code() {
        let length = Error::from(InputError::Empty { what: "time" });
        assert_eq!(length.code().kind(), ErrorKind::Input);
        assert_eq!(length.code(), Concept::Empty);
        let model = Error::model("propensity model")(epistat_glm::Error::Aliased { column: 2 });
        assert_eq!(model.code().kind(), ErrorKind::Numerical);
        assert_eq!(model.code(), Concept::Singular);
        assert_eq!(model.origin(), "epistat-glm");
        assert_eq!(
            model.to_string(),
            "propensity model: design column 2 is aliased"
        );
        let counted = Error::Counted {
            error: InputError::NotFinite {
                what: "stop",
                row: 1,
                column: None,
            },
            count: 2,
        };
        assert_eq!(counted.code(), Concept::NotFinite);
        assert_eq!(
            counted.to_string(),
            "stop: 2 values are not finite; drop or resolve them before building, first at row 1"
        );
        assert_eq!(
            Error::out_of_range("cause 3 is not a code").code().kind(),
            ErrorKind::Input
        );
    }
}
