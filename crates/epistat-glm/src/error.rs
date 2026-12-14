//! The one error of the crate.
//!
//! Every model, the fixed-effect absorption, the sandwich covariances, the
//! attributable fraction and the Park tests return [`Error`]. Invalid input is
//! [`Error::Input`] with the shared [`InputError`], so a column of the wrong
//! length or a negative weight is reported as in every other epistat crate.
//! The few input errors whose payload the shared type cannot carry, such as
//! the row of a response outside the family's support, have variants of their
//! own. The other variants are failures of the computation on accepted input.
//! [`Classify`] gives a binding the kind and a stable code.

use epistat_core::{
    Classify, CoefficientError, Concept, Concern, Diagnostics, FitError, FitPolicy, InputError,
    Refusal, check,
};
use epistat_linalg::MatRef;
use rayon::prelude::*;

/// Why a model could not be fitted or a quantity of a fit could not be
/// formed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// The input cannot be used: an argument of the wrong length, a value
    /// that is not finite, a weight that is negative, a control outside its
    /// range.
    #[error(transparent)]
    Input(#[from] InputError),
    /// A response lies outside the support of the family, or a
    /// class label outside the classes.
    #[error("response {row} is {value}, outside the model's support")]
    Response {
        /// The row of the response.
        row: usize,
        /// Its value.
        value: f64,
    },
    /// Codes of a factor, of a cluster variable or of a group
    /// are not usable, an outcome has too few categories, or two fits
    /// compared are not nested.
    #[error("{0}")]
    Invalid(&'static str),
    /// A cluster of a GEE has two rows at one wave.
    #[error("cluster {cluster} has two rows at wave {wave}")]
    DuplicateWave {
        /// The cluster label.
        cluster: u32,
        /// The wave.
        wave: u32,
    },
    /// A column of an ordinal model's design is constant and
    /// not zero: the thresholds are the intercepts of the model.
    #[error("column {column} is constant, and the thresholds already are the intercepts")]
    Intercept {
        /// The column.
        column: usize,
    },
    /// Column `column` of the design is taken as the
    /// intercept, by a ridge that spares it or a penalty that leaves it out,
    /// but is not constant.
    #[error("column {column} is taken as the intercept but is not constant")]
    NotIntercept {
        /// The column.
        column: usize,
    },
    /// A class or category of the outcome has no row with
    /// positive weight.
    #[error("class {class} has no row with positive weight")]
    EmptyClass {
        /// The class.
        class: usize,
    },
    /// The response does not vary, so glmnet's scaling
    /// is undefined.
    #[error("the response has no weighted variation to scale by")]
    ConstantResponse,
    /// The model does not do what the options ask: a link or
    /// family it is not defined for, a covariance it does not have.
    #[error("not available: {what}")]
    Unsupported {
        /// What was asked for.
        what: &'static str,
    },
    /// The first iterate left the model's domain, with no
    /// earlier one to halve toward.
    #[error("no valid coefficients were found; supply starting values")]
    NoValidStart,
    /// Halving a step did not bring the fit back into the
    /// domain.
    #[error("the step could not be corrected by halving")]
    StepHalving,
    /// An inner step with no result of its own did not converge: the
    /// demeaning of column `column`, a constrained fit of a profile, or a
    /// fit that finds a likelihood above the maximum it profiles. A fit that
    /// has a result and did not converge is refused with the fit inside.
    #[error("no convergence in {iterations} iterations")]
    NotConverged {
        /// The iterations run.
        iterations: usize,
        /// The demeaned column, for the absorption of fixed effects.
        column: Option<usize>,
    },
    /// Column `column` of the design is a combination of the
    /// columns before it, where a fit must have every coefficient.
    #[error("design column {column} is aliased")]
    Aliased {
        /// The first aliased column.
        column: usize,
    },
    /// The information matrix is singular.
    #[error("the information matrix is singular")]
    Singular,
    /// The estimated unstructured correlation
    /// matrix of a GEE is not positive definite.
    #[error("the estimated unstructured correlation matrix is not positive definite")]
    NotPositiveDefinite,
    /// The estimated correlation of a GEE is outside
    /// the range for which the working correlation matrix is positive definite.
    #[error(
        "the estimated correlation {0} gives a working correlation that is not positive definite"
    )]
    CorrelationRange(f64),
    /// A quantity the computation needs does not exist for
    /// this input, such as a dispersion without residual degrees of freedom or
    /// a correlation without pairs of rows.
    #[error("undefined: {0}")]
    Undefined(&'static str),
    /// The design could not be reduced to its identifiable columns.
    #[error(transparent)]
    Design(epistat_linalg::Error),
    /// A linear system could not be solved.
    #[error(transparent)]
    Solve(#[from] epistat_linalg::Error),
    /// A sandwich variance or cluster sum could not be formed.
    #[error(transparent)]
    Inference(Box<epistat_inference::Error>),
    /// Data passed with a fit are not the data it was
    /// fitted to, as their linear predictor or deviance shows.
    #[error("the data are not those the fit was made from")]
    OtherData,
    /// A linear programme of the separation check could not be solved.
    #[error(transparent)]
    Programme(Box<epistat_optim::Error>),
    /// A coefficient table could not be formed.
    #[error(transparent)]
    Table(epistat_stats::Error),
    /// A fixed-point sum met a term or reached a total it cannot hold.
    #[error(transparent)]
    Sum(epistat_stats::Error),
    /// A fit was refused for a concern its specification does not accept,
    /// such as separation or non-convergence; the refused fit itself is in
    /// the [`FitError`] the fit returned.
    #[error(transparent)]
    Refused(Box<Refusal>),
    /// A coefficient asked for by name is not in the fit, or has no
    /// estimate or ratio.
    #[error(transparent)]
    Coefficient(#[from] CoefficientError),
}

impl From<epistat_inference::Error> for Error {
    fn from(error: epistat_inference::Error) -> Self {
        Self::Inference(Box::new(error))
    }
}

impl From<Refusal> for Error {
    fn from(error: Refusal) -> Self {
        Self::Refused(Box::new(error))
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::Design(error) | Self::Solve(error) => error.code(),
            Self::Inference(error) => error.code(),
            Self::Table(error) | Self::Sum(error) => error.code(),
            Self::Programme(error) => error.code(),
            Self::Refused(refusal) => refusal.code(),
            Self::Coefficient(error) => error.code(),
            Self::Response { .. }
            | Self::OtherData
            | Self::Invalid(_)
            | Self::NotIntercept { .. } => Concept::Domain,
            Self::DuplicateWave { .. } => Concept::Duplicate,
            Self::EmptyClass { .. } => Concept::Empty,
            Self::Unsupported { .. } => Concept::UnsupportedOption,
            Self::NoValidStart
            | Self::StepHalving
            | Self::NotPositiveDefinite
            | Self::CorrelationRange(_) => Concept::Numerical,
            Self::NotConverged { .. } => Concept::NotConverged,
            Self::Intercept { .. } | Self::Aliased { .. } | Self::Singular => Concept::Singular,
            Self::ConstantResponse | Self::Undefined(_) => Concept::Undefined,
        }
    }

    /// `"epistat-glm"`, or for a wrapped error of another crate, or a
    /// refusal, the crate that raised it.
    fn origin(&self) -> &'static str {
        match self {
            Self::Design(error) | Self::Solve(error) => error.origin(),
            Self::Inference(error) => error.origin(),
            Self::Table(error) | Self::Sum(error) => error.origin(),
            Self::Programme(error) => error.origin(),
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

/// The crate name every error raised here reports as its origin.
pub(crate) const ORIGIN: &str = "epistat-glm";

/// The refusal of separated data, found by
/// [`separation::check`](crate::separation::check) before a fit that then
/// failed or was not run: coded `fit.separation`, with the separated
/// columns `columns` by name and `policy`'s acceptances in its diagnostics.
pub(crate) fn separation_refusal(policy: FitPolicy, columns: Vec<String>) -> Error {
    let diagnostics = Diagnostics::new(policy.into()).with_separation(columns);
    Error::from(Refusal::new(Concern::Separation, ORIGIN, diagnostics))
}

/// `found` equals `expected`, or [`InputError::Length`].
pub(crate) fn length(what: &'static str, expected: usize, found: usize) -> Result<(), Error> {
    Ok(check::same_length(what, expected, found)?)
}

/// Every value is finite, or [`InputError::NotFinite`] at the first that is
/// not.
pub(crate) fn finite(what: &'static str, values: &[f64]) -> Result<(), Error> {
    Ok(check::finite(what, values)?)
}

/// Every entry of `x` is finite, or [`InputError::NotFinite`] with the first
/// row that holds an entry that is not.
///
/// Each column is read in blocks of rows, the blocks of all columns in
/// parallel, or in turn inside `epistat_linalg::serial::run`, and the first
/// row is the least of the rows the blocks find.
pub(crate) fn finite_matrix(what: &'static str, x: MatRef<'_, f64>) -> Result<(), Error> {
    const BLOCK: usize = 1 << 16;
    let n = x.nrows();
    let blocks = n.div_ceil(BLOCK);
    let first_in = |task: usize| {
        let (j, block) = (task / blocks, task % blocks);
        let rows = block * BLOCK..((block + 1) * BLOCK).min(n);
        let column = x.col(j).subrows(rows.start, rows.len());
        let found = match column.try_as_col_major() {
            Some(column) => match check::finite(what, column.as_slice()) {
                Err(InputError::NotFinite { row, .. }) => Some(row),
                _ => None,
            },
            None => (0..rows.len()).find(|&i| !column[i].is_finite()),
        };
        found.map(|row| rows.start + row)
    };
    let tasks = 0..x.ncols() * blocks;
    let first = if crate::columns::rows::serial() {
        tasks.filter_map(first_in).min()
    } else {
        tasks.into_par_iter().filter_map(first_in).min()
    };
    first.map_or(Ok(()), |row| {
        Err(InputError::NotFinite {
            what,
            row,
            column: None,
        }
        .into())
    })
}

/// Every weight is finite and not negative, or the error of the first that is
/// not, as [`weight_error`] gives it.
pub(crate) fn weights(what: &'static str, values: &[f64]) -> Result<(), Error> {
    values
        .iter()
        .position(|&w| !(w.is_finite() && w >= 0.0))
        .map_or(Ok(()), |row| Err(weight_error(what, row, values[row])))
}

/// The error of a weight `value` at `row` that is negative or not finite:
/// [`InputError::NotFinite`] for NaN or an infinity, [`InputError::Domain`]
/// for a negative weight.
pub(crate) fn weight_error(what: &'static str, row: usize, value: f64) -> Error {
    if value.is_finite() {
        InputError::Domain {
            what,
            value,
            domain: "[0, inf)",
            row: Some(row),
        }
        .into()
    } else {
        InputError::NotFinite {
            what,
            row,
            column: None,
        }
        .into()
    }
}

/// A convergence tolerance is positive and finite.
pub(crate) fn tolerance(what: &'static str, value: f64) -> Result<(), Error> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(InputError::Domain {
            what,
            value,
            domain: "(0, inf)",
            row: None,
        }
        .into())
    }
}

/// An iteration limit is at least 1.
pub(crate) fn iterations(what: &'static str, value: usize) -> Result<(), Error> {
    if value >= 1 {
        Ok(())
    } else {
        Err(InputError::Domain {
            what,
            value: 0.0,
            domain: "at least 1",
            row: None,
        }
        .into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first row with an entry that is not finite, column by column with
    /// each search stopped at the row found so far.
    fn first_by_columns(x: MatRef<'_, f64>) -> Option<usize> {
        let mut first: Option<usize> = None;
        for j in 0..x.ncols() {
            let column = x.col(j);
            let limit = first.unwrap_or(x.nrows());
            if let Some(row) = (0..limit).find(|&i| !column[i].is_finite()) {
                first = Some(row);
            }
        }
        first
    }

    #[test]
    fn the_first_row_not_finite_is_found_in_blocks() {
        use epistat_linalg::Mat;
        let n = 150_000;
        let cases: [&[(usize, usize, f64)]; 6] = [
            &[],
            &[(0, 0, f64::NAN)],
            &[(n - 1, 2, f64::INFINITY)],
            &[(140_000, 0, f64::NAN), (70_000, 2, f64::NEG_INFINITY)],
            &[
                (65_536, 1, f64::NAN),
                (65_535, 2, f64::NAN),
                (131_072, 0, f64::NAN),
            ],
            &[(3, 2, f64::INFINITY), (3, 0, f64::NAN)],
        ];
        for bad in cases {
            let mut x = Mat::from_fn(n, 3, |i, j| (i * 3 + j) as f64 * 0.5 - 1e5);
            for &(i, j, v) in bad {
                x[(i, j)] = v;
            }
            let expected = first_by_columns(x.as_ref());
            let row_major = x.transpose().to_owned();
            for view in [x.as_ref(), row_major.transpose()] {
                for found in
                    epistat_testkit::on_threads(&[1, 4], || match finite_matrix("x", view) {
                        Err(Error::Input(InputError::NotFinite { row, .. })) => Some(row),
                        _ => None,
                    })
                {
                    assert_eq!(found, expected, "{bad:?}");
                }
            }
        }
    }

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
            (
                Error::Response {
                    row: 0,
                    value: -1.0,
                },
                Concept::Domain,
            ),
            (Error::Invalid("codes"), Concept::Domain),
            (
                Error::DuplicateWave {
                    cluster: 1,
                    wave: 2,
                },
                Concept::Duplicate,
            ),
            (Error::Intercept { column: 0 }, Concept::Singular),
            (Error::NotIntercept { column: 0 }, Concept::Domain),
            (Error::OtherData, Concept::Domain),
            (Error::EmptyClass { class: 1 }, Concept::Empty),
            (Error::ConstantResponse, Concept::Undefined),
            (
                Error::Unsupported { what: "a link" },
                Concept::UnsupportedOption,
            ),
            (Error::NoValidStart, Concept::Numerical),
            (Error::StepHalving, Concept::Numerical),
            (
                Error::NotConverged {
                    iterations: 25,
                    column: None,
                },
                Concept::NotConverged,
            ),
            (Error::Aliased { column: 2 }, Concept::Singular),
            (Error::Singular, Concept::Singular),
            (Error::NotPositiveDefinite, Concept::Numerical),
            (Error::CorrelationRange(1.5), Concept::Numerical),
            (Error::Undefined("the dispersion"), Concept::Undefined),
        ];
        for (error, concept) in &own {
            assert_eq!(error.code(), *concept, "{error:?}");
            assert_eq!(error.origin(), ORIGIN, "{error:?}");
        }
        let wrapped = Error::from(InputError::Empty { what: "y" });
        assert_eq!(wrapped.code(), Concept::Empty);
        let solve = Error::Solve(epistat_linalg::Error::Singular);
        assert_eq!(solve.code(), Concept::Singular);
        assert_eq!(solve.origin(), "epistat-linalg");
        let separated = separation_refusal(FitPolicy::strict(), vec!["x".into()]);
        assert_eq!(separated.code(), Concept::Separation);
        assert_eq!(separated.origin(), ORIGIN);
    }

    #[test]
    fn weights_name_the_first_bad_row() {
        assert!(weights("weights", &[1.0, 0.0, 2.0]).is_ok());
        assert_eq!(
            weights("weights", &[1.0, -2.0, f64::NAN]),
            Err(Error::Input(InputError::Domain {
                what: "weights",
                value: -2.0,
                domain: "[0, inf)",
                row: Some(1)
            }))
        );
        assert_eq!(
            weights("weights", &[1.0, f64::INFINITY]),
            Err(Error::Input(InputError::NotFinite {
                what: "weights",
                row: 1,
                column: None
            }))
        );
    }
}
