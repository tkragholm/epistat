//! The four traits every method shares: [`Estimator`], [`Fitted`],
//! [`Tidy`] and [`Predict`].
//!
//! A method is a specification that fits a [`Table`]:
//! `Spec::new(required).setters().fit(&table)`. Because every estimator
//! reads the same table type, [`Estimator`] is object-safe, and one
//! implementation serves every model for the bootstrap, the pooling of
//! imputed fits, standardisation and the bindings' registry.
//!
//! - [`Estimator`]: a specification that fits, and refits with resample
//!   counts as frequency weights.
//! - [`Fitted`]: what every fit has: diagnostics, a one-row summary, a long
//!   table for the bindings, and a printed form.
//! - [`Tidy`]: a fit with a coefficient table.
//! - [`Predict`]: a fit that predicts for new rows.
//!
//! A sketch of a fit and its specification:
//!
//! ```
//! use core::fmt;
//!
//! use epistat_core::{
//!     Acceptances, Col, Diagnostics, Estimator, FitError, Fitted, Glance, InputError, Table,
//! };
//!
//! /// The mean of a column.
//! struct Mean {
//!     column: String,
//! }
//!
//! struct MeanFit {
//!     mean: f64,
//!     n: usize,
//!     diagnostics: Diagnostics,
//! }
//!
//! impl fmt::Display for MeanFit {
//!     fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
//!         write!(f, "mean {} of {} rows", self.mean, self.n)
//!     }
//! }
//!
//! impl Fitted for MeanFit {
//!     type Error = InputError;
//!
//!     fn diagnostics(&self) -> &Diagnostics {
//!         &self.diagnostics
//!     }
//!
//!     fn glance(&self) -> Glance {
//!         Glance::new(self.n, self.n)
//!     }
//!
//!     fn to_table(&self) -> Table<'static> {
//!         Table::builder()
//!             .col("estimate", Col::from_vec(vec![self.mean]))
//!             .build()
//!             .expect("one column")
//!     }
//! }
//!
//! impl Estimator for Mean {
//!     type Fit = MeanFit;
//!     type Error = InputError;
//!
//!     fn fit(&self, data: &Table<'_>) -> Result<MeanFit, FitError<MeanFit, InputError>> {
//!         self.fit_resampled(data, &vec![1; data.n_rows()])
//!     }
//!
//!     fn fit_resampled(
//!         &self,
//!         data: &Table<'_>,
//!         counts: &[u32],
//!     ) -> Result<MeanFit, FitError<MeanFit, InputError>> {
//!         let _column = data.column("outcome", &self.column)?;
//!         let n: u32 = counts.iter().sum();
//!         let fit = MeanFit {
//!             mean: 0.0,
//!             n: n as usize,
//!             diagnostics: Diagnostics::new(Acceptances::none()),
//!         };
//!         FitError::check(fit, "an example")
//!     }
//! }
//!
//! // Object-safe: a registry can hold any estimator of a given fit and error.
//! let _estimators: Vec<Box<dyn Estimator<Fit = MeanFit, Error = InputError>>> =
//!     vec![Box::new(Mean { column: "y".to_owned() })];
//! ```

use core::fmt;

use crate::coefficients::{CoefficientError, Coefficients, Glance, VarianceKind};
use crate::diagnostics::Diagnostics;
use crate::error::{Classify, ErrorKind};
use crate::estimate::Estimate;
use crate::level::Level;
use crate::refusal::FitError;
use crate::table::Table;
use crate::time::Horizon;

/// A specification that fits a table.
///
/// `fit` returns the fit, a refused fit inside [`FitError::Refused`] when a
/// concern the specification does not accept is present, or the crate's
/// error inside [`FitError::Failed`].
pub trait Estimator {
    /// The fit.
    type Fit: Fitted;
    /// The error of the specification's crate.
    type Error: Classify;

    /// The fit of the specification to `data`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit for a concern present and not
    /// accepted, and [`FitError::Failed`] when there is no fit: a role
    /// unset, a column missing or of the wrong kind, input the method
    /// cannot use.
    fn fit(&self, data: &Table<'_>) -> Result<Self::Fit, FitError<Self::Fit, Self::Error>>;

    /// The same fit with row `i` counted `counts[i]` times, as frequency
    /// weights: the refit of a resampling driver. A row with a count of 0
    /// is left out.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), and the crate's `input.length` error when
    /// `counts` has a length other than the table's number of rows.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<Self::Fit, FitError<Self::Fit, Self::Error>>;
}

/// What every fit has.
///
/// The printed form names the estimand, the comparison group where there is
/// one, and the variance, and ends with the [`Diagnostics`] lines, so an
/// accepted concern is printed with the result.
pub trait Fitted: fmt::Display {
    /// The error of the fit's crate, for the calls a fit answers.
    type Error: Classify;

    /// How the fit was reached: convergence, separation, skipped cells,
    /// dropped rows, and the acceptances in force.
    fn diagnostics(&self) -> &Diagnostics;

    /// The one-row summary of the fit, as broom's `glance`.
    fn glance(&self) -> Glance;

    /// The fit as one long, owned table, the form the bindings export.
    /// Undefined numbers are nulls, never NaN. A fit that has no coefficient
    /// table gives one without rows.
    ///
    /// # Panics
    ///
    /// For a fit whose table is its coefficients, when they cannot be
    /// formed into one, as [`Tidy::default_table`].
    fn to_table(&self) -> Table<'static>;
}

/// A fit with a coefficient table.
///
/// ```
/// use core::fmt;
///
/// use epistat_core::{
///     Acceptances, Coefficients, Covariance, Diagnostics, EffectScale, Fitted, Glance,
///     InputError, Level, Table, Tidy, VarianceKind,
/// };
///
/// struct Fit {
///     diagnostics: Diagnostics,
/// }
///
/// impl fmt::Display for Fit {
///     fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
///         f.write_str("an empty model")
///     }
/// }
///
/// impl Fitted for Fit {
///     type Error = InputError;
///
///     fn diagnostics(&self) -> &Diagnostics {
///         &self.diagnostics
///     }
///
///     fn glance(&self) -> Glance {
///         Glance::new(10, 10)
///     }
///
///     fn to_table(&self) -> Table<'static> {
///         Table::builder().build().expect("no columns")
///     }
/// }
///
/// impl Tidy for Fit {
///     fn coefficients(
///         &self,
///         level: Level,
///         variance: VarianceKind,
///     ) -> Result<Coefficients, InputError> {
///         Coefficients::new(
///             Vec::new(),
///             Covariance::new(0, Vec::new())?,
///             level,
///             variance,
///             EffectScale::Identity,
///         )
///     }
///
///     fn default_variance(&self) -> VarianceKind {
///         VarianceKind::ModelBased
///     }
///
///     fn level(&self) -> Level {
///         Level::P95
///     }
/// }
///
/// let fit = Fit { diagnostics: Diagnostics::new(Acceptances::none()) };
/// let table = fit.tidy()?;
/// assert_eq!(table.variance(), VarianceKind::ModelBased);
/// assert_eq!(table.level(), Level::P95);
/// # Ok::<(), InputError>(())
/// ```
pub trait Tidy: Fitted {
    /// The coefficient table with intervals at `level` and standard errors
    /// from the covariance `variance` names.
    ///
    /// # Errors
    ///
    /// An error of the kind [`ErrorKind::Unsupported`] when the fit has no
    /// such covariance, such as a robust variance for a fit without one, and
    /// of another kind when the table cannot be built.
    fn coefficients(
        &self,
        level: Level,
        variance: VarianceKind,
    ) -> Result<Coefficients, Self::Error>;

    /// The covariance this fit reports by default: the robust one where the
    /// specification has a cluster role, otherwise the one R's `summary`
    /// prints for the same model. Each fit documents its choice.
    fn default_variance(&self) -> VarianceKind;

    /// The level of the fit's specification, at which it reports every
    /// interval.
    fn level(&self) -> Level;

    /// The coefficient table at the specification's level, with the default
    /// variance.
    ///
    /// # Errors
    ///
    /// As [`coefficients`](Self::coefficients).
    fn tidy(&self) -> Result<Coefficients, Self::Error> {
        self.coefficients(self.level(), self.default_variance())
    }

    /// The table of [`tidy`](Self::tidy), `None` for a fit that has none:
    /// one whose default covariance was not computed, for which `tidy` gives
    /// an error of the kind [`ErrorKind::Unsupported`].
    ///
    /// # Panics
    ///
    /// With the message of the error when `tidy` fails for any other reason,
    /// such as a coefficient that is not finite or two with one name. Call
    /// `tidy` to have the error itself.
    fn default_table(&self) -> Option<Coefficients> {
        match self.tidy() {
            Ok(table) => Some(table),
            Err(error) if error.kind() == ErrorKind::Unsupported => None,
            Err(error) => panic!("the coefficient table of a fit could not be formed: {error}"),
        }
    }

    /// The long form of [`default_table`](Self::default_table), as
    /// [`Coefficients::to_table`] gives it, and the same columns without
    /// rows when the fit has no coefficient table. A fit's
    /// [`Fitted::to_table`] returns it when the coefficients are the whole
    /// result.
    ///
    /// # Panics
    ///
    /// As [`default_table`](Self::default_table).
    fn tidy_table(&self) -> Table<'static> {
        self.default_table()
            .map_or_else(Coefficients::empty_table, |table| table.to_table())
    }

    /// The coefficient named `name` on the scale it was fitted on, from
    /// [`tidy`](Self::tidy), as [`Coefficients::estimate`] gives it.
    ///
    /// # Errors
    ///
    /// As [`tidy`](Self::tidy), and a [`CoefficientError`] for a name the
    /// fit does not have or a coefficient it did not estimate.
    fn estimate(&self, name: &str) -> Result<Estimate, Self::Error>
    where
        Self::Error: From<CoefficientError>,
    {
        Ok(self.tidy()?.estimate(name)?)
    }

    /// The coefficient named `name` exponentiated, a hazard, odds, risk or
    /// rate ratio, from [`tidy`](Self::tidy), as [`Coefficients::ratio`]
    /// gives it.
    ///
    /// # Errors
    ///
    /// As [`estimate`](Self::estimate), and a [`CoefficientError`] for a
    /// fit on the identity scale, which has no ratio.
    fn ratio(&self, name: &str) -> Result<Estimate, Self::Error>
    where
        Self::Error: From<CoefficientError>,
    {
        Ok(self.tidy()?.ratio(name)?)
    }
}

/// What a prediction is of.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Prediction {
    /// The linear predictor, R's `type = "link"` or `"lp"`.
    Link,
    /// The mean of the outcome, R's `type = "response"`.
    Response,
    /// The risk of the event by a horizon.
    Risk(Horizon),
    /// The probability of being event-free at a horizon.
    Survival(Horizon),
}

impl Prediction {
    /// The risk of the event by `horizon`, such as `Prediction::risk(5.0)`.
    #[must_use]
    pub fn risk(horizon: impl Into<Horizon>) -> Self {
        Self::Risk(horizon.into())
    }

    /// The probability of being event-free at `horizon`.
    #[must_use]
    pub fn survival(horizon: impl Into<Horizon>) -> Self {
        Self::Survival(horizon.into())
    }
}

/// A fit that predicts for new rows.
pub trait Predict: Fitted {
    /// One row per row of `new`, in its order, null where a row cannot be
    /// predicted. The fit rebuilds its design from `new` with its own factor
    /// levels and basis, and refuses a level it did not see.
    ///
    /// # Errors
    ///
    /// When a column the fit needs is missing or of the wrong kind, or
    /// `new` holds a factor level the fit did not see.
    fn predict(&self, new: &Table<'_>, what: Prediction) -> Result<Table<'static>, Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Acceptances, Concept, Covariance, EffectScale, Term};

    /// The error of a fit whose table cannot be given, with its concept.
    #[derive(Debug)]
    struct Failure(Concept);

    impl fmt::Display for Failure {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("no table")
        }
    }

    impl core::error::Error for Failure {}

    impl Classify for Failure {
        fn code(&self) -> Concept {
            self.0
        }

        fn origin(&self) -> &'static str {
            "test"
        }
    }

    /// A fit of one coefficient, or one whose table fails.
    struct Fit {
        failure: Option<Concept>,
        diagnostics: Diagnostics,
    }

    impl Fit {
        fn new(failure: Option<Concept>) -> Self {
            Self {
                failure,
                diagnostics: Diagnostics::new(Acceptances::none()),
            }
        }
    }

    impl fmt::Display for Fit {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a fit")
        }
    }

    impl Fitted for Fit {
        type Error = Failure;

        fn diagnostics(&self) -> &Diagnostics {
            &self.diagnostics
        }

        fn glance(&self) -> Glance {
            Glance::new(1, 1)
        }

        fn to_table(&self) -> Table<'static> {
            self.tidy_table()
        }
    }

    impl Tidy for Fit {
        fn coefficients(
            &self,
            level: Level,
            variance: VarianceKind,
        ) -> Result<Coefficients, Failure> {
            if let Some(concept) = self.failure {
                return Err(Failure(concept));
            }
            let term = Term::new("x", Some(Estimate::point(1.0)), None);
            let covariance = Covariance::new(1, vec![None]).unwrap();
            Ok(Coefficients::new(
                vec![term],
                covariance,
                level,
                variance,
                EffectScale::Identity,
            )
            .unwrap())
        }

        fn default_variance(&self) -> VarianceKind {
            VarianceKind::ModelBased
        }

        fn level(&self) -> Level {
            Level::P95
        }
    }

    #[test]
    fn a_fit_without_a_covariance_has_a_table_without_rows() {
        assert_eq!(Fit::new(None).to_table().n_rows(), 1);
        let none = Fit::new(Some(Concept::UnsupportedOption));
        assert!(none.default_table().is_none());
        assert_eq!(none.to_table().n_rows(), 0);
    }

    #[test]
    #[should_panic(expected = "the coefficient table of a fit could not be formed: no table")]
    fn a_table_that_cannot_be_formed_is_not_an_empty_one() {
        let _ = Fit::new(Some(Concept::NotFinite)).to_table();
    }
}
