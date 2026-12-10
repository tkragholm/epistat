//! The canonical 2x2 difference in means of a repeated cross-section, read
//! from a table.

use epistat_core::{
    Acceptances, CodeOrder, Diagnostics, Estimate, FitError, Level, Missing, Table, WeightKind,
    Weights,
};

use super::data::two_by_two;
use super::with_data;
use crate::error::Error;
use crate::methods::bind::{Arms, BoundTwoPeriods, TwoPeriodRoles, required};

epistat_core::spec! {
    /// The canonical 2x2 difference in means of a repeated cross-section
    /// without covariates: the change of the treated arm's weighted mean
    /// minus the comparison arm's, with the standard error from the four
    /// cell variances (see [`engine::two_by_two`](crate::engine::two_by_two)).
    ///
    /// [`fit`](Self::fit) reads one row per observation: the period, with
    /// exactly two distinct values, the later the post-treatment period;
    /// whether the row is in the treated arm; the outcome; and optionally
    /// prior weights.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_did::two_period::TwoByTwo;
    ///
    /// let table = Table::builder()
    ///     .col("treated", &[true, true, true, true, false, false, false, false][..])
    ///     .col("year", vec![1_i64, 1, 2, 2, 1, 1, 2, 2])
    ///     .col("y", vec![1.0, 1.2, 4.1, 3.9, 1.1, 0.9, 2.0, 2.1])
    ///     .build()?;
    /// let fit = TwoByTwo::new()
    ///     .period("year")
    ///     .treated("treated")
    ///     .outcome("y")
    ///     .fit(&table)?;
    /// assert!((fit.effect().estimate - 1.85).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Debug, Clone, PartialEq)]
    pub struct TwoByTwo {
        optional {
            /// The confidence level of the normal interval.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role reads does:
            /// [`Missing::Error`], the default, refuses it, and
            /// [`Missing::DropRows`] leaves the row out and counts it in the
            /// diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the period, with two distinct values.
            period / get_period: String as into, r "tname";
            /// The column of whether the row is in the treated arm.
            treated / get_treated: String as into, r "dname";
            /// The column of the outcome.
            outcome / get_outcome: String as into, r "yname";
            /// The prior weights, `Weights::prior(column)`, positive;
            /// weights of another kind are refused.
            weights / get_weights: Weights, r "weightsname";
        }
    }
}

impl TwoByTwo {
    /// The columns the roles name.
    fn roles(&self) -> Result<TwoPeriodRoles<'_>, Error> {
        Ok(TwoPeriodRoles {
            method: "TwoByTwo",
            id: None,
            period: self.period.as_ref(),
            outcome: self.outcome.as_ref(),
            change: None,
            arms: Arms::Treated(required(self.treated.as_ref(), "treated")?),
            covariates: None,
            weights: self.weights.as_ref(),
            weight_kind: WeightKind::Prior,
            cluster: None,
            cluster_order: CodeOrder::Natural,
            missing_pre: false,
            missing: self.missing,
        })
    }

    /// The 2x2 difference in means of the columns of `table` that the roles
    /// name.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing, of the wrong kind or null, or a period
    /// column without exactly two values, and [`Error::EmptyCell`] for an
    /// arm and period without rows.
    pub fn fit(&self, table: &Table<'_>) -> Result<TwoByTwoFit, FitError<TwoByTwoFit, Error>> {
        let bound = BoundTwoPeriods::read(&self.roles()?, table)?;
        bound.dropped.record(self.fit_bound(&bound))
    }

    /// The 2x2 difference in means of a bound sample.
    fn fit_bound(
        &self,
        bound: &BoundTwoPeriods,
    ) -> Result<TwoByTwoFit, FitError<TwoByTwoFit, Error>> {
        let n = bound.pre.len();
        let estimate = with_data(bound, |data| two_by_two(data, self.level))??;
        Ok(TwoByTwoFit {
            estimate,
            n,
            level: self.level,
            diagnostics: Diagnostics::new(Acceptances::none()),
        })
    }
}

two_period_estimator!(TwoByTwo, TwoByTwoFit);

/// A 2x2 difference in means.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct TwoByTwoFit {
    estimate: Estimate,
    n: usize,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
}

impl TwoByTwoFit {
    /// The difference in differences of the weighted cell means, with its
    /// standard error, normal interval and p-value; a part that is not
    /// finite is `None`.
    #[must_use]
    pub const fn effect(&self) -> &Estimate {
        &self.estimate
    }

    /// The rows used.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }
}
