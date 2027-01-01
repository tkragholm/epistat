//! Covariate balance between two groups, such as treated and control
//! samples after matching or weighting.
//!
//! [`BalanceTable`] summarises the balance of each covariate of a table, as
//! cobalt's `bal.tab` does, and [`KolmogorovSmirnov`] tests whether one
//! covariate has the same distribution in both groups, as R's `ks.test`.
//! The treatment role splits the rows into the treated and the others, and
//! every difference and ratio is the treated against the others.
//!
//! ```
//! use epistat_core::Table;
//! use epistat_epi::balance::{BalanceTable, KolmogorovSmirnov};
//!
//! let data = Table::builder()
//!     .col("treated", &[true, true, true, false, false, false])
//!     .col("age", &[52.0, 61.0, 47.0, 50.0, 58.0, 44.0])
//!     .col("sex", &["F", "M", "F", "M", "M", "F"])
//!     .build()?;
//! let balance = BalanceTable::new().treatment("treated").terms(["age", "sex"]).apply(&data)?;
//! let age = balance.get("age").expect("a row for age");
//! assert!(age.smd().is_some());
//! assert!(balance.get("sex[F]").is_some());
//!
//! let ks = KolmogorovSmirnov::new().outcome("age").treatment("treated").test(&data)?;
//! assert!(ks.is_exact());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What the table holds
//!
//! A numeric covariate has one row: the mean and the variance in each
//! group, the standardised mean difference, the variance ratio, and the mean
//! and the largest distance between the two empirical distribution functions
//! (eCDF) and between the two empirical quantile functions (eQQ). A factor
//! has one row per level, named `column[level]`, with the proportion in each
//! group, the variance of the level's 0 and 1 indicator and the standardised
//! difference of the proportions, and one row for the factor as a whole with
//! Cramér's V. The formulas are those of [`crate::engine::balance`].
//!
//! Without weights the means and variances are the sample ones, with
//! divisor $n - 1$. With weights $w_i$ and $W = \sum_i w_i$ in a group, the
//! mean is $\bar x = \sum_i w_i x_i / W$ and the variance
//!
//! $$
//! \operatorname{var} = \frac{\sum_i w_i (x_i - \bar x)^2}{D},
//! \qquad
//! D = \begin{cases}
//! W - \sum_i w_i^2 / W, & \text{prior and sampling weights,} \cr
//! W - 1, & \text{frequency weights,}
//! \end{cases}
//! $$
//!
//! the reliability-weight divisor that cobalt and MatchIt use for any
//! weights, and the divisor of the expanded rows for counts. The distances
//! are then the weighted ones, and Cramér's V is formed from the weight of
//! each level. The standardised mean difference divides by the square root
//! of the mean of the two groups' variances in the same weighted sample.
//! cobalt divides by the standard deviation of the unweighted sample by
//! default, so after weighting the two differ.
//!
//! # Against a reference sample
//!
//! Matching and weighting change the spread of a covariate as well as its
//! means, so differences before and after are comparable only on one scale
//! \[1\]. [`BalanceTable::apply_against`] takes that scale from a reference
//! table, such as the sample before matching:
//!
//! $$
//! d = \frac{\bar x_1 - \bar x_0}{\sqrt{(s_1^2 + s_0^2) / 2}},
//! $$
//!
//! with $\bar x$ the weighted means of the sample compared and $s^2$ the
//! unweighted variances, divisor $n - 1$, of the two groups of the
//! reference, for a level those of its indicator. When only one group of the
//! reference has two known values its variance is the scale. A factor's
//! levels are those of the reference, and a value of the sample that is
//! none of them counts among the known values of every level. The sample
//! itself, given as its own reference, has cobalt's default scale.
//!
//! # The units behind a row
//!
//! Each row counts the distinct units of the `id` role, or the rows without
//! it, in each group: see [`GroupUnits`].
//!
//! Without weights the eQQ distance reads both groups by R's type 7
//! quantile; with weights it reads the larger group as a step function, as
//! `summary.matchit()` does, so unit weights do not give the unweighted
//! eQQ distance.
//!
//! A statistic that is undefined, such as a variance ratio with a group of
//! one row, is `None`.
//!
//! # References
//!
//! 1. Stuart EA. Matching methods for causal inference: a review and a look
//!    forward. Statistical Science 2010;25(1):1-21.

mod compare;

use core::fmt;

use epistat_core::{
    Classify, CodeOrder, Coded, Col, Column, Concept, InputError, Missing, Role, Table, Test,
    TextCol, WeightColumn, WeightKind, Weights,
};
use epistat_linalg::design::{Terms, Variable};

use self::compare::{Covariate, Groups, Values, recode};
use crate::Error;
use crate::engine::balance as engine;

/// A two-sample Kolmogorov-Smirnov test.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KsTest {
    test: Test,
    exact: bool,
}

impl KsTest {
    pub(crate) const fn new(test: Test, exact: bool) -> Self {
        Self { test, exact }
    }

    /// The test: the largest absolute difference between the two empirical
    /// distribution functions as the statistic, and the two-sided p-value.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }

    /// The largest absolute difference between the two empirical
    /// distribution functions.
    #[must_use]
    pub fn statistic(&self) -> f64 {
        self.test.statistic().unwrap_or(f64::NAN)
    }

    /// The two-sided p-value.
    #[must_use]
    pub fn p_value(&self) -> f64 {
        self.test.p_value().unwrap_or(f64::NAN)
    }

    /// Whether the p-value is the exact one; otherwise it is the limiting
    /// distribution of Kolmogorov.
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        self.exact
    }
}

impl AsRef<Test> for KsTest {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for KsTest {
    /// The name of the test with the kind of its p-value, then
    /// `D = 0.250, p = 0.031`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = if self.exact { "exact" } else { "asymptotic" };
        writeln!(f, "Two-sample Kolmogorov-Smirnov test, {kind} p-value")?;
        write!(f, "{}", self.test)
    }
}

epistat_core::spec! {
    /// The two-sample Kolmogorov-Smirnov test of a numeric column between
    /// the treated rows and the others, R's `ks.test(x, y)`: exact given
    /// ties below $m n = 10000$, by Kolmogorov's limit from there on. The
    /// method is that of [`crate::engine::balance::ks_test`].
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_epi::balance::KolmogorovSmirnov;
    ///
    /// let data = Table::builder()
    ///     .col("treated", &[true, true, true, false, false, false])
    ///     .col("age", &[52.0, 61.0, 47.0, 30.0, 38.0, 44.0])
    ///     .build()?;
    /// let ks = KolmogorovSmirnov::new().outcome("age").treatment("treated").test(&data)?;
    /// assert!((ks.statistic() - 1.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct KolmogorovSmirnov {
        optional {
            /// What a null in a column the test reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The numeric column whose distributions are compared.
            outcome / get_outcome: String as into, r "x";
            /// The binary column that splits the rows into the two samples.
            treatment / get_treatment: String as into, r "y";
        }
    }
}

impl Default for KolmogorovSmirnov {
    fn default() -> Self {
        Self::new()
    }
}

impl KolmogorovSmirnov {
    /// The test of the table's columns; see the [type](Self).
    ///
    /// # Errors
    ///
    /// [`InputError::RoleNotSet`] without an `outcome` or a `treatment`;
    /// the errors of the role readers for a missing column, a column of
    /// another kind, a value that is not finite or a null under
    /// [`Missing::Error`]; and [`Error::Undefined`] when a sample has no
    /// rows.
    pub fn test(&self, data: &Table<'_>) -> Result<KsTest, Error> {
        let outcome = self
            .outcome
            .as_deref()
            .ok_or(InputError::RoleNotSet { role: "outcome" })?;
        let treatment = self
            .treatment
            .as_deref()
            .ok_or(InputError::RoleNotSet { role: "treatment" })?;
        let kept;
        let data = match self.missing {
            Missing::DropRows => {
                kept = data.select_when_read(&data.complete_rows(&[outcome, treatment])?)?;
                &kept
            }
            Missing::Error => data,
        };
        let x = Role::new("outcome", outcome).numeric(data)?;
        let arm = Role::new("treatment", treatment).binary(data)?;
        let (treated, untreated) = split(x.values(), arm.values());
        engine::ks_test(&treated, &untreated).map_err(|error| match error.code() {
            Concept::Undefined => no_arm(),
            _ => error,
        })
    }
}

epistat_core::spec! {
    /// The balance of each covariate between the treated rows and the
    /// others, as cobalt's `bal.tab`; see the [module](self) for what each
    /// row holds.
    ///
    /// The terms are main effects of numeric columns and factors: an `f64`
    /// column is numeric and a text, factor or bool column a factor, as
    /// [`Terms::add`] codes them, and an integer column is declared with
    /// [`Terms::numeric`] or [`Terms::factor`]. Splines and interactions
    /// are refused.
    ///
    /// ```
    /// use epistat_core::{Table, Weights};
    /// use epistat_epi::balance::BalanceTable;
    /// use epistat_linalg::design::Terms;
    ///
    /// let data = Table::builder()
    ///     .col("treated", &[true, true, true, false, false, false])
    ///     .col("parity", &[0_i32, 1, 2, 1, 1, 0])
    ///     .col("ipw", &[1.0, 1.0, 1.0, 2.0, 0.5, 1.5])
    ///     .build()?;
    /// let balance = BalanceTable::new()
    ///     .treatment("treated")
    ///     .terms(Terms::new().numeric("parity"))
    ///     .weights(Weights::sampling("ipw"))
    ///     .apply(&data)?;
    /// let parity = balance.get("parity").expect("a row for parity");
    /// assert_eq!(parity.means().map(|(treated, _)| treated), Some(1.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct BalanceTable {
        optional {
            /// What a null in a column the table reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in [`Balances::rows_dropped`].
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// Whether a null in a covariate leaves its row out of that
            /// covariate alone, each covariate compared over the rows where
            /// it is known. `missing` then governs the other roles.
            available / get_available: bool = false, r _;
            /// Whether a numeric covariate has the distances between the two
            /// distributions and between their quantiles, which sort the
            /// values of each group.
            distances / get_distances: bool = true, r _;
        }
        maybe {
            /// The binary column that splits the rows into the treated and
            /// the others.
            treatment / get_treatment: String as into, r "treat";
            /// The covariates.
            terms / get_terms: Terms as into, r "covs";
            /// The column of the weights and what they mean; see the
            /// [module](self) for how each kind enters the variances.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the units the rows belong to, counted behind
            /// each row of the result. Without it each row is a unit.
            id / get_id: String as into, r "id";
            /// The most levels a factor may have to get a row per level; one
            /// with more has only the row of the whole. No limit unless set.
            max_levels / get_max_levels: usize, r _;
        }
    }
}

impl Default for BalanceTable {
    fn default() -> Self {
        Self::new()
    }
}

impl BalanceTable {
    /// The balance of the table's covariates; see the [type](Self).
    ///
    /// # Errors
    ///
    /// [`InputError::RoleNotSet`] without a `treatment` or `terms`;
    /// [`InputError::Empty`] for terms without a variable; the errors of
    /// the role readers for a missing column, a column of another kind, a
    /// value that is not finite, a weight that is negative or a null under
    /// [`Missing::Error`]; [`Error::Invalid`] for an integer column the
    /// terms do not declare; [`Error::Unsupported`] for a spline or an
    /// interaction; and [`Error::Undefined`] when a group has no rows of
    /// positive weight.
    pub fn apply(&self, data: &Table<'_>) -> Result<Balances, Error> {
        self.compare(data, None)
    }

    /// The balance of the table's covariates with the standardised
    /// differences scaled by `reference`, and the levels of a factor taken
    /// from it; see the [module](self). The reference has the `treatment`
    /// and the `terms`, and is read without weights.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_epi::balance::BalanceTable;
    ///
    /// let before = Table::builder()
    ///     .col("treated", &[true, true, false, false, false, false])
    ///     .col("age", &[50.0, 60.0, 30.0, 40.0, 52.0, 58.0])
    ///     .build()?;
    /// let after = before.select(&[0, 1, 4, 5])?;
    /// let spec = BalanceTable::new().treatment("treated").terms("age");
    /// let smd = |balance: &epistat_epi::balance::Balances| {
    ///     balance.get("age").and_then(|age| age.smd())
    /// };
    /// assert!(smd(&spec.apply_against(&before, &before)?) > Some(0.9));
    /// assert_eq!(smd(&spec.apply_against(&after, &before)?), Some(0.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`apply`](Self::apply), for either table, and
    /// [`Error::Invalid`] for a covariate that is numeric in one table and a
    /// factor in the other.
    pub fn apply_against(
        &self,
        data: &Table<'_>,
        reference: &Table<'_>,
    ) -> Result<Balances, Error> {
        self.compare(data, Some(reference))
    }

    fn compare(&self, data: &Table<'_>, reference: Option<&Table<'_>>) -> Result<Balances, Error> {
        let treatment = self
            .treatment
            .as_deref()
            .ok_or(InputError::RoleNotSet { role: "treatment" })?;
        let terms = self
            .terms
            .as_ref()
            .ok_or(InputError::RoleNotSet { role: "terms" })?;
        let variables = main_effects(terms)?;

        let mut read: Vec<&str> = vec![treatment];
        if !self.available {
            read.extend(terms.columns());
        }
        let reference = reference
            .map(|table| self.complete(table, &read))
            .transpose()?;
        if let Some(weights) = &self.weights {
            read.push(weights.column());
        }
        read.extend(self.id.as_deref());
        let n_rows = data.n_rows();
        let data = self.complete(data, &read)?;

        let arm = Role::new("treatment", treatment).binary(&data)?;
        let weights = self
            .weights
            .as_ref()
            .map(|weights| weights.read(&data))
            .transpose()?;
        let units = self
            .id
            .as_deref()
            .map(|id| Role::new("id", id).code(&data, CodeOrder::FirstSeen))
            .transpose()?;
        let reference_arm = reference
            .as_ref()
            .map(|table| Role::new("treatment", treatment).binary(table))
            .transpose()?;

        let mut covariates = Vec::with_capacity(variables.len());
        for variable in variables {
            covariates.push((
                variable.column(),
                self.covariate(variable, &data, reference.as_ref())?,
            ));
        }
        let treated = arm.values();
        let rows = compare::rows(
            &covariates,
            &Groups {
                treated,
                weights: weights.as_ref().map(WeightColumn::values),
                kind: weights
                    .as_ref()
                    .map_or(WeightKind::Prior, WeightColumn::kind),
                units: units.as_ref().map(|units| units.codes().values()),
                n_units: units.as_ref().map_or(treated.len(), Coded::n_codes),
                reference: reference_arm.as_ref().map(Col::values),
                distances: self.distances,
            },
        )?;
        let n_treated = treated.iter().filter(|&&t| t).count();
        Ok(Balances {
            rows,
            n_treated,
            n_untreated: treated.len() - n_treated,
            rows_dropped: n_rows - data.n_rows(),
            weighted: weights.is_some(),
        })
    }

    /// The table, without the rows null in `read` under
    /// [`Missing::DropRows`].
    fn complete<'a>(&self, data: &Table<'a>, read: &[&str]) -> Result<Table<'a>, Error> {
        Ok(match self.missing {
            Missing::DropRows => data.select_when_read(&data.complete_rows(read)?)?,
            Missing::Error => data.clone(),
        })
    }

    /// The values of `variable` in both tables, numeric or coded as a factor
    /// as [`Terms::add`] codes a column by its kind.
    fn covariate(
        &self,
        variable: &Variable,
        data: &Table<'_>,
        reference: Option<&Table<'_>>,
    ) -> Result<Covariate, Error> {
        let role = Role::new("terms", variable.column());
        let role = if self.available {
            role.keep_nulls()
        } else {
            role
        };
        let numeric = |table: &Table<'_>| -> Result<Values<f64>, Error> {
            Ok(match role.column(table)? {
                Column::Bool(_) => role.binary_f64(table)?,
                _ => role.numeric(table)?,
            }
            .iter()
            .collect())
        };
        let factor = |table: &Table<'_>| -> Result<(Values<u32>, Vec<String>), Error> {
            let coded = role.code(table, CodeOrder::Natural)?;
            let labels = (0_u32..)
                .map_while(|code| coded.label(code))
                .map(|label| label.to_string())
                .collect();
            Ok((coded.codes().iter().collect(), labels))
        };
        let as_factor = is_factor(variable, role.column(data)?)?;
        if let Some(table) = reference
            && is_factor(variable, role.column(table)?)? != as_factor
        {
            return Err(Error::Invalid {
                what: "terms",
                rule: "a covariate is numeric in both tables or a factor in both",
            });
        }
        if !as_factor {
            return Ok(Covariate::Numeric {
                values: numeric(data)?,
                reference: reference.map(numeric).transpose()?,
            });
        }
        let (codes, own) = factor(data)?;
        let (codes, labels, reference) = match reference.map(factor).transpose()? {
            Some((reference, labels)) => (recode(&codes, &own, &labels), labels, Some(reference)),
            None => (codes, own, None),
        };
        let expanded = self.max_levels.is_none_or(|most| labels.len() <= most);
        Ok(Covariate::Factor {
            labels,
            codes,
            reference,
            expanded,
        })
    }
}

/// Whether `variable` is a factor in a table that holds it as `column`.
fn is_factor(variable: &Variable, column: &Column<'_>) -> Result<bool, Error> {
    match variable {
        Variable::Numeric(_) => Ok(false),
        Variable::Factor(_) => Ok(true),
        Variable::Column(_) => match column {
            Column::Text(_) | Column::Factor(_) | Column::Bool(_) => Ok(true),
            Column::I32(_) | Column::I64(_) | Column::U32(_) | Column::U64(_) => {
                Err(Error::Invalid {
                    what: "terms",
                    rule: "an integer column is declared with Terms::numeric or Terms::factor",
                })
            }
            _ => Ok(false),
        },
        _ => Err(Error::Unsupported {
            what: "a spline among the terms of a balance table",
        }),
    }
}

/// What a row of [`Balances`] describes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BalanceRowKind {
    /// A numeric covariate.
    Numeric,
    /// One level of a factor.
    Level,
    /// A factor as a whole.
    Factor,
}

impl BalanceRowKind {
    /// `numeric`, `level` or `factor`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Numeric => "numeric",
            Self::Level => "level",
            Self::Factor => "factor",
        }
    }
}

/// The distinct units behind one row of [`Balances`] in one group: those
/// with a known value of the covariate and a positive weight.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupUnits {
    known: usize,
    inside: Option<usize>,
    outside: Option<usize>,
    fewest: Option<usize>,
}

impl GroupUnits {
    const NONE: Self = Self {
        known: 0,
        inside: None,
        outside: None,
        fewest: None,
    };

    /// The units with a known value.
    #[must_use]
    pub const fn known(&self) -> usize {
        self.known
    }

    /// The units with a row in the level, or with the value 1 of a covariate
    /// whose values are all 0 and 1; `None` for any other covariate. A unit
    /// with rows in and out of the level is counted in both.
    #[must_use]
    pub const fn inside(&self) -> Option<usize> {
        self.inside
    }

    /// The units with a row out of the level, or with the value 0; see
    /// [`inside`](Self::inside).
    #[must_use]
    pub const fn outside(&self) -> Option<usize> {
        self.outside
    }

    /// The fewest units at one of the values the group holds, for a
    /// covariate of two or three distinct values that are not 0 and 1. The
    /// mean of such a covariate, with its variance when the values are
    /// three, gives the number of units at each value, so a rule on small
    /// counts applies to them. `None` for any other covariate and for a
    /// group without a known value.
    #[must_use]
    pub const fn fewest(&self) -> Option<usize> {
        self.fewest
    }
}

/// The balance of one covariate, one level of a factor, or a factor as a
/// whole; see the [module](self).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct CovariateRow {
    name: String,
    column: String,
    level: Option<String>,
    kind: BalanceRowKind,
    means: Option<(Option<f64>, Option<f64>)>,
    variances: Option<(Option<f64>, Option<f64>)>,
    smd: Option<f64>,
    variance_ratio: Option<f64>,
    ecdf: Option<(f64, f64)>,
    eqq: Option<(f64, f64)>,
    cramers_v: Option<f64>,
    n_levels: Option<usize>,
    units: (GroupUnits, GroupUnits),
}

impl CovariateRow {
    const fn empty(kind: BalanceRowKind) -> Self {
        Self {
            name: String::new(),
            column: String::new(),
            level: None,
            kind,
            means: None,
            variances: None,
            smd: None,
            variance_ratio: None,
            ecdf: None,
            eqq: None,
            cramers_v: None,
            n_levels: None,
            units: (GroupUnits::NONE, GroupUnits::NONE),
        }
    }

    /// The covariate's name: the column, or `column[level]` for a level.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The covariate's column.
    #[must_use]
    pub fn column(&self) -> &str {
        &self.column
    }

    /// The level of a factor the row describes, `None` for the other rows.
    #[must_use]
    pub fn level(&self) -> Option<&str> {
        self.level.as_deref()
    }

    /// What the row describes.
    #[must_use]
    pub const fn kind(&self) -> BalanceRowKind {
        self.kind
    }

    /// The number of levels of a factor, on the row of the whole.
    #[must_use]
    pub const fn n_levels(&self) -> Option<usize> {
        self.n_levels
    }

    /// The units behind the row, among the treated and among the others.
    #[must_use]
    pub const fn units(&self) -> (GroupUnits, GroupUnits) {
        self.units
    }

    /// The mean of a numeric covariate or the proportion of a level among the
    /// treated; `None` for a factor as a whole and without a known value.
    #[must_use]
    pub fn mean_treated(&self) -> Option<f64> {
        self.means.and_then(|(treated, _)| treated)
    }

    /// [`mean_treated`](Self::mean_treated) among the others.
    #[must_use]
    pub fn mean_untreated(&self) -> Option<f64> {
        self.means.and_then(|(_, untreated)| untreated)
    }

    /// The variance of a numeric covariate or of a level's indicator among
    /// the treated; `None` for a factor as a whole and where undefined.
    #[must_use]
    pub fn variance_treated(&self) -> Option<f64> {
        self.variances.and_then(|(treated, _)| treated)
    }

    /// [`variance_treated`](Self::variance_treated) among the others.
    #[must_use]
    pub fn variance_untreated(&self) -> Option<f64> {
        self.variances.and_then(|(_, untreated)| untreated)
    }

    /// The mean of a numeric covariate, or the proportion of a level, among
    /// the treated and among the others; `None` for a factor as a whole and
    /// when either is undefined.
    #[must_use]
    pub fn means(&self) -> Option<(f64, f64)> {
        self.means.and_then(|(a, b)| a.zip(b))
    }

    /// The standardised mean difference of a numeric covariate or of a
    /// level's proportions, treated minus the others.
    #[must_use]
    pub const fn smd(&self) -> Option<f64> {
        self.smd
    }

    /// The variance of a numeric covariate or of a level's indicator among
    /// the treated over that among the others.
    #[must_use]
    pub const fn variance_ratio(&self) -> Option<f64> {
        self.variance_ratio
    }

    /// The mean distance between the two empirical distribution functions
    /// of a numeric covariate.
    #[must_use]
    pub fn ecdf_mean(&self) -> Option<f64> {
        self.ecdf.map(|(mean, _)| mean)
    }

    /// The largest distance between the two empirical distribution
    /// functions of a numeric covariate, the Kolmogorov-Smirnov statistic.
    #[must_use]
    pub fn ecdf_max(&self) -> Option<f64> {
        self.ecdf.map(|(_, max)| max)
    }

    /// The mean distance between the two empirical quantile functions of a
    /// numeric covariate.
    #[must_use]
    pub fn eqq_mean(&self) -> Option<f64> {
        self.eqq.map(|(mean, _)| mean)
    }

    /// The largest distance between the two empirical quantile functions of
    /// a numeric covariate.
    #[must_use]
    pub fn eqq_max(&self) -> Option<f64> {
        self.eqq.map(|(_, max)| max)
    }

    /// Cramér's V of a factor across the two groups.
    #[must_use]
    pub const fn cramers_v(&self) -> Option<f64> {
        self.cramers_v
    }
}

/// The result of [`BalanceTable::apply`]: one row per numeric covariate,
/// per level of a factor and per factor, in the order of the terms.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Balances {
    rows: Vec<CovariateRow>,
    n_treated: usize,
    n_untreated: usize,
    rows_dropped: usize,
    weighted: bool,
}

/// One count of [`GroupUnits`].
type UnitCount = fn(&GroupUnits) -> Option<usize>;

impl Balances {
    /// The rows, in the order of the terms.
    #[must_use]
    pub fn rows(&self) -> &[CovariateRow] {
        &self.rows
    }

    /// The row named `name`: a column, or `column[level]`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&CovariateRow> {
        self.rows.iter().find(|row| row.name == name)
    }

    /// The treated rows read.
    #[must_use]
    pub const fn n_treated(&self) -> usize {
        self.n_treated
    }

    /// The other rows read.
    #[must_use]
    pub const fn n_untreated(&self) -> usize {
        self.n_untreated
    }

    /// The rows left out for a null under [`Missing::DropRows`].
    #[must_use]
    pub const fn rows_dropped(&self) -> usize {
        self.rows_dropped
    }

    /// Whether the statistics are weighted.
    #[must_use]
    pub const fn is_weighted(&self) -> bool {
        self.weighted
    }

    /// One row per row of [`rows`](Self::rows): `term`, its `column` and
    /// `level`, `kind`, `mean_treated`, `mean_untreated`,
    /// `variance_treated`, `variance_untreated`, `smd`, `variance_ratio`,
    /// `ecdf_mean`, `ecdf_max`, `eqq_mean`, `eqq_max`, `cramers_v`,
    /// `n_levels`, and per group the units `known`, `inside`, `outside` and
    /// `fewest` of [`GroupUnits`], as `known_treated` and `known_untreated`
    /// and so on; null where a value is undefined or does not apply.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let column = |f: &dyn Fn(&CovariateRow) -> Option<f64>| -> Col<'static, f64> {
            Col::from_options(&self.rows.iter().map(f).collect::<Vec<_>>())
        };
        let count = |f: &dyn Fn(&CovariateRow) -> Option<usize>| -> Col<'static, i64> {
            let counts = self.rows.iter().map(|row| {
                f(row).map(|n| i64::try_from(n).expect("a count of rows is within i64"))
            });
            Col::from_options(&counts.collect::<Vec<_>>())
        };
        let text = |f: &dyn Fn(&CovariateRow) -> String| -> Vec<String> {
            self.rows.iter().map(f).collect()
        };
        let mut table = Table::builder()
            .col("term", text(&|row| row.name.clone()))
            .col("column", text(&|row| row.column.clone()))
            .col(
                "level",
                TextCol::from_options(
                    &self
                        .rows
                        .iter()
                        .map(|row| row.level.as_deref())
                        .collect::<Vec<_>>(),
                ),
            )
            .col("kind", text(&|row| row.kind.as_str().to_owned()))
            .col("mean_treated", column(&CovariateRow::mean_treated))
            .col("mean_untreated", column(&CovariateRow::mean_untreated))
            .col("variance_treated", column(&CovariateRow::variance_treated))
            .col(
                "variance_untreated",
                column(&CovariateRow::variance_untreated),
            )
            .col("smd", column(&CovariateRow::smd))
            .col("variance_ratio", column(&CovariateRow::variance_ratio))
            .col("ecdf_mean", column(&CovariateRow::ecdf_mean))
            .col("ecdf_max", column(&CovariateRow::ecdf_max))
            .col("eqq_mean", column(&CovariateRow::eqq_mean))
            .col("eqq_max", column(&CovariateRow::eqq_max))
            .col("cramers_v", column(&CovariateRow::cramers_v))
            .col("n_levels", count(&CovariateRow::n_levels));
        let counts: [(&str, UnitCount); 4] = [
            ("known", |units| Some(units.known)),
            ("inside", |units| units.inside),
            ("outside", |units| units.outside),
            ("fewest", |units| units.fewest),
        ];
        for (name, pick) in counts {
            table = table
                .col(format!("{name}_treated"), count(&|row| pick(&row.units.0)))
                .col(
                    format!("{name}_untreated"),
                    count(&|row| pick(&row.units.1)),
                );
        }
        table
            .build()
            .expect("the columns of the balance table have one length and distinct names")
    }
}

impl fmt::Display for Balances {
    /// The rows as `bal.tab` prints them: the means of each group, the
    /// standardised difference, the variance ratio, the largest eCDF
    /// distance and Cramér's V, blank where a statistic does not apply.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let weighting = if self.weighted {
            "weighted"
        } else {
            "unweighted"
        };
        writeln!(
            f,
            "Balance of {} treated and {} other rows, {weighting}",
            self.n_treated, self.n_untreated
        )?;
        if self.rows_dropped > 0 {
            writeln!(f, "{} rows with a null left out", self.rows_dropped)?;
        }
        let width = self
            .rows
            .iter()
            .map(|row| row.name.chars().count())
            .max()
            .unwrap_or(0)
            .max(4);
        write!(
            f,
            "{:<width$} {:>10} {:>10} {:>8} {:>9} {:>8} {:>10}",
            "term", "treated", "others", "smd", "var.ratio", "ecdf.max", "cramers.v"
        )?;
        let cell = |value: Option<f64>| value.map_or_else(String::new, |v| format!("{v:.4}"));
        for row in &self.rows {
            let (treated, others) = row.means.unwrap_or((None, None));
            write!(
                f,
                "\n{:<width$} {:>10} {:>10} {:>8} {:>9} {:>8} {:>10}",
                row.name,
                cell(treated),
                cell(others),
                cell(row.smd),
                cell(row.variance_ratio),
                cell(row.ecdf_max()),
                cell(row.cramers_v),
            )?;
        }
        Ok(())
    }
}

/// The error of a group without rows, or without rows of positive weight.
const fn no_arm() -> Error {
    Error::Undefined {
        what: "the balance between the groups",
        reason: "a group has no rows of positive weight",
    }
}

/// The values of the treated rows and of the others, in row order.
fn split(values: &[f64], treated: &[bool]) -> (Vec<f64>, Vec<f64>) {
    let mut first = Vec::new();
    let mut second = Vec::new();
    for (&value, &is_treated) in values.iter().zip(treated) {
        if is_treated {
            first.push(value);
        } else {
            second.push(value);
        }
    }
    (first, second)
}

/// The variables of `terms`, each a main effect that is not a spline.
fn main_effects(terms: &Terms) -> Result<Vec<&Variable>, Error> {
    let mut variables = Vec::with_capacity(terms.len());
    for term in terms.iter() {
        match term {
            [Variable::Spline(_)] => {
                return Err(Error::Unsupported {
                    what: "a spline among the terms of a balance table",
                });
            }
            [variable] => variables.push(variable),
            _ => {
                return Err(Error::Unsupported {
                    what: "an interaction among the terms of a balance table",
                });
            }
        }
    }
    if variables.is_empty() {
        return Err(InputError::Empty { what: "terms" }.into());
    }
    Ok(variables)
}
