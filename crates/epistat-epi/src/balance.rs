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
//! A numeric covariate has one row: the mean in each group, the
//! standardised mean difference, the variance ratio, and the mean and the
//! largest distance between the two empirical distribution functions (eCDF)
//! and between the two empirical quantile functions (eQQ). A factor has one
//! row per level, named `column[level]`, with the proportion in each group
//! and the standardised difference of the proportions, and one row for the
//! factor as a whole with Cramér's V. The formulas are those of
//! [`crate::engine::balance`].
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
//! Without weights the eQQ distance reads both groups by R's type 7
//! quantile; with weights it reads the larger group as a step function, as
//! `summary.matchit()` does, so unit weights do not give the unweighted
//! eQQ distance.
//!
//! A statistic that is undefined, such as a variance ratio with a group of
//! one row, is `None`.

use core::fmt;

use epistat_core::{
    Classify, CodeOrder, Coded, Col, Column, Concept, InputError, Missing, Role, Table, Test,
    WeightColumn, WeightKind, Weights,
};
use epistat_linalg::design::{Terms, Variable};
use epistat_stats::moments::{self, Divisor};
use epistat_stats::sum::lanes;

use crate::Error;
use crate::engine::balance::{self as engine, Moments};
use crate::error::defined;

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
                kept = data.select(&data.complete_rows(&[outcome, treatment])?)?;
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
        read.extend(terms.columns());
        if let Some(weights) = &self.weights {
            read.push(weights.column());
        }
        let n_rows = data.n_rows();
        let kept;
        let data = match self.missing {
            Missing::DropRows => {
                kept = data.select(&data.complete_rows(&read)?)?;
                &kept
            }
            Missing::Error => data,
        };

        let arm = Role::new("treatment", treatment).binary(data)?;
        let weights = self
            .weights
            .as_ref()
            .map(|weights| weights.read(data))
            .transpose()?;
        let groups = Groups::new(arm.values(), weights.as_ref())?;

        let mut rows = Vec::new();
        for variable in variables {
            let column = variable.column();
            match covariate(variable, data)? {
                Covariate::Numeric(values) => rows.push(groups.numeric(column, values.values())?),
                Covariate::Factor(coded) => groups.factor(column, &coded, &mut rows)?,
            }
        }
        Ok(Balances {
            rows,
            n_treated: groups.n_treated,
            n_untreated: groups.n_untreated,
            rows_dropped: n_rows - data.n_rows(),
            weighted: weights.is_some(),
        })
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

/// The balance of one covariate, one level of a factor, or a factor as a
/// whole; see the [module](self).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct CovariateRow {
    name: String,
    kind: BalanceRowKind,
    means: Option<(Option<f64>, Option<f64>)>,
    smd: Option<f64>,
    variance_ratio: Option<f64>,
    ecdf: Option<(f64, f64)>,
    eqq: Option<(f64, f64)>,
    cramers_v: Option<f64>,
}

impl CovariateRow {
    /// The covariate's name: the column, or `column[level]` for a level.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// What the row describes.
    #[must_use]
    pub const fn kind(&self) -> BalanceRowKind {
        self.kind
    }

    /// The mean of a numeric covariate, or the proportion of a level, among
    /// the treated and among the others; `None` for a factor as a whole and
    /// when either is undefined.
    #[must_use]
    pub fn means(&self) -> Option<(f64, f64)> {
        match self.means {
            Some((Some(treated), Some(untreated))) => Some((treated, untreated)),
            _ => None,
        }
    }

    /// The standardised mean difference of a numeric covariate or of a
    /// level's proportions, treated minus the others.
    #[must_use]
    pub const fn smd(&self) -> Option<f64> {
        self.smd
    }

    /// The variance of a numeric covariate among the treated over that
    /// among the others.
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

    /// One row per row of [`rows`](Self::rows): `term`, `kind`,
    /// `mean_treated`, `mean_untreated`, `smd`, `variance_ratio`,
    /// `ecdf_mean`, `ecdf_max`, `eqq_mean`, `eqq_max` and `cramers_v`, null
    /// where a statistic is undefined or does not apply.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let column = |f: fn(&CovariateRow) -> Option<f64>| -> Col<'static, f64> {
            let values: Vec<Option<f64>> = self.rows.iter().map(f).collect();
            Col::from_options(&values)
        };
        Table::builder()
            .col(
                "term",
                self.rows
                    .iter()
                    .map(|row| row.name.clone())
                    .collect::<Vec<String>>(),
            )
            .col(
                "kind",
                self.rows
                    .iter()
                    .map(|row| row.kind.as_str().to_owned())
                    .collect::<Vec<String>>(),
            )
            .col("mean_treated", column(|row| row.means.and_then(|m| m.0)))
            .col("mean_untreated", column(|row| row.means.and_then(|m| m.1)))
            .col("smd", column(CovariateRow::smd))
            .col("variance_ratio", column(CovariateRow::variance_ratio))
            .col("ecdf_mean", column(CovariateRow::ecdf_mean))
            .col("ecdf_max", column(CovariateRow::ecdf_max))
            .col("eqq_mean", column(CovariateRow::eqq_mean))
            .col("eqq_max", column(CovariateRow::eqq_max))
            .col("cramers_v", column(CovariateRow::cramers_v))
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

/// A covariate's values, read by its coding.
enum Covariate<'a> {
    Numeric(Col<'a, f64>),
    Factor(Coded<'a>),
}

/// The values of `variable` in `data`, numeric or coded as a factor as
/// [`Terms::add`] codes a column by its kind.
fn covariate<'a>(variable: &Variable, data: &Table<'a>) -> Result<Covariate<'a>, Error> {
    let role = Role::new("terms", variable.column());
    let factor = |role: &Role<'_>| -> Result<Covariate<'a>, Error> {
        Ok(Covariate::Factor(role.code(data, CodeOrder::Natural)?))
    };
    match variable {
        Variable::Numeric(_) => match data.get(variable.column()) {
            Some(Column::Bool(_)) => Ok(Covariate::Numeric(role.binary_f64(data)?)),
            _ => Ok(Covariate::Numeric(role.numeric(data)?)),
        },
        Variable::Factor(_) => factor(&role),
        Variable::Column(_) => match role.column(data)? {
            Column::Text(_) | Column::Factor(_) | Column::Bool(_) => factor(&role),
            Column::I32(_) | Column::I64(_) | Column::U32(_) | Column::U64(_) => {
                Err(Error::Invalid {
                    what: "terms",
                    rule: "an integer column is declared with Terms::numeric or Terms::factor",
                })
            }
            _ => Ok(Covariate::Numeric(role.numeric(data)?)),
        },
        _ => Err(Error::Unsupported {
            what: "a spline among the terms of a balance table",
        }),
    }
}

/// The two groups and their weights.
struct Groups<'a> {
    treated: &'a [bool],
    weights: Option<&'a [f64]>,
    kind: WeightKind,
    n_treated: usize,
    n_untreated: usize,
}

/// The mean and the variance of one group, each `None` where undefined.
#[derive(Clone, Copy)]
struct GroupMoments {
    mean: Option<f64>,
    variance: Option<f64>,
}

impl<'a> Groups<'a> {
    fn new(treated: &'a [bool], weights: Option<&'a WeightColumn<'_>>) -> Result<Self, Error> {
        let n_treated = treated.iter().filter(|&&t| t).count();
        let n_untreated = treated.len() - n_treated;
        let groups = Self {
            treated,
            weights: weights.map(WeightColumn::values),
            kind: weights.map_or(WeightKind::Prior, WeightColumn::kind),
            n_treated,
            n_untreated,
        };
        let positive = |first: bool| match groups.weights {
            Some(w) => treated
                .iter()
                .zip(w)
                .any(|(&t, &weight)| t == first && weight > 0.0),
            None => treated.contains(&first),
        };
        if positive(true) && positive(false) {
            Ok(groups)
        } else {
            Err(no_arm())
        }
    }

    /// The weights of the treated rows and of the others, in row order.
    fn split_weights(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        self.weights.map(|w| split(w, self.treated))
    }

    fn moments(&self, values: &[f64], weights: Option<&[f64]>) -> GroupMoments {
        let Some(weights) = weights else {
            return GroupMoments {
                mean: moments::mean(values),
                variance: moments::variance(values, Divisor::NMinusOne),
            };
        };
        let total = lanes::sum(weights);
        if total <= 0.0 {
            return GroupMoments {
                mean: None,
                variance: None,
            };
        }
        let products: Vec<f64> = values.iter().zip(weights).map(|(x, w)| x * w).collect();
        let mean = lanes::sum(&products) / total;
        let squares: Vec<f64> = values
            .iter()
            .zip(weights)
            .map(|(x, w)| w * (x - mean) * (x - mean))
            .collect();
        let divisor = if matches!(self.kind, WeightKind::Frequency) {
            total - 1.0
        } else {
            let weight_squares: Vec<f64> = weights.iter().map(|w| w * w).collect();
            total - lanes::sum(&weight_squares) / total
        };
        GroupMoments {
            mean: Some(mean),
            variance: (divisor > 0.0).then(|| lanes::sum(&squares) / divisor),
        }
    }

    fn numeric(&self, name: &str, values: &[f64]) -> Result<CovariateRow, Error> {
        let (treated, untreated) = split(values, self.treated);
        let weights = self.split_weights();
        let (first, second) = match &weights {
            Some((wt, wu)) => (
                self.moments(&treated, Some(wt)),
                self.moments(&untreated, Some(wu)),
            ),
            None => (self.moments(&treated, None), self.moments(&untreated, None)),
        };
        let smd = match (first, second) {
            (
                GroupMoments {
                    mean: Some(mean_a),
                    variance: Some(variance_a),
                },
                GroupMoments {
                    mean: Some(mean_b),
                    variance: Some(variance_b),
                },
            ) => defined(engine::smd(
                Moments {
                    mean: mean_a,
                    variance: variance_a,
                },
                Moments {
                    mean: mean_b,
                    variance: variance_b,
                },
            ))?,
            _ => None,
        };
        let variance_ratio = match (first.variance, second.variance) {
            (Some(a), Some(b)) => defined(engine::variance_ratio(a, b))?,
            _ => None,
        };
        let (ecdf, eqq) = match (&weights, self.weights) {
            (Some((wt, wu)), Some(w)) => {
                let points: Vec<(f64, bool, f64)> = values
                    .iter()
                    .zip(self.treated)
                    .zip(w)
                    .map(|((&x, &t), &weight)| (x, t, weight))
                    .collect();
                (
                    defined(engine::ecdf_distance_weighted(&points))?,
                    defined(engine::eqq_distance_weighted(&treated, wt, &untreated, wu))?,
                )
            }
            _ => (
                defined(engine::ecdf_distance(&treated, &untreated))?,
                defined(engine::eqq_distance(&treated, &untreated))?,
            ),
        };
        Ok(CovariateRow {
            name: name.to_owned(),
            kind: BalanceRowKind::Numeric,
            means: Some((first.mean, second.mean)),
            smd,
            variance_ratio,
            ecdf,
            eqq,
            cramers_v: None,
        })
    }

    /// A row per level of the factor and one for the factor, pushed onto
    /// `rows`.
    fn factor(
        &self,
        name: &str,
        coded: &Coded<'_>,
        rows: &mut Vec<CovariateRow>,
    ) -> Result<(), Error> {
        let levels = coded.n_codes();
        let row_codes = coded.codes().values();
        let mut weight_treated = vec![0.0_f64; levels];
        let mut weight_untreated = vec![0.0_f64; levels];
        let mut count_treated = vec![0_usize; levels];
        let mut count_untreated = vec![0_usize; levels];
        for (row, (&code, &is_treated)) in row_codes.iter().zip(self.treated).enumerate() {
            let level = code as usize;
            let weight = self.weights.map_or(1.0, |w| w[row]);
            if is_treated {
                weight_treated[level] += weight;
                count_treated[level] += 1;
            } else {
                weight_untreated[level] += weight;
                count_untreated[level] += 1;
            }
        }
        let total_treated: f64 = weight_treated.iter().sum();
        let total_untreated: f64 = weight_untreated.iter().sum();
        for level in 0..levels {
            let label = u32::try_from(level)
                .ok()
                .and_then(|code| coded.label(code))
                .map_or_else(String::new, |label| label.to_string());
            let p_treated = (total_treated > 0.0).then(|| weight_treated[level] / total_treated);
            let p_untreated =
                (total_untreated > 0.0).then(|| weight_untreated[level] / total_untreated);
            let smd = match (p_treated, p_untreated) {
                (Some(a), Some(b)) => defined(engine::smd_proportion(a, b))?,
                _ => None,
            };
            rows.push(CovariateRow {
                name: format!("{name}[{label}]"),
                kind: BalanceRowKind::Level,
                means: Some((p_treated, p_untreated)),
                smd,
                variance_ratio: None,
                ecdf: None,
                eqq: None,
                cramers_v: None,
            });
        }
        let cramers_v = defined(if self.weights.is_some() {
            engine::cramers_v_weighted(&weight_treated, &weight_untreated)
        } else {
            engine::cramers_v(&count_treated, &count_untreated)
        })?;
        rows.push(CovariateRow {
            name: name.to_owned(),
            kind: BalanceRowKind::Factor,
            means: None,
            smd: None,
            variance_ratio: None,
            ecdf: None,
            eqq: None,
            cramers_v,
        });
        Ok(())
    }
}
