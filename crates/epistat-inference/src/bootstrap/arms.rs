//! Contrasts of two arms of a table over windows of its rows: weighted means,
//! shares and quantiles by column name, with clustered bootstrap intervals.
//!
//! [`ArmContrast`] compares the treated rows of a table with its other rows
//! in each window, such as the rows at one age, and returns one row per
//! outcome, window and statistic with each arm's value, the difference, its
//! interval and the rows and people behind it. [`TwoPartContrast`] splits the
//! difference in the mean of an amount into the part from how many have any
//! of it and the part from how much they have.
//!
//! ```
//! use epistat_core::{Bootstrap, Estimator, Fitted, Seed, Table};
//! use epistat_inference::bootstrap::arms::{ArmContrast, Statistic, Windows};
//!
//! let table = Table::builder()
//!     .col("ill", &[true, true, true, false, false, false][..])
//!     .col("family", &["a", "b", "c", "d", "e", "f"][..])
//!     .col("age", &[25, 25, 30, 25, 30, 30][..])
//!     .col("wage", &[10.0, 20.0, 30.0, 40.0, 50.0, 70.0][..])
//!     .build()?;
//! let fit = ArmContrast::new()
//!     .treated("ill")
//!     .cluster("family")
//!     .outcomes(["wage"])
//!     .windows(Windows::each("age", [25, 30]))
//!     .statistics([Statistic::Mean, Statistic::Quantile(0.5)])
//!     .bootstrap(Bootstrap::new(200, Seed(7)))
//!     .fit(&table)?;
//! let mean_at_30 = fit.get("wage", "30", Statistic::Mean).unwrap();
//! assert_eq!(mean_at_30.difference.point(), Some(-30.0));
//! assert_eq!(mean_at_30.arms[1].observed, 2);
//! assert_eq!(fit.to_table().n_rows(), 4);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Algorithm
//!
//! The means, the quantiles and their draws are those of
//! [`bootstrap::weighted`](super::weighted): every replicate gives each
//! cluster one fractional random weight, and every outcome, window and
//! statistic of a fit reads the same weights. An arm's mean is a quotient of
//! two correctly rounded sums, so it does not depend on the order of the
//! rows. An arm's quantile is the inverse of its weighted distribution
//! function. The interval is the percentile interval of the defined draws, by
//! linear interpolation, and is left out with fewer than
//! [`min_draws`](ArmContrast::min_draws) of them.
//!
//! [`Statistic::SumOfMeans`] adds the difference in means over the windows in
//! which both arms have a mean, such as the difference in income summed over
//! the ages of a panel. A draw of the sum is the sum of the windows' draws of
//! that replicate, undefined where one of them is.
//!
//! With $p_a$ the share of arm $a$ with a positive amount and $m_a$ the mean
//! among them, [`TwoPartContrast`] splits the difference in means as
//!
//! $$
//! p_1 m_1 - p_0 m_0 = (p_1 - p_0) m_0 + p_1 (m_1 - m_0) .
//! $$
//!
//! The interval of each part is that of the difference it contains, times
//! the other factor at its estimate. It does not carry the uncertainty of
//! that factor.
//!
//! # Rows that are not used
//!
//! A null outcome leaves the row out of that outcome. A weight of zero
//! leaves the row out of the estimates, and the row is still counted as
//! observed; where every weight of an arm is zero its estimates are
//! undefined. A null treatment, weight, cluster or id is refused unless
//! [`missing`](ArmContrast::missing) leaves its row out of the whole
//! contrast. [`null_weight_as_zero`](ArmContrast::null_weight_as_zero) reads
//! a null weight as zero. A negative weight is refused, and so is a
//! frequency weight that is not a whole number.

use core::fmt;
use std::collections::BTreeMap;

use epistat_core::role::{Nulls, joint_codes};
use epistat_core::{
    Acceptances, Bootstrap, CaseWeights, CodeOrder, Coded, Col, Column, Diagnostics, Estimator,
    FitError, Fitted, Glance, InputError, Interval, Level, Missing, Role, Seed, Table, Weights,
    check,
};
use epistat_stats::quantile::{QuantileSearch, WeightedRule, weighted_quantiles};
use epistat_stats::sum::{Exact, exact};
use rayon::prelude::*;

use super::Replicated;
use super::weighted::{
    ArmMean, ArmRows, MeanContrast, level_contrasts, mean_contrasts, quantile_differences,
};
use crate::{Error, check_length};

/// The windows of rows in which two arms are compared. A row may be in
/// several windows or in none.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Windows {
    /// One window, `"all"`, of every row.
    #[default]
    All,
    /// The rows whose integer in `column` is among the values of a window.
    /// A null is in no window.
    Values {
        /// The integer column, such as an age.
        column: String,
        /// Each window's label and values, in order.
        sets: Vec<(String, Vec<i64>)>,
    },
    /// One window for each label of `column`, in the order of the labels. A
    /// null is in no window.
    Levels {
        /// The column of labels: text, a factor or integers.
        column: String,
    },
    /// One window for each of the binary `columns`, of the rows it marks.
    /// Windows that share rows, such as subgroups with the same comparison
    /// rows, are written so. A null marks nothing.
    Marked {
        /// The binary columns; each names its window.
        columns: Vec<String>,
    },
    /// One window for each label of `column` among the treated rows, in the
    /// order of the labels: the treated rows with that label, and the
    /// comparison rows of the strata they are in. It compares a subgroup
    /// that only the treated have, such as a diagnosis, with the rows it is
    /// standardised against. A row with a null in a column of `strata` is in
    /// no stratum. Without `strata` every comparison row is in every window.
    TreatedLevels {
        /// The column of labels, read among the treated rows.
        column: String,
        /// The columns whose values together are a stratum.
        strata: Vec<String>,
    },
    /// The windows of `of` with one of `labels`, in the order of `labels`. A
    /// label `of` does not have gives a window without rows.
    Only {
        /// The windows chosen from.
        of: Box<Windows>,
        /// The labels, in order.
        labels: Vec<String>,
    },
}

impl Windows {
    /// One window for each of `values` of the integer column `column`,
    /// labelled by the value.
    #[must_use]
    pub fn each<V: Into<i64>>(
        column: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        Self::Values {
            column: column.into(),
            sets: values
                .into_iter()
                .map(Into::into)
                .map(|value| (value.to_string(), vec![value]))
                .collect(),
        }
    }

    /// Windows of several values of the integer column `column`, each with
    /// its label, such as bands of age. They may overlap.
    #[must_use]
    pub fn bands<V: Into<i64>, S: IntoIterator<Item = V>>(
        column: impl Into<String>,
        bands: impl IntoIterator<Item = (impl Into<String>, S)>,
    ) -> Self {
        Self::Values {
            column: column.into(),
            sets: bands
                .into_iter()
                .map(|(label, values)| (label.into(), values.into_iter().map(Into::into).collect()))
                .collect(),
        }
    }

    /// One window for each label of `column`.
    #[must_use]
    pub fn levels(column: impl Into<String>) -> Self {
        Self::Levels {
            column: column.into(),
        }
    }

    /// One window for each of the binary `columns`.
    #[must_use]
    pub fn marked(columns: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::Marked {
            columns: columns.into_iter().map(Into::into).collect(),
        }
    }

    /// One window for each label of `column` among the treated rows, with the
    /// comparison rows of the strata its treated rows are in.
    #[must_use]
    pub fn treated_levels(
        column: impl Into<String>,
        strata: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self::TreatedLevels {
            column: column.into(),
            strata: strata.into_iter().map(Into::into).collect(),
        }
    }

    /// The windows of these with one of `labels`, in the order of `labels`,
    /// such as the two levels of a contrast.
    #[must_use]
    pub fn only(self, labels: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::Only {
            of: Box::new(self),
            labels: labels.into_iter().map(Into::into).collect(),
        }
    }

    /// The columns the windows read, to take only those of a wide table.
    #[must_use]
    pub fn columns(&self) -> Vec<&str> {
        match self {
            Self::All => Vec::new(),
            Self::Values { column, .. } | Self::Levels { column } => vec![column],
            Self::Marked { columns } => columns.iter().map(String::as_str).collect(),
            Self::TreatedLevels { column, strata } => {
                let strata = strata.iter().filter(|name| *name != column);
                core::iter::once(column)
                    .chain(strata)
                    .map(String::as_str)
                    .collect()
            }
            Self::Only { of, .. } => of.columns(),
        }
    }

    /// The label and the rows of each window of `table`, whose treated rows
    /// `treated` marks. The rows of a window are in increasing order.
    ///
    /// # Errors
    ///
    /// The errors of the columns' [`Role`]s, and [`InputError::Length`] when
    /// `treated` is not as long as the table.
    pub fn rows(
        &self,
        table: &Table<'_>,
        treated: &[bool],
    ) -> Result<(Vec<String>, Vec<Vec<u32>>), Error> {
        check_length("treated", table.n_rows(), treated.len())?;
        let n = row_count(table.n_rows())?;
        Ok(match self {
            Self::All => (vec!["all".to_owned()], vec![(0..n).collect()]),
            Self::Values { column, sets } => {
                let mut of_value: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
                for (window, (_, values)) in sets.iter().enumerate() {
                    for &value in values {
                        let windows = of_value.entry(value).or_default();
                        if windows.last() != Some(&window) {
                            windows.push(window);
                        }
                    }
                }
                let values = integers("windows", column, table)?;
                let mut rows = vec![Vec::new(); sets.len()];
                for (row, value) in (0..n).zip(values.iter()) {
                    for &window in value.and_then(|v| of_value.get(&v)).into_iter().flatten() {
                        rows[window].push(row);
                    }
                }
                (sets.iter().map(|(label, _)| label.clone()).collect(), rows)
            }
            Self::Levels { column } => {
                let coded = Role::new("windows", column)
                    .keep_nulls()
                    .code(table, CodeOrder::Natural)?;
                let mut rows = vec![Vec::new(); coded.n_codes()];
                for (row, code) in (0..n).zip(coded.codes().iter()) {
                    if let Some(code) = code {
                        rows[code as usize].push(row);
                    }
                }
                let labels = (0..coded.n_codes())
                    .map(|code| {
                        let label = u32::try_from(code).ok().and_then(|c| coded.label(c));
                        label.map_or_else(String::new, |l| l.to_string())
                    })
                    .collect();
                (labels, rows)
            }
            Self::Marked { columns } => {
                let rows = columns
                    .iter()
                    .map(|column| {
                        let marks = Role::new("windows", column).keep_nulls().binary(table)?;
                        Ok((0..n)
                            .zip(marks.iter())
                            .filter_map(|(row, mark)| (mark == Some(true)).then_some(row))
                            .collect())
                    })
                    .collect::<Result<_, Error>>()?;
                (columns.clone(), rows)
            }
            Self::TreatedLevels { column, strata } => {
                let coded = Role::new("windows", column)
                    .keep_nulls()
                    .code(table, CodeOrder::Natural)?;
                let stratum = joint_codes("windows", strata, table, Nulls::Keep)?;
                treated_levels(&coded, &stratum, treated)
            }
            Self::Only { of, labels } => {
                let (found, rows) = of.rows(table, treated)?;
                let chosen = labels.iter().map(|label| {
                    let at = found.iter().position(|of| of == label);
                    at.map_or_else(Vec::new, |at| rows[at].clone())
                });
                (labels.clone(), chosen.collect())
            }
        })
    }
}

/// The windows of [`Windows::TreatedLevels`].
fn treated_levels(
    coded: &Coded<'_>,
    stratum: &[Option<u32>],
    treated: &[bool],
) -> (Vec<String>, Vec<Vec<u32>>) {
    let n_strata = stratum
        .iter()
        .flatten()
        .max()
        .map_or(0, |&s| s as usize + 1);
    // The comparison rows of each stratum, and the treated rows of each level.
    let mut comparison = vec![Vec::new(); n_strata];
    let mut of_level = vec![Vec::new(); coded.n_codes()];
    for (((row, &treated), stratum), code) in (0_u32..)
        .zip(treated)
        .zip(stratum)
        .zip(coded.codes().iter())
    {
        match (treated, stratum, code) {
            (true, _, Some(code)) => of_level[code as usize].push(row),
            (false, Some(stratum), _) => comparison[*stratum as usize].push(row),
            _ => {}
        }
    }
    let mut labels = Vec::new();
    let mut windows = Vec::new();
    for (code, mut rows) in (0_u32..).zip(of_level) {
        if rows.is_empty() {
            continue;
        }
        let mut occupied: Vec<u32> = rows
            .iter()
            .filter_map(|&row| stratum[row as usize])
            .collect();
        occupied.sort_unstable();
        occupied.dedup();
        for stratum in occupied {
            rows.extend_from_slice(&comparison[stratum as usize]);
        }
        rows.sort_unstable();
        labels.push(
            coded
                .label(code)
                .map_or_else(String::new, |l| l.to_string()),
        );
        windows.push(rows);
    }
    (labels, windows)
}

/// A statistic of [`ArmContrast`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Statistic {
    /// The weighted mean, or the share of a level.
    Mean,
    /// The weighted quantile at a probability. Levels have none.
    Quantile(f64),
    /// The difference in means summed over the windows in which both arms
    /// have a mean.
    SumOfMeans,
}

impl fmt::Display for Statistic {
    /// `mean`, `median`, `q25` for another quantile, and `sum_of_means`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Mean => f.write_str("mean"),
            Self::Quantile(0.5) => f.write_str("median"),
            Self::Quantile(p) => write!(f, "q{}", (p * 1e10).round() / 1e8),
            Self::SumOfMeans => f.write_str("sum_of_means"),
        }
    }
}

/// One arm of a contrast.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Arm {
    /// The statistic, `None` where undefined and for a
    /// [`SumOfMeans`](Statistic::SumOfMeans).
    pub value: Option<f64>,
    /// The rows, with or without an outcome.
    pub rows: usize,
    /// The rows with an outcome.
    pub observed: usize,
    /// The observed rows with a positive weight, which the estimate reads.
    pub usable: usize,
    /// The observed rows whose outcome is not zero: for an indicator, the
    /// rows with the event.
    pub nonzero: usize,
    /// The distinct ids among the observed rows, `None` without an id
    /// column.
    pub people: Option<usize>,
    /// The distinct ids among the rows counted in `nonzero`.
    pub nonzero_people: Option<usize>,
    /// The sum of each usable row's outcome times its weight.
    pub total: f64,
    /// The sum of the usable rows' weights.
    pub weight: f64,
    /// The positive weight of the arm's rows in the window, with or without
    /// an outcome, over that of all its rows in the table. `None` where the
    /// arm has no weight and for a sum of means.
    pub weight_share: Option<f64>,
}

/// One statistic of one outcome in one window.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Contrast {
    /// The outcome column, or the level of [`ArmContrast::category`].
    pub outcome: String,
    /// The label of the window, `"all"` for a sum of means.
    pub window: String,
    /// The label of the statistic.
    pub statistic: String,
    /// The treated arm, then the comparison arm.
    pub arms: [Arm; 2],
    /// The treated value minus the comparison value, with its draws.
    pub difference: Replicated,
    /// The percentile interval of the difference.
    pub interval: Option<Interval>,
    /// The windows the statistic reads: 1, or the number summed.
    pub n_windows: usize,
}

epistat_core::spec! {
    /// The difference between two arms in weighted means, shares and
    /// quantiles, over windows of rows. See the [module](self).
    #[derive(Clone, Debug, PartialEq)]
    pub struct ArmContrast {
        optional {
            /// The windows the arms are compared in.
            windows / get_windows: Windows = Windows::All, r _;
            /// The statistics, reported in this order within a window.
            statistics / get_statistics: Vec<Statistic> as list = vec![Statistic::Mean], r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r "conf.level";
            /// How a quantile's cumulative weight is searched.
            quantile_search / get_quantile_search: QuantileSearch = QuantileSearch::Exact, r _;
            /// The fewest defined draws an interval is formed from.
            min_draws / get_min_draws: usize = 3, r _;
            /// What a null in the column of the treated arm, of the weights,
            /// of the clusters or of the ids does. A null outcome leaves its
            /// row out of that outcome alone.
            missing / get_missing: Missing = Missing::Error, r _;
            /// Whether a null weight is read as zero, so that its row is
            /// counted as observed and enters no estimate.
            null_weight_as_zero / get_null_weight_as_zero: bool = false, r _;
            /// Whether the rows are independent, so that the bootstrap gives
            /// each row a weight of its own. It takes the place of
            /// [`cluster`](Self::cluster).
            independent_rows / get_independent_rows: bool = false, r _;
        }
        maybe {
            /// The binary column of the treated arm.
            treated / get_treated: String as into, r _;
            /// The outcome columns, of numbers or of true and false.
            outcomes / get_outcomes: Vec<String> as list, r _;
            /// A column of labels whose levels are the outcomes: the share
            /// of each level among the rows with one.
            category / get_category: String as into, r _;
            /// The levels of [`category`](Self::category) that are reported,
            /// in this order, whether or not a row has them. Another level is
            /// not reported and its rows still count among those with a
            /// label. Without it every level present is reported.
            category_levels / get_category_levels: Vec<String> as list, r _;
            /// The column of the weights; without it every row weighs 1.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters, which a bootstrap needs unless
            /// the rows are [independent](Self::independent_rows).
            cluster / get_cluster: String as into, r "cluster";
            /// The column of the ids counted as people.
            id / get_id: String as into, r "id";
            /// The replicates and the seed of a fractional random weight
            /// bootstrap: a replicate multiplies the weights of each cluster
            /// by one random weight above zero. Without it there are no
            /// intervals.
            bootstrap / get_bootstrap: Bootstrap, r _;
            /// The seed of each replicate, in place of those that
            /// [`bootstrap`](Self::bootstrap) gives.
            replicate_seeds / get_replicate_seeds: Vec<Seed> as list, r _;
        }
    }
}

epistat_core::spec! {
    /// The difference between two arms in the mean of an amount, split into
    /// the part from the share with any of it and the part from the amount
    /// among those with some. See the [module](self).
    #[derive(Clone, Debug, PartialEq)]
    pub struct TwoPartContrast {
        optional {
            /// The windows the arms are compared in.
            windows / get_windows: Windows = Windows::All, r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r "conf.level";
            /// The fewest defined draws an interval is formed from.
            min_draws / get_min_draws: usize = 3, r _;
            /// What a null in the column of the treated arm, of the weights,
            /// of the clusters or of the ids does. A null outcome leaves its
            /// row out of that outcome alone.
            missing / get_missing: Missing = Missing::Error, r _;
            /// Whether a null weight is read as zero, so that its row is
            /// counted as observed and enters no estimate.
            null_weight_as_zero / get_null_weight_as_zero: bool = false, r _;
            /// Whether the rows are independent, so that the bootstrap gives
            /// each row a weight of its own. It takes the place of
            /// [`cluster`](Self::cluster).
            independent_rows / get_independent_rows: bool = false, r _;
        }
        maybe {
            /// The binary column of the treated arm.
            treated / get_treated: String as into, r _;
            /// The column of the amount. Zero and below count as none.
            outcome / get_outcome: String as into, r "outcome";
            /// The column of the weights; without it every row weighs 1.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters, which a bootstrap needs unless
            /// the rows are [independent](Self::independent_rows).
            cluster / get_cluster: String as into, r "cluster";
            /// The column of the ids counted as people.
            id / get_id: String as into, r "id";
            /// The replicates and the seed of a fractional random weight
            /// bootstrap: a replicate multiplies the weights of each cluster
            /// by one random weight above zero. Without it there are no
            /// intervals.
            bootstrap / get_bootstrap: Bootstrap, r _;
        }
    }
}

/// The columns of the two arms, read by name.
struct Rows {
    treated: Vec<bool>,
    weight: Vec<f64>,
    cluster: Vec<u32>,
    id: Option<Vec<u32>>,
}

/// The columns two arms are read from, and how.
struct Names<'a> {
    treated: Option<&'a String>,
    weights: Option<&'a Weights>,
    cluster: Option<&'a String>,
    id: Option<&'a String>,
    null_weight_as_zero: bool,
    independent_rows: bool,
    /// Whether replicates are drawn.
    drawn: bool,
}

impl Names<'_> {
    /// The columns a null of which [`Missing`] decides on.
    fn columns(&self) -> Vec<&str> {
        let weights = self.weights.filter(|_| !self.null_weight_as_zero);
        [self.treated, self.cluster, self.id]
            .into_iter()
            .flatten()
            .map(String::as_str)
            .chain(weights.map(Weights::column))
            .collect()
    }
}

/// The rows of a table that [`Missing`] keeps.
struct Kept<'t> {
    /// The rows kept, when some were left out.
    selected: Option<Table<'t>>,
    diagnostics: Diagnostics,
}

impl<'t> Kept<'t> {
    fn rows(table: &Table<'t>, columns: &[&str], missing: Missing) -> Result<Self, Error> {
        if missing == Missing::Error {
            return Ok(Self {
                selected: None,
                diagnostics: Diagnostics::default(),
            });
        }
        let rows = table.complete_rows(columns)?;
        let dropped = table.n_rows() - rows.len();
        Ok(Self {
            selected: (dropped > 0)
                .then(|| table.select_when_read(&rows))
                .transpose()?,
            diagnostics: Diagnostics::new(Acceptances::none().with_missing(missing))
                .with_rows_dropped(dropped),
        })
    }
}

fn unset(role: &'static str) -> Error {
    InputError::RoleNotSet { role }.into()
}

fn row_count(n: usize) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| {
        InputError::TooLarge {
            what: "rows",
            limit: u64::from(u32::MAX),
            found: n as u64,
        }
        .into()
    })
}

/// A numeric column with NaN for a null, or a binary one as 0 and 1.
fn numbers(role: &'static str, column: &str, table: &Table<'_>) -> Result<Vec<f64>, Error> {
    if let Column::Bool(col) = table.column(role, column)? {
        let value = |mark: Option<bool>| mark.map_or(f64::NAN, |m| f64::from(u8::from(m)));
        return Ok(col.iter().map(value).collect());
    }
    let values = Role::new(role, column).keep_nulls().numeric(table)?;
    Ok(values.iter().map(|v| v.unwrap_or(f64::NAN)).collect())
}

/// An integer column with its nulls.
fn integers(
    role: &'static str,
    column: &str,
    table: &Table<'_>,
) -> Result<Col<'static, i64>, Error> {
    let found = table.column(role, column)?;
    let rows: Vec<Option<i64>> = match found {
        Column::I32(col) => col.iter().map(|v| v.map(i64::from)).collect(),
        Column::U32(col) => col.iter().map(|v| v.map(i64::from)).collect(),
        Column::I64(col) => col.iter().collect(),
        other => {
            return Err(InputError::ColumnKind {
                role,
                name: column.to_owned(),
                found: other.kind(),
                expected: "an i32, i64 or u32 column",
            }
            .into());
        }
    };
    Ok(Col::from_options(&rows))
}

/// The codes of a column of labels without a null.
fn codes(role: &'static str, column: &str, table: &Table<'_>) -> Result<Vec<u32>, Error> {
    let coded = Role::new(role, column).code(table, CodeOrder::Natural)?;
    Ok(coded.codes().values().to_vec())
}

/// The weights of their declared kind, all zero ones among them.
fn case_weights(
    weights: &Weights,
    null_as_zero: bool,
    table: &Table<'_>,
) -> Result<Vec<f64>, Error> {
    let role = Role::new("weights", weights.column());
    let values: Vec<f64> = if null_as_zero {
        let values = role.keep_nulls().numeric(table)?;
        values.iter().map(|w| w.unwrap_or(0.0)).collect()
    } else {
        role.numeric(table)?.values().to_vec()
    };
    match CaseWeights::of_kind(&values, weights.kind()) {
        Ok(_) | Err(InputError::AllZero { .. }) => Ok(values),
        Err(error) => Err(InputError::InColumn {
            name: weights.column().to_owned(),
            error: Box::new(error),
        }
        .into()),
    }
}

impl Rows {
    fn read(names: &Names<'_>, table: &Table<'_>) -> Result<Self, Error> {
        let n = table.n_rows();
        let treated = names.treated.ok_or_else(|| unset("treated"))?;
        let treated = Role::new("treated", treated).binary(table)?;
        Ok(Self {
            treated: treated.values().to_vec(),
            weight: match names.weights {
                Some(weights) => case_weights(weights, names.null_weight_as_zero, table)?,
                None => vec![1.0; n],
            },
            cluster: match names.cluster {
                Some(_) if names.independent_rows => {
                    return Err(InputError::Domain {
                        what: "independent_rows",
                        value: 1.0,
                        domain: "false, as a cluster is set",
                        row: None,
                    }
                    .into());
                }
                Some(column) => codes("cluster", column, table)?,
                None if names.drawn && !names.independent_rows => return Err(unset("cluster")),
                None => (0..row_count(n)?).collect(),
            },
            id: names
                .id
                .map(|column| codes("id", column, table))
                .transpose()?,
        })
    }

    fn arms(&self) -> Result<ArmRows<'_>, Error> {
        ArmRows::new(&self.weight, &self.cluster, &self.treated)
    }

    /// Each arm's positive weight in the table.
    fn weights(&self) -> [f64; 2] {
        self.weight_of(0..self.weight.len())
    }

    /// Each arm's positive weight over `rows`, exactly summed.
    fn weight_of(&self, rows: impl Iterator<Item = usize>) -> [f64; 2] {
        let mut sums = [Exact::new(), Exact::new()];
        for row in rows {
            if self.weight[row] > 0.0 {
                sums[usize::from(!self.treated[row])].add(self.weight[row]);
            }
        }
        sums.map(|sum| sum.value())
    }

    /// The arms' rows in a window, their share of the arms' weights `whole`
    /// and their people.
    fn window(
        &self,
        rows: &[u32],
        whole: [f64; 2],
        observed: impl Fn(usize) -> bool,
        nonzero: impl Fn(usize) -> bool,
    ) -> [Arm; 2] {
        let mut n = [0; 2];
        for &row in rows {
            n[usize::from(!self.treated[row as usize])] += 1;
        }
        let weight = self.weight_of(rows.iter().map(|&row| row as usize));
        let people = self.people(rows.iter().copied(), observed);
        let nonzero_people = self.people(rows.iter().copied(), nonzero);
        [0, 1].map(|a| Arm {
            rows: n[a],
            people: people[a],
            nonzero_people: nonzero_people[a],
            weight_share: (whole[a] > 0.0).then(|| weight[a] / whole[a]),
            ..Arm::default()
        })
    }

    /// The distinct ids of each arm among the `rows` that `counted` keeps.
    fn people(
        &self,
        rows: impl Iterator<Item = u32>,
        counted: impl Fn(usize) -> bool,
    ) -> [Option<usize>; 2] {
        let Some(id) = &self.id else {
            return [None; 2];
        };
        let mut seen = [Vec::new(), Vec::new()];
        for row in rows.map(|row| row as usize).filter(|&row| counted(row)) {
            seen[usize::from(!self.treated[row])].push(id[row]);
        }
        seen.map(|mut ids| {
            ids.sort_unstable();
            ids.dedup();
            Some(ids.len())
        })
    }
}

/// The arm of a window with its mean.
fn with_mean(arm: Arm, mean: &ArmMean) -> Arm {
    Arm {
        value: mean.mean,
        observed: mean.observed,
        usable: mean.usable,
        nonzero: mean.nonzero,
        total: mean.total,
        weight: mean.weight,
        ..arm
    }
}

fn seeds_of(bootstrap: Option<&Bootstrap>) -> Vec<Seed> {
    bootstrap.map_or_else(Vec::new, |&b| epistat_rng::replicate_seeds(b))
}

/// The outcomes of an [`ArmContrast`]: numeric columns, or the levels of one
/// column of labels.
enum Outcomes {
    Columns(Vec<Vec<f64>>),
    Levels(Vec<Option<u32>>),
}

impl Outcomes {
    fn observed(&self, outcome: usize, row: usize) -> bool {
        match self {
            Self::Columns(values) => !values[outcome][row].is_nan(),
            Self::Levels(codes) => codes[row].is_some(),
        }
    }

    fn nonzero(&self, outcome: usize, row: usize) -> bool {
        match self {
            Self::Columns(values) => {
                let value = values[outcome][row];
                !value.is_nan() && value != 0.0
            }
            Self::Levels(codes) => codes[row].is_some_and(|code| code as usize == outcome),
        }
    }
}

/// The contrasts of an [`ArmContrast`].
#[derive(Clone, Debug, PartialEq)]
pub struct ArmContrastFit {
    rows: Vec<Contrast>,
    level: Level,
    min_draws: usize,
    n_rows: usize,
    n_used: usize,
    diagnostics: Diagnostics,
}

/// A statistic of [`TwoPartContrast`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TwoPartStatistic {
    /// The share without an amount.
    ZeroShare,
    /// The mean among those with an amount.
    MeanPositive,
    /// The mean of all.
    MeanAll,
    /// The part of the difference in the mean of all from how many have an
    /// amount.
    ExtensiveComponent,
    /// The part of it from how much they have.
    IntensiveComponent,
}

impl fmt::Display for TwoPartStatistic {
    /// The label in [`Contrast::statistic`], such as `zero_share`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ZeroShare => "zero_share",
            Self::MeanPositive => "mean_positive",
            Self::MeanAll => "mean_all",
            Self::ExtensiveComponent => "extensive_component",
            Self::IntensiveComponent => "intensive_component",
        })
    }
}

/// The observed rows of an arm in a window, by whether they have an amount.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AmountCounts {
    /// The rows with an amount of zero or below.
    pub none: usize,
    /// The rows with an amount above zero.
    pub some: usize,
}

/// One statistic of a [`TwoPartContrast`] in one window.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct TwoPartRow {
    /// The statistic.
    pub statistic: TwoPartStatistic,
    /// The arms, their difference and its interval.
    pub contrast: Contrast,
    /// The rows of the window in the treated and in the comparison arm.
    pub counts: [AmountCounts; 2],
}

/// The contrasts of a [`TwoPartContrast`].
#[derive(Clone, Debug, PartialEq)]
pub struct TwoPartFit {
    rows: Vec<TwoPartRow>,
    level: Level,
    n_rows: usize,
    n_used: usize,
    diagnostics: Diagnostics,
}

impl ArmContrast {
    fn names(&self) -> Names<'_> {
        Names {
            treated: self.treated.as_ref(),
            weights: self.weights.as_ref(),
            cluster: self.cluster.as_ref(),
            id: self.id.as_ref(),
            null_weight_as_zero: self.null_weight_as_zero,
            independent_rows: self.independent_rows,
            drawn: self.bootstrap.is_some() || self.replicate_seeds.is_some(),
        }
    }

    /// Whether the statistics have one that `is` keeps.
    fn asks(&self, is: impl Fn(&Statistic) -> bool) -> bool {
        self.statistics.iter().any(is)
    }

    fn fit_table(&self, data: &Table<'_>) -> Result<ArmContrastFit, Error> {
        let names = self.names();
        let kept = Kept::rows(data, &names.columns(), self.missing)?;
        let table = kept.selected.as_ref().unwrap_or(data);
        let rows = Rows::read(&names, table)?;
        let arms = rows.arms()?;
        let (labels, windows) = self.windows.rows(table, &rows.treated)?;
        let slices: Vec<&[u32]> = windows.iter().map(Vec::as_slice).collect();
        let seeds = match &self.replicate_seeds {
            Some(seeds) => seeds.clone(),
            None => seeds_of(self.bootstrap.as_ref()),
        };
        let whole = rows.weights();
        let probabilities: Vec<f64> = self
            .statistics
            .iter()
            .filter_map(|statistic| match statistic {
                Statistic::Quantile(p) => Some(*p),
                Statistic::Mean | Statistic::SumOfMeans => None,
            })
            .collect();
        for &p in &probabilities {
            check::probability("a quantile", p)?;
        }
        let (names, outcomes) = self.read_outcomes(table)?;
        if matches!(outcomes, Outcomes::Levels(_)) && !probabilities.is_empty() {
            return Err(InputError::Domain {
                what: "statistics",
                value: probabilities[0],
                domain: "means only, since levels have no quantiles",
                row: None,
            }
            .into());
        }
        let means = if self.asks(|s| !matches!(s, Statistic::Quantile(_))) {
            match &outcomes {
                Outcomes::Columns(values) => {
                    let values: Vec<&[f64]> = values.iter().map(Vec::as_slice).collect();
                    mean_contrasts(&arms, &values, &slices, &seeds)?
                }
                Outcomes::Levels(codes) => {
                    level_contrasts(&arms, codes, names.len(), &slices, &seeds)?
                }
            }
        } else {
            Vec::new()
        };
        let mut out = Vec::new();
        for (k, name) in names.iter().enumerate() {
            let quantiles = match &outcomes {
                Outcomes::Columns(values) if !probabilities.is_empty() => {
                    self.quantiles(&arms, &values[k], &slices, &probabilities, &seeds)?
                }
                _ => Vec::new(),
            };
            let per_window: Vec<Vec<Contrast>> = (0..windows.len())
                .into_par_iter()
                .map(|w| {
                    let arms = rows.window(
                        &windows[w],
                        whole,
                        |row| outcomes.observed(k, row),
                        |row| outcomes.nonzero(k, row),
                    );
                    let mut next = quantiles.get(w).into_iter().flatten();
                    let mut found = Vec::with_capacity(self.statistics.len());
                    for statistic in &self.statistics {
                        let (arms, difference) = match statistic {
                            Statistic::Mean => {
                                let mean = &means[k * windows.len() + w];
                                let arms = [0, 1].map(|a| with_mean(arms[a], &mean.arms[a]));
                                (arms, mean.difference.clone())
                            }
                            Statistic::Quantile(_) => {
                                let Some((quantile, difference)) = next.next() else {
                                    continue;
                                };
                                let arms = [0, 1].map(|a| with_mean(arms[a], &quantile[a]));
                                (arms, difference.clone())
                            }
                            Statistic::SumOfMeans => continue,
                        };
                        found.push(self.contrast(name, &labels[w], statistic, arms, difference, 1));
                    }
                    Ok(found)
                })
                .collect::<Result<_, Error>>()?;
            out.extend(per_window.into_iter().flatten());
            if self.asks(|s| matches!(s, Statistic::SumOfMeans)) {
                let of = &means[k * windows.len()..(k + 1) * windows.len()];
                let summed: Vec<usize> = (0..of.len())
                    .filter(|&w| of[w].difference.point().is_some())
                    .collect();
                let of_sum = || summed.iter().flat_map(|&w| windows[w].iter().copied());
                let people = rows.people(of_sum(), |row| outcomes.observed(k, row));
                let nonzero_people = rows.people(of_sum(), |row| outcomes.nonzero(k, row));
                let counted = [0, 1].map(|a| Arm {
                    rows: of_sum()
                        .filter(|&row| usize::from(!rows.treated[row as usize]) == a)
                        .count(),
                    people: people[a],
                    nonzero_people: nonzero_people[a],
                    ..Arm::default()
                });
                let (arms, difference) = sum_of_means(of, &summed, counted, seeds.len());
                out.push(self.contrast(
                    name,
                    "all",
                    &Statistic::SumOfMeans,
                    arms,
                    difference,
                    summed.len(),
                ));
            }
        }
        Ok(ArmContrastFit {
            rows: out,
            level: self.level,
            min_draws: self.min_draws,
            n_rows: data.n_rows(),
            n_used: table.n_rows(),
            diagnostics: kept.diagnostics,
        })
    }

    fn contrast(
        &self,
        outcome: &str,
        window: &str,
        statistic: &Statistic,
        arms: [Arm; 2],
        difference: Replicated,
        n_windows: usize,
    ) -> Contrast {
        Contrast {
            outcome: outcome.to_owned(),
            window: window.to_owned(),
            statistic: statistic.to_string(),
            arms,
            interval: difference.percentile_interval(self.level, self.min_draws),
            difference,
            n_windows,
        }
    }

    fn read_outcomes(&self, table: &Table<'_>) -> Result<(Vec<String>, Outcomes), Error> {
        match (&self.outcomes, &self.category) {
            (Some(columns), None) => {
                let values = columns
                    .iter()
                    .map(|column| numbers("outcomes", column, table))
                    .collect::<Result<_, _>>()?;
                Ok((columns.clone(), Outcomes::Columns(values)))
            }
            (None, Some(column)) => {
                let coded = Role::new("category", column)
                    .keep_nulls()
                    .code(table, CodeOrder::Natural)?;
                let present: Vec<String> = (0..coded.n_codes())
                    .filter_map(|code| u32::try_from(code).ok())
                    .filter_map(|code| coded.label(code).map(|label| label.to_string()))
                    .collect();
                let Some(levels) = &self.category_levels else {
                    return Ok((present, Outcomes::Levels(coded.codes().iter().collect())));
                };
                // A level that is not reported has the code after the last.
                let place: Vec<u32> = present
                    .iter()
                    .map(|label| {
                        row_count(
                            levels
                                .iter()
                                .position(|l| l == label)
                                .unwrap_or(levels.len()),
                        )
                    })
                    .collect::<Result<_, _>>()?;
                let found = coded.codes().iter();
                let placed = found.map(|code| code.map(|code| place[code as usize]));
                Ok((levels.clone(), Outcomes::Levels(placed.collect())))
            }
            _ => Err(unset("outcomes or category, one of the two")),
        }
    }

    /// Per window and probability, each arm's quantile and the difference.
    #[expect(clippy::type_complexity, reason = "one nested result, read once")]
    fn quantiles(
        &self,
        arms: &ArmRows<'_>,
        value: &[f64],
        windows: &[&[u32]],
        probabilities: &[f64],
        seeds: &[Seed],
    ) -> Result<Vec<Vec<([ArmMean; 2], Replicated)>>, Error> {
        let search = self.quantile_search;
        let rule = WeightedRule::InverseCdf(search);
        let draws = quantile_differences(arms, value, windows, probabilities, seeds, search)?;
        windows
            .par_iter()
            .zip(draws)
            .map(|(rows, draws)| {
                let mut points = [Vec::new(), Vec::new()];
                let mut counts = [ArmMean::default(); 2];
                for (side, point) in points.iter_mut().enumerate() {
                    let mut values = Vec::new();
                    let mut weights = Vec::new();
                    let mut total = [Exact::new(), Exact::new()];
                    for &row in *rows {
                        let i = row as usize;
                        let (y, w) = (value[i], arms.weight[i]);
                        if usize::from(!arms.exposed[i]) != side || y.is_nan() {
                            continue;
                        }
                        counts[side].observed += 1;
                        counts[side].nonzero += usize::from(y != 0.0);
                        if w > 0.0 {
                            counts[side].usable += 1;
                            values.push(Some(y));
                            weights.push(Some(w));
                            total[0].add(y * w);
                            total[1].add(w);
                        }
                    }
                    counts[side].total = total[0].value();
                    counts[side].weight = total[1].value();
                    *point = weighted_quantiles(&values, Some(&weights), probabilities, rule)
                        .map_err(Error::Sum)?;
                }
                Ok(draws
                    .into_iter()
                    .enumerate()
                    .map(|(q, draws)| {
                        let values = [points[0][q], points[1][q]];
                        let arms = [0, 1].map(|side| ArmMean {
                            mean: values[side],
                            ..counts[side]
                        });
                        let point = values[0].zip(values[1]).map(|(a, b)| a - b);
                        (arms, Replicated::new(point, draws.draws().to_vec()))
                    })
                    .collect())
            })
            .collect()
    }
}

/// The difference in means summed over the windows `summed`.
fn sum_of_means(
    of: &[MeanContrast],
    summed: &[usize],
    counted: [Arm; 2],
    replicates: usize,
) -> ([Arm; 2], Replicated) {
    let arms = [0, 1].map(|a| {
        let count =
            |count: fn(&ArmMean) -> usize| summed.iter().map(|&w| count(&of[w].arms[a])).sum();
        let total = |sum: fn(&ArmMean) -> f64| exact(summed.iter().map(|&w| sum(&of[w].arms[a])));
        Arm {
            observed: count(|m| m.observed),
            usable: count(|m| m.usable),
            nonzero: count(|m| m.nonzero),
            total: total(|m| m.total),
            weight: total(|m| m.weight),
            ..counted[a]
        }
    });
    if summed.is_empty() {
        return (arms, Replicated::undefined());
    }
    let point = exact(summed.iter().filter_map(|&w| of[w].difference.point()));
    let draws = (0..replicates)
        .map(|r| {
            let mut total = Exact::new();
            for &w in summed {
                total.add(of[w].difference.draws().get(r).copied().flatten()?);
            }
            Some(total.value())
        })
        .collect();
    (arms, Replicated::new(Some(point), draws))
}

/// The error of a refit by resample counts.
const fn not_resampled() -> Error {
    Error::Unsupported {
        what: "fit_resampled",
        reason: "a contrast of two arms carries its own bootstrap and is not resampled again",
    }
}

impl Estimator for ArmContrast {
    type Fit = ArmContrastFit;
    type Error = Error;

    /// The contrasts of the arms of `data`: for each outcome, the
    /// statistics of each window in the order of the windows, and then the
    /// sum of the means.
    ///
    /// # Errors
    ///
    /// Inside [`FitError::Failed`]: [`InputError::RoleNotSet`] without a
    /// treated column or an outcome, with both outcomes and a category, and
    /// for a bootstrap without a cluster of rows that are not said to be
    /// independent; [`InputError::Domain`] for a probability outside
    /// $[0, 1]$, a quantile of a category, a weight its kind does not allow
    /// and independent rows with a cluster; the errors of the columns'
    /// [`Role`]s; and those of [`bootstrap::weighted`](super::weighted).
    fn fit(&self, data: &Table<'_>) -> Result<ArmContrastFit, FitError<ArmContrastFit, Error>> {
        Ok(self.fit_table(data)?)
    }

    /// Refused: the fit is a bootstrap already.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<ArmContrastFit, FitError<ArmContrastFit, Error>> {
        Err(not_resampled().into())
    }
}

impl Estimator for TwoPartContrast {
    type Fit = TwoPartFit;
    type Error = Error;

    /// The split of the arms' difference in each window: the share with
    /// none, the mean among those with some, the mean of all, and the
    /// extensive and the intensive component of the difference in it, which
    /// count the rows of the mean of all.
    ///
    /// # Errors
    ///
    /// As [`ArmContrast::fit`].
    fn fit(&self, data: &Table<'_>) -> Result<TwoPartFit, FitError<TwoPartFit, Error>> {
        Ok(self.fit_table(data)?)
    }

    /// Refused: the fit is a bootstrap already.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<TwoPartFit, FitError<TwoPartFit, Error>> {
        Err(not_resampled().into())
    }
}

impl TwoPartContrast {
    fn fit_table(&self, data: &Table<'_>) -> Result<TwoPartFit, Error> {
        use TwoPartStatistic::{
            ExtensiveComponent, IntensiveComponent, MeanAll, MeanPositive, ZeroShare,
        };
        let names = Names {
            treated: self.treated.as_ref(),
            weights: self.weights.as_ref(),
            cluster: self.cluster.as_ref(),
            id: self.id.as_ref(),
            null_weight_as_zero: self.null_weight_as_zero,
            independent_rows: self.independent_rows,
            drawn: self.bootstrap.is_some(),
        };
        let kept = Kept::rows(data, &names.columns(), self.missing)?;
        let table = kept.selected.as_ref().unwrap_or(data);
        let rows = Rows::read(&names, table)?;
        let outcome = self.outcome.as_ref().ok_or_else(|| unset("outcome"))?;
        let amount = numbers("outcome", outcome, table)?;
        let none: Vec<f64> = amount
            .iter()
            .map(|&y| {
                if y.is_nan() {
                    y
                } else {
                    f64::from(u8::from(y <= 0.0))
                }
            })
            .collect();
        let (labels, windows) = self.windows.rows(table, &rows.treated)?;
        let whole = rows.weights();
        let some: Vec<Vec<u32>> = windows
            .iter()
            .map(|rows| {
                rows.iter()
                    .copied()
                    .filter(|&r| amount[r as usize] > 0.0)
                    .collect()
            })
            .collect();
        // The windows of all rows, then those of the rows with an amount.
        let slices: Vec<&[u32]> = windows.iter().chain(&some).map(Vec::as_slice).collect();
        let seeds = seeds_of(self.bootstrap.as_ref());
        let found = mean_contrasts(&rows.arms()?, &[&none, &amount], &slices, &seeds)?;
        let (n, width) = (windows.len(), slices.len());
        let mut out = Vec::with_capacity(5 * n);
        for w in 0..n {
            let of = |rows_of: &[u32], nonzero: fn(f64) -> bool| {
                rows.window(
                    rows_of,
                    whole,
                    |row| !amount[row].is_nan(),
                    |row| nonzero(amount[row]),
                )
            };
            let without = of(&windows[w], |y| y <= 0.0);
            let all = of(&windows[w], |y| !y.is_nan() && y != 0.0);
            let positive = of(&some[w], |y| y > 0.0);
            let counts = [0, 1].map(|a| {
                let some_rows = found[width + n + w].arms[a].observed;
                AmountCounts {
                    none: found[w].arms[a].observed - some_rows,
                    some: some_rows,
                }
            });
            let contrast =
                |statistic: TwoPartStatistic, of: &MeanContrast, arms: [Arm; 2]| Contrast {
                    outcome: outcome.clone(),
                    window: labels[w].clone(),
                    statistic: statistic.to_string(),
                    arms: [0, 1].map(|a| with_mean(arms[a], &of.arms[a])),
                    difference: of.difference.clone(),
                    interval: of
                        .difference
                        .percentile_interval(self.level, self.min_draws),
                    n_windows: 1,
                };
            let zero_share = contrast(ZeroShare, &found[w], without);
            let mean_positive = contrast(MeanPositive, &found[width + n + w], positive);
            let mean_all = contrast(MeanAll, &found[width + w], all);
            let [extensive, intensive] =
                match (zero_share.arms[0].value, mean_positive.arms[1].value) {
                    (Some(without), Some(comparison_mean)) => [
                        part(ExtensiveComponent, &zero_share, -comparison_mean, &mean_all),
                        part(IntensiveComponent, &mean_positive, 1.0 - without, &mean_all),
                    ],
                    _ => [ExtensiveComponent, IntensiveComponent]
                        .map(|statistic| undefined(statistic, &mean_all)),
                };
            out.extend(
                [
                    (ZeroShare, zero_share),
                    (MeanPositive, mean_positive),
                    (MeanAll, mean_all),
                    (ExtensiveComponent, extensive),
                    (IntensiveComponent, intensive),
                ]
                .map(|(statistic, contrast)| TwoPartRow {
                    statistic,
                    contrast,
                    counts,
                }),
            );
        }
        Ok(TwoPartFit {
            rows: out,
            level: self.level,
            n_rows: data.n_rows(),
            n_used: table.n_rows(),
            diagnostics: kept.diagnostics,
        })
    }
}

/// `margin` times `factor`, as the part named `statistic` of the difference
/// `whole`, whose rows it counts.
fn part(statistic: TwoPartStatistic, margin: &Contrast, factor: f64, whole: &Contrast) -> Contrast {
    let difference = &margin.difference;
    let interval = margin.interval.as_ref().and_then(|interval| {
        let (a, b) = (interval.lower? * factor, interval.upper? * factor);
        Some(Interval::new(
            Some(if b < a { b } else { a }),
            Some(if b > a { b } else { a }),
            interval.level,
        ))
    });
    Contrast {
        statistic: statistic.to_string(),
        arms: whole.arms.map(|arm| Arm { value: None, ..arm }),
        difference: Replicated::new(
            difference.point().map(|d| d * factor),
            difference
                .draws()
                .iter()
                .map(|d| d.map(|d| d * factor))
                .collect(),
        ),
        interval,
        ..whole.clone()
    }
}

/// A part that a missing factor leaves undefined.
fn undefined(statistic: TwoPartStatistic, whole: &Contrast) -> Contrast {
    Contrast {
        statistic: statistic.to_string(),
        arms: whole.arms.map(|arm| Arm { value: None, ..arm }),
        difference: Replicated::undefined(),
        interval: None,
        ..whole.clone()
    }
}

/// The columns every table of contrasts has.
fn contrast_table(rows: &[&Contrast]) -> epistat_core::table::TableBuilder<'static> {
    let text = |f: fn(&Contrast) -> &String| rows.iter().map(|&r| f(r).clone()).collect::<Vec<_>>();
    let number = |f: fn(&Contrast) -> Option<f64>| -> Col<'static, f64> {
        Col::from_options(&rows.iter().map(|&r| f(r)).collect::<Vec<_>>())
    };
    let count = |f: fn(&Contrast) -> usize| -> Col<'static, i64> {
        Col::from_vec(rows.iter().map(|&r| signed(f(r))).collect::<Vec<_>>())
    };
    let people = |arm: usize| -> Col<'static, i64> {
        Col::from_options(
            &rows
                .iter()
                .map(|r| r.arms[arm].people.map(signed))
                .collect::<Vec<_>>(),
        )
    };
    Table::builder()
        .col("outcome", text(|r| &r.outcome))
        .col("window", text(|r| &r.window))
        .col("statistic", text(|r| &r.statistic))
        .col("estimate", number(|r| r.difference.point()))
        .col("lower", number(|r| r.interval.and_then(|i| i.lower)))
        .col("upper", number(|r| r.interval.and_then(|i| i.upper)))
        .col("treated", number(|r| r.arms[0].value))
        .col("comparison", number(|r| r.arms[1].value))
        .col("n_treated", count(|r| r.arms[0].observed))
        .col("n_comparison", count(|r| r.arms[1].observed))
        .col("nonzero_treated", count(|r| r.arms[0].nonzero))
        .col("nonzero_comparison", count(|r| r.arms[1].nonzero))
        .col("people_treated", people(0))
        .col("people_comparison", people(1))
        .col("n_windows", count(|r| r.n_windows))
        .col("draws", count(|r| r.difference.defined().count()))
}

fn signed(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The header and a line per contrast, then what the diagnostics say.
fn print<'a>(
    f: &mut fmt::Formatter<'_>,
    header: &str,
    level: Level,
    rows: impl Iterator<Item = &'a Contrast>,
    diagnostics: &Diagnostics,
) -> fmt::Result {
    write!(f, "{header}, cluster bootstrap, {level} intervals")?;
    let show = |v: Option<f64>| v.map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}"));
    for row in rows {
        write!(
            f,
            "\n  {} {} in {}: {} ({}, {})",
            row.outcome,
            row.statistic,
            row.window,
            show(row.difference.point()),
            show(row.interval.and_then(|i| i.lower)),
            show(row.interval.and_then(|i| i.upper)),
        )?;
    }
    if !diagnostics.is_clean() {
        write!(f, "\n{diagnostics}")?;
    }
    Ok(())
}

impl ArmContrastFit {
    /// The contrasts, in the order [`ArmContrast::fit`] gives.
    #[must_use]
    pub fn rows(&self) -> &[Contrast] {
        &self.rows
    }

    /// The level of the intervals.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }

    /// The `statistic` of `outcome` in `window`, which is `"all"` for a
    /// [`Statistic::SumOfMeans`]. `None` when the fit does not have it.
    #[must_use]
    pub fn get(&self, outcome: &str, window: &str, statistic: Statistic) -> Option<&Contrast> {
        let label = statistic.to_string();
        self.rows
            .iter()
            .find(|row| row.statistic == label && row.outcome == outcome && row.window == window)
    }

    /// The difference in means of `outcome` in `window`.
    #[must_use]
    pub fn mean(&self, outcome: &str, window: &str) -> Option<&Contrast> {
        self.get(outcome, window, Statistic::Mean)
    }

    /// The means of `outcome` summed over the windows `over`, such as the
    /// expected years in a state from the shares at each age of a band. The
    /// sum has the window `label`.
    ///
    /// Each arm's value is the sum of its means, and it and the difference
    /// are defined only where every window has a mean in both arms, unlike
    /// [`Statistic::SumOfMeans`], which leaves the other windows out. A draw
    /// is the sum of the windows' draws of that replicate. The counts are the
    /// smallest of the windows'.
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] when a window of `over` has no mean of `outcome`
    /// in the fit.
    pub fn sum_of_means(
        &self,
        outcome: &str,
        label: &str,
        over: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<Contrast, Error> {
        let windows: Vec<&Contrast> = over
            .into_iter()
            .map(|window| {
                self.mean(outcome, window.as_ref()).ok_or_else(|| {
                    InputError::Domain {
                        what: "a window of a sum of means",
                        value: f64::NAN,
                        domain: "the windows with a mean in the fit",
                        row: None,
                    }
                    .into()
                })
            })
            .collect::<Result<_, Error>>()?;
        let values = |arm: usize| -> Option<Vec<f64>> {
            windows.iter().map(|row| row.arms[arm].value).collect()
        };
        let sums = values(0)
            .zip(values(1))
            .map(|(treated, comparison)| [exact(treated), exact(comparison)]);
        let fewest = |arm: usize, count: fn(&Arm) -> Option<usize>| {
            let counts = windows.iter().map(|row| count(&row.arms[arm]));
            counts.min().flatten()
        };
        let arms = [0, 1].map(|arm| Arm {
            value: sums.map(|sums| sums[arm]),
            rows: fewest(arm, |a| Some(a.rows)).unwrap_or(0),
            observed: fewest(arm, |a| Some(a.observed)).unwrap_or(0),
            usable: fewest(arm, |a| Some(a.usable)).unwrap_or(0),
            nonzero: fewest(arm, |a| Some(a.nonzero)).unwrap_or(0),
            people: fewest(arm, |a| a.people),
            nonzero_people: fewest(arm, |a| a.nonzero_people),
            total: exact(windows.iter().map(|row| row.arms[arm].total)),
            weight: exact(windows.iter().map(|row| row.arms[arm].weight)),
            weight_share: None,
        });
        let replicates = windows
            .first()
            .map_or(0, |row| row.difference.draws().len());
        let difference = sums.map_or_else(Replicated::undefined, |[treated, comparison]| {
            let draws = (0..replicates).map(|r| {
                let mut total = Exact::new();
                for row in &windows {
                    total.add(row.difference.draws()[r]?);
                }
                Some(total.value())
            });
            Replicated::new(Some(treated - comparison), draws.collect())
        });
        Ok(Contrast {
            outcome: outcome.to_owned(),
            window: label.to_owned(),
            statistic: Statistic::SumOfMeans.to_string(),
            arms,
            interval: difference.percentile_interval(self.level, self.min_draws),
            difference,
            n_windows: windows.len(),
        })
    }
}

impl Fitted for ArmContrastFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    /// One row per contrast: `outcome`, `window`, `statistic`, `estimate`
    /// with `lower` and `upper`, each arm's value as `treated` and
    /// `comparison`, its observed rows, the observed rows that are not zero
    /// and its people, the number of windows and the defined draws.
    fn to_table(&self) -> Table<'static> {
        contrast_table(&self.rows.iter().collect::<Vec<_>>())
            .build()
            .expect("columns of one length")
    }
}

impl fmt::Display for ArmContrastFit {
    /// The difference of each contrast with its interval.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rows = self.rows.iter();
        print(
            f,
            "Contrasts of two arms",
            self.level,
            rows,
            &self.diagnostics,
        )
    }
}

impl TwoPartFit {
    /// The contrasts, the five of a [`TwoPartStatistic`] for each window.
    #[must_use]
    pub fn rows(&self) -> &[TwoPartRow] {
        &self.rows
    }

    /// The `statistic` in `window`. `None` when there is no such window.
    #[must_use]
    pub fn get(&self, window: &str, statistic: TwoPartStatistic) -> Option<&TwoPartRow> {
        self.rows
            .iter()
            .find(|row| row.statistic == statistic && row.contrast.window == window)
    }

    /// The level of the intervals.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for TwoPartFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    /// The columns of the table of an [`ArmContrastFit`], and the rows of
    /// each arm in the window without and with an amount, as `none_treated`,
    /// `some_treated`, `none_comparison` and `some_comparison`.
    fn to_table(&self) -> Table<'static> {
        let count = |of: fn(&[AmountCounts; 2]) -> usize| -> Col<'static, i64> {
            let counts = self.rows.iter().map(|row| signed(of(&row.counts)));
            Col::from_vec(counts.collect::<Vec<_>>())
        };
        contrast_table(
            &self
                .rows
                .iter()
                .map(|row| &row.contrast)
                .collect::<Vec<_>>(),
        )
        .col("none_treated", count(|arms| arms[0].none))
        .col("some_treated", count(|arms| arms[0].some))
        .col("none_comparison", count(|arms| arms[1].none))
        .col("some_comparison", count(|arms| arms[1].some))
        .build()
        .expect("columns of one length")
    }
}

impl fmt::Display for TwoPartFit {
    /// The difference of each contrast with its interval.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rows = self.rows.iter().map(|row| &row.contrast);
        print(
            f,
            "Two-part contrasts of two arms",
            self.level,
            rows,
            &self.diagnostics,
        )
    }
}

#[cfg(test)]
mod tests {
    use epistat_core::column::TextCol;

    use super::*;

    const N: usize = 400;

    /// Two ages of 100 families in each arm, some without a wage and some
    /// without a weight.
    fn panel() -> Table<'static> {
        let wage: Vec<Option<f64>> = (0..N)
            .map(|i| {
                (i % 17 != 0).then(|| {
                    if i % 5 == 0 {
                        0.0
                    } else {
                        (i * 37 % 101) as f64
                    }
                })
            })
            .collect();
        let weight: Vec<Option<f64>> = (0..N)
            .map(|i| (i % 23 != 0).then(|| 0.5 + (i % 4) as f64 / 4.0))
            .collect();
        let state: Vec<Option<&str>> = (0..N)
            .map(|i| (i % 19 != 0).then(|| ["work", "school", "neither"][i * 7 % 3]))
            .collect();
        Table::builder()
            .col("ill", (0..N).map(|i| i % 4 < 2).collect::<Vec<bool>>())
            .col(
                "person",
                (0..N).map(|i| format!("p{:03}", i / 2)).collect::<Vec<_>>(),
            )
            .col(
                "family",
                (0..N).map(|i| format!("f{:03}", i / 4)).collect::<Vec<_>>(),
            )
            .col(
                "age",
                (0..N)
                    .map(|i| if i % 2 == 0 { 25 } else { 30 })
                    .collect::<Vec<i32>>(),
            )
            .col("wage", Col::from_options(&wage))
            .col("weight", Col::from_options(&weight))
            .col("state", TextCol::from_options(&state))
            .build()
            .unwrap()
    }

    fn contrast() -> ArmContrast {
        ArmContrast::new()
            .treated("ill")
            .weights(Weights::sampling("weight"))
            .null_weight_as_zero(true)
            .cluster("family")
            .id("person")
            .windows(Windows::each("age", [25, 30]))
            .bootstrap(Bootstrap::new(50, Seed(11)))
    }

    /// The columns of [`panel`] as the slice functions read them.
    fn slices(table: &Table<'_>) -> (Rows, Vec<f64>, Vec<Vec<u32>>) {
        let (treated, weights) = ("ill".to_owned(), Weights::sampling("weight"));
        let (cluster, id) = ("family".to_owned(), "person".to_owned());
        let names = Names {
            treated: Some(&treated),
            weights: Some(&weights),
            cluster: Some(&cluster),
            id: Some(&id),
            null_weight_as_zero: true,
            independent_rows: false,
            drawn: true,
        };
        let of_age = |rest: u32| (0..400).filter(|row| row % 2 == rest).collect();
        (
            Rows::read(&names, table).unwrap(),
            numbers("outcome", "wage", table).unwrap(),
            vec![of_age(0), of_age(1)],
        )
    }

    #[test]
    fn the_table_form_has_the_draws_of_the_slice_form() {
        let table = panel();
        let fit = contrast()
            .outcomes(["wage"])
            .statistics([Statistic::Mean, Statistic::Quantile(0.25)])
            .fit(&table)
            .unwrap();
        let (rows, wage, windows) = slices(&table);
        let windows: Vec<&[u32]> = windows.iter().map(Vec::as_slice).collect();
        let seeds = epistat_rng::replicate_seeds(Bootstrap::new(50, Seed(11)));
        let arms = rows.arms().unwrap();
        let means = mean_contrasts(&arms, &[&wage], &windows, &seeds).unwrap();
        let quantiles = quantile_differences(
            &arms,
            &wage,
            &windows,
            &[0.25],
            &seeds,
            QuantileSearch::Exact,
        )
        .unwrap();
        for w in 0..2 {
            assert_eq!(fit.rows()[2 * w].difference, means[w].difference);
            assert_eq!(fit.rows()[2 * w].arms[0].value, means[w].arms[0].mean);
            assert_eq!(fit.rows()[2 * w + 1].difference, quantiles[w][0]);
        }
        let labels: Vec<(&str, &str)> = fit
            .rows()
            .iter()
            .map(|row| (row.window.as_str(), row.statistic.as_str()))
            .collect();
        assert_eq!(
            labels,
            [("25", "mean"), ("25", "q25"), ("30", "mean"), ("30", "q25")]
        );
    }

    #[test]
    fn a_person_in_two_windows_is_counted_once_in_the_sum() {
        let fit = contrast()
            .outcomes(["wage"])
            .statistics([Statistic::Mean, Statistic::SumOfMeans])
            .fit(&panel())
            .unwrap();
        let [at_25, at_30, sum] = fit.rows() else {
            panic!("two means and their sum");
        };
        assert_eq!(sum.n_windows, 2);
        assert_eq!(
            sum.arms[0].observed,
            at_25.arms[0].observed + at_30.arms[0].observed
        );
        assert_eq!(sum.arms[0].people, Some(100));
        assert!(at_25.arms[0].people < Some(100));
        let total = at_25.difference.point().unwrap() + at_30.difference.point().unwrap();
        assert!((sum.difference.point().unwrap() - total).abs() < 1e-12);
        let draws = |row: &Contrast| row.difference.draws()[7].unwrap();
        assert!((draws(sum) - draws(at_25) - draws(at_30)).abs() < 1e-12);
    }

    #[test]
    fn the_shares_of_the_levels_sum_to_one() {
        let fit = contrast().category("state").fit(&panel()).unwrap();
        assert_eq!(fit.rows().len(), 6);
        for arm in 0..2 {
            let total: f64 = fit
                .rows()
                .iter()
                .filter(|row| row.window == "30")
                .map(|row| row.arms[arm].value.unwrap())
                .sum();
            assert!((total - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn the_two_parts_add_up_to_the_difference_in_means() {
        let fit = TwoPartContrast::new()
            .treated("ill")
            .weights(Weights::sampling("weight"))
            .null_weight_as_zero(true)
            .cluster("family")
            .outcome("wage")
            .bootstrap(Bootstrap::new(50, Seed(3)))
            .fit(&panel())
            .unwrap();
        let row = |statistic| fit.get("all", statistic).unwrap();
        let point = |statistic| row(statistic).contrast.difference.point().unwrap();
        let parts = point(TwoPartStatistic::ExtensiveComponent)
            + point(TwoPartStatistic::IntensiveComponent);
        assert!((parts - point(TwoPartStatistic::MeanAll)).abs() < 1e-9);
        assert_eq!(
            row(TwoPartStatistic::IntensiveComponent).contrast.arms[0].observed,
            row(TwoPartStatistic::MeanAll).contrast.arms[0].observed
        );
        assert!(fit.get("25", TwoPartStatistic::MeanAll).is_none());
        let counts = row(TwoPartStatistic::ZeroShare).counts[0];
        let table = fit.to_table();
        let first = |column: &str| table.i64(column).unwrap().get(0).unwrap();
        assert_eq!(first("none_treated"), signed(counts.none));
        assert_eq!(first("some_treated"), signed(counts.some));
        assert_eq!(signed(counts.none + counts.some), first("n_treated"));
        for row in fit.rows() {
            let interval = row.contrast.interval.unwrap();
            assert!(interval.lower < interval.upper, "{}", row.statistic);
            assert_eq!(row.contrast.statistic, row.statistic.to_string());
        }
    }

    #[test]
    fn windows_may_overlap_and_a_null_is_in_none() {
        let table = Table::builder()
            .col(
                "age",
                Col::from_options(&[Some(18), Some(19), None, Some(20)]),
            )
            .col(
                "site",
                TextCol::from_options(&[Some("b"), None, Some("a"), Some("b")]),
            )
            .col("x", &[true, true, false, false][..])
            .col("y", &[false, true, false, true][..])
            .build()
            .unwrap();
        let read = |windows: Windows| windows.rows(&table, &[true, true, false, false]).unwrap();
        let (labels, rows) = read(Windows::bands(
            "age",
            [("young", 18..=19), ("all", 18..=20)],
        ));
        assert_eq!(labels, ["young", "all"]);
        assert_eq!(rows, [vec![0, 1], vec![0, 1, 3]]);
        let (labels, rows) = read(Windows::levels("site"));
        assert_eq!(labels, ["a", "b"]);
        assert_eq!(rows, [vec![2], vec![0, 3]]);
        let (labels, rows) = read(Windows::marked(["x", "y"]));
        assert_eq!(labels, ["x", "y"]);
        assert_eq!(rows, [vec![0, 1], vec![1, 3]]);
        assert_eq!(read(Windows::All).1, [vec![0, 1, 2, 3]]);
        // Only the first row is treated and has a site; its stratum is x.
        let (labels, rows) = read(Windows::treated_levels("site", ["y"]));
        assert_eq!((labels, rows), (vec!["b".to_owned()], vec![vec![0, 2]]));
        let (_, rows) = read(Windows::treated_levels("site", [] as [&str; 0]));
        assert_eq!(rows, [vec![0, 2, 3]]);
        assert!(Windows::All.rows(&table, &[true]).is_err());
    }

    #[test]
    fn the_levels_asked_for_are_reported_whether_or_not_they_are_there() {
        let all = contrast().category("state").fit(&panel()).unwrap();
        let fit = contrast()
            .category("state")
            .category_levels(["work", "abroad"])
            .fit(&panel())
            .unwrap();
        assert_eq!(fit.rows().len(), 4);
        assert_eq!(fit.mean("work", "25"), all.mean("work", "25"));
        let abroad = fit.mean("abroad", "30").unwrap();
        assert_eq!(abroad.arms[0].value, Some(0.0));
        assert_eq!(abroad.arms[0].nonzero_people, Some(0));
    }

    #[test]
    fn a_sum_of_means_needs_every_window() {
        let fit = contrast()
            .outcomes(["wage"])
            .windows(Windows::each("age", [25, 30, 99]))
            .fit(&panel())
            .unwrap();
        let [at_25, at_30, _] = fit.rows() else {
            panic!("one mean an age");
        };
        let sum = fit.sum_of_means("wage", "both", ["25", "30"]).unwrap();
        for arm in 0..2 {
            let parts = [at_25, at_30].map(|row| row.arms[arm]);
            let total = parts[0].value.unwrap() + parts[1].value.unwrap();
            assert!((sum.arms[arm].value.unwrap() - total).abs() < 1e-12);
            assert_eq!(
                sum.arms[arm].observed,
                parts[0].observed.min(parts[1].observed)
            );
        }
        assert!(sum.interval.is_some());
        let short = fit.sum_of_means("wage", "all", ["25", "99"]).unwrap();
        assert_eq!(short.difference, Replicated::undefined());
        assert!(fit.sum_of_means("wage", "none", ["31"]).is_err());
    }

    #[test]
    fn a_window_counts_its_rows_and_its_share_of_the_weight() {
        let fit = contrast().outcomes(["wage"]).fit(&panel()).unwrap();
        let [at_25, at_30] = fit.rows() else {
            panic!("one mean an age");
        };
        for arm in 0..2 {
            assert_eq!(at_25.arms[arm].rows + at_30.arms[arm].rows, N / 2);
            assert!(at_25.arms[arm].rows > at_25.arms[arm].observed);
            let shares = at_25.arms[arm]
                .weight_share
                .zip(at_30.arms[arm].weight_share);
            assert!((shares.map(|(a, b)| a + b).unwrap() - 1.0).abs() < 1e-12);
            let mean = at_25.arms[arm].total / at_25.arms[arm].weight;
            assert_eq!(at_25.arms[arm].value, Some(mean));
        }
    }

    #[test]
    fn the_seeds_of_the_replicates_can_be_given() {
        let own = epistat_rng::replicate_seeds(Bootstrap::new(50, Seed(11)));
        let fit = |spec: ArmContrast| spec.outcomes(["wage"]).fit(&panel()).unwrap();
        assert_eq!(fit(contrast().replicate_seeds(own)), fit(contrast()));
        assert_ne!(
            fit(contrast().replicate_seeds([Seed(1), Seed(2), Seed(3)])),
            fit(contrast())
        );
    }

    #[test]
    fn an_arm_without_rows_has_no_estimate_and_few_draws_no_interval() {
        let fit = contrast()
            .outcomes(["wage"])
            .windows(Windows::each("age", [25, 99]))
            .min_draws(51)
            .fit(&panel())
            .unwrap();
        assert!(fit.rows()[0].difference.point().is_some());
        assert_eq!(fit.rows()[0].interval, None);
        assert_eq!(fit.rows()[1].difference.point(), None);
        assert_eq!(fit.rows()[1].arms[0].observed, 0);
    }

    #[test]
    fn what_cannot_be_read_is_refused() {
        let table = panel();
        let refused = |spec: ArmContrast| spec.fit(&table).unwrap_err().into_error();
        let unset = |role| Error::from(InputError::RoleNotSet { role });
        assert_eq!(
            refused(ArmContrast::new().outcomes(["wage"])),
            unset("treated")
        );
        assert_eq!(
            refused(contrast()),
            unset("outcomes or category, one of the two")
        );
        let quantile_of_levels = contrast()
            .category("state")
            .statistics([Statistic::Quantile(0.5)]);
        for spec in [
            contrast().outcomes(["wage"]).treated("age"),
            contrast().outcomes(["state"]),
            contrast()
                .outcomes(["wage"])
                .windows(Windows::each("wage", [1])),
            contrast()
                .outcomes(["wage"])
                .statistics([Statistic::Quantile(1.5)]),
            contrast().outcomes(["wage"]).cluster("state"),
            quantile_of_levels,
        ] {
            assert!(matches!(refused(spec), Error::Input(_)));
        }
    }

    #[test]
    fn a_bootstrap_needs_a_cluster_or_rows_said_to_be_independent() {
        let table = panel();
        let spec = || ArmContrast::new().treated("ill").outcomes(["wage"]);
        let unset = Error::from(InputError::RoleNotSet { role: "cluster" });
        let refused = |spec: ArmContrast| spec.fit(&table).unwrap_err().into_error();
        let bootstrap = Bootstrap::new(9, Seed(2));
        assert!(spec().fit(&table).is_ok());
        assert_eq!(refused(spec().bootstrap(bootstrap)), unset);
        assert_eq!(refused(spec().replicate_seeds([Seed(1)])), unset);
        let alone = spec().bootstrap(bootstrap).independent_rows(true);
        let fit = alone.fit(&table).unwrap();
        assert_eq!(fit.rows()[0].difference.draws().len(), 9);
        assert!(matches!(
            refused(alone.cluster("family")),
            Error::Input(InputError::Domain { .. })
        ));
        let parts = TwoPartContrast::new().treated("ill").outcome("wage");
        let error = parts.bootstrap(bootstrap).fit(&table).unwrap_err();
        assert_eq!(error.into_error(), unset);
    }

    #[test]
    fn a_weight_is_read_as_its_kind() {
        let table = |weight: [Option<f64>; 4]| {
            Table::builder()
                .col("ill", &[true, true, false, false][..])
                .col("y", &[1.0, 3.0, 5.0, 9.0][..])
                .col("w", Col::from_options(&weight))
                .build()
                .unwrap()
        };
        let spec = |weights: Weights| {
            ArmContrast::new()
                .treated("ill")
                .outcomes(["y"])
                .weights(weights)
        };
        let prior = || spec(Weights::prior("w"));
        let negative = table([Some(1.0), Some(-1.0), Some(1.0), Some(1.0)]);
        assert!(prior().fit(&negative).is_err());
        let half = table([Some(1.0), Some(0.5), Some(1.0), Some(1.0)]);
        assert!(prior().fit(&half).is_ok());
        assert!(spec(Weights::frequency("w")).fit(&half).is_err());

        let null = table([Some(1.0), None, Some(1.0), Some(1.0)]);
        assert!(prior().fit(&null).is_err());
        let as_zero = prior().null_weight_as_zero(true).fit(&null).unwrap();
        let dropped = prior().missing(Missing::DropRows).fit(&null).unwrap();
        let arms = |fit: &ArmContrastFit| fit.mean("y", "all").unwrap().arms[0];
        assert_eq!((arms(&as_zero).observed, arms(&as_zero).usable), (2, 1));
        assert_eq!((arms(&dropped).observed, arms(&dropped).usable), (1, 1));
        assert_eq!(arms(&as_zero).value, arms(&dropped).value);
        assert_eq!(as_zero.diagnostics().rows_dropped(), 0);
        assert_eq!(dropped.diagnostics().rows_dropped(), 1);
        assert_eq!(dropped.glance().n_used, 3);

        let none = table([Some(0.0); 4]);
        assert_eq!(
            prior().fit(&none).unwrap().rows()[0].difference.point(),
            None
        );
    }

    #[test]
    fn a_contrast_is_found_by_its_statistic() {
        let statistics = [
            Statistic::Mean,
            Statistic::Quantile(0.25),
            Statistic::SumOfMeans,
        ];
        let fit = contrast()
            .outcomes(["wage"])
            .statistics(statistics)
            .fit(&panel())
            .unwrap();
        let quantile = fit.get("wage", "30", statistics[1]).unwrap();
        assert_eq!(quantile, &fit.rows()[3]);
        assert!(fit.get("wage", "all", Statistic::SumOfMeans).is_some());
        assert!(fit.get("wage", "30", Statistic::Quantile(0.5)).is_none());
        assert!(fit.to_string().contains("wage q25 in 30"));
    }
}
