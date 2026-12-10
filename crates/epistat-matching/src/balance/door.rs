//! Balance on a [`Matched`]: `summary.matchit()` and `cobalt::bal.tab()`
//! on the data a match was run on.
//!
//! [`Matched::balance`] reads the covariates from the data, the weights
//! from the result and the sampling weights the data had when they were
//! matched, and computes for every term the statistics of
//! [`balance_summary`](crate::balance_summary), before and after matching.
//! The formulas are those of that function's module: the difference in
//! weighted means divided by a standard deviation of the data before
//! matching (the treated group's for the ATT, the untreated group's for the
//! ATC, the root mean of the two variances for the ATE), the variance ratio
//! with `cov.wt()`'s weighted variance after matching, the mean and maximum
//! distance between the two weighted eCDFs, the eQQ distances, and the mean
//! absolute difference within pairs.
//!
//! # References
//!
//! 1. Austin PC. Balance diagnostics for comparing the distribution of
//!    baseline covariates between treatment groups in propensity-score
//!    matched samples. Statistics in Medicine 2009;28:3083-3107.
//! 2. Greifer N. `summary.matchit()`, MatchIt 4.8; `bal.tab()`, cobalt 5.1.
//! 3. Stuart EA, Green KM. Using full matching to estimate causal effects in
//!    nonexperimental studies. Developmental Psychology 2008;44:395-406.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::Write;

use serde::{Deserialize, Serialize};

use super::report::{RecordWeights, balance_summary_by_position};
use crate::cohort::{Cohort, CohortRow};
use crate::matched::{DataKey, MatchKind, MatchRole, Matched, Unmatched, csv_field, write_lines};
use crate::matching::{CovariateRecord, MatchingRecord};
use crate::treatment::Covariates;
use crate::types::{
    BalanceReportOptions, CovariateRef, CovariateValue, Estimand, GroupSampleSizes,
    NumericBalanceTransform, NumericImprovement, SampleSizeTable,
};
use crate::views::ColumnKind;
use crate::{Error, RiskSetCohort, TreatmentData};
use epistat_kernels::math;

/// The options of [`Matched::balance`], the arguments of
/// `summary.matchit()` and `bal.tab()`. Write the ones that differ from the
/// defaults and take the rest from [`BalanceOptions::default`].
///
/// ```
/// use epistat_matching::{BalanceOptions, Thresholds};
///
/// let options = BalanceOptions {
///     thresholds: Thresholds { mean_diff: Some(0.1), ..Thresholds::default() },
///     ..BalanceOptions::default()
/// };
/// assert!(options.distance);
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BalanceOptions {
    /// The columns whose balance is computed: any numeric or categorical
    /// column of the data, read by the match or not, as `addlvariables`.
    /// Default: every numeric and categorical column, in the order added.
    pub covariates: Covariates,
    /// Squares and two-way products of the covariates, `interactions =
    /// TRUE`. Default: the covariates alone.
    pub terms: NumericBalanceTransform,
    /// The score of each row as the first term, `distance`, when the match
    /// had one. Default true, as `summary.matchit()`.
    pub distance: bool,
    /// Whether the mean absolute differences within pairs are computed,
    /// `pair.dist`. A subclass or stratum pairs each of its treated units
    /// with each of its untreated ones. Default `None`: as
    /// `summary.matchit()`, for every method but subclassification.
    pub pair_distance: Option<bool>,
    /// The percent improvement of each statistic, `improvement = TRUE`,
    /// which `Display` prints. Default false. [`Balance::improvement`]
    /// gives it either way.
    pub improvement: bool,
    /// The difference of a binary term that the thresholds read: the
    /// standardised mean difference, as `summary.matchit()` reports it, or
    /// the difference in proportions, as `bal.tab()` does by default.
    /// Default the standardised difference.
    pub binary: BinaryDifference,
    /// `bal.tab()`'s thresholds, whose balance table and tallies `Display`
    /// prints when one is set. Default none.
    pub thresholds: Thresholds,
}

impl Default for BalanceOptions {
    fn default() -> Self {
        Self {
            covariates: Covariates::All,
            terms: NumericBalanceTransform::None,
            distance: true,
            pair_distance: None,
            improvement: false,
            binary: BinaryDifference::Standardised,
            thresholds: Thresholds::default(),
        }
    }
}

/// The difference of a binary term that [`Thresholds`] read.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryDifference {
    /// The standardised mean difference, as for every other term.
    #[default]
    Standardised,
    /// The difference in proportions, `bal.tab(binary = "raw")`.
    Raw,
}

/// The thresholds of `bal.tab()`, each `None` when not checked. A term is
/// balanced on the mean difference when its absolute difference after
/// matching is below `mean_diff`, on the variance ratio when the ratio and
/// its reciprocal are below `variance_ratio`, and on the
/// Kolmogorov-Smirnov statistic, the largest eCDF distance, when it is
/// below `ks`. The distance term is not checked, a binary term has no
/// variance ratio, and a statistic that has no value is not counted.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Thresholds {
    /// The largest absolute difference after matching, `m`.
    pub mean_diff: Option<f64>,
    /// The largest variance ratio or reciprocal, `v`, above 1.
    pub variance_ratio: Option<f64>,
    /// The largest Kolmogorov-Smirnov statistic, `ks`.
    pub ks: Option<f64>,
}

impl Thresholds {
    fn any(&self) -> bool {
        self.mean_diff.is_some() || self.variance_ratio.is_some() || self.ks.is_some()
    }

    fn check(&self) -> Result<(), Error> {
        let positive = |value: Option<f64>| value.is_none_or(|v| v.is_finite() && v > 0.0);
        if !positive(self.mean_diff) || !positive(self.ks) {
            return Err(Error::option(
                "thresholds",
                "a threshold of the mean difference or the KS statistic must be finite and above 0",
            ));
        }
        if self
            .variance_ratio
            .is_some_and(|v| !v.is_finite() || v <= 1.0)
        {
            return Err(Error::option(
                "thresholds",
                "a threshold of the variance ratio must be finite and above 1",
            ));
        }
        Ok(())
    }
}

/// What a balance term is.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TermKind {
    /// The score of the match, `distance`.
    Distance,
    /// A numeric term with a value other than 0 and 1.
    Continuous,
    /// A term of 0 and 1: a level of a categorical column, or a numeric
    /// column or product whose values are all 0 or 1.
    Binary,
}

impl TermKind {
    /// `bal.tab()`'s name of the kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Distance => "Distance",
            Self::Continuous => "Contin.",
            Self::Binary => "Binary",
        }
    }
}

/// The statistics of one term in one sample, before or after matching.
/// A statistic that does not exist for the data is `None`, as
/// [`NumericBalance`](crate::NumericBalance) says.
///
/// In treatment-group matching the cases are the treated units under every
/// estimand, as `summary.matchit()`'s `Means Treated`, and the differences
/// are the treated minus the untreated; in risk-set matching the cases are
/// the people with an index date and the controls every person.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Stats {
    mean_case: Option<f64>,
    mean_control: Option<f64>,
    smd: Option<f64>,
    var_ratio: Option<f64>,
    ecdf_mean: Option<f64>,
    ecdf_max: Option<f64>,
    eqq_mean: Option<f64>,
    eqq_max: Option<f64>,
}

impl Stats {
    /// The cases' weighted mean, or proportion.
    #[must_use]
    pub const fn mean_case(&self) -> Option<f64> {
        self.mean_case
    }

    /// The controls' weighted mean, or proportion.
    #[must_use]
    pub const fn mean_control(&self) -> Option<f64> {
        self.mean_control
    }

    /// The standardised mean difference, `Std. Mean Diff.`.
    #[must_use]
    pub const fn smd(&self) -> Option<f64> {
        self.smd
    }

    /// The cases' variance over the controls', `Var. Ratio`; `None` for a
    /// binary term.
    #[must_use]
    pub const fn var_ratio(&self) -> Option<f64> {
        self.var_ratio
    }

    /// The mean distance between the two eCDFs, `eCDF Mean`.
    #[must_use]
    pub const fn ecdf_mean(&self) -> Option<f64> {
        self.ecdf_mean
    }

    /// The largest distance between the two eCDFs, `eCDF Max`, the
    /// Kolmogorov-Smirnov statistic.
    #[must_use]
    pub const fn ecdf_max(&self) -> Option<f64> {
        self.ecdf_max
    }

    /// The mean distance between the two quantile functions, `eQQ Mean`.
    #[must_use]
    pub const fn eqq_mean(&self) -> Option<f64> {
        self.eqq_mean
    }

    /// The largest distance between the two quantile functions, `eQQ Max`.
    #[must_use]
    pub const fn eqq_max(&self) -> Option<f64> {
        self.eqq_max
    }
}

impl Stats {
    /// The difference in means: the cases' minus the controls'.
    #[must_use]
    pub fn mean_diff(&self) -> Option<f64> {
        Some(self.mean_case? - self.mean_control?)
    }
}

/// One term of a [`Balance`]: a covariate, a level of a categorical
/// covariate, the distance or a product, with its statistics before and
/// after matching.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BalanceRow {
    term: String,
    covariate: Option<String>,
    level: Option<String>,
    kind: TermKind,
    before: Stats,
    after: Stats,
    pair_distance: Option<f64>,
    raw_pair_distance: Option<f64>,
}

impl BalanceRow {
    /// The term as `summary.matchit()` names it: the column, the column
    /// followed by the level (`raceblack`), `distance`, `"age^2"` or
    /// `"age * educ"`.
    #[must_use]
    pub fn term(&self) -> &str {
        &self.term
    }

    /// The level of a factor the row is for, `None` for a numeric term.
    #[must_use]
    pub fn level(&self) -> Option<&str> {
        self.level.as_deref()
    }

    /// The column the term reads; `None` for the distance and a product.
    #[must_use]
    pub fn covariate(&self) -> Option<&str> {
        self.covariate.as_deref()
    }

    /// What the term is.
    #[must_use]
    pub const fn kind(&self) -> TermKind {
        self.kind
    }

    /// The statistics on every unit, with the sampling weights.
    #[must_use]
    pub const fn before(&self) -> &Stats {
        &self.before
    }

    /// The statistics on the matched units, with the matching weights
    /// multiplied by the sampling weights.
    #[must_use]
    pub const fn after(&self) -> &Stats {
        &self.after
    }

    /// The mean absolute difference within pairs divided by the standard
    /// deviation of the mean difference, `Std. Pair Dist.`; `None` when not
    /// computed.
    #[must_use]
    pub const fn pair_distance(&self) -> Option<f64> {
        self.pair_distance
    }

    /// The mean absolute difference within pairs on the scale of the term,
    /// `Pair Dist.` of `summary(standardize = FALSE)`.
    #[must_use]
    pub const fn raw_pair_distance(&self) -> Option<f64> {
        self.raw_pair_distance
    }
}

impl BalanceRow {
    /// The difference after matching that the mean-difference threshold
    /// reads: the standardised mean difference, or for a binary term under
    /// [`BinaryDifference::Raw`] the difference in proportions.
    #[must_use]
    pub fn difference(&self, binary: BinaryDifference, stats: &Stats) -> Option<f64> {
        if self.kind == TermKind::Binary && binary == BinaryDifference::Raw {
            stats.mean_diff()
        } else {
            stats.smd
        }
    }
}

/// The balance of a match: one [`BalanceRow`] per term and the sample
/// sizes, from [`Matched::balance`].
///
/// `Display` prints `summary.matchit()`'s tables, `Summary of Balance for
/// All Data`, `for Matched Data` or `Across Subclasses` after
/// subclassification (with `Std. Pair Dist.` when computed), the
/// percent improvement when asked and the sample sizes, and with a
/// threshold set `bal.tab()`'s balance measures, tallies and the term of
/// greatest imbalance.
///
/// ```
/// use epistat_core::Estimand;
/// use epistat_matching::treatment::{self, Distance, Mahalanobis, Options};
/// use epistat_matching::{BalanceOptions, Thresholds};
/// use epistat_matching::engine::TreatmentData;
///
/// let ids = ["a", "b", "c", "d", "e", "f"];
/// let treated = [true, true, false, false, false, false];
/// let age = [30.0, 40.0, 31.0, 52.0, 39.0, 60.0];
/// let data = TreatmentData::builder(&ids, &treated).numeric("age", &age[..]).build()?;
/// let options = Options { distance: Distance::Mahalanobis(Mahalanobis::default()), ..Options::new(Estimand::Att) };
/// let matched = treatment::match_groups(&data, &options)?;
/// let balance = matched.balance_data(&data, &BalanceOptions {
///     thresholds: Thresholds { mean_diff: Some(0.1), ..Thresholds::default() },
///     ..BalanceOptions::default()
/// })?;
/// let text = balance.to_string();
/// assert!(text.contains("Summary of Balance for Matched Data:"));
/// assert!(text.contains("age"));
/// assert!(text.contains("Balance tally for mean differences"));
/// # Ok::<(), epistat_matching::Error>(())
/// ```
#[derive(Clone, Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent facts of the result, each read by one part of the printed tables"
)]
pub struct Balance {
    rows: Vec<BalanceRow>,
    sample_sizes: SampleSizeTable,
    estimand: Estimand,
    risk_set: bool,
    sampled: bool,
    pair_distances: bool,
    across_subclasses: bool,
    options: BalanceOptions,
}

/// The data [`Matched::balance`] reads: [`TreatmentData`] or
/// [`RiskSetCohort`], the view the match was run on.
pub trait BalanceInput: private::Input {}

impl BalanceInput for TreatmentData {}
impl BalanceInput for RiskSetCohort {}

/// What [`Matched::from_outcome_on`] reads of the view an engine's records
/// came from.
pub(crate) struct ViewParts {
    /// The ids in row order.
    pub ids: Vec<String>,
    /// Whether each row is treated, or may be a case of a risk set.
    pub first: Vec<bool>,
    /// Whether the view is a risk-set cohort.
    pub risk_set: bool,
    /// The rank of each row in the order of the ids' codes.
    pub rank: Vec<u32>,
    pub key: DataKey,
}

/// The parts of `data` a result of engine outcomes takes on.
pub(crate) fn view_parts(data: &impl BalanceInput) -> ViewParts {
    let view = private::Input::view(data);
    ViewParts {
        ids: view
            .cohort
            .rows()
            .map(|row| {
                view.cohort
                    .label(MatchingRecord::id(&row))
                    .unwrap_or_default()
                    .to_string()
            })
            .collect(),
        first: view.first,
        risk_set: view.everyone_second,
        rank: view.rank,
        key: view.key,
    }
}

mod private {
    use super::{Cohort, ColumnKind, DataKey, RiskSetCohort, TreatmentData};

    /// What balance reads of a view.
    pub struct View<'a> {
        pub(crate) cohort: &'a Cohort,
        pub(crate) columns: Vec<(&'a str, ColumnKind)>,
        /// Whether each row is in the first group: treated, or a case.
        pub(crate) first: Vec<bool>,
        /// Whether every row is in the second group, as in a risk set.
        pub(crate) everyone_second: bool,
        /// The rank of each row in the order of the ids' codes.
        pub(crate) rank: Vec<u32>,
        pub(crate) key: DataKey,
    }

    pub trait Input {
        fn view(&self) -> View<'_>;
    }

    impl Input for TreatmentData {
        fn view(&self) -> View<'_> {
            View {
                cohort: self.cohort(),
                columns: self.columns().collect(),
                first: self.treated().to_vec(),
                everyone_second: false,
                rank: (0..self.len())
                    .map(|row| self.id_order().rank(row))
                    .collect(),
                key: DataKey::of_treatment(self),
            }
        }
    }

    impl Input for RiskSetCohort {
        fn view(&self) -> View<'_> {
            let cohort = self.cohort();
            let first = (0..self.len())
                .map(|row| self.can_be_case()[row] && cohort.event_of(row).is_some())
                .collect();
            View {
                cohort,
                columns: self.columns().collect(),
                first,
                everyone_second: true,
                rank: (0..self.len())
                    .map(|row| self.id_order().rank(row))
                    .collect(),
                key: DataKey::of_risk_set(self),
            }
        }
    }
}

/// The name of the distance term.
const DISTANCE: &str = "distance";

/// The slot of the distance among a [`Selected`] record's covariates.
const DISTANCE_SLOT: usize = usize::MAX;

/// The covariates balance reads, and the score of each row.
struct Selection<'a> {
    names: Vec<String>,
    distance: Option<&'a [f64]>,
}

/// A row of the data that carries the selected covariates only, and the
/// distance as one more.
#[derive(Clone, Copy)]
struct Selected<'a> {
    row: CohortRow<'a>,
    selection: &'a Selection<'a>,
}

impl MatchingRecord for Selected<'_> {
    crate::delegate_matching_record!(row);
}

impl CovariateRecord for Selected<'_> {
    fn covariates(&self) -> &HashMap<String, CovariateValue> {
        self.row.covariates()
    }

    fn covariate(&self, name: &str) -> Option<CovariateRef<'_>> {
        if name == DISTANCE
            && let Some(distance) = self.selection.distance
        {
            return Some(CovariateRef::Numeric(distance[self.row.index()]));
        }
        self.selection
            .names
            .iter()
            .any(|selected| selected == name)
            .then(|| self.row.covariate(name))
            .flatten()
    }

    fn covariate_names(&self) -> impl Iterator<Item = &str> {
        let distance = self.selection.distance.map(|_| DISTANCE);
        self.selection
            .names
            .iter()
            .map(String::as_str)
            .chain(distance)
    }

    fn covariate_table(&self) -> Option<usize> {
        self.row.covariate_table()
    }

    fn covariate_slot(&self, name: &str) -> Option<usize> {
        if name == DISTANCE && self.selection.distance.is_some() {
            return Some(DISTANCE_SLOT);
        }
        if self.selection.names.iter().any(|selected| selected == name) {
            self.row.covariate_slot(name)
        } else {
            None
        }
    }

    fn covariate_in_slot(&self, slot: usize) -> CovariateRef<'_> {
        match (slot, self.selection.distance) {
            (DISTANCE_SLOT, Some(distance)) => CovariateRef::Numeric(distance[self.row.index()]),
            _ => self.row.covariate_in_slot(slot),
        }
    }
}

impl Matched {
    /// The balance of the match on `data`, as `summary.matchit()` and
    /// `bal.tab()` compute it. The data must be the view the match was run
    /// on: the same rows with the same ids, the same treatment column or the
    /// same index dates. Other columns may differ, so a view built again
    /// with more columns gives their balance as well.
    ///
    /// Before matching every unit weighs its sampling weight, or 1; after
    /// matching the weights of [`UnitTable`](crate::UnitTable) multiplied by
    /// the sampling weights. A unit in several sets counts once, with the
    /// sum of its weights. The differences are standardised by the
    /// requested estimand: the treated group's standard deviation for the
    /// ATT, the untreated group's for the ATC, the root mean of the two
    /// variances for the ATE; the cases' in a risk set. In a risk set the
    /// controls are every person, the cases those with an index date, so a
    /// person who is a case and earlier a control counts in both.
    ///
    /// ```
    /// use epistat_core::Estimand;
    /// use epistat_matching::treatment::{self, Distance, Mahalanobis, Options};
    /// use epistat_matching::BalanceOptions;
    /// use epistat_matching::engine::TreatmentData;
    ///
    /// let ids = ["a", "b", "c", "d", "e", "f"];
    /// let treated = [true, true, false, false, false, false];
    /// let age = [30.0, 40.0, 31.0, 52.0, 39.0, 60.0];
    /// let data = TreatmentData::builder(&ids, &treated)
    ///     .numeric("age", &age[..])
    ///     .build()?;
    /// let options = Options {
    ///     distance: Distance::Mahalanobis(Mahalanobis::default()),
    ///     ..Options::new(Estimand::Att)
    /// };
    /// let matched = treatment::match_groups(&data, &options)?;
    /// let balance = matched.balance_data(&data, &BalanceOptions::default())?;
    /// let age = &balance.rows()[0];
    /// assert_eq!(age.term(), "age");
    /// assert_eq!(age.after().mean_case(), Some(35.0));
    /// assert_eq!(age.after().mean_control(), Some(35.0));
    /// assert_eq!(balance.sample_sizes().controls().matched(), 2);
    /// # Ok::<(), epistat_matching::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::DataMismatch`] when the data are not those matched, or the
    /// result was built from engine outcomes, which keep no record of their
    /// data; [`Error::UnknownColumn`] and [`Error::WrongColumnKind`] for a
    /// covariate the data do not have as a numeric or categorical column;
    /// [`Error::Option`] for a threshold out of range, no covariate, or a
    /// covariate called `distance` beside the score.
    pub fn balance_data(
        &self,
        data: &impl BalanceInput,
        options: &BalanceOptions,
    ) -> Result<Balance, Error> {
        let view = private::Input::view(data);
        self.check_data(&view)?;
        options.thresholds.check()?;
        let covariates = selected_columns(&view, &options.covariates)?;
        let distance = self.distance().filter(|_| options.distance);
        if distance.is_some() && covariates.iter().any(|(name, _)| name == DISTANCE) {
            return Err(Error::option(
                "covariates",
                "a column called distance would be read as the score's term; rename it or set distance to false",
            ));
        }
        if covariates.is_empty() && distance.is_none() {
            return Err(Error::option(
                "covariates",
                "nothing to balance: the data have no numeric or categorical column",
            ));
        }
        let selection = Selection {
            names: covariates.iter().map(|(name, _)| name.clone()).collect(),
            distance,
        };
        let rows: Vec<Selected<'_>> = view
            .cohort
            .rows()
            .map(|row| Selected {
                row,
                selection: &selection,
            })
            .collect();
        let first: Vec<Selected<'_>> = rows
            .iter()
            .zip(&view.first)
            .filter(|(_, first)| **first)
            .map(|(record, _)| *record)
            .collect();
        let second: Vec<Selected<'_>> = rows
            .iter()
            .zip(&view.first)
            .filter(|(_, first)| view.everyone_second || !**first)
            .map(|(record, _)| *record)
            .collect();

        let first_role = if view.everyone_second {
            MatchRole::Case
        } else {
            MatchRole::Treated
        };
        // The weights are summed by row, in the order of the units, and read
        // by position, so no identifier is looked up.
        let n_rows = rows.len();
        let mut first_weight = vec![0.0; n_rows];
        let mut second_weight = vec![0.0; n_rows];
        for unit in self.unit_rows() {
            let weights = if unit.role == first_role {
                &mut first_weight
            } else {
                &mut second_weight
            };
            weights[unit.row as usize] += unit.weight;
        }
        let sampling = self.sampling_weights();
        check_weights(&rows, &first_weight, &second_weight, sampling)?;
        let estimand = match self.estimand().requested() {
            Estimand::Atc if !view.everyone_second => Estimand::Atc,
            Estimand::Ate if !view.everyone_second => Estimand::Ate,
            _ => Estimand::Att,
        };
        let mut discarded = Vec::new();
        for row in self
            .unmatched()
            .iter()
            .filter(|unit| unit.reason() == &Unmatched::Discarded)
            .map(super::super::matched::UnmatchedUnit::row)
            .chain(self.other_discarded_rows().iter().copied())
        {
            if discarded.is_empty() {
                discarded = vec![false; n_rows];
            }
            discarded[row as usize] = true;
        }
        let pair_distances = options
            .pair_distance
            .unwrap_or(self.kind() != MatchKind::Selection && !self.score_subclasses());
        let pairs = if pair_distances {
            let mut first_at = vec![usize::MAX; n_rows];
            let mut second_at = vec![usize::MAX; n_rows];
            for (at, record) in first.iter().enumerate() {
                first_at[record.row.index()] = at;
            }
            for (at, record) in second.iter().enumerate() {
                second_at[record.row.index()] = first.len() + at;
            }
            self.balance_pairs(first_role)
                .into_iter()
                .filter_map(|(a, b)| {
                    let (a, b) = (first_at[a as usize], second_at[b as usize]);
                    (a != usize::MAX && b != usize::MAX).then_some((a, b))
                })
                .collect()
        } else {
            Vec::new()
        };
        let by_record = |records: &[Selected<'_>], values: &[f64]| -> Vec<f64> {
            records
                .iter()
                .map(|record| values[record.row.index()])
                .collect()
        };
        let flags = |records: &[Selected<'_>]| -> Vec<bool> {
            if discarded.is_empty() {
                return Vec::new();
            }
            records
                .iter()
                .map(|record| discarded[record.row.index()])
                .collect()
        };
        let weights = RecordWeights {
            estimand,
            case_matching: by_record(&first, &first_weight),
            control_matching: by_record(&second, &second_weight),
            sampling: sampling
                .map(|sampling| (by_record(&first, sampling), by_record(&second, sampling))),
            case_discarded: flags(&first),
            control_discarded: flags(&second),
            pairs,
        };
        let summary = balance_summary_by_position(
            &first,
            &second,
            weights,
            &BalanceReportOptions {
                numeric_transforms: options.terms,
                ..BalanceReportOptions::default()
            },
        )?;
        let computed = !summary.pair_distances().is_empty();
        let rows = assemble(&summary, &covariates, distance.is_some(), &first, &second);
        Ok(Balance {
            rows,
            sample_sizes: summary.sample_sizes().clone(),
            estimand,
            risk_set: view.everyone_second,
            sampled: self.sampling_weights().is_some(),
            pair_distances: computed,
            across_subclasses: self.score_subclasses(),
            options: options.clone(),
        })
    }

    /// Refuses data other than those matched.
    fn check_data(&self, view: &private::View<'_>) -> Result<(), Error> {
        let Some(key) = self.data_key() else {
            return Err(Error::DataMismatch {
                reason: "this result was built from engine outcomes, which keep no record of \
                         their data; balance a result of match_groups or match_cases"
                    .to_string(),
            });
        };
        if key.n_rows != view.key.n_rows {
            return Err(Error::DataMismatch {
                reason: format!(
                    "the match had {} rows and these data {}",
                    key.n_rows, view.key.n_rows
                ),
            });
        }
        if key.fingerprint != view.key.fingerprint {
            return Err(Error::DataMismatch {
                reason: if view.everyone_second {
                    "the ids, the index dates or who may be a case differ".to_string()
                } else {
                    "the ids or the treatment column differ".to_string()
                },
            });
        }
        Ok(())
    }

    /// The pairs of the pair distances, each as the rows of the first
    /// group's unit and the second's: every set's focal unit with each of
    /// its controls, and in a subclass or stratum every unit of the first
    /// group with every unit of the second.
    fn balance_pairs(&self, first_role: MatchRole) -> Vec<(u32, u32)> {
        let focal_first = self.focal_role() == first_role;
        let pair = |focal: u32, other: u32| {
            if focal_first {
                (focal, other)
            } else {
                (other, focal)
            }
        };
        match self.kind() {
            MatchKind::Pairs => self
                .sets()
                .flat_map(|set| set.controls().iter().map(move |&c| (set.focal(), c)))
                .map(|(focal, other)| pair(focal, other))
                .collect(),
            MatchKind::Selection => Vec::new(),
            _ => self
                .subclasses()
                .iter()
                .flat_map(|subclass| {
                    subclass.focal().iter().flat_map(move |&focal| {
                        subclass.others().iter().map(move |&other| (focal, other))
                    })
                })
                .map(|(focal, other)| pair(focal, other))
                .collect(),
        }
    }
}

/// Refuses a weight that is negative or not finite, as
/// [`BalanceWeights::validate`](crate::BalanceWeights::validate) does: the one of the unit whose id sorts
/// first, a matching weight of the first group before one of the second and
/// a sampling weight last.
fn check_weights(
    rows: &[Selected<'_>],
    first: &[f64],
    second: &[f64],
    sampling: Option<&[f64]>,
) -> Result<(), Error> {
    let bad = |weight: f64| !weight.is_finite() || weight < 0.0;
    let mut found: Vec<(u32, f64)> = first
        .iter()
        .chain(second)
        .chain(sampling.into_iter().flatten())
        .enumerate()
        .filter(|(_, weight)| bad(**weight))
        .map(|(at, weight)| (rows[at % rows.len()].id(), *weight))
        .collect();
    found.sort_by_key(|found| found.0);
    match found.first() {
        Some(&(id, weight)) => Err(Error::InvalidWeight { id, weight }),
        None => Ok(()),
    }
}

/// The numeric and categorical columns `covariates` names, in its order or
/// the data's.
fn selected_columns(
    view: &private::View<'_>,
    covariates: &Covariates,
) -> Result<Vec<(String, ColumnKind)>, Error> {
    match covariates {
        Covariates::All => Ok(view
            .columns
            .iter()
            .filter(|(_, kind)| *kind != ColumnKind::Date)
            .map(|(name, kind)| ((*name).to_string(), *kind))
            .collect()),
        Covariates::Named(names) => names
            .iter()
            .map(|name| {
                let kind = view
                    .columns
                    .iter()
                    .find(|(column, _)| column == name)
                    .map(|(_, kind)| *kind)
                    .ok_or_else(|| Error::UnknownColumn {
                        name: name.clone(),
                        known: view
                            .columns
                            .iter()
                            .map(|(column, _)| (*column).to_string())
                            .collect(),
                    })?;
                if kind == ColumnKind::Date {
                    return Err(Error::WrongColumnKind {
                        name: name.clone(),
                        expected: ColumnKind::Numeric,
                        found: kind,
                    });
                }
                Ok((name.clone(), kind))
            })
            .collect(),
    }
}

/// Whether every value of a numeric covariate in either group is 0 or 1.
#[expect(
    clippy::float_cmp,
    reason = "a binary term's values are exactly 0 or 1, as the engine reads them"
)]
fn is_binary(name: &str, first: &[Selected<'_>], second: &[Selected<'_>]) -> bool {
    first.iter().chain(second).all(|record| {
        !matches!(record.covariate(name), Some(CovariateRef::Numeric(value)) if value != 0.0 && value != 1.0)
    })
}

/// The rows in the order of `summary.matchit()`: the distance, then each
/// covariate in order with a categorical one's levels in sorted order, then
/// the products.
fn assemble(
    summary: &crate::BalanceSummary,
    covariates: &[(String, ColumnKind)],
    with_distance: bool,
    first: &[Selected<'_>],
    second: &[Selected<'_>],
) -> Vec<BalanceRow> {
    let report = &summary.report();
    let n_numeric = report.numeric().len();
    let pair = |at: usize| {
        summary
            .pair_distances()
            .get(at)
            .map_or((None, None), |distance| {
                (distance.standardised(), distance.raw())
            })
    };
    let numeric_row = |at: usize, kind: TermKind, covariate: Option<String>| {
        let row = &report.numeric()[at];
        BalanceRow {
            term: row.name().to_owned(),
            covariate,
            level: None,
            kind,
            before: Stats {
                mean_case: row.mean_case_pre(),
                mean_control: row.mean_control_pre(),
                smd: row.smd_pre(),
                var_ratio: row.var_ratio_pre(),
                ecdf_mean: row.ecdf_mean_diff_pre(),
                ecdf_max: row.ecdf_max_diff_pre(),
                eqq_mean: row.eqq_mean_diff_pre(),
                eqq_max: row.eqq_max_diff_pre(),
            },
            after: Stats {
                mean_case: row.mean_case_post(),
                mean_control: row.mean_control_post(),
                smd: row.smd_post(),
                var_ratio: row.var_ratio_post(),
                ecdf_mean: row.ecdf_mean_diff_post(),
                ecdf_max: row.ecdf_max_diff_post(),
                eqq_mean: row.eqq_mean_diff_post(),
                eqq_max: row.eqq_max_diff_post(),
            },
            pair_distance: pair(at).0,
            raw_pair_distance: pair(at).1,
        }
    };
    let level_stats = |case: Option<f64>, control: Option<f64>, smd: Option<f64>| {
        let distance = case
            .zip(control)
            .map(|(case, control)| (case - control).abs());
        Stats {
            mean_case: case,
            mean_control: control,
            smd,
            var_ratio: None,
            ecdf_mean: distance,
            ecdf_max: distance,
            eqq_mean: distance,
            eqq_max: distance,
        }
    };
    // The pair distances of the levels follow the numeric terms', in the
    // order of the report.
    let mut level_start = Vec::with_capacity(report.categorical().len());
    let mut next = n_numeric;
    for covariate in report.categorical() {
        level_start.push(next);
        next += covariate.levels().len();
    }
    let numeric_at = |name: &str| report.numeric().iter().position(|row| row.name() == name);
    let mut rows = Vec::with_capacity(next);
    let mut used = vec![false; n_numeric];
    if with_distance && let Some(at) = numeric_at(DISTANCE) {
        used[at] = true;
        rows.push(numeric_row(at, TermKind::Distance, None));
    }
    let mut binary_columns: HashSet<String> = HashSet::new();
    for (name, kind) in covariates {
        if *kind == ColumnKind::Categorical {
            binary_columns.insert(name.clone());
            let Some(at) = report.categorical().iter().position(|c| c.name() == name) else {
                continue;
            };
            let covariate = &report.categorical()[at];
            for (k, level) in covariate.levels().iter().enumerate() {
                rows.push(BalanceRow {
                    term: format!("{name}{}", level.level()),
                    covariate: Some(name.clone()),
                    level: Some(level.level().to_owned()),
                    kind: TermKind::Binary,
                    before: level_stats(level.p_case_pre(), level.p_control_pre(), level.smd_pre()),
                    after: level_stats(
                        level.p_case_post(),
                        level.p_control_post(),
                        level.smd_post(),
                    ),
                    pair_distance: pair(level_start[at] + k).0,
                    raw_pair_distance: pair(level_start[at] + k).1,
                });
            }
        } else if let Some(at) = numeric_at(name) {
            used[at] = true;
            let binary = is_binary(name, first, second);
            if binary {
                binary_columns.insert(name.clone());
            }
            let kind = if binary {
                TermKind::Binary
            } else {
                TermKind::Continuous
            };
            rows.push(numeric_row(at, kind, Some(name.clone())));
        }
    }
    for at in (0..n_numeric).filter(|&at| !used[at]) {
        let name = &report.numeric()[at].name();
        let binary = factors(name).iter().all(|factor| {
            binary_columns
                .iter()
                .any(|column| factor.starts_with(column.as_str()))
        });
        let kind = if binary {
            TermKind::Binary
        } else {
            TermKind::Continuous
        };
        rows.push(numeric_row(at, kind, None));
    }
    rows
}

/// The factors of a product term, `"age^2"` or `"age * educ"`.
fn factors(term: &str) -> Vec<&str> {
    term.strip_suffix("^2").map_or_else(
        || term.split(" * ").collect(),
        |square| vec![square, square],
    )
}

impl Balance {
    /// One row per term, in the order of `summary.matchit()`.
    #[must_use]
    pub fn rows(&self) -> &[BalanceRow] {
        &self.rows
    }

    /// The row of `term`, as [`BalanceRow::term`] names it.
    #[must_use]
    pub fn row(&self, term: &str) -> Option<&BalanceRow> {
        self.rows.iter().find(|row| row.term == term)
    }

    /// The sample sizes, as `summary.matchit()`'s `nn`: `cases` are the
    /// treated units, or the cases of a risk set, and `controls` the
    /// untreated, or every person of a risk set. The effective sizes are of
    /// the weights multiplied by the sampling weights.
    #[must_use]
    pub const fn sample_sizes(&self) -> &SampleSizeTable {
        &self.sample_sizes
    }

    /// The estimand whose standard deviation standardises the differences.
    #[must_use]
    pub const fn estimand(&self) -> Estimand {
        self.estimand
    }

    /// The percent improvement of each statistic of each term, as
    /// `summary(improvement = TRUE)`: $100 \thinspace (\lvert b \rvert - \lvert a \rvert) / \lvert b \rvert$,
    /// with $b$ the statistic before matching and $a$ after, for the variance
    /// ratio on its logarithm. `None` where the statistic
    /// before is 0 or either is undefined.
    #[must_use]
    pub fn improvement(&self) -> Vec<NumericImprovement> {
        let percent = |before: Option<f64>, after: Option<f64>| {
            let (before, after) = (before?.abs(), after?.abs());
            (before.is_finite() && after.is_finite() && before > 0.0)
                .then(|| 100.0 * (before - after) / before)
        };
        let log = |ratio: Option<f64>| ratio.filter(|value| *value > 0.0).map(math::ln);
        self.rows
            .iter()
            .map(|row| {
                let (b, a) = (&row.before, &row.after);
                let mut improvement = NumericImprovement::default();
                improvement.name.clone_from(&row.term);
                improvement.smd = percent(b.smd(), a.smd());
                improvement.var_ratio = percent(log(b.var_ratio()), log(a.var_ratio()));
                improvement.ecdf_mean = percent(b.ecdf_mean(), a.ecdf_mean());
                improvement.ecdf_max = percent(b.ecdf_max(), a.ecdf_max());
                improvement.eqq_mean = percent(b.eqq_mean(), a.eqq_mean());
                improvement.eqq_max = percent(b.eqq_max(), a.eqq_max());
                improvement
            })
            .collect()
    }

    /// The improvement of the numeric rows of a report on records, for the
    /// reference tests that compare the report with R.
    #[cfg(test)]
    pub(crate) fn improvement_of_report(
        report: &crate::types::BalanceReport,
    ) -> Vec<NumericImprovement> {
        let stats = |mean_case, mean_control, smd, var_ratio, ecdf: (_, _), eqq: (_, _)| Stats {
            mean_case,
            mean_control,
            smd,
            var_ratio,
            ecdf_mean: ecdf.0,
            ecdf_max: ecdf.1,
            eqq_mean: eqq.0,
            eqq_max: eqq.1,
        };
        let rows = report
            .numeric
            .iter()
            .map(|row| BalanceRow {
                term: row.name.clone(),
                covariate: Some(row.name.clone()),
                level: None,
                kind: TermKind::Continuous,
                before: stats(
                    row.mean_case_pre,
                    row.mean_control_pre,
                    row.smd_pre,
                    row.var_ratio_pre,
                    (row.ecdf_mean_diff_pre, row.ecdf_max_diff_pre),
                    (row.eqq_mean_diff_pre, row.eqq_max_diff_pre),
                ),
                after: stats(
                    row.mean_case_post,
                    row.mean_control_post,
                    row.smd_post,
                    row.var_ratio_post,
                    (row.ecdf_mean_diff_post, row.ecdf_max_diff_post),
                    (row.eqq_mean_diff_post, row.eqq_max_diff_post),
                ),
                pair_distance: None,
                raw_pair_distance: None,
            })
            .collect();
        Self {
            rows,
            sample_sizes: SampleSizeTable::default(),
            estimand: Estimand::Att,
            risk_set: false,
            sampled: false,
            pair_distances: false,
            across_subclasses: false,
            options: BalanceOptions::default(),
        }
        .improvement()
    }

    /// The checks of the thresholds after matching, one per term that is
    /// checked on anything, in the order of the rows, as `bal.tab()`'s
    /// `M.Threshold`, `V.Threshold` and `KS.Threshold` columns.
    #[must_use]
    pub fn threshold_checks(&self) -> Vec<ThresholdCheck> {
        let thresholds = &self.options.thresholds;
        self.rows
            .iter()
            .filter(|row| row.kind != TermKind::Distance)
            .map(|row| ThresholdCheck {
                term: row.term.clone(),
                mean_diff: thresholds.mean_diff.and_then(|limit| {
                    row.difference(self.options.binary, &row.after)
                        .map(|value| value.abs() < limit)
                }),
                variance_ratio: thresholds.variance_ratio.and_then(|limit| {
                    row.after
                        .var_ratio
                        .filter(|ratio| *ratio > 0.0)
                        .map(|ratio| ratio.max(1.0 / ratio) < limit)
                }),
                ks: thresholds
                    .ks
                    .and_then(|limit| row.after.ecdf_max.map(|ks| ks < limit)),
            })
            .collect()
    }

    /// The term of greatest imbalance after matching for each threshold
    /// set, as `bal.tab()`'s `Max.Imbalance`: the largest absolute
    /// difference, the largest variance ratio or reciprocal, the largest KS
    /// statistic. The distance is left out.
    #[must_use]
    pub fn max_imbalance(&self) -> MaxImbalance {
        let largest = |measure: &dyn Fn(&BalanceRow) -> Option<f64>| {
            self.rows
                .iter()
                .filter(|row| row.kind != TermKind::Distance)
                .filter_map(|row| measure(row).map(|value| (row, value)))
                .fold(
                    None::<(&BalanceRow, f64)>,
                    |best, (row, value)| match best {
                        Some((_, top)) if top >= value => best,
                        _ => Some((row, value)),
                    },
                )
                .map(|(row, _)| row.term.clone())
        };
        let binary = self.options.binary;
        MaxImbalance {
            mean_diff: largest(&|row| row.difference(binary, &row.after).map(f64::abs)),
            variance_ratio: largest(&|row| {
                row.after
                    .var_ratio
                    .filter(|ratio| *ratio > 0.0)
                    .map(|ratio| ratio.max(1.0 / ratio))
            }),
            ks: largest(&|row| row.after.ecdf_max),
        }
    }

    /// The statistics as a long table: one row per term, sample and
    /// statistic, with the statistics that have no value left out.
    ///
    /// ```
    /// use epistat_core::Estimand;
    /// use epistat_matching::treatment::{self, Distance, Mahalanobis, Options};
    /// use epistat_matching::{BalanceOptions, Statistic};
    /// use epistat_matching::engine::TreatmentData;
    ///
    /// let ids = ["a", "b", "c", "d"];
    /// let treated = [true, true, false, false];
    /// let age = [30.0, 40.0, 31.0, 52.0];
    /// let data = TreatmentData::builder(&ids, &treated).numeric("age", &age[..]).build()?;
    /// let options = Options { distance: Distance::Mahalanobis(Mahalanobis::default()), ..Options::new(Estimand::Att) };
    /// let matched = treatment::match_groups(&data, &options)?;
    /// let tidy = matched.balance_data(&data, &BalanceOptions::default())?.tidy();
    /// let at = (0..tidy.len())
    ///     .find(|&i| tidy.statistic()[i] == Statistic::MeanCase && !tidy.after()[i])
    ///     .expect("the mean before matching");
    /// assert_eq!(tidy.value()[at], 35.0);
    /// let mut csv = Vec::new();
    /// tidy.write_csv(&mut csv)?;
    /// assert!(String::from_utf8(csv).unwrap().starts_with("term,kind,sample,statistic,value\n"));
    /// # Ok::<(), epistat_matching::Error>(())
    /// ```
    #[must_use]
    pub fn tidy(&self) -> TidyBalance {
        let mut tidy = TidyBalance::default();
        for row in &self.rows {
            for (after, stats) in [(false, &row.before), (true, &row.after)] {
                let pair = if after { row.pair_distance } else { None };
                for (statistic, value) in [
                    (Statistic::MeanCase, stats.mean_case),
                    (Statistic::MeanControl, stats.mean_control),
                    (Statistic::Smd, stats.smd),
                    (Statistic::VarRatio, stats.var_ratio),
                    (Statistic::EcdfMean, stats.ecdf_mean),
                    (Statistic::EcdfMax, stats.ecdf_max),
                    (Statistic::EqqMean, stats.eqq_mean),
                    (Statistic::EqqMax, stats.eqq_max),
                    (Statistic::PairDistance, pair),
                ] {
                    if let Some(value) = value {
                        tidy.term.push(row.term.clone());
                        tidy.kind.push(row.kind);
                        tidy.after.push(after);
                        tidy.statistic.push(statistic);
                        tidy.value.push(value);
                    }
                }
            }
        }
        tidy
    }
}

/// The threshold checks of one term after matching: `Some(true)` when
/// balanced, `Some(false)` when not, `None` when the threshold is not set
/// or the statistic has no value.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThresholdCheck {
    term: String,
    mean_diff: Option<bool>,
    variance_ratio: Option<bool>,
    ks: Option<bool>,
}

impl ThresholdCheck {
    /// The term.
    #[must_use]
    pub fn term(&self) -> &str {
        &self.term
    }

    /// The absolute difference below [`Thresholds::mean_diff`].
    #[must_use]
    pub const fn mean_diff(&self) -> Option<bool> {
        self.mean_diff
    }

    /// The variance ratio and its reciprocal below
    /// [`Thresholds::variance_ratio`].
    #[must_use]
    pub const fn variance_ratio(&self) -> Option<bool> {
        self.variance_ratio
    }

    /// The KS statistic below [`Thresholds::ks`].
    #[must_use]
    pub const fn ks(&self) -> Option<bool> {
        self.ks
    }
}

/// The term of greatest imbalance after matching on each measure, `None`
/// when no term has the statistic.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaxImbalance {
    mean_diff: Option<String>,
    variance_ratio: Option<String>,
    ks: Option<String>,
}

impl MaxImbalance {
    /// The largest absolute mean difference.
    #[must_use]
    pub fn mean_diff(&self) -> Option<&str> {
        self.mean_diff.as_deref()
    }

    /// The largest variance ratio or reciprocal.
    #[must_use]
    pub fn variance_ratio(&self) -> Option<&str> {
        self.variance_ratio.as_deref()
    }

    /// The largest KS statistic.
    #[must_use]
    pub fn ks(&self) -> Option<&str> {
        self.ks.as_deref()
    }
}

/// A statistic of [`TidyBalance`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Statistic {
    /// [`Stats::mean_case`].
    MeanCase,
    /// [`Stats::mean_control`].
    MeanControl,
    /// [`Stats::smd`].
    Smd,
    /// [`Stats::var_ratio`].
    VarRatio,
    /// [`Stats::ecdf_mean`].
    EcdfMean,
    /// [`Stats::ecdf_max`].
    EcdfMax,
    /// [`Stats::eqq_mean`].
    EqqMean,
    /// [`Stats::eqq_max`].
    EqqMax,
    /// [`BalanceRow::pair_distance`], after matching only.
    PairDistance,
}

impl Statistic {
    /// The statistic as a snake-case word.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MeanCase => "mean_case",
            Self::MeanControl => "mean_control",
            Self::Smd => "smd",
            Self::VarRatio => "var_ratio",
            Self::EcdfMean => "ecdf_mean",
            Self::EcdfMax => "ecdf_max",
            Self::EqqMean => "eqq_mean",
            Self::EqqMax => "eqq_max",
            Self::PairDistance => "pair_distance",
        }
    }
}

/// The statistics of a [`Balance`] as columns of equal length, one row per
/// term, sample and statistic, for a data frame or a file.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TidyBalance {
    term: Vec<String>,
    kind: Vec<TermKind>,
    after: Vec<bool>,
    statistic: Vec<Statistic>,
    value: Vec<f64>,
}

impl TidyBalance {
    /// The term.
    #[must_use]
    pub fn term(&self) -> &[String] {
        &self.term
    }

    /// What the term is.
    #[must_use]
    pub fn kind(&self) -> &[TermKind] {
        &self.kind
    }

    /// Whether the value is after matching.
    #[must_use]
    pub fn after(&self) -> &[bool] {
        &self.after
    }

    /// The statistic.
    #[must_use]
    pub fn statistic(&self) -> &[Statistic] {
        &self.statistic
    }

    /// The value.
    #[must_use]
    pub fn value(&self) -> &[f64] {
        &self.value
    }
}

impl TidyBalance {
    /// The number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.term.len()
    }

    /// Whether the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.term.is_empty()
    }

    /// Writes a header, `term,kind,sample,statistic,value`, and one line per
    /// row, the sample `all` or `matched`.
    ///
    /// # Errors
    ///
    /// [`Error::Write`] when writing fails.
    pub fn write_csv(&self, out: impl Write) -> Result<(), Error> {
        write_lines(
            out,
            &["term", "kind", "sample", "statistic", "value"],
            (0..self.len()).map(|i| {
                Ok(vec![
                    csv_field(&self.term[i]).into_owned(),
                    self.kind[i].as_str().to_string(),
                    if self.after[i] { "matched" } else { "all" }.to_string(),
                    self.statistic[i].as_str().to_string(),
                    self.value[i].to_string(),
                ])
            }),
        )
    }
}

/// A right-aligned table of text cells under a header, the first column
/// left-aligned.
fn write_table(f: &mut fmt::Formatter<'_>, header: &[&str], lines: &[Vec<String>]) -> fmt::Result {
    let mut widths: Vec<usize> = header.iter().map(|cell| cell.chars().count()).collect();
    for line in lines {
        for (width, cell) in widths.iter_mut().zip(line) {
            *width = (*width).max(cell.chars().count());
        }
    }
    let write_line = |f: &mut fmt::Formatter<'_>, cells: &[&str]| -> fmt::Result {
        for (k, (cell, width)) in cells.iter().zip(&widths).enumerate() {
            if k == 0 {
                write!(f, "{cell:<width$}")?;
            } else {
                write!(f, " {cell:>width$}")?;
            }
        }
        writeln!(f)
    };
    write_line(f, header)?;
    for line in lines {
        write_line(f, &line.iter().map(String::as_str).collect::<Vec<_>>())?;
    }
    Ok(())
}

/// A statistic with four decimals, `.` when it has no value, as
/// `print.summary.matchit()`.
fn cell(value: Option<f64>) -> String {
    value.map_or_else(|| ".".to_string(), |value| format!("{value:.4}"))
}

/// The label of a threshold check, as `bal.tab()`.
fn check_label(check: Option<bool>, limit: f64) -> String {
    match check {
        Some(true) => format!("Balanced, <{limit}"),
        Some(false) => format!("Not Balanced, >{limit}"),
        None => String::new(),
    }
}

impl Balance {
    fn group_names(&self) -> (&'static str, &'static str) {
        if self.risk_set {
            ("Cases", "Control")
        } else {
            ("Treated", "Control")
        }
    }

    fn write_stats(&self, f: &mut fmt::Formatter<'_>, after: bool) -> fmt::Result {
        let (case, control) = self.group_names();
        let means_case = format!("Means {case}");
        let means_control = format!("Means {control}");
        let mut header = vec![
            "",
            &means_case,
            &means_control,
            "Std. Mean Diff.",
            "Var. Ratio",
            "eCDF Mean",
            "eCDF Max",
        ];
        let pairs = after && self.pair_distances;
        if pairs {
            header.push("Std. Pair Dist.");
        }
        let lines: Vec<Vec<String>> = self
            .rows
            .iter()
            .map(|row| {
                let stats = if after { &row.after } else { &row.before };
                let mut line = vec![
                    row.term.clone(),
                    cell(stats.mean_case),
                    cell(stats.mean_control),
                    cell(stats.smd),
                    cell(stats.var_ratio),
                    cell(stats.ecdf_mean),
                    cell(stats.ecdf_max),
                ];
                if pairs {
                    line.push(cell(row.pair_distance));
                }
                line
            })
            .collect();
        write_table(f, &header, &lines)
    }

    fn write_sample_sizes(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (case, control) = self.group_names();
        let sizes = &self.sample_sizes;
        let groups = [&sizes.controls(), &sizes.cases()];
        // As R prints a column: with two decimals when a size in it is not
        // whole.
        let whole = |value: Option<f64>| value.is_none_or(|v| (v - v.round()).abs() < 1e-9);
        let decimals: Vec<bool> = groups
            .iter()
            .map(|group| !whole(group.all_ess()) || !whole(group.matched_ess()))
            .collect();
        let ess = |value: Option<f64>, decimals: bool| {
            value.map_or_else(
                || "0".to_string(),
                |v| {
                    if decimals {
                        format!("{v:.2}")
                    } else {
                        format!("{v:.0}")
                    }
                },
            )
        };
        let uniform = groups.iter().all(|group| {
            group
                .matched_ess()
                .is_none_or(|ess| (ess - crate::matching::to_f64(group.matched())).abs() < 1e-9)
        });
        let mut lines: Vec<Vec<String>> = Vec::new();
        let row = |label: &str, value: &dyn Fn(&GroupSampleSizes, bool) -> String| {
            let mut line = vec![label.to_string()];
            line.extend(
                groups
                    .iter()
                    .zip(&decimals)
                    .map(|(group, &d)| value(group, d)),
            );
            line
        };
        if self.sampled {
            lines.push(row("All (ESS)", &|group, d| ess(group.all_ess(), d)));
        }
        lines.push(row("All", &|group, _| group.all().to_string()));
        if self.sampled || !uniform {
            lines.push(row("Matched (ESS)", &|group, d| {
                ess(group.matched_ess(), d)
            }));
        }
        lines.push(row("Matched", &|group, _| group.matched().to_string()));
        lines.push(row("Unmatched", &|group, _| group.unmatched().to_string()));
        lines.push(row("Discarded", &|group, _| group.discarded().to_string()));
        write_table(f, &["", control, case], &lines)
    }

    fn write_thresholds(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let thresholds = &self.options.thresholds;
        let checks = self.threshold_checks();
        let binary = self.options.binary;
        let mut header = vec!["", "Type", "Diff.Adj"];
        if thresholds.mean_diff.is_some() {
            header.push("M.Threshold");
        }
        header.push("V.Ratio.Adj");
        if thresholds.variance_ratio.is_some() {
            header.push("V.Threshold");
        }
        header.push("KS.Adj");
        if thresholds.ks.is_some() {
            header.push("KS.Threshold");
        }
        let lines: Vec<Vec<String>> = self
            .rows
            .iter()
            .map(|row| {
                let check = checks.iter().find(|check| check.term == row.term);
                let mut line = vec![
                    row.term.clone(),
                    row.kind.as_str().to_string(),
                    cell(row.difference(binary, &row.after)),
                ];
                if let Some(limit) = thresholds.mean_diff {
                    line.push(check_label(check.and_then(|c| c.mean_diff), limit));
                }
                line.push(cell(row.after.var_ratio));
                if let Some(limit) = thresholds.variance_ratio {
                    line.push(check_label(check.and_then(|c| c.variance_ratio), limit));
                }
                line.push(cell(row.after.ecdf_max));
                if let Some(limit) = thresholds.ks {
                    line.push(check_label(check.and_then(|c| c.ks), limit));
                }
                line
            })
            .collect();
        writeln!(f, "Balance Measures")?;
        write_table(f, &header, &lines)?;
        let max = self.max_imbalance();
        let measures: [Measure<'_>; 3] = [
            (
                "mean differences",
                thresholds.mean_diff,
                |c| c.mean_diff,
                &max.mean_diff,
            ),
            (
                "variance ratios",
                thresholds.variance_ratio,
                |c| c.variance_ratio,
                &max.variance_ratio,
            ),
            ("KS statistics", thresholds.ks, |c| c.ks, &max.ks),
        ];
        for (what, limit, pick, worst) in measures {
            let Some(limit) = limit else { continue };
            let balanced = checks.iter().filter(|c| pick(c) == Some(true)).count();
            let not = checks.iter().filter(|c| pick(c) == Some(false)).count();
            writeln!(f)?;
            writeln!(f, "Balance tally for {what}")?;
            write_table(
                f,
                &["", "count"],
                &[
                    vec![check_label(Some(true), limit), balanced.to_string()],
                    vec![check_label(Some(false), limit), not.to_string()],
                ],
            )?;
            if let Some(term) = worst {
                writeln!(f)?;
                writeln!(
                    f,
                    "Variable with the greatest {}: {term}",
                    what.trim_end_matches('s')
                )?;
            }
        }
        Ok(())
    }
}

/// A measure of `bal.tab()`'s tallies: its name, its threshold, the check
/// that reads it and the term of greatest imbalance on it.
type Measure<'a> = (
    &'a str,
    Option<f64>,
    fn(&ThresholdCheck) -> Option<bool>,
    &'a Option<String>,
);

impl fmt::Display for Balance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Summary of Balance for All Data:")?;
        self.write_stats(f, false)?;
        writeln!(f)?;
        if self.across_subclasses {
            writeln!(f, "Summary of Balance Across Subclasses")?;
        } else {
            writeln!(f, "Summary of Balance for Matched Data:")?;
        }
        self.write_stats(f, true)?;
        if self.options.improvement {
            writeln!(f)?;
            writeln!(f, "Percent Balance Improvement:")?;
            let lines: Vec<Vec<String>> = self
                .improvement()
                .iter()
                .map(|row| {
                    let pct =
                        |v: Option<f64>| v.map_or_else(|| ".".to_string(), |v| format!("{v:.1}"));
                    vec![
                        row.name().to_owned(),
                        pct(row.smd()),
                        pct(row.var_ratio()),
                        pct(row.ecdf_mean()),
                        pct(row.ecdf_max()),
                    ]
                })
                .collect();
            write_table(
                f,
                &["", "Std. Mean Diff.", "Var. Ratio", "eCDF Mean", "eCDF Max"],
                &lines,
            )?;
        }
        writeln!(f)?;
        writeln!(f, "Sample Sizes:")?;
        self.write_sample_sizes(f)?;
        if self.options.thresholds.any() {
            writeln!(f)?;
            self.write_thresholds(f)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
