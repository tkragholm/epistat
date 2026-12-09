//! Balance report, threshold and diagnostic types.

use super::records::CovariateValue;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Cohort-level balance diagnostics from match results.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BalanceDiagnostics {
    match_rate: Option<f64>,
    matched_cases: usize,
    unmatched_cases: usize,
    avg_controls_per_case: Option<f64>,
    strata_counts: HashMap<String, (usize, usize)>,
}

impl BalanceDiagnostics {
    /// Proportion of cases matched, `None` when there are no cases.
    #[must_use]
    pub const fn match_rate(&self) -> Option<f64> {
        self.match_rate
    }

    /// Number of matched cases.
    #[must_use]
    pub const fn matched_cases(&self) -> usize {
        self.matched_cases
    }

    /// Number of unmatched cases.
    #[must_use]
    pub const fn unmatched_cases(&self) -> usize {
        self.unmatched_cases
    }

    /// Average controls per matched case, `None` when no case is matched.
    #[must_use]
    pub const fn avg_controls_per_case(&self) -> Option<f64> {
        self.avg_controls_per_case
    }

    /// Counts by strata key (`case_count`, `control_count`).
    #[must_use]
    pub const fn strata_counts(&self) -> &HashMap<String, (usize, usize)> {
        &self.strata_counts
    }
}

/// Numeric covariate balance summary.
///
/// A statistic that does not exist for the data is `None`: a mean or proportion of an
/// empty group, a standardized mean difference or variance ratio whose variances are
/// not usable, a distance with an empty group, Cramér's V with no observations.
/// Serialized as `null`; the CSV reports write `NA`.
///
/// The standardized mean differences divide by a standard deviation from the
/// sample before matching, chosen by the realised estimand as in
/// [`Matched::balance`](crate::Matched::balance). A binary variable has no variance
/// ratio, and its eCDF and eQQ distances are the absolute difference in
/// proportions. The eQQ distances read the larger group at the smaller group's
/// cumulative weights as a step function, as `summary()` of MatchIt does with
/// `standardize = FALSE`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NumericBalance {
    pub(crate) name: String,
    pub(crate) mean_case_pre: Option<f64>,
    pub(crate) mean_control_pre: Option<f64>,
    pub(crate) smd_pre: Option<f64>,
    #[serde(default)]
    pub(crate) var_ratio_pre: Option<f64>,
    #[serde(default)]
    pub(crate) ecdf_mean_diff_pre: Option<f64>,
    #[serde(default)]
    pub(crate) ecdf_max_diff_pre: Option<f64>,
    #[serde(default)]
    pub(crate) eqq_mean_diff_pre: Option<f64>,
    #[serde(default)]
    pub(crate) eqq_max_diff_pre: Option<f64>,
    pub(crate) mean_case_post: Option<f64>,
    pub(crate) mean_control_post: Option<f64>,
    pub(crate) smd_post: Option<f64>,
    #[serde(default)]
    pub(crate) var_ratio_post: Option<f64>,
    #[serde(default)]
    pub(crate) ecdf_mean_diff_post: Option<f64>,
    #[serde(default)]
    pub(crate) ecdf_max_diff_post: Option<f64>,
    #[serde(default)]
    pub(crate) eqq_mean_diff_post: Option<f64>,
    #[serde(default)]
    pub(crate) eqq_max_diff_post: Option<f64>,
}

impl NumericBalance {
    /// Covariate name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Pre-match case mean.
    #[must_use]
    pub const fn mean_case_pre(&self) -> Option<f64> {
        self.mean_case_pre
    }

    /// Pre-match control mean.
    #[must_use]
    pub const fn mean_control_pre(&self) -> Option<f64> {
        self.mean_control_pre
    }

    /// Pre-match standardized mean difference.
    #[must_use]
    pub const fn smd_pre(&self) -> Option<f64> {
        self.smd_pre
    }

    /// Pre-match variance ratio (`anchor / candidate`).
    #[must_use]
    pub const fn var_ratio_pre(&self) -> Option<f64> {
        self.var_ratio_pre
    }

    /// Pre-match mean absolute eCDF distance.
    #[must_use]
    pub const fn ecdf_mean_diff_pre(&self) -> Option<f64> {
        self.ecdf_mean_diff_pre
    }

    /// Pre-match max absolute eCDF distance.
    #[must_use]
    pub const fn ecdf_max_diff_pre(&self) -> Option<f64> {
        self.ecdf_max_diff_pre
    }

    /// Pre-match mean absolute eQQ distance.
    #[must_use]
    pub const fn eqq_mean_diff_pre(&self) -> Option<f64> {
        self.eqq_mean_diff_pre
    }

    /// Pre-match max absolute eQQ distance.
    #[must_use]
    pub const fn eqq_max_diff_pre(&self) -> Option<f64> {
        self.eqq_max_diff_pre
    }

    /// Post-match case mean.
    #[must_use]
    pub const fn mean_case_post(&self) -> Option<f64> {
        self.mean_case_post
    }

    /// Post-match control mean.
    #[must_use]
    pub const fn mean_control_post(&self) -> Option<f64> {
        self.mean_control_post
    }

    /// Post-match standardized mean difference.
    #[must_use]
    pub const fn smd_post(&self) -> Option<f64> {
        self.smd_post
    }

    /// Post-match variance ratio (`anchor / candidate`).
    #[must_use]
    pub const fn var_ratio_post(&self) -> Option<f64> {
        self.var_ratio_post
    }

    /// Post-match mean absolute eCDF distance.
    #[must_use]
    pub const fn ecdf_mean_diff_post(&self) -> Option<f64> {
        self.ecdf_mean_diff_post
    }

    /// Post-match max absolute eCDF distance.
    #[must_use]
    pub const fn ecdf_max_diff_post(&self) -> Option<f64> {
        self.ecdf_max_diff_post
    }

    /// Post-match mean absolute eQQ distance.
    #[must_use]
    pub const fn eqq_mean_diff_post(&self) -> Option<f64> {
        self.eqq_mean_diff_post
    }

    /// Post-match max absolute eQQ distance.
    #[must_use]
    pub const fn eqq_max_diff_post(&self) -> Option<f64> {
        self.eqq_max_diff_post
    }
}

/// Categorical level balance summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CategoricalLevelBalance {
    pub(crate) level: String,
    pub(crate) p_case_pre: Option<f64>,
    pub(crate) p_control_pre: Option<f64>,
    pub(crate) smd_pre: Option<f64>,
    pub(crate) p_case_post: Option<f64>,
    pub(crate) p_control_post: Option<f64>,
    pub(crate) smd_post: Option<f64>,
}

impl CategoricalLevelBalance {
    /// The level of the factor.
    #[must_use]
    pub fn level(&self) -> &str {
        &self.level
    }

    /// Pre-match case proportion.
    #[must_use]
    pub const fn p_case_pre(&self) -> Option<f64> {
        self.p_case_pre
    }

    /// Pre-match control proportion.
    #[must_use]
    pub const fn p_control_pre(&self) -> Option<f64> {
        self.p_control_pre
    }

    /// Pre-match standardized mean difference.
    #[must_use]
    pub const fn smd_pre(&self) -> Option<f64> {
        self.smd_pre
    }

    /// Post-match case proportion.
    #[must_use]
    pub const fn p_case_post(&self) -> Option<f64> {
        self.p_case_post
    }

    /// Post-match control proportion.
    #[must_use]
    pub const fn p_control_post(&self) -> Option<f64> {
        self.p_control_post
    }

    /// Post-match standardized mean difference.
    #[must_use]
    pub const fn smd_post(&self) -> Option<f64> {
        self.smd_post
    }
}

/// Categorical covariate balance summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CategoricalBalance {
    pub(crate) name: String,
    pub(crate) levels: Vec<CategoricalLevelBalance>,
    pub(crate) cramers_v_pre: Option<f64>,
    pub(crate) cramers_v_post: Option<f64>,
}

impl CategoricalBalance {
    /// Covariate name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Per-level balance statistics.
    #[must_use]
    pub fn levels(&self) -> &[CategoricalLevelBalance] {
        &self.levels
    }

    /// Pre-match Cramer's V.
    #[must_use]
    pub const fn cramers_v_pre(&self) -> Option<f64> {
        self.cramers_v_pre
    }

    /// Post-match Cramer's V.
    #[must_use]
    pub const fn cramers_v_post(&self) -> Option<f64> {
        self.cramers_v_post
    }
}

/// Full balance report across numeric and categorical covariates.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BalanceReport {
    pub(crate) numeric: Vec<NumericBalance>,
    pub(crate) categorical: Vec<CategoricalBalance>,
}

impl BalanceReport {
    /// Numeric covariate summaries.
    #[must_use]
    pub fn numeric(&self) -> &[NumericBalance] {
        &self.numeric
    }

    /// Categorical covariate summaries.
    #[must_use]
    pub fn categorical(&self) -> &[CategoricalBalance] {
        &self.categorical
    }
}

/// Sample sizes of one group, as in the sample size table of MatchIt's
/// `summary()`.
///
/// Weights are the matching weights multiplied by the sampling weights, so a
/// unit is matched when that product is positive. The effective sample size of
/// a set of weights $w_i$ is $(\sum_i w_i)^2 / \sum_i w_i^2$, `None` when no
/// weight is positive.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GroupSampleSizes {
    pub(crate) all: usize,
    pub(crate) all_ess: Option<f64>,
    pub(crate) matched: usize,
    pub(crate) matched_ess: Option<f64>,
    pub(crate) unmatched: usize,
    pub(crate) discarded: usize,
}

impl GroupSampleSizes {
    /// Units in the group before matching.
    #[must_use]
    pub const fn all(&self) -> usize {
        self.all
    }

    /// Effective sample size of the group before matching. It differs from
    /// `all` only with sampling weights.
    #[must_use]
    pub const fn all_ess(&self) -> Option<f64> {
        self.all_ess
    }

    /// Units with a positive weight.
    #[must_use]
    pub const fn matched(&self) -> usize {
        self.matched
    }

    /// Effective sample size of the weights after matching.
    #[must_use]
    pub const fn matched_ess(&self) -> Option<f64> {
        self.matched_ess
    }

    /// Units that were not discarded and have no weight.
    #[must_use]
    pub const fn unmatched(&self) -> usize {
        self.unmatched
    }

    /// Units discarded before matching, for example by common support.
    #[must_use]
    pub const fn discarded(&self) -> usize {
        self.discarded
    }
}

/// The sample size table of a balance summary: one column per group.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SampleSizeTable {
    pub(crate) cases: GroupSampleSizes,
    pub(crate) controls: GroupSampleSizes,
}

impl SampleSizeTable {
    /// The cases (treated units).
    #[must_use]
    pub const fn cases(&self) -> &GroupSampleSizes {
        &self.cases
    }

    /// The controls (control units).
    #[must_use]
    pub const fn controls(&self) -> &GroupSampleSizes {
        &self.controls
    }
}

/// Mean absolute difference between the members of matched pairs, for one
/// covariate or one level of a categorical covariate.
///
/// A unit that is in several pairs contributes one difference per pair. Pairs in
/// which either unit lacks the covariate are left out. Sampling weights do not
/// enter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PairDistance {
    pub(crate) name: String,
    pub(crate) raw: Option<f64>,
    pub(crate) standardised: Option<f64>,
}

impl PairDistance {
    /// Covariate name; a level of a categorical covariate is the covariate
    /// name followed by the level.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Mean absolute difference on the scale of the covariate. `None` without
    /// a pair that has the covariate on both sides.
    #[must_use]
    pub const fn raw(&self) -> Option<f64> {
        self.raw
    }

    /// The mean absolute difference divided by the standard deviation that
    /// standardises the mean difference. `None` when either is undefined.
    #[must_use]
    pub const fn standardised(&self) -> Option<f64> {
        self.standardised
    }
}

/// A balance report with the sample size table and pair distances.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct BalanceSummary {
    pub(crate) report: BalanceReport,
    pub(crate) sample_sizes: SampleSizeTable,
    pub(crate) pair_distances: Vec<PairDistance>,
}

impl BalanceSummary {
    /// Covariate balance before and after matching.
    #[must_use]
    pub const fn report(&self) -> &BalanceReport {
        &self.report
    }

    /// Sample sizes before and after matching.
    #[must_use]
    pub const fn sample_sizes(&self) -> &SampleSizeTable {
        &self.sample_sizes
    }

    /// Pair distances of the numeric covariates and then of each level of the
    /// categorical covariates, in the order of the report. Empty when no pairs
    /// were given.
    #[must_use]
    pub fn pair_distances(&self) -> &[PairDistance] {
        &self.pair_distances
    }
}

/// Percent balance improvement of one numeric covariate.
///
/// Each value is $100 \thinspace (\lvert b \rvert - \lvert a \rvert) / \lvert b \rvert$, with $b$ the statistic before
/// matching and $a$ after, and for the variance ratio the same on the
/// logarithm of the ratio. It is `None` when
/// the statistic before matching is 0 or either value is undefined.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NumericImprovement {
    pub(crate) name: String,
    pub(crate) smd: Option<f64>,
    pub(crate) var_ratio: Option<f64>,
    pub(crate) ecdf_mean: Option<f64>,
    pub(crate) ecdf_max: Option<f64>,
    pub(crate) eqq_mean: Option<f64>,
    pub(crate) eqq_max: Option<f64>,
}

impl NumericImprovement {
    /// Covariate name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Improvement in the standardised mean difference.
    #[must_use]
    pub const fn smd(&self) -> Option<f64> {
        self.smd
    }

    /// Improvement in the variance ratio.
    #[must_use]
    pub const fn var_ratio(&self) -> Option<f64> {
        self.var_ratio
    }

    /// Improvement in the mean eCDF distance.
    #[must_use]
    pub const fn ecdf_mean(&self) -> Option<f64> {
        self.ecdf_mean
    }

    /// Improvement in the maximum eCDF distance.
    #[must_use]
    pub const fn ecdf_max(&self) -> Option<f64> {
        self.ecdf_max
    }

    /// Improvement in the mean eQQ distance.
    #[must_use]
    pub const fn eqq_mean(&self) -> Option<f64> {
        self.eqq_mean
    }

    /// Improvement in the maximum eQQ distance.
    #[must_use]
    pub const fn eqq_max(&self) -> Option<f64> {
        self.eqq_max
    }
}

/// Optional transformed numeric covariates included in balance summaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum NumericBalanceTransform {
    /// Include only observed covariates.
    #[default]
    None,
    /// Include squared numeric terms (for example $\text{age}^2$).
    Squares,
    /// Include squared terms and pairwise interactions (for example
    /// $\text{age} \times \text{income}$).
    ///
    /// As with `interactions = TRUE` in MatchIt, the columns are the numeric
    /// covariates and one indicator per level of each categorical covariate,
    /// in the order of the covariate names, and a level is named by the
    /// covariate name followed by the level. Each column's square and its
    /// products with the later columns follow the covariates in that order. A
    /// term that is zero everywhere or equal to its first factor, such as the
    /// square of an indicator or the product of two levels of one covariate, is
    /// left out.
    SquaresAndPairwiseInteractions,
}

/// Configuration for balance reporting behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BalanceReportOptions {
    /// Which transformed numeric terms to include.
    #[serde(default)]
    pub numeric_transforms: NumericBalanceTransform,
    /// Optional supplemental covariates for balance-only diagnostics.
    #[serde(default)]
    pub supplemental_covariates: SupplementalBalanceCovariates,
}

impl Default for BalanceReportOptions {
    fn default() -> Self {
        Self {
            numeric_transforms: NumericBalanceTransform::None,
            supplemental_covariates: SupplementalBalanceCovariates::default(),
        }
    }
}

/// Supplemental covariates used only for balance diagnostics.
///
/// This enables `addlvariables`-style workflows where diagnostics include
/// variables not stored in the matching records.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SupplementalBalanceCovariates {
    /// Supplemental covariates for case/case records keyed by record code.
    #[serde(default)]
    pub cases: HashMap<u32, HashMap<String, CovariateValue>>,
    /// Supplemental covariates for control/control records keyed by record code.
    #[serde(default)]
    pub controls: HashMap<u32, HashMap<String, CovariateValue>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balance_thresholds_default_is_reasonable() {
        let thresholds = BalanceThresholds::default();
        assert_eq!(thresholds.smd_abs_max, Some(0.1));
        assert_eq!(thresholds.var_ratio_min, Some(0.8));
        assert_eq!(thresholds.var_ratio_max, Some(1.25));
        assert_eq!(thresholds.ecdf_max_diff_max, Some(0.1));
        assert_eq!(thresholds.eqq_max_diff_max, None);
    }

    #[test]
    fn balance_report_options_defaults_to_no_transforms() {
        let options = BalanceReportOptions::default();
        assert_eq!(options.numeric_transforms, NumericBalanceTransform::None);
        assert!(options.supplemental_covariates.cases.is_empty());
        assert!(options.supplemental_covariates.controls.is_empty());
    }

    #[test]
    fn balance_threshold_presets_are_ordered_by_strictness() {
        let strict = BalanceThresholds::strict();
        let moderate = BalanceThresholds::moderate();
        let lenient = BalanceThresholds::lenient();

        assert!(strict.smd_abs_max < moderate.smd_abs_max);
        assert!(moderate.smd_abs_max < lenient.smd_abs_max);
        assert!(strict.ecdf_max_diff_max < moderate.ecdf_max_diff_max);
        assert!(moderate.ecdf_max_diff_max < lenient.ecdf_max_diff_max);
    }
}
