//! Matching with more than two treatment groups: the generalised propensity
//! score and vector matching.
//!
//! MatchIt has no counterpart, so this is built from parts that are each
//! checked against R, and the procedure as a whole is checked by those parts
//! only (see the end of this page).
//!
//! # Generalised propensity score
//!
//! [`generalised_propensity_score`] fits a multinomial logistic model of the
//! group on the encoded covariates, [`epistat_glm::Multinom`], and returns for
//! every unit the probability of each group, the generalised propensity score
//! of Imbens \[1\]. It is checked against `nnet::multinom()` in
//! `epistat-glm`.
//!
//! # Vector matching
//!
//! [`vector_match`] is the algorithm of Lopez and Gutman \[2\] for the effect
//! in a focal group, the reference treatment $t$, on $Z$ groups:
//!
//! 1. Fit the generalised propensity score $r(l, x)$ of every group $l$.
//! 2. With `common_support` set, drop the units outside the rectangular common
//!    support. For each group $l$,
//!    $\text{low}(l) = \max_g \min_{i \in g} r(l, x_i)$ and
//!    $\text{high}(l) = \min_g \max_{i \in g} r(l, x_i)$ over the groups $g$.
//!    A unit is dropped when some $r(l, x)$ is not strictly between
//!    $\text{low}(l)$ and $\text{high}(l)$. With `refit` set, the model is
//!    fitted again once on the units that remain.
//! 3. For each group $t^{\prime}$ other than $t$: cluster all remaining units by
//!    k-means on $\operatorname{logit} r(l, x)$ for the $Z - 2$ groups $l$ other
//!    than $t$ and $t^{\prime}$ ([`epistat_stats::cluster`]; with two groups there
//!    is nothing to cluster on and one cluster holds everyone). Within each
//!    cluster, match each unit of $t$ to the unit of $t^{\prime}$ nearest in
//!    $\operatorname{logit} r(t, x)$, with replacement, and refuse a match
//!    further apart than `caliper` standard deviations of that score (0.25 in
//!    the paper), the deviation, with divisor $n$, taken over the units of $t$
//!    and $t^{\prime}$ in the cluster. This is [`match_within_clusters`].
//! 4. The final cohort is the units of $t$ matched in every comparison, with
//!    their matches.
//!
//! The number of clusters is the caller's: the paper gives no rule.
//! The k-means start is deterministic and not R's random one: the first
//! centre is the point with the smallest first coordinate, and each further
//! centre is the point farthest from the centres chosen so far (ties by
//! position). The algorithm is Hartigan and Wong's by default.
//!
//! [`balance_by_group`] gives the balance report of the focal group against
//! each other group on the final cohort, from the balance functions of this
//! crate.
//!
//! # What is checked
//!
//! Not checked against R as a whole. The parts are: the multinomial fit
//! against `nnet::multinom()` (`epistat-glm`), the k-means step against
//! `stats::kmeans()` from the same start centres (`epistat-stats`), and the
//! matching within clusters against `Matching::Match()` on the same scores and
//! clusters (`tests/methods/r_vector_matching.rs`). The common-support rule, the choice
//! of start centres and the assembly of the final cohort have no R reference
//! and are covered by tests of their properties.
//!
//! # References
//!
//! 1. Imbens GW. The role of the propensity score in estimating dose-response
//!    functions. Biometrika. 2000;87(3):706-10.
//! 2. Lopez MJ, Gutman R. Estimation of causal effects with multiple
//!    treatments: a review and new ideas. Stat Sci. 2017;32(3):432-54.

use crate::Error;
use epistat_core::Seed;
use std::collections::{BTreeMap, HashMap, HashSet};

use epistat_core::Day;
use epistat_glm::Multinom;
use epistat_linalg::Mat;
use epistat_stats::cluster::{KMeansAlgorithm, kmeans};
use rayon::prelude::*;

use crate::balance::{BalanceWeights, balance_summary};
use crate::matching::{
    CovariateEncodingConfig, CovariateRecord, MatchingRecord, encode_covariates,
};
use crate::types::{
    BalanceRecord, DistanceCaliper, MatchDiagnostics, MatchRatio, MatchedPair, PassOutcome,
};
use crate::{BalanceReport, BalanceReportOptions, DistanceConfig, MatchJob};
use epistat_core::Estimand;
use epistat_glm::engine::MultinomData;
use epistat_kernels::math;
use rapidhash::RapidHashMap;

/// How the generalised propensity score is fitted.
#[derive(Debug, Clone)]
pub struct GpsConfig {
    /// Covariate encoding. The default has an intercept.
    pub encoding: CovariateEncodingConfig,
    /// The multinomial fit controls. Its policy is strict by default, so a
    /// fit that does not converge or whose classes are separated refuses
    /// the weights; `Multinom::policy` accepts either.
    pub fit: Multinom,
}

impl Default for GpsConfig {
    fn default() -> Self {
        Self {
            encoding: CovariateEncodingConfig {
                include_intercept: true,
                ..CovariateEncodingConfig::default()
            },
            fit: Multinom::default(),
        }
    }
}

/// The generalised propensity score of a set of units.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GeneralisedPropensityScore {
    groups: usize,
    ids: Vec<u32>,
    probabilities: Vec<f64>,
    coefficients: Vec<f64>,
    column_names: Vec<String>,
    converged: bool,
    fitted_at_boundary: bool,
}

impl GeneralisedPropensityScore {
    /// The number of groups.
    #[must_use]
    pub const fn groups(&self) -> usize {
        self.groups
    }

    /// The ids of the units, in the order of the probabilities.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// The probability of each group for each unit, row by row, `ids.len() *
    /// groups` values.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// The coefficients of the groups after the first, group by group.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The names of the design columns.
    #[must_use]
    pub fn column_names(&self) -> &[String] {
        &self.column_names
    }

    /// Whether the fit converged.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// Whether a fitted probability is within ten machine epsilons of 0 or 1.
    #[must_use]
    pub const fn fitted_at_boundary(&self) -> bool {
        self.fitted_at_boundary
    }
}

impl GeneralisedPropensityScore {
    /// The probability of `group` for the unit in row `row`.
    #[must_use]
    pub fn probability(&self, row: usize, group: usize) -> f64 {
        self.probabilities[row * self.groups + group]
    }

    /// The logit of that probability, `None` when it is not finite.
    #[must_use]
    pub fn logit(&self, row: usize, group: usize) -> Option<f64> {
        let p = self.probability(row, group);
        let value = math::ln(p / (1.0 - p));
        value.is_finite().then_some(value)
    }
}

fn check_groups(groups: &[usize], n_groups: usize, n: usize) -> Result<(), Error> {
    if n_groups < 2 || groups.iter().any(|&g| g >= n_groups) {
        return Err(Error::Groups { groups: n_groups });
    }
    if groups.len() != n {
        return Err(Error::length("groups", n, groups.len()));
    }
    Ok(())
}

/// Fits the generalised propensity score of `records`, whose groups are
/// `groups` (labels in `0..n_groups`).
///
/// # Errors
///
/// See [`Error`].
pub fn generalised_propensity_score<R: CovariateRecord>(
    records: &[R],
    groups: &[usize],
    n_groups: usize,
    config: &GpsConfig,
) -> Result<GeneralisedPropensityScore, Error> {
    check_groups(groups, n_groups, records.len())?;
    let matrix = encode_covariates(records, &config.encoding)?;
    let x = Mat::from_fn(matrix.n_rows, matrix.n_cols, |i, j| {
        matrix.values[i * matrix.n_cols + j]
    });
    let data = MultinomData::builder(x.as_ref(), groups, n_groups)
        .build()
        .map_err(Error::Glm)?;
    let fit = config
        .fit
        .fit_data(&data)
        .map_err(|error| Error::Glm(error.into_error()))?;
    let coefficients = fit.estimates().to_vec();
    let converged = fit.converged();
    let fitted_at_boundary = fit.fitted_at_boundary();
    Ok(GeneralisedPropensityScore {
        groups: n_groups,
        ids: matrix.row_ids,
        probabilities: fit.into_probabilities(),
        coefficients,
        column_names: matrix.column_names,
        converged,
        fitted_at_boundary,
    })
}

fn dummy_date() -> Day {
    Day::civil(2000, 1, 1).expect("a valid date")
}

/// Matches each focal unit to the nearest other unit in its cluster by score,
/// with replacement, and returns the pairs.
///
/// `is_focal` marks the units to match, the rest are the controls. A focal
/// unit is matched to the control of its cluster with the nearest `score`,
/// the lowest position on a tie, unless that control is further than
/// `caliper` standard deviations away. The standard deviation, with divisor
/// $n$, is that of the scores of all units in the cluster, as
/// `Matching::Match()` takes it over the units it is given. (`matchit()`
/// divides by $n - 1$.) A focal unit with
/// no control in its cluster or within the caliper is not matched. Pairs are
/// listed by cluster, in order of the cluster label, then in the order the
/// matching assigns them.
///
/// The matching is the nearest neighbour matching of this crate, checked
/// against `matchit()`, and the whole is checked against `Matching::Match()`
/// on the same scores and clusters.
///
/// # Errors
///
/// [`Error::Input`] for lists of different lengths and
/// [`Error::InvalidCaliper`] for a caliper that is not positive and finite.
///
/// # Panics
///
/// Never: the ratio of 1 it asks the matcher for is valid.
pub fn match_within_clusters(
    ids: &[u32],
    score: &[f64],
    is_focal: &[bool],
    cluster: &[usize],
    caliper: Option<f64>,
) -> Result<Vec<MatchedPair>, Error> {
    let n = ids.len();
    for (what, found) in [
        ("score", score.len()),
        ("is_focal", is_focal.len()),
        ("cluster", cluster.len()),
    ] {
        if found != n {
            return Err(Error::length(what, n, found));
        }
    }
    if caliper.is_some_and(|c| !(c.is_finite() && c > 0.0)) {
        return Err(Error::InvalidCaliper);
    }
    let mut by_cluster: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, &c) in cluster.iter().enumerate() {
        by_cluster.entry(c).or_default().push(i);
    }
    // The clusters are independent. Their pairs are joined in the order of the
    // cluster labels.
    let members_of: Vec<&Vec<usize>> = by_cluster.values().collect();
    let per_cluster: Vec<Vec<MatchedPair>> = members_of
        .par_iter()
        .map(|members| {
            let anchors: Vec<BalanceRecord> = members
                .iter()
                .filter(|&&i| is_focal[i])
                .map(|&i| BalanceRecord::new(ids[i], dummy_date()))
                .collect();
            let candidates: Vec<BalanceRecord> = members
                .iter()
                .filter(|&&i| !is_focal[i])
                .map(|&i| BalanceRecord::new(ids[i], dummy_date()))
                .collect();
            if anchors.is_empty() || candidates.is_empty() {
                return Ok(Vec::new());
            }
            let scores: RapidHashMap<u32, f64> =
                members.iter().map(|&i| (ids[i], score[i])).collect();
            // The width is a multiple of the population standard deviation of
            // the scores in the cluster, as Matching::Match() takes it. A
            // cluster whose scores are all equal has no caliper to apply.
            let width = caliper.and_then(|c| {
                let values: Vec<f64> = members.iter().map(|&i| score[i]).collect();
                let mean = epistat_stats::sum::lanes::sum(&values) / values.len() as f64;
                let variance =
                    epistat_stats::sum::lanes::centred_squares(&values, mean) / values.len() as f64;
                DistanceCaliper::new(c * variance.sqrt())
            });
            MatchJob::new_standard(&anchors, &candidates, Seed(0))
                .with_nearest()
                .with_ratio(MatchRatio::new(1).expect("a ratio of 1"))
                .with_replacement(true)
                .with_distance_config(DistanceConfig::propensity_score_map(scores, width))
                .run()
                .map(|outcome| outcome.pairs().to_vec())
        })
        .collect::<Result<_, Error>>()?;
    let pairs: Vec<MatchedPair> = per_cluster.into_iter().flatten().collect();
    Ok(pairs)
}

/// The choices of a vector match.
#[derive(Debug, Clone)]
pub struct VectorMatchSpec {
    /// The focal group, whose effect is estimated.
    pub focal: usize,
    /// The number of k-means clusters.
    pub clusters: usize,
    /// The caliper in standard deviations of the score, 0.25 in the paper;
    /// `None` for no caliper.
    pub caliper: Option<f64>,
    /// Drop the units outside the rectangular common support.
    pub common_support: bool,
    /// Fit the generalised propensity score again on the units that remain.
    pub refit: bool,
    /// The k-means algorithm.
    pub algorithm: KMeansAlgorithm,
    /// The generalised propensity score model.
    pub gps: GpsConfig,
}

impl VectorMatchSpec {
    /// The choices of the paper: a caliper of 0.25, common support and one
    /// refit, with `clusters` clusters.
    #[must_use]
    pub fn new(focal: usize, clusters: usize) -> Self {
        Self {
            focal,
            clusters,
            caliper: Some(0.25),
            common_support: true,
            refit: true,
            algorithm: KMeansAlgorithm::HartiganWong,
            gps: GpsConfig::default(),
        }
    }
}

/// The match of the focal group to one other group.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct GroupMatch {
    group: usize,
    cluster: Vec<usize>,
    outcome: PassOutcome,
}

impl GroupMatch {
    /// The group matched to the focal group.
    #[must_use]
    pub const fn group(&self) -> usize {
        self.group
    }

    /// The cluster of each unit of [`VectorMatchOutcome::kept`], in that
    /// order.
    #[must_use]
    pub fn cluster(&self) -> &[usize] {
        &self.cluster
    }

    /// The pairs of the final cohort, focal unit first. The match is with
    /// replacement, so a control can be in several pairs.
    #[must_use]
    pub const fn outcome(&self) -> &PassOutcome {
        &self.outcome
    }
}

/// The result of a vector match.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct VectorMatchOutcome {
    gps: GeneralisedPropensityScore,
    discarded: Vec<u32>,
    kept: Vec<u32>,
    comparisons: Vec<GroupMatch>,
    matched_focal: Vec<u32>,
}

impl VectorMatchOutcome {
    /// The score the matching used: the refit one when refitting.
    #[must_use]
    pub const fn gps(&self) -> &GeneralisedPropensityScore {
        &self.gps
    }

    /// The units outside the common support.
    #[must_use]
    pub fn discarded(&self) -> &[u32] {
        &self.discarded
    }

    /// The units inside it, in the order of the input.
    #[must_use]
    pub fn kept(&self) -> &[u32] {
        &self.kept
    }

    /// The match to each group other than the focal one, in order of group.
    #[must_use]
    pub fn comparisons(&self) -> &[GroupMatch] {
        &self.comparisons
    }

    /// The focal units matched in every comparison.
    #[must_use]
    pub fn matched_focal(&self) -> &[u32] {
        &self.matched_focal
    }
}

/// The first centre is the point with the smallest first coordinate, and each
/// further one the point farthest from the nearest centre so far, the lowest
/// position on a tie.
fn farthest_point_start(points: &[f64], d: usize, k: usize) -> Vec<f64> {
    let n = points.len() / d;
    let row = |i: usize| &points[i * d..(i + 1) * d];
    let mut first = 0;
    for i in 1..n {
        if points[i * d] < points[first * d] {
            first = i;
        }
    }
    let mut chosen = vec![first];
    let mut nearest = vec![f64::INFINITY; n];
    while chosen.len() < k {
        let last = row(chosen[chosen.len() - 1]);
        let mut best = 0;
        let mut best_distance = -1.0;
        for (i, near) in nearest.iter_mut().enumerate() {
            let mut dist = 0.0;
            for (a, b) in row(i).iter().zip(last) {
                dist += (a - b) * (a - b);
            }
            *near = near.min(dist);
            if *near > best_distance {
                best_distance = *near;
                best = i;
            }
        }
        chosen.push(best);
    }
    chosen.iter().flat_map(|&i| row(i).to_vec()).collect()
}

/// The units inside the rectangular common support of the probabilities.
fn inside_support(gps: &GeneralisedPropensityScore, groups: &[usize]) -> Vec<bool> {
    let n = groups.len();
    let k = gps.groups;
    let mut inside = vec![true; n];
    for l in 0..k {
        let mut low = f64::NEG_INFINITY;
        let mut high = f64::INFINITY;
        for g in 0..k {
            let values = (0..n)
                .filter(|&i| groups[i] == g)
                .map(|i| gps.probability(i, l));
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for v in values {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            low = low.max(lo);
            high = high.min(hi);
        }
        for (i, flag) in inside.iter_mut().enumerate() {
            let p = gps.probability(i, l);
            if !(p > low && p < high) {
                *flag = false;
            }
        }
    }
    inside
}

/// Matches the focal group to every other group by vector matching.
///
/// # Errors
///
/// See [`Error`].
pub fn vector_match<R: CovariateRecord>(
    records: &[R],
    groups: &[usize],
    n_groups: usize,
    spec: &VectorMatchSpec,
) -> Result<VectorMatchOutcome, Error> {
    check_groups(groups, n_groups, records.len())?;
    if spec.focal >= n_groups {
        return Err(Error::Groups { groups: n_groups });
    }
    if spec.clusters == 0 {
        return Err(Error::Clusters);
    }
    if spec.caliper.is_some_and(|c| !(c.is_finite() && c > 0.0)) {
        return Err(Error::InvalidCaliper);
    }
    let mut gps = generalised_propensity_score(records, groups, n_groups, &spec.gps)?;
    let mut keep: Vec<usize> = (0..records.len()).collect();
    if spec.common_support {
        let inside = inside_support(&gps, groups);
        keep = (0..records.len()).filter(|&i| inside[i]).collect();
        for group in 0..n_groups {
            if !keep.iter().any(|&i| groups[i] == group) {
                return Err(Error::EmptySupport { group });
            }
        }
        if spec.refit && keep.len() < records.len() {
            let kept_records: Vec<&R> = keep.iter().map(|&i| &records[i]).collect();
            let kept_groups: Vec<usize> = keep.iter().map(|&i| groups[i]).collect();
            gps = generalised_propensity_score(&kept_records, &kept_groups, n_groups, &spec.gps)?;
        } else {
            // The units that remain keep the scores of the one fit.
            let mut probabilities = Vec::with_capacity(keep.len() * n_groups);
            for &i in &keep {
                probabilities
                    .extend_from_slice(&gps.probabilities[i * n_groups..(i + 1) * n_groups]);
            }
            gps.ids = keep.iter().map(|&i| gps.ids[i]).collect();
            gps.probabilities = probabilities;
        }
    }
    let kept_ids: Vec<u32> = keep.iter().map(|&i| records[i].id()).collect();
    let mut kept = vec![false; records.len()];
    for &i in &keep {
        kept[i] = true;
    }
    let discarded: Vec<u32> = (0..records.len())
        .filter(|&i| !kept[i])
        .map(|i| records[i].id())
        .collect();
    let kept_groups: Vec<usize> = keep.iter().map(|&i| groups[i]).collect();
    let n = keep.len();
    let logit = |row: usize, group: usize| gps.logit(row, group).ok_or(Error::Separated);

    // The comparisons with the other groups are independent. They are gathered
    // in the order of the groups, and the first error in that order is the one
    // returned.
    let others: Vec<usize> = (0..n_groups).filter(|&g| g != spec.focal).collect();
    let compare = |other: usize| -> Result<GroupMatch, Error> {
        let dims: Vec<usize> = (0..n_groups)
            .filter(|&l| l != spec.focal && l != other)
            .collect();
        let cluster = if dims.is_empty() {
            vec![0; n]
        } else {
            let mut points = Vec::with_capacity(n * dims.len());
            for row in 0..n {
                for &l in &dims {
                    points.push(logit(row, l)?);
                }
            }
            let start = farthest_point_start(&points, dims.len(), spec.clusters.min(n));
            kmeans(&points, dims.len(), &start, spec.algorithm, 1000)?.cluster
        };
        let in_pair: Vec<usize> = (0..n)
            .filter(|&i| kept_groups[i] == spec.focal || kept_groups[i] == other)
            .collect();
        let mut scores = Vec::with_capacity(in_pair.len());
        for &i in &in_pair {
            scores.push(logit(i, spec.focal)?);
        }
        let pairs = match_within_clusters(
            &in_pair.iter().map(|&i| kept_ids[i]).collect::<Vec<_>>(),
            &scores,
            &in_pair
                .iter()
                .map(|&i| kept_groups[i] == spec.focal)
                .collect::<Vec<_>>(),
            &in_pair.iter().map(|&i| cluster[i]).collect::<Vec<_>>(),
            spec.caliper,
        )?;
        Ok(GroupMatch {
            group: other,
            cluster,
            outcome: outcome_of(pairs, 0),
        })
    };
    let compared: Vec<Result<GroupMatch, Error>> =
        others.par_iter().map(|&other| compare(other)).collect();
    let mut comparisons = compared.into_iter().collect::<Result<Vec<_>, _>>()?;

    // The focal units matched against every other group.
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for comparison in &comparisons {
        let matched: HashSet<u32> = comparison
            .outcome
            .pairs()
            .iter()
            .map(|pair: &MatchedPair| pair.case_id)
            .collect();
        #[expect(
            clippy::iter_over_hash_type,
            reason = "adding one to each id's count is the same in any order"
        )]
        for id in matched {
            *counts.entry(id).or_default() += 1;
        }
    }
    let matched_focal: Vec<u32> = (0..n)
        .filter(|&i| kept_groups[i] == spec.focal)
        .map(|i| kept_ids[i])
        .filter(|id| counts.get(id) == Some(&comparisons.len()))
        .collect();
    let final_set: HashSet<u32> = matched_focal.iter().copied().collect();
    let focal_total = kept_groups.iter().filter(|&&g| g == spec.focal).count();
    for comparison in &mut comparisons {
        let pairs: Vec<MatchedPair> = comparison
            .outcome
            .pairs()
            .iter()
            .filter(|p| final_set.contains(&p.case_id))
            .copied()
            .collect();
        comparison.outcome = outcome_of(pairs, focal_total);
    }
    Ok(VectorMatchOutcome {
        gps,
        discarded,
        kept: kept_ids,
        comparisons,
        matched_focal,
    })
}

/// An outcome of with-replacement pairs of `focal_total` cases, 1:1.
fn outcome_of(pairs: Vec<MatchedPair>, focal_total: usize) -> PassOutcome {
    let matched: HashSet<u32> = pairs
        .iter()
        .map(|pair: &MatchedPair| pair.case_id)
        .collect();
    let matched_cases = matched.len();
    let diagnostics = MatchDiagnostics {
        realized_estimand: Estimand::Att,
        ..MatchDiagnostics::default()
    };
    PassOutcome {
        unmatched_cases: focal_total.saturating_sub(matched_cases),
        used_controls: 0,
        matched_cases,
        avg_controls_per_case: (matched_cases != 0).then_some(1.0),
        diagnostics,
        pairs,
    }
}

/// The balance of the focal group against each other group on the final
/// cohort.
///
/// For each comparison, the report is the balance of the focal units and the
/// units of the other group inside the common support, with the matching
/// weights of the pairs of the final cohort. A unit outside the cohort has weight 0.
///
/// # Errors
///
/// [`Error`] for a weight that is not valid.
pub fn balance_by_group<R: CovariateRecord>(
    records: &[R],
    groups: &[usize],
    focal: usize,
    outcome: &VectorMatchOutcome,
    options: &BalanceReportOptions,
) -> Result<Vec<(usize, BalanceReport)>, Error> {
    let kept: HashSet<u32> = outcome.kept.iter().copied().collect();
    let focal_records: Vec<&R> = records
        .iter()
        .zip(groups)
        .filter(|(r, g)| **g == focal && kept.contains(&r.id()))
        .map(|(r, _)| r)
        .collect();
    outcome
        .comparisons
        .iter()
        .map(|comparison| {
            let others: Vec<&R> = records
                .iter()
                .zip(groups)
                .filter(|(r, g)| **g == comparison.group && kept.contains(&r.id()))
                .map(|(r, _)| r)
                .collect();
            let weights = BalanceWeights::from_outcome(&comparison.outcome)?;
            balance_summary(&focal_records, &others, &weights, options)
                .map(|summary| summary.report().clone())
                .map(|report| (comparison.group, report))
        })
        .collect()
}
