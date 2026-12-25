//! Aggregation of $\mathrm{ATT}(g,t)$ into the four summaries `did::aggte`
//! produces.
//!
//! [`AttGtFit::aggregate`] forms the summary [`Aggregation::kind`] names,
//! with the weights [`Aggregation::cell_weights`] names.
//!
//! # The weights are estimated, and that shows up in the standard error
//!
//! Under [`CellWeights::Estimated`], `did::aggte`'s, three of the four
//! summaries weight cells by cohort share $p_g = \Pr(G = g)$,
//!
//! $$
//! p_g = \frac{1}{n} \sum_{i=1}^{n} w_i \mathbf{1}(G_i = g),
//! $$
//!
//! which is estimated from the same sample. Treating it as fixed understates
//! the variance: measured against `did` 2.5.1 on `mpdta` at event time 0, the
//! fixed-weight standard error is 0.0114607 and the correct one is 0.0114942.
//! The correction, ported from `did:::wif`, adds to the influence function of
//! a combination $\sum_k a_k \mathrm{ATT}_ k$ with
//! $a_k = p_{g_k} / \sum_l p_{g_l}$
//!
//! $$
//! \begin{aligned}
//! \mathrm{wif}_ {ik} &= \frac{w_i \mathbf{1}(G_i = g_k) - p_{g_k}}{\sum_l p_{g_l}} -
//! p_{g_k} \frac{\sum_l \bigl( w_i \mathbf{1}(G_i = g_l) - p_{g_l} \bigr)}{\bigl( \sum_l p_{g_l} \bigr)^2}, \cr
//! \psi_i &= \sum_k a_k \psi_{ik} + \sum_k \mathrm{wif}_ {ik} \mathrm{ATT}_ k.
//! \end{aligned}
//! $$
//!
//! The group summary averages a cohort's cells with equal weights, which are
//! not estimated, so no correction applies within a cohort; the overall
//! effect weights the cohorts by share and has it. The event-study overall is
//! the mean of the non-negative event times, and the calendar overall the
//! mean of the periods.
//!
//! The fixed weights, [`CellWeights::Equal`], [`CellWeights::TreatedCount`]
//! and [`CellWeights::TotalWeight`], normalise the cells' weights within a
//! key and take them as known. The event-study summary then aggregates every
//! cell of an event time, adding each weighted cell in index order; the
//! cohort, calendar and simple summaries aggregate the post-treatment cells.
//! Only the simple summary has an overall effect.
//!
//! # Standard errors and the bootstrap
//!
//! Every aggregate has an influence function $\psi_i$. Its analytic
//! standard error is $\sqrt{\sum_g s_g^2}$ with $s_g$ the sum of the centred
//! $\psi_i$ in cluster $g$, divided by $n$, as `did` forms it, with each unit
//! its own cluster when the panel has no clusters
//! ([`crate::engine::did_cluster_sums`]). The one exception is the
//! fixed-weight event-study summary without clusters, whose standard error
//! is $\sqrt{n^{-1} \sum_i (\psi_i - \bar\psi)^2 / n}$, the same quantity up
//! to the order of the sums.
//!
//! With [`Aggregation::bootstrap`] the standard errors come from the
//! multiplier bootstrap of `did::mboot`. Replicate $b$ draws a Rademacher
//! weight $v_{gb}$ per cluster (per unit without clusters) and forms
//!
//! $$
//! T_b = \sqrt{G} \thinspace \frac{1}{G} \sum_{g=1}^{G} v_{gb} S_g,
//! $$
//!
//! with $S_g$ the uncentred cluster sum of the influence function and $G$
//! the number of clusters. For each point $j$ of a path, $\sigma_j$ is the
//! interquartile range of its $T_{bj}$ divided by
//! $\Phi^{-1}(0.75) - \Phi^{-1}(0.25)$, and its standard error is
//! $\sigma_j \sqrt{G} / n$. With [`AggteBand::Uniform`] the critical value
//! $c$ is the type 1 quantile at $1 - \alpha$ of
//! $\max_j \lvert T_{bj} \rvert / \sigma_j$ over the points of the path, so
//! the band $\mathrm{ATT}_ j \pm c \thinspace \mathrm{se}_ j$ covers the whole
//! path with probability about $1 - \alpha$. Those intervals are
//! [simultaneous](epistat_core::Coverage::Simultaneous), with the critical
//! value, and their points have no p-value, since a pointwise p-value would
//! contradict a band that holds for the whole path. The overall effect has
//! its own bootstrap on its influence function, from the same seed, and a
//! pointwise interval.
//!
//! The analytic and the bootstrap standard errors differ when the draws are
//! not normal, since the interquartile range ignores the tails: for a cell
//! with few units the bootstrap value can be several per cent above the
//! analytic one. That is a property of `did::mboot`, which this reproduces.
//!
//! # `max_e`, `min_e` and `balance_e`
//!
//! `did::aggte` applies `max_e` to the simple, group and dynamic summaries,
//! `min_e` and `balance_e` to the dynamic one only, and none of them to the
//! calendar one; the fixed weights follow the same rule. See
//! [`Aggregation::max_e`] for the unit in which `max_e` is counted.
//!
//! # References
//!
//! Callaway B, Sant'Anna PHC. Difference-in-differences with multiple time
//! periods. J Econom 2021;225(2):200-30. R package `did` 2.5.1, functions
//! `aggte`, `mboot`, `getSE` and `wif`.

use epistat_core::{Acceptances, Diagnostics};
use std::collections::{BTreeMap, BTreeSet};

use epistat_core::{
    Bootstrap, Covariance, Estimate, EventStudy, InputError, Interval, Level, check,
};
use epistat_inference::simultaneous::multiplier_bands;
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};

use crate::error::Error;
use crate::inference::did_clusters::{did_cluster_sums, standard_error};
use crate::inference::did_variance;
use crate::inference::{estimate_from_parts, finite, normal_interval, z_score_for_confidence};
use crate::methods::event_curve::EventCurve;
use crate::util::usize_to_f64;

use super::bands::by_unit;
use super::{AttGtFit, BasePeriod, aggregation, cell_estimate};
use epistat_stats::sum::{compensated, lanes};

/// Which summary to produce, `aggte(type = ...)`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum AggteType {
    /// One number: every post-treatment cell, `"simple"`.
    Simple,
    /// By event time, then averaged over the non-negative event times,
    /// `"dynamic"`: the event study.
    Dynamic,
    /// By cohort, then averaged over cohorts by share, `"group"`, `aggte`'s
    /// default.
    #[default]
    Group,
    /// By calendar period, then averaged over periods, `"calendar"`.
    Calendar,
}

/// How the cells are weighted within a summary.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum CellWeights {
    /// By cohort share, estimated from the sample's weights, with the
    /// influence of that estimate in the standard error: `did::aggte`.
    #[default]
    Estimated,
    /// Equal weights within a key, taken as known.
    Equal,
    /// By each cell's number of treated units or rows, taken as known.
    TreatedCount,
    /// By each cell's sum of weights, taken as known.
    TotalWeight,
}

/// The intervals of a bootstrapped summary, `aggte`'s `cband`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum AggteBand {
    /// Pointwise intervals, `cband = FALSE`.
    #[default]
    Pointwise,
    /// The uniform band over the path, `cband = TRUE`, R's default and what
    /// it prints. It needs [`Aggregation::bootstrap`]. The critical value
    /// is never below the pointwise normal value. When no finite critical
    /// value exists the intervals stay pointwise and
    /// [`Aggte::uniform_band`] is `false`.
    Uniform,
}

/// How the standard errors and intervals of a summary are formed, from
/// [`Aggregation::bootstrap`] and [`Aggregation::cband`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Inference {
    /// Analytic standard errors from the influence function and pointwise
    /// normal intervals, `bstrap = FALSE`.
    #[default]
    Analytic,
    /// Standard errors from the multiplier bootstrap with `biters`
    /// replicates and pointwise intervals, `bstrap = TRUE, cband = FALSE`.
    Bootstrap(Bootstrap),
    /// The bootstrap standard errors and the uniform band over the path,
    /// `bstrap = TRUE, cband = TRUE`, R's default and what it prints. The
    /// critical value is never below the pointwise normal value. When no
    /// finite critical value exists the intervals stay pointwise and
    /// [`Aggte::uniform_band`] is `false`.
    UniformBand(Bootstrap),
}

impl Inference {
    /// The bootstrap of the two bootstrap variants.
    pub(crate) const fn bootstrap(self) -> Option<Bootstrap> {
        match self {
            Self::Analytic => None,
            Self::Bootstrap(bootstrap) | Self::UniformBand(bootstrap) => Some(bootstrap),
        }
    }
}

epistat_core::spec! {
    /// The aggregation of the group-time cells, `did::aggte`, with its
    /// defaults except that the inference is analytic and pointwise: R
    /// bootstraps and prints a uniform band, which needs a seed, and none is
    /// chosen for the caller. Set
    /// `.bootstrap(Bootstrap::new(1_000, seed)).cband(AggteBand::Uniform)`
    /// for R's printed table. The summary is required:
    /// [`dynamic`](Self::dynamic), [`group`](Self::group),
    /// [`calendar`](Self::calendar) and [`simple`](Self::simple) name it.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct Aggregation {
        required {
            /// Which summary to produce.
            kind / get_kind: AggteType, r "type";
        }
        optional {
            /// How the cells are weighted within the summary.
            cell_weights / get_cell_weights: CellWeights = CellWeights::Estimated, r _;
            /// Pointwise intervals or a uniform band; a uniform band needs
            /// [`bootstrap`](Self::bootstrap).
            cband / get_cband: AggteBand = AggteBand::Pointwise, r "cband";
        }
        maybe {
            /// The multiplier bootstrap of the standard errors, `bstrap =
            /// TRUE` with `biters` replicates; unset, analytic standard
            /// errors from the influence function.
            bootstrap / get_bootstrap: Bootstrap, r "biters";
            /// The confidence level of the intervals; unset, the level of
            /// the fit.
            level / get_level: Level, r "alp";
            /// Restrict the event study to a fixed composition of cohorts,
            /// those observed for at least this many post-treatment periods,
            /// and to event times up to it. Without it the effect at a long
            /// horizon is estimated from other cohorts than the effect at a
            /// short one. Dynamic only, as in `did`.
            balance_e / get_balance_e: i64, r "balance_e";
            /// Drop event times below this inclusive bound, after
            /// `balance_e`. It narrows the overall effect as well as the
            /// path, since the event-study overall is the mean over the
            /// retained non-negative event times. Dynamic only, as in `did`.
            min_e / get_min_e: i64, r "min_e";
            /// Drop event times above this inclusive bound.
            ///
            /// For [`AggteType::Dynamic`] the bound is in the units of the
            /// period. For [`AggteType::Simple`] and [`AggteType::Group`]
            /// only the post-treatment cells at most `max_e` periods after
            /// the cohort's first treated period enter, as `did` 2.5.1
            /// selects them, and the distance is counted in steps of the
            /// sorted list of periods and cohorts that occur in the cells,
            /// where `did` counts in its own period list. The two agree when
            /// the periods are consecutive. Ignored by
            /// [`AggteType::Calendar`], as in `did`.
            max_e / get_max_e: i64, r "max_e";
        }
    }
}

impl Aggregation {
    /// The event study, by event time, `type = "dynamic"`.
    #[must_use]
    pub fn dynamic() -> Self {
        Self::new(AggteType::Dynamic)
    }

    /// The summary by cohort, `type = "group"`.
    #[must_use]
    pub fn group() -> Self {
        Self::new(AggteType::Group)
    }

    /// The summary by calendar period, `type = "calendar"`.
    #[must_use]
    pub fn calendar() -> Self {
        Self::new(AggteType::Calendar)
    }

    /// One number over every post-treatment cell, `type = "simple"`.
    #[must_use]
    pub fn simple() -> Self {
        Self::new(AggteType::Simple)
    }

    /// The options with the level of `fit` where none is set, after
    /// checking the bootstrap.
    fn resolve(&self, fit: &AttGtFit) -> Result<Resolved, Error> {
        let inference = self.inference()?;
        if let Some(bootstrap) = inference.bootstrap()
            && bootstrap.replicates == 0
        {
            return Err(InputError::Domain {
                what: "bootstrap replicates",
                value: 0.0,
                domain: "[1, inf)",
                row: None,
            }
            .into());
        }
        Ok(Resolved {
            aggregation: self.kind,
            cell_weights: self.cell_weights,
            balance_e: self.balance_e,
            min_e: self.min_e,
            max_e: self.max_e,
            level: self.level.unwrap_or(fit.level),
            inference,
        })
    }

    /// The inference that the bootstrap and the band give.
    pub(crate) fn inference(&self) -> Result<Inference, Error> {
        match (self.bootstrap, self.cband) {
            (None, AggteBand::Pointwise) => Ok(Inference::Analytic),
            (None, AggteBand::Uniform) => Err(Error::Unsupported {
                what: "a uniform band without a bootstrap",
            }),
            (Some(bootstrap), AggteBand::Pointwise) => Ok(Inference::Bootstrap(bootstrap)),
            (Some(bootstrap), AggteBand::Uniform) => Ok(Inference::UniformBand(bootstrap)),
        }
    }
}

/// An [`Aggregation`] with its level resolved.
#[derive(Debug, Clone, Copy)]
struct Resolved {
    aggregation: AggteType,
    cell_weights: CellWeights,
    balance_e: Option<i64>,
    min_e: Option<i64>,
    max_e: Option<i64>,
    level: Level,
    inference: Inference,
}

/// The treated and comparison units behind an aggregate, from the counts of
/// its cells. A cohort's cells hold much the same units, so each cohort counts
/// with its largest cell.
///
/// The cohorts' treated units are distinct, and their counts add up. Their
/// comparison units may be shared, so the cells give the number of distinct
/// ones only within bounds.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnitCounts {
    /// The treated units: the largest cell of each cohort, summed over the
    /// cohorts.
    pub treated: usize,
    /// The comparison units when the cohorts share them, as the never treated
    /// are shared: the largest cell of any cohort. No fewer units are behind
    /// the aggregate.
    pub control_shared: usize,
    /// The comparison units when each cohort has its own, as under
    /// [`Comparison::MatchedNeverTreated`](super::Comparison::MatchedNeverTreated):
    /// the largest cell of each cohort, summed over the cohorts.
    pub control_summed: usize,
}

impl UnitCounts {
    /// The counts of the cells `selected`.
    pub(super) fn of(cells: &[Cell], selected: &[usize]) -> Self {
        let mut cohorts = BTreeMap::<i64, (usize, usize)>::new();
        for &c in selected {
            let largest = cohorts.entry(cells[c].group).or_default();
            largest.0 = largest.0.max(cells[c].treated_n);
            largest.1 = largest.1.max(cells[c].control_n);
        }
        let mut counts = Self::default();
        for (treated, control) in cohorts.into_values() {
            counts.treated += treated;
            counts.control_shared = counts.control_shared.max(control);
            counts.control_summed += control;
        }
        counts
    }
}

/// One point of a summary's path.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AggtePoint {
    /// The event time, cohort or period, as the summary has it.
    pub key: i64,
    /// The estimate with its standard error and interval. Under a uniform
    /// band ([`Aggte::uniform_band`]) the interval is simultaneous, with the
    /// band's critical value, and there is no p-value.
    pub estimate: Estimate,
    /// The number of cells that entered it.
    pub n_cells: usize,
    /// The sum of those cells' total weights.
    pub total_weight: f64,
    /// The units behind it.
    pub units: UnitCounts,
}

/// The overall effect of a summary.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AggteOverall {
    /// The estimate with its standard error and pointwise interval.
    pub estimate: Estimate,
    /// The number of cells behind it.
    pub n_cells: usize,
    /// The sum of those cells' total weights.
    pub total_weight: f64,
    /// The units behind it.
    pub units: UnitCounts,
}

/// A summary of $\mathrm{ATT}(g,t)$: its path, its overall effect and their
/// influence
/// function.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Aggte {
    aggregation: AggteType,
    cell_weights: CellWeights,
    points: Vec<AggtePoint>,
    pub(crate) overall: Option<AggteOverall>,
    critical_value: f64,
    uniform_band: bool,
    influence: Influence,
    clusters: Option<Vec<u32>>,
    pub(crate) level: Level,
    anticipation: i64,
    base_period: BasePeriod,
    pub(crate) diagnostics: Diagnostics,
}

impl Aggte {
    /// The summary.
    #[must_use]
    pub const fn aggregation(&self) -> AggteType {
        self.aggregation
    }

    /// How its cells were weighted.
    #[must_use]
    pub const fn cell_weights(&self) -> CellWeights {
        self.cell_weights
    }

    /// The path by event time, cohort or period; empty for
    /// [`AggteType::Simple`].
    #[must_use]
    pub fn points(&self) -> &[AggtePoint] {
        &self.points
    }

    /// The multiplier of a point's standard error in its interval: the
    /// pointwise normal quantile, or the uniform critical value when
    /// [`Aggte::uniform_band`] is set.
    #[must_use]
    pub const fn critical_value(&self) -> f64 {
        self.critical_value
    }

    /// Whether the intervals of the path use a uniform critical value, in
    /// which case they are simultaneous and the points have no p-value.
    #[must_use]
    pub const fn uniform_band(&self) -> bool {
        self.uniform_band
    }
}

impl Aggte {
    /// The overall effect with its standard error and pointwise interval;
    /// `None` for a summary without one, as under fixed weights every
    /// summary but the simple one.
    #[must_use]
    pub fn overall(&self) -> Option<&Estimate> {
        self.overall.as_ref().map(|overall| &overall.estimate)
    }

    /// The overall effect with the number of cells behind it and their
    /// total weight.
    #[must_use]
    pub const fn overall_summary(&self) -> Option<&AggteOverall> {
        self.overall.as_ref()
    }

    /// The influence function of the points, in order, followed by that of
    /// the overall effect when there is one, over the units of the
    /// $\mathrm{ATT}(g,t)$'s influence function.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// The point of the path at `key`.
    #[must_use]
    pub fn point(&self, key: i64) -> Option<&AggtePoint> {
        self.points.iter().find(|point| point.key == key)
    }

    /// The linear combination $\sum_k w_k \theta_k$ of points of the path, each
    /// given by its key and weight, with its standard error from the combined
    /// influence function, clustered as the summary's, and a normal interval
    /// at the summary's level. A window average of event times 2 and 3 is
    /// `combine(&[(2, 0.5), (3, 0.5)])`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for no weights, a weight that is not finite, or a key
    /// the path does not have.
    pub fn combine(&self, weights: &[(i64, f64)]) -> Result<Estimate, Error> {
        epistat_core::check::non_empty("weights", weights.len())?;
        let mut columns = vec![0.0; self.influence.n_columns()];
        let mut estimate = 0.0;
        for &(key, weight) in weights {
            if !weight.is_finite() {
                return Err(InputError::NotFinite {
                    what: "weights",
                    row: 0,
                    column: None,
                }
                .into());
            }
            let index = self
                .points
                .iter()
                .position(|point| point.key == key)
                .ok_or(InputError::Domain {
                    what: "key",
                    value: key as f64,
                    domain: "the keys of the path",
                    row: None,
                })?;
            columns[index] += weight;
            estimate += weight * self.points[index].estimate.estimate;
        }
        let combined = self.influence.combine(&columns)?;
        let se = did_variance(&combined, Some(&self.numbered_clusters()?))
            .and_then(|covariance| covariance.get(0, 0))
            .map_or(f64::NAN, f64::sqrt);
        let ci = normal_interval(estimate, se, self.level.confidence_value());
        Ok(cell_estimate(estimate, se, ci, self.level))
    }

    /// The event study of a dynamic summary under a universal base period:
    /// the points' estimates by event time, their covariance clustered as
    /// `did` clusters it, and the reference period $-1$ minus the anticipation.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for another summary or a varying base period,
    /// and [`Error::Input`] when the path holds the reference period.
    pub fn event_study(&self) -> Result<EventStudy, Error> {
        if self.aggregation != AggteType::Dynamic {
            return Err(Error::Unsupported {
                what: "an event study of a summary other than the dynamic one; aggregate with \
                       `aggregation: AggteType::Dynamic`",
            });
        }
        if self.base_period != BasePeriod::Universal {
            return Err(VARYING_BASE);
        }
        let k = self.points.len();
        let points = self.influence.select(&(0..k).collect::<Vec<_>>())?;
        let covariance = match did_variance(&points, Some(&self.numbered_clusters()?)) {
            Some(covariance) => covariance,
            None => Covariance::new(k, vec![None; k * k])?,
        };
        Ok(EventStudy::new(
            self.points
                .iter()
                .map(|point| point.estimate.estimate)
                .collect(),
            covariance,
            self.points.iter().map(|point| point.key).collect(),
            -1 - self.anticipation,
        )?)
    }

    /// The event curve of a dynamic summary, for the averages, bands and
    /// cumulative sums of [`EventCurve`]: the points with a positive standard
    /// error, each with the treated units behind it. `None` when no point has
    /// one.
    ///
    /// The curve's influence function has one value per cluster, the cluster
    /// sum of [`did_cluster_sums`](crate::engine::did_cluster_sums), so it does not hold on to the units.
    /// Each cluster is a unit of its own there, and the multipliers of a
    /// bootstrap follow the order of the cluster codes.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for another summary.
    pub fn curve(&self) -> Result<Option<EventCurve>, Error> {
        if self.aggregation != AggteType::Dynamic {
            return Err(Error::Unsupported {
                what: "an event curve of a summary other than the dynamic one",
            });
        }
        let kept: Vec<usize> = (0..self.points.len())
            .filter(|&j| self.points[j].estimate.se.is_some_and(|se| se > 0.0))
            .collect();
        if kept.is_empty() {
            return Ok(None);
        }
        let clusters = self.numbered_clusters()?;
        let mut sums = Vec::with_capacity(kept.len() * clusters.count());
        for &j in &kept {
            sums.extend(did_cluster_sums(self.influence.column(j), &clusters)?);
        }
        let count = check::fits_u32("clusters", clusters.count())?;
        let influence = Influence::from_values(
            sums,
            Keys::Units((0..count).collect()),
            kept.len(),
            InfluenceScale::Dfbeta,
            ClusterRule::NoSmallSample,
        )?;
        let points = || kept.iter().map(|&j| &self.points[j]);
        EventCurve::new(
            points().map(|point| point.key).collect(),
            points().map(|point| point.estimate.estimate).collect(),
            points().map(|point| point.units.treated as u64).collect(),
            influence,
            None,
        )
        .map(Some)
    }

    /// The cluster code of each unit of the influence function, when the
    /// fit was clustered.
    pub(crate) fn cluster_codes(&self) -> Option<&[u32]> {
        self.clusters.as_deref()
    }

    fn numbered_clusters(&self) -> Result<Clusters, Error> {
        Ok(match &self.clusters {
            Some(codes) => Clusters::from_codes(codes),
            None => Clusters::singletons(self.influence.n_units())?,
        })
    }
}

/// The refusal of an event study under a varying base period, whose
/// pre-treatment cells are not measured against one reference.
pub(super) const VARYING_BASE: Error = Error::Unsupported {
    what: "an event study under a varying base period, `did`'s default; set \
           `.base_period(BasePeriod::Universal)` on the AttGt specification",
};

/// A fitted cell as the aggregations read it.
#[derive(Debug, Clone, Copy)]
pub(super) struct Cell {
    pub group: i64,
    pub time: i64,
    pub event_time: i64,
    pub att: f64,
    pub treated_n: usize,
    pub control_n: usize,
    pub total_weight: f64,
}

/// One aggregated point before it becomes an [`AggtePoint`]; a standard error
/// or interval end that is not finite is `None`.
#[derive(Debug, Clone)]
pub(super) struct Point {
    pub key: i64,
    pub att: f64,
    pub se: Option<f64>,
    pub interval: (Option<f64>, Option<f64>),
    pub influence: Vec<f64>,
    pub n_cells: usize,
    pub total_weight: f64,
    pub units: UnitCounts,
}

impl Point {
    /// The point at `key` with the normal interval at `confidence_level`,
    /// from the cells `selected`.
    pub(super) fn normal(
        key: i64,
        (att, influence): (f64, Vec<f64>),
        se: f64,
        confidence_level: f64,
        cells: &[Cell],
        selected: &[usize],
    ) -> Self {
        let (lower, upper) = normal_interval(att, se, confidence_level);
        Self {
            key,
            att,
            se: finite(se),
            interval: (finite(lower), finite(upper)),
            influence,
            n_cells: selected.len(),
            total_weight: compensated(selected.iter().map(|&c| cells[c].total_weight)),
            units: UnitCounts::of(cells, selected),
        }
    }

    /// Replaces the standard error, and the interval by
    /// $\mathrm{ATT} \mp c \thinspace \mathrm{se}$ for the critical value $c$.
    fn rescale(&mut self, se: Option<f64>, critical: f64) {
        self.se = se.and_then(finite);
        let margin = self.se.map(|se| critical * se);
        self.interval = (
            margin.and_then(|margin| finite(self.att - margin)),
            margin.and_then(|margin| finite(self.att + margin)),
        );
    }
}

/// A summary before it becomes an [`Aggte`].
struct Summary {
    points: Vec<Point>,
    overall: Option<Point>,
    critical_value: f64,
    uniform_band: bool,
}

/// The per-unit inputs the cohort shares are estimated from, and the share
/// of each cohort of the cells, computed once.
struct Units<'a> {
    groups: &'a [Option<i64>],
    weights: &'a [f64],
    shares: BTreeMap<i64, f64>,
}

impl<'a> Units<'a> {
    /// The units, with the [`cohort_share`] of each cohort of `cells`.
    fn new(groups: &'a [Option<i64>], weights: &'a [f64], cells: &[Cell]) -> Self {
        let mut units = Self {
            groups,
            weights,
            shares: BTreeMap::new(),
        };
        let cohorts: BTreeSet<i64> = cells.iter().map(|cell| cell.group).collect();
        units.shares = cohorts
            .into_iter()
            .map(|group| (group, cohort_share(&units, group)))
            .collect();
        units
    }

    /// The [`cohort_share`] of a cohort of the cells.
    fn share(&self, group: i64) -> f64 {
        self.shares[&group]
    }
}

/// Cohort share $p_g = \sum_i w_i \mathbf{1}(G_i = g) / n$, as `did`
/// computes it.
///
/// The denominator is the full unit count, never-treated included. It cancels
/// out of the normalised weights, but not out of [`weight_influence`], so it
/// has to be the same $n$ in both.
fn cohort_share(units: &Units<'_>, group: i64) -> f64 {
    let n = usize_to_f64(units.groups.len());
    let total = lanes::sum_map2(units.groups, units.weights, |unit_group, weight| {
        if unit_group == Some(group) {
            weight
        } else {
            0.0
        }
    });
    total / n
}

/// The influence function of the estimated weights, ported from `did:::wif`,
/// `n_units x n_cells`, row-major: the row of `unit` is
/// `out[unit * groups.len()..(unit + 1) * groups.len()]`.
fn weight_influence(units: &Units<'_>, groups: &[i64], shares: &[f64]) -> Vec<f64> {
    let share_total: f64 = lanes::sum(shares);
    let n_units = units.groups.len();
    let mut out = Vec::with_capacity(n_units * groups.len());
    for unit in 0..n_units {
        // `if2` needs the row sum of the centred indicators.
        let row_sum = lanes::sum_map2(groups, shares, |group, share| {
            indicator(units, unit, group) - share
        });
        out.extend(groups.iter().zip(shares).map(|(group, share)| {
            let if1 = (indicator(units, unit, *group) - share) / share_total;
            let if2 = row_sum * share / (share_total * share_total);
            if1 - if2
        }));
    }
    out
}

fn indicator(units: &Units<'_>, unit: usize, group: i64) -> f64 {
    if units.groups[unit] == Some(group) {
        units.weights[unit]
    } else {
        0.0
    }
}

/// Combine selected cells with cohort-share weights, correcting for the fact
/// that those weights were estimated.
fn combine_by_share(
    selected: &[usize],
    cells: &[Cell],
    influence: &[&[f64]],
    units: &Units<'_>,
) -> (f64, Vec<f64>) {
    let groups = selected.iter().map(|&c| cells[c].group).collect::<Vec<_>>();
    let shares = groups.iter().map(|&g| units.share(g)).collect::<Vec<_>>();
    let share_total: f64 = lanes::sum(&shares);
    let weights = shares.iter().map(|s| s / share_total).collect::<Vec<_>>();

    let att = lanes::sum_map2(selected, &weights, |c, w| w * cells[c].att);

    let wif = weight_influence(units, &groups, &shares);
    let k = selected.len();
    let combined = (0..units.groups.len())
        .map(|unit| {
            let wif = &wif[unit * k..(unit + 1) * k];
            let weighted = lanes::sum_map2(selected, &weights, |c, w| w * influence[c][unit]);
            let correction = lanes::sum_map2(wif, selected, |w, c| w * cells[c].att);
            weighted + correction
        })
        .collect();

    (att, combined)
}

/// Combine selected cells with equal weights. No correction: $1/k$ is not
/// estimated from the sample.
fn combine_equally(
    selected: &[usize],
    cells: &[Cell],
    influence: &[&[f64]],
    n_units: usize,
) -> (f64, Vec<f64>) {
    let weights = vec![1.0 / usize_to_f64(selected.len()); selected.len()];
    combine_fixed(selected, &weights, cells, influence, n_units)
}

/// Combine selected cells with the given weights, which are taken as known,
/// so the influence function is the weighted sum of the cells' and nothing
/// more.
pub(super) fn combine_fixed(
    selected: &[usize],
    weights: &[f64],
    cells: &[Cell],
    influence: &[&[f64]],
    n_units: usize,
) -> (f64, Vec<f64>) {
    let att = lanes::sum_map2(selected, weights, |c, w| w * cells[c].att);
    let combined = (0..n_units)
        .map(|unit| lanes::sum_map2(selected, weights, |c, w| w * influence[c][unit]))
        .collect();
    (att, combined)
}

/// Average already-aggregated points with equal weights.
fn average_points(points: &[&Point], n_units: usize) -> (f64, Vec<f64>) {
    let weight = 1.0 / usize_to_f64(points.len());
    let att = compensated(points.iter().map(|p| weight * p.att));
    let influence = (0..n_units)
        .map(|unit| compensated(points.iter().map(|p| weight * p.influence[unit])))
        .collect();
    (att, influence)
}

/// The point with its standard error and interval, from the cells
/// `selected` that entered it.
fn finish(
    key: i64,
    (att, influence): (f64, Vec<f64>),
    selected: &[usize],
    cells: &[Cell],
    confidence_level: f64,
    clusters: &Clusters,
) -> Point {
    let se = standard_error(&influence, clusters);
    Point::normal(key, (att, influence), se, confidence_level, cells, selected)
}

/// Position of each period or cohort in the sorted list of those that occur
/// in the cells, which is how `did` measures `max_e` for the simple and group
/// summaries.
fn period_ranks(cells: &[Cell]) -> BTreeMap<i64, i64> {
    let periods = cells
        .iter()
        .flat_map(|cell| [cell.time, cell.group])
        .collect::<BTreeSet<i64>>();
    periods
        .into_iter()
        .enumerate()
        .map(|(rank, period)| (period, i64::try_from(rank).unwrap_or(i64::MAX)))
        .collect()
}

/// The post-treatment cells that `max_e` leaves in the simple and group
/// summaries.
fn post_cells_within(cells: &[Cell], max_e: Option<i64>) -> Vec<usize> {
    let ranks = max_e.map(|_| period_ranks(cells));
    (0..cells.len())
        .filter(|&i| cells[i].time >= cells[i].group)
        .filter(|&i| match (max_e, ranks.as_ref()) {
            (Some(limit), Some(ranks)) => ranks[&cells[i].time] - ranks[&cells[i].group] <= limit,
            _ => true,
        })
        .collect()
}

/// The cells of the event study that `balance_e`, `min_e` and `max_e` leave,
/// by event time.
///
/// `balance_e` keeps only cohorts with at least $b$ post-treatment periods
/// observed, and then shows event times up to $b$. Both halves are needed:
/// without the first the composition still moves, without the second the
/// path runs past where every kept cohort is present. The last period is taken
/// over all cells, since it is the end of the data.
fn dynamic_cells(cells: &[Cell], options: &Resolved) -> BTreeMap<i64, Vec<usize>> {
    let max_time = cells.iter().map(|e| e.time).max().unwrap_or_default();
    let kept_groups = options.balance_e.map(|b| {
        cells
            .iter()
            .map(|e| e.group)
            .filter(|g| max_time - g >= b)
            .collect::<BTreeSet<i64>>()
    });

    let mut buckets = BTreeMap::<i64, Vec<usize>>::new();
    for (index, cell) in cells.iter().enumerate() {
        if kept_groups
            .as_ref()
            .is_some_and(|keep| !keep.contains(&cell.group))
        {
            continue;
        }
        if options.balance_e.is_some_and(|b| cell.event_time > b) {
            continue;
        }
        if options.min_e.is_some_and(|e| cell.event_time < e)
            || options.max_e.is_some_and(|e| cell.event_time > e)
        {
            continue;
        }
        buckets.entry(cell.event_time).or_default().push(index);
    }
    buckets
}

/// The post-treatment cells `post` by the key of the summary.
fn post_buckets(
    cells: &[Cell],
    post: &[usize],
    key: fn(&Cell) -> i64,
) -> BTreeMap<i64, Vec<usize>> {
    let mut buckets = BTreeMap::<i64, Vec<usize>>::new();
    for &index in post {
        buckets.entry(key(&cells[index])).or_default().push(index);
    }
    buckets
}

/// The summary under the estimated cohort shares, `did::aggte`.
#[expect(
    clippy::too_many_lines,
    reason = "the four aggregation types differ in which cells they select and \
              how they weight them; splitting them apart hides the comparison"
)]
fn by_share(
    cells: &[Cell],
    influence: &[&[f64]],
    units: &Units<'_>,
    clusters: &Clusters,
    options: &Resolved,
) -> Result<Summary, Error> {
    let n_units = units.groups.len();
    let confidence_level = options.level.confidence_value();
    let critical_value = z_score_for_confidence(confidence_level);
    let post = post_cells_within(cells, options.max_e);
    let summary = |points, overall| Summary {
        points,
        overall: Some(overall),
        critical_value,
        uniform_band: false,
    };

    match options.aggregation {
        AggteType::Simple => {
            if post.is_empty() {
                return Err(Error::NoPostTreatmentCells);
            }
            let combined = combine_by_share(&post, cells, influence, units);
            let overall = finish(0, combined, &post, cells, confidence_level, clusters);
            Ok(summary(Vec::new(), overall))
        }
        AggteType::Dynamic => {
            let buckets = dynamic_cells(cells, options);
            let points = buckets
                .iter()
                .map(|(&event_time, selected)| {
                    let combined = combine_by_share(selected, cells, influence, units);
                    finish(
                        event_time,
                        combined,
                        selected,
                        cells,
                        confidence_level,
                        clusters,
                    )
                })
                .collect::<Vec<_>>();
            let positive = points.iter().filter(|p| p.key >= 0).collect::<Vec<_>>();
            if positive.is_empty() {
                return Err(Error::NoPostTreatmentCells);
            }
            let behind: Vec<usize> = buckets
                .iter()
                .filter(|(key, _)| **key >= 0)
                .flat_map(|(_, selected)| selected.iter().copied())
                .collect();
            let combined = average_points(&positive, n_units);
            let overall = finish(0, combined, &behind, cells, confidence_level, clusters);
            Ok(summary(points, overall))
        }
        AggteType::Group => {
            if post.is_empty() {
                return Err(Error::NoPostTreatmentCells);
            }
            let buckets = post_buckets(cells, &post, |cell| cell.group);
            // Equal weights WITHIN a cohort: an ATT(g,t) for one cohort is
            // averaged over its own post periods, and 1/k is not estimated.
            let points = buckets
                .iter()
                .map(|(&group, selected)| {
                    let combined = combine_equally(selected, cells, influence, n_units);
                    finish(group, combined, selected, cells, confidence_level, clusters)
                })
                .collect::<Vec<_>>();

            // Cohort shares ACROSS cohorts, so the correction applies here.
            let shares = points
                .iter()
                .map(|point| units.share(point.key))
                .collect::<Vec<_>>();
            let share_total: f64 = lanes::sum(&shares);
            let weights = shares.iter().map(|s| s / share_total).collect::<Vec<_>>();
            let groups = points.iter().map(|point| point.key).collect::<Vec<_>>();
            let atts = points.iter().map(|point| point.att).collect::<Vec<_>>();
            let wif = weight_influence(units, &groups, &shares);

            let overall_att = lanes::dot(&weights, &atts);
            let overall_influence = (0..n_units)
                .map(|unit| {
                    let weighted = compensated(
                        points
                            .iter()
                            .zip(&weights)
                            .map(|(point, w)| w * point.influence[unit]),
                    );
                    let correction =
                        lanes::dot(&wif[unit * atts.len()..(unit + 1) * atts.len()], &atts);
                    weighted + correction
                })
                .collect();
            let overall = finish(
                0,
                (overall_att, overall_influence),
                &post,
                cells,
                confidence_level,
                clusters,
            );
            Ok(summary(points, overall))
        }
        AggteType::Calendar => {
            let post = post_cells_within(cells, None);
            if post.is_empty() {
                return Err(Error::NoPostTreatmentCells);
            }
            let buckets = post_buckets(cells, &post, |cell| cell.time);
            let points = buckets
                .iter()
                .map(|(&time, selected)| {
                    let combined = combine_by_share(selected, cells, influence, units);
                    finish(time, combined, selected, cells, confidence_level, clusters)
                })
                .collect::<Vec<_>>();
            let all = points.iter().collect::<Vec<_>>();
            let combined = average_points(&all, n_units);
            let overall = finish(0, combined, &post, cells, confidence_level, clusters);
            Ok(summary(points, overall))
        }
    }
}

/// The summary under fixed weights.
fn by_fixed_weights(
    cells: &[Cell],
    influence: &[&[f64]],
    clusters: &Clusters,
    has_clusters: bool,
    options: &Resolved,
) -> Result<Summary, Error> {
    let confidence_level = options.level.confidence_value();
    let critical_value = z_score_for_confidence(confidence_level);
    let keyed = |buckets: BTreeMap<i64, Vec<usize>>| {
        aggregation::by_key(
            buckets,
            cells,
            influence,
            options.cell_weights,
            clusters,
            confidence_level,
        )
    };
    let (points, overall) = match options.aggregation {
        AggteType::Dynamic => {
            let selected: Vec<usize> = dynamic_cells(cells, options)
                .into_values()
                .flatten()
                .collect::<BTreeSet<usize>>()
                .into_iter()
                .collect();
            let kept: Vec<Cell> = selected.iter().map(|&c| cells[c]).collect();
            let columns: Vec<&[f64]> = selected.iter().map(|&c| influence[c]).collect();
            let points = aggregation::by_event_time(
                &kept,
                &columns,
                options.cell_weights,
                has_clusters.then_some(clusters),
                confidence_level,
            );
            (points, None)
        }
        AggteType::Simple => {
            let post = post_cells_within(cells, options.max_e);
            if post.is_empty() {
                return Err(Error::NoPostTreatmentCells);
            }
            let overall = keyed(BTreeMap::from([(0, post)])).pop();
            (Vec::new(), overall)
        }
        AggteType::Group => {
            let post = post_cells_within(cells, options.max_e);
            if post.is_empty() {
                return Err(Error::NoPostTreatmentCells);
            }
            (keyed(post_buckets(cells, &post, |cell| cell.group)), None)
        }
        AggteType::Calendar => {
            let post = post_cells_within(cells, None);
            if post.is_empty() {
                return Err(Error::NoPostTreatmentCells);
            }
            (keyed(post_buckets(cells, &post, |cell| cell.time)), None)
        }
    };
    Ok(Summary {
        points,
        overall,
        critical_value,
        uniform_band: false,
    })
}

/// Replaces the analytic standard errors and the pointwise critical value by
/// the bootstrap ones, as `did::aggte` does for `bstrap = TRUE` and
/// `cband = TRUE`.
///
/// The path is bootstrapped as one matrix, so its standard errors and
/// critical value come from the same draws. The overall effect has a separate
/// bootstrap from the same seed, so for a path whose overall effect is a
/// fixed linear combination of its points the draw of the overall effect is
/// that combination of the draws of the points.
fn apply_bootstrap(
    mut summary: Summary,
    clusters: Option<&Clusters>,
    bootstrap: Bootstrap,
    uniform_band: bool,
    confidence_level: f64,
) -> Result<Summary, Error> {
    let alpha = 1.0 - confidence_level;
    let pointwise = z_score_for_confidence(confidence_level);
    let finite = summary
        .points
        .iter()
        .chain(summary.overall.as_ref())
        .all(|point| point.influence.iter().all(|value| value.is_finite()));
    if !finite {
        return Err(Error::NotFinite);
    }
    // An alpha of 0 or 1 is an error of every band call below, as an invalid
    // level is.
    let level = Level::alpha(alpha).map_err(epistat_inference::Error::from);

    if !summary.points.is_empty() {
        let columns = summary
            .points
            .iter()
            .map(|point| point.influence.as_slice())
            .collect::<Vec<_>>();
        let bands = level.clone().and_then(|level| {
            multiplier_bands(by_unit(&columns)?.as_ref(), clusters, level, bootstrap)
        });
        // An error here means that no draw gave a finite studentised maximum,
        // so there are no bootstrap standard errors either.
        let standard_errors = bands.as_ref().ok().map(|bands| bands.se.clone());
        if let (true, Ok(bands)) = (uniform_band, bands.as_ref())
            && bands.critical.is_finite()
            && bands.critical >= pointwise
        {
            summary.critical_value = bands.critical;
            summary.uniform_band = true;
        }
        for (index, point) in summary.points.iter_mut().enumerate() {
            let se = standard_errors.as_ref().and_then(|se| se[index]);
            point.rescale(se, summary.critical_value);
        }
    }

    if let Some(overall) = summary.overall.as_mut() {
        let bands = level.and_then(|level| {
            let influence = by_unit(&[overall.influence.as_slice()])?;
            multiplier_bands(influence.as_ref(), clusters, level, bootstrap)
        });
        overall.rescale(bands.ok().and_then(|bands| bands.se[0]), pointwise);
    }
    Ok(summary)
}

/// [`AttGtFit::aggregate`].
pub(super) fn aggregate(fit: &AttGtFit, options: &Aggregation) -> Result<Aggte, Error> {
    let influence = fit.kept_influence()?;
    let options = &options.resolve(fit)?;
    let inference = options.inference;
    let cells: Vec<Cell> = fit
        .estimated()
        .map(|(cell, estimate)| Cell {
            group: cell.group,
            time: cell.time,
            event_time: cell.event_time,
            att: estimate.estimate,
            treated_n: cell.n_treated,
            control_n: cell.n_control,
            total_weight: cell.total_weight,
        })
        .collect();
    let columns: Vec<&[f64]> = (0..influence.n_columns())
        .map(|j| influence.column(j))
        .collect();
    let units = Units::new(&fit.sample.groups, &fit.sample.weights, &cells);
    let codes = fit.clusters.as_deref();
    let clusters = match codes {
        Some(codes) => Clusters::from_codes(codes),
        None => Clusters::singletons(units.groups.len())?,
    };

    let summary = match options.cell_weights {
        CellWeights::Estimated => by_share(&cells, &columns, &units, &clusters, options)?,
        _ => by_fixed_weights(&cells, &columns, &clusters, codes.is_some(), options)?,
    };
    let confidence_level = options.level.confidence_value();
    let summary = match inference.bootstrap() {
        None => summary,
        Some(bootstrap) => {
            let bootstrap_clusters = codes.map(Clusters::from_codes);
            apply_bootstrap(
                summary,
                bootstrap_clusters.as_ref(),
                bootstrap,
                matches!(inference, Inference::UniformBand(_)),
                confidence_level,
            )?
        }
    };
    into_aggte(fit, options, &summary, influence)
}

/// The public summary, with the points' and the overall effect's influence
/// functions in one [`Influence`].
fn into_aggte(
    fit: &AttGtFit,
    options: &Resolved,
    summary: &Summary,
    cells_influence: &Influence,
) -> Result<Aggte, Error> {
    let level = options.level;
    let estimate = |point: &Point| estimate_from_parts(point.att, point.se, point.interval, level);
    // A uniform band covers the whole path, so its intervals are simultaneous
    // and a pointwise p-value would contradict them.
    let path_estimate = |point: &Point| -> Result<Estimate, Error> {
        let pointwise = estimate(point);
        if !summary.uniform_band {
            return Ok(pointwise);
        }
        let interval = Interval::simultaneous(
            pointwise.lower(),
            pointwise.upper(),
            level,
            summary.critical_value,
        )?;
        Ok(pointwise.with_interval(Some(interval)).with_p_value(None))
    };
    let points: Vec<AggtePoint> = summary
        .points
        .iter()
        .map(|point| {
            Ok(AggtePoint {
                key: point.key,
                estimate: path_estimate(point)?,
                n_cells: point.n_cells,
                total_weight: point.total_weight,
                units: point.units,
            })
        })
        .collect::<Result<_, Error>>()?;
    let overall = summary.overall.as_ref().map(|point| AggteOverall {
        estimate: estimate(point),
        n_cells: point.n_cells,
        total_weight: point.total_weight,
        units: point.units,
    });
    let n_columns = summary.points.len() + usize::from(summary.overall.is_some());
    // Only a fixed-weight event study whose restrictions keep no cell gets here
    // without a point.
    if n_columns == 0 {
        return Err(Error::NoPostTreatmentCells);
    }
    let mut values = Vec::with_capacity(n_columns * cells_influence.n_units());
    for point in summary.points.iter().chain(summary.overall.as_ref()) {
        values.extend_from_slice(&point.influence);
    }
    let influence = cells_influence
        .with_values(values, n_columns, ClusterRule::NoSmallSample)
        .map_err(|_| Error::NotFinite)?;
    Ok(Aggte {
        diagnostics: Diagnostics::new(Acceptances::none()),
        aggregation: options.aggregation,
        cell_weights: options.cell_weights,
        points,
        overall,
        critical_value: summary.critical_value,
        uniform_band: summary.uniform_band,
        influence,
        clusters: fit.clusters.clone(),
        level,
        anticipation: fit.anticipation,
        base_period: fit.base_period,
    })
}
