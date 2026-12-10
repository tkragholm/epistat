//! An event study of two-period contrasts against one fixed baseline event
//! time, each on the units observed at both.
//!
//! For each event time $e$ other than the baseline $b$, the units observed at
//! both $b$ and $e$ form a two-period panel, and a [`TwoPeriod`] estimator,
//! the doubly robust one by default, gives the average effect on the treated
//! at $e$ relative to $b$. The contrasts of the event times come from
//! separate fits on different samples, so their influence functions are
//! summed within cluster and [`FixedBaselineFit::curve`] places them on the
//! union of the clusters, for the window averages and cumulative sums of
//! [`EventCurve`].
//!
//! ```
//! use epistat_did::fixed_baseline::{BaselinePanel, FixedBaseline};
//!
//! // Eight units over event times -1, 0 and 1: four treated whose outcome
//! // rises by 2 from event time 0, four comparators.
//! let (mut unit, mut time, mut treated, mut y) = (vec![], vec![], vec![], vec![]);
//! for u in 0..8_u64 {
//!     for e in -1..=1_i64 {
//!         unit.push(u);
//!         time.push(e);
//!         treated.push(u < 4);
//!         let effect = if u < 4 && e >= 0 { 2.0 } else { 0.0 };
//!         y.push(u as f64 + 0.5 * e as f64 + effect);
//!     }
//! }
//! let data = BaselinePanel::builder(&unit, &time, &treated, &y).build()?;
//! let fit = FixedBaseline::new(-1).fit_data(&data, &[-1, 0, 1])?;
//! let contrast = fit.contrasts()[0].result.as_ref().expect("estimated");
//! assert!((contrast.estimate - 2.0).abs() < 1e-9);
//! assert_eq!(fit.curve()?.map(|c| c.event_times().to_vec()), Some(vec![0, 1]));
//! # Ok::<(), epistat_did::Error>(())
//! ```
//!
//! # Algorithm
//!
//! Let $S_e$ be the units with a row at both $b$ and $e$. Each contributes
//! the change $\Delta Y_i = Y_{ie} - Y_{ib}$, and its treatment, weight,
//! cluster and covariates from its row at $b$. The target is
//!
//! $$
//! \mathrm{ATT}_ b(e) = E[Y_{ie}(1) - Y_{ie}(0) \mid D_i = 1, i \in S_e],
//! $$
//!
//! identified under parallel trends between $b$ and $e$ given the covariates
//! within $S_e$, no anticipation at $b$, and overlap \[1\]. $S_e$ changes with
//! $e$, so the contrasts at different event times refer to different
//! samples; for $e < b$ they are placebo contrasts. Every unit of a
//! comparison shares the event-time clock of its treated unit, so no already
//! treated unit serves as a comparator, which is what biases two-way
//! fixed-effects event studies under staggered timing \[2\] \[3\].
//!
//! An event time with fewer than [`min_treated`](FixedBaseline::min_treated)
//! treated units in $S_e$, or with no comparator, is not estimated. Under
//! [`CovariateScreen::ArmVariation`] the covariates of each $S_e$ are first
//! reduced to those with more than one distinct value overall and within
//! each arm present, and then to those linearly independent of the
//! intercept and of the columns kept before them, in column order, by the
//! weighted Gram matrix of all of $S_e$
//! ([`Pruning::Pooled`](crate::engine::nuisance::Pruning::Pooled)). A
//! subset of a sample can hold a covariate constant that varies in the
//! whole.
//!
//! The standard error is clustered as `did` clusters it, from the influence
//! function of the two-period fit without a finite-cluster factor
//! ([`did_standard_error`](crate::engine::did_standard_error)). Without
//! clusters each unit is its own. The interval is normal at the two-period
//! estimator's level, and the estimator's own standard error, which treats
//! each unit as independent, is kept beside it.
//!
//! [`FixedBaselineFit::curve`] puts the contrasts on one influence function
//! over the union $U$ of their samples, for window averages and sums across
//! event times. The fit at $e$ has
//! $\hat\theta_e - \theta_e \approx \sum_{i \in S_e} \psi_{ie} / n_e$, and
//! its variance is that of $\psi_{ie}$ centred at its mean $\bar\psi_e$ over
//! $S_e$. On $U$, with $n$ units, unit $i$ of $S_e$ has the value
//! $(\psi_{ie} - \bar\psi_e) n / n_e$ and a unit outside $S_e$ the value 0.
//! Each column then has mean zero over $U$, so centring it there changes
//! nothing, and its variance is the contrast's own. A combination of the
//! columns has the variance of the same combination of the centred
//! contrasts, as the cluster sums of each contrast's own centred influence
//! function give it.
//!
//! The event times are fitted in parallel, and every sum runs in a fixed
//! order, so the results do not depend on the number of threads.
//!
//! # References
//!
//! 1. Sant'Anna PHC, Zhao J. Doubly robust difference-in-differences
//!    estimators. J Econom 2020;219(1):101-22.
//!    doi:10.1016/j.jeconom.2020.06.003
//! 2. Callaway B, Sant'Anna PHC. Difference-in-differences with multiple time
//!    periods. J Econom 2021;225(2):200-30.
//!    doi:10.1016/j.jeconom.2020.12.001
//! 3. Goodman-Bacon A. Difference-in-differences with variation in treatment
//!    timing. J Econom 2021;225(2):254-77.
//!    doi:10.1016/j.jeconom.2021.03.014

use std::collections::HashMap;

use epistat_core::{CaseWeights, InputError, Interval, check};
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};
use epistat_linalg::MatRef;
use epistat_stats::sum::lanes;
use rayon::prelude::*;

use crate::error::Error;
use crate::inference::did_clusters::did_standard_error;
use crate::methods::event_curve::EventCurve;
use crate::methods::two_period::nuisance::{Pruning, independent_columns};
use crate::methods::two_period::{TwoPeriod, TwoPeriodData, TwoPeriodEstimator};

/// Which covariates each event time's fit is given.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CovariateScreen {
    /// Every covariate; the two-period estimator drops what it cannot
    /// identify by its own rule.
    #[default]
    All,
    /// Those that vary overall and within each arm of the event time's
    /// sample, then those linearly independent at `tolerance` under the
    /// pooled rule.
    ArmVariation {
        /// The share of a column's weighted sum of squares left after
        /// projection at or below which it is dependent.
        tolerance: f64,
    },
}

epistat_core::spec! {
    /// The event study of two-period contrasts against a fixed baseline
    /// event time, on a [`BaselinePanel`]. See the
    /// [module documentation](self).
    #[derive(Debug, Clone, PartialEq)]
    pub struct FixedBaseline {
        required {
            /// The baseline event time $b$.
            baseline / get_baseline: i64, r _;
        }
        optional {
            /// The two-period estimator of each contrast, whose level sets
            /// the intervals; the doubly robust one by default.
            estimator / get_estimator: TwoPeriod =
                TwoPeriod::new().estimator(TwoPeriodEstimator::DoublyRobust), r _;
            /// The fewest treated units in an event time's sample for it to
            /// be estimated.
            min_treated / get_min_treated: usize = 1, r _;
            /// Which covariates each fit is given.
            screen / get_screen: CovariateScreen = CovariateScreen::All, r _;
        }
    }
}

/// The long panel a [`FixedBaseline`] reads: one row per unit and event
/// time.
#[derive(Debug, Clone, Copy)]
pub struct BaselinePanel<'a> {
    unit: &'a [u64],
    event_time: &'a [i64],
    treated: &'a [bool],
    outcome: &'a [f64],
    weights: Option<&'a [f64]>,
    clusters: Option<&'a [u32]>,
    covariates: Option<MatRef<'a, f64>>,
}

/// The builder of a [`BaselinePanel`].
#[derive(Debug, Clone, Copy)]
#[must_use]
pub struct BaselinePanelBuilder<'a> {
    panel: BaselinePanel<'a>,
}

impl<'a> BaselinePanel<'a> {
    /// The unit, event time, treatment and outcome of each row. Treatment,
    /// weight, cluster and covariates are read from a unit's row at the
    /// baseline.
    pub const fn builder(
        unit: &'a [u64],
        event_time: &'a [i64],
        treated: &'a [bool],
        outcome: &'a [f64],
    ) -> BaselinePanelBuilder<'a> {
        BaselinePanelBuilder {
            panel: BaselinePanel {
                unit,
                event_time,
                treated,
                outcome,
                weights: None,
                clusters: None,
                covariates: None,
            },
        }
    }

    /// The number of rows.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.unit.len()
    }

    /// Whether there are no rows; a built panel always has some.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.unit.is_empty()
    }

    /// The number of covariates.
    #[must_use]
    pub fn n_covariates(&self) -> usize {
        self.covariates.map_or(0, |x| x.ncols())
    }
}

impl<'a> BaselinePanelBuilder<'a> {
    /// Prior weights, one per row.
    pub const fn weights(mut self, weights: CaseWeights<'a>) -> Self {
        self.panel.weights = Some(weights.as_slice());
        self
    }

    /// Cluster codes, one per row. Without them each unit is its own
    /// cluster.
    pub const fn clusters(mut self, clusters: &'a [u32]) -> Self {
        self.panel.clusters = Some(clusters);
        self
    }

    /// Covariates, one row per row, without an intercept.
    pub const fn covariates(mut self, covariates: MatRef<'a, f64>) -> Self {
        self.panel.covariates = Some(covariates);
        self
    }

    /// The validated panel.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for no rows, a column of the wrong length, an
    /// outcome or covariate that is not finite, and a unit with two rows at
    /// one event time.
    pub fn build(self) -> Result<BaselinePanel<'a>, Error> {
        let panel = self.panel;
        let n = panel.unit.len();
        check::non_empty("unit", n)?;
        check::fits_u32("rows of a baseline panel", n)?;
        check::same_length("event_time", n, panel.event_time.len())?;
        check::same_length("treated", n, panel.treated.len())?;
        check::same_length("outcome", n, panel.outcome.len())?;
        check::finite("outcome", panel.outcome)?;
        if let Some(weights) = panel.weights {
            check::same_length("weights", n, weights.len())?;
        }
        if let Some(clusters) = panel.clusters {
            check::same_length("clusters", n, clusters.len())?;
        }
        if let Some(x) = panel.covariates {
            check::same_length("covariates", n, x.nrows())?;
            for j in 0..x.ncols() {
                for i in 0..n {
                    if !x[(i, j)].is_finite() {
                        return Err(InputError::NotFinite {
                            what: "covariates",
                            row: i,
                            column: Some(j),
                        }
                        .into());
                    }
                }
            }
        }
        let mut keys: Vec<(u64, i64, usize)> = (0..n)
            .map(|i| (panel.unit[i], panel.event_time[i], i))
            .collect();
        keys.sort_unstable();
        for pair in keys.windows(2) {
            if (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1) {
                return Err(InputError::DuplicateOf {
                    what: "unit and event time",
                    row: pair[1].2.max(pair[0].2),
                    first: pair[1].2.min(pair[0].2),
                }
                .into());
            }
        }
        Ok(panel)
    }
}

/// One event time's contrast with the baseline, or why there is none.
#[non_exhaustive]
#[derive(Debug)]
pub struct BaselineContrast {
    /// The event time.
    pub event_time: i64,
    /// Treated units observed at the baseline and the event time.
    pub n_treated: usize,
    /// Comparators observed at both.
    pub n_control: usize,
    /// The contrast, or why it was not estimated.
    pub result: Result<Contrast, ContrastSkip>,
}

/// An estimated contrast.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Contrast {
    /// The average effect on the treated at the event time against the
    /// baseline.
    pub estimate: f64,
    /// Its standard error, clustered, `None` with fewer than two clusters.
    pub se: Option<f64>,
    /// The normal interval of the clustered standard error.
    pub interval: Option<Interval>,
    /// The two-period estimator's own standard error, each unit independent.
    pub se_unclustered: Option<f64>,
    /// The number of clusters in the sample.
    pub n_clusters: usize,
    /// The two-period fit's influence function, one column, keyed by the
    /// position of each unit of the sample among the panel's distinct units
    /// in increasing order.
    pub influence: Influence,
    /// The covariates the fit was given, as column positions of the panel's.
    pub covariates: Vec<usize>,
    /// Design columns the two-period estimator dropped of those.
    pub columns_dropped: usize,
    /// The sum of the sample's weights.
    pub total_weight: f64,
}

/// Why a contrast was not estimated.
#[non_exhaustive]
#[derive(Debug)]
pub enum ContrastSkip {
    /// Fewer treated units than the minimum, or no comparator.
    TooFew,
    /// The two-period fit or its clustering failed.
    Failed(Error),
}

/// The contrasts of a [`FixedBaseline`].
#[non_exhaustive]
#[derive(Debug)]
pub struct FixedBaselineFit {
    baseline: i64,
    contrasts: Vec<BaselineContrast>,
    /// The cluster of each unit with a baseline row, keyed as the
    /// contrasts' influence functions; `None` without clusters.
    clusters: Option<Clusters>,
}

impl FixedBaselineFit {
    /// The baseline event time.
    #[must_use]
    pub const fn baseline(&self) -> i64 {
        self.baseline
    }

    /// One contrast per event time asked for other than the baseline, in
    /// increasing event time.
    #[must_use]
    pub fn contrasts(&self) -> &[BaselineContrast] {
        &self.contrasts
    }

    /// The estimated contrasts as one curve over the union of their units,
    /// clustered as the panel is, `None` when none was estimated. See the
    /// [module documentation](self).
    ///
    /// # Errors
    ///
    /// As [`EventCurve::new`].
    pub fn curve(&self) -> Result<Option<EventCurve>, Error> {
        let estimated: Vec<(&BaselineContrast, &Contrast)> = self
            .contrasts
            .iter()
            .filter_map(|contrast| Some((contrast, contrast.result.as_ref().ok()?)))
            .collect();
        if estimated.is_empty() {
            return Ok(None);
        }
        let mut union: Vec<u32> = estimated
            .iter()
            .flat_map(|(_, fitted)| fitted.influence.keys().iter().copied())
            .collect();
        union.sort_unstable();
        union.dedup();
        let n = union.len();
        let mut values = vec![0.0; n * estimated.len()];
        for (j, (_, fitted)) in estimated.iter().enumerate() {
            let own = fitted.influence.column(0);
            let n_e = fitted.influence.n_units() as f64;
            let mean = lanes::sum(own) / n_e;
            let scale = n as f64 / n_e;
            let column = &mut values[j * n..(j + 1) * n];
            for (key, value) in fitted.influence.keys().iter().zip(own) {
                // Every key is in the union.
                let at = union.binary_search(key).unwrap_or(0);
                column[at] = (value - mean) * scale;
            }
        }
        let influence = Influence::from_values(
            values,
            Keys::Units(union),
            estimated.len(),
            InfluenceScale::PerUnit,
            ClusterRule::NoSmallSample,
        )?;
        EventCurve::new(
            estimated.iter().map(|(c, _)| c.event_time).collect(),
            estimated.iter().map(|(_, f)| f.estimate).collect(),
            estimated.iter().map(|(c, _)| c.n_treated as u64).collect(),
            influence,
            self.clusters.clone(),
        )
        .map(Some)
    }
}

/// The covariates of `x` with more than one distinct value overall and
/// within each arm present among `treated`, in column order. A value is
/// told apart by its bits, with -0 read as 0.
///
/// # Errors
///
/// [`Error::Input`] when `x` does not have one row per entry of `treated`.
pub fn varying_in_each_arm(treated: &[bool], x: MatRef<'_, f64>) -> Result<Vec<usize>, Error> {
    check::same_length("covariates", treated.len(), x.nrows())?;
    let distinct = |rows: &mut dyn Iterator<Item = usize>, j: usize| {
        let mut bits: Vec<u64> = rows.map(|i| (x[(i, j)] + 0.0).to_bits()).collect();
        bits.sort_unstable();
        bits.dedup();
        bits.len()
    };
    let arms: Vec<bool> = [false, true]
        .into_iter()
        .filter(|arm| treated.contains(arm))
        .collect();
    Ok((0..x.ncols())
        .filter(|&j| {
            distinct(&mut (0..treated.len()), j) > 1
                && arms.iter().all(|&arm| {
                    distinct(&mut (0..treated.len()).filter(|&i| treated[i] == arm), j) > 1
                })
        })
        .collect())
}

/// One event time's two-period sample.
struct Sample {
    treated: Vec<bool>,
    change: Vec<f64>,
    weight: Vec<f64>,
    cluster: Vec<u32>,
    /// The unit's position among the panel's distinct units.
    key: Vec<u32>,
    /// The baseline rows, in the panel's order.
    rows: Vec<usize>,
}

impl FixedBaseline {
    /// The contrast of each of `event_times` other than the baseline with
    /// the baseline. Event times are sorted and repeats ignored.
    ///
    /// # Errors
    ///
    /// None for the data, which the panel's builder has checked; an event
    /// time that cannot be estimated is a [`ContrastSkip`].
    pub fn fit_data(
        &self,
        data: &BaselinePanel<'_>,
        event_times: &[i64],
    ) -> Result<FixedBaselineFit, Error> {
        let mut times: Vec<i64> = event_times
            .iter()
            .copied()
            .filter(|&e| e != self.baseline)
            .collect();
        times.sort_unstable();
        times.dedup();

        let baseline_rows: Vec<usize> = (0..data.len())
            .filter(|&i| data.event_time[i] == self.baseline)
            .collect();
        let row_of: HashMap<(u64, i64), usize> = (0..data.len())
            .map(|i| ((data.unit[i], data.event_time[i]), i))
            .collect();
        let key_of = unit_keys(data);
        let cluster_of = data
            .clusters
            .map_or_else(|| key_of.clone(), <[u32]>::to_vec);
        let clusters = match data.clusters {
            Some(_) if !baseline_rows.is_empty() => {
                let keys: Vec<u32> = baseline_rows.iter().map(|&i| key_of[i]).collect();
                let codes: Vec<u32> = baseline_rows.iter().map(|&i| cluster_of[i]).collect();
                Some(Clusters::per_unit(&keys, &codes)?)
            }
            _ => None,
        };

        let contrasts = times
            .par_iter()
            .map(|&event_time| {
                let sample = sample(
                    data,
                    &baseline_rows,
                    &row_of,
                    (&key_of, &cluster_of),
                    event_time,
                );
                let n_treated = sample.treated.iter().filter(|&&t| t).count();
                let n_control = sample.treated.len() - n_treated;
                let result = if n_treated < self.min_treated || n_control == 0 {
                    Err(ContrastSkip::TooFew)
                } else {
                    self.contrast(data, &sample).map_err(ContrastSkip::Failed)
                };
                BaselineContrast {
                    event_time,
                    n_treated,
                    n_control,
                    result,
                }
            })
            .collect();
        Ok(FixedBaselineFit {
            baseline: self.baseline,
            contrasts,
            clusters,
        })
    }

    /// The covariates of the sample, column-major, and their positions.
    fn covariates(
        &self,
        data: &BaselinePanel<'_>,
        sample: &Sample,
    ) -> Result<(Vec<f64>, Vec<usize>), Error> {
        let Some(x) = data.covariates else {
            return Ok((Vec::new(), Vec::new()));
        };
        let gather = |columns: &[usize]| -> Vec<f64> {
            columns
                .iter()
                .flat_map(|&j| sample.rows.iter().map(move |&i| x[(i, j)]))
                .collect()
        };
        let all: Vec<usize> = (0..x.ncols()).collect();
        let CovariateScreen::ArmVariation { tolerance } = self.screen else {
            return Ok((gather(&all), all));
        };
        let n = sample.rows.len();
        let flat = gather(&all);
        let varying = varying_in_each_arm(
            &sample.treated,
            MatRef::from_column_major_slice(&flat, n, all.len()),
        )?;
        if varying.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let candidates = gather(&varying);
        let data = TwoPeriodData::panel(&sample.treated, &sample.change)
            .weights(CaseWeights::new(&sample.weight)?)
            .covariates(MatRef::from_column_major_slice(
                &candidates,
                n,
                varying.len(),
            ))
            .build()?;
        let kept = independent_columns(&data, Pruning::Pooled, tolerance)?;
        let chosen: Vec<usize> = varying
            .iter()
            .zip(kept.iter().skip(1))
            .filter(|&(_, &keep)| keep)
            .map(|(&j, _)| j)
            .collect();
        Ok((gather(&chosen), chosen))
    }

    /// The two-period fit of one sample, clustered.
    fn contrast(&self, data: &BaselinePanel<'_>, sample: &Sample) -> Result<Contrast, Error> {
        let n = sample.rows.len();
        let (flat, covariates) = self.covariates(data, sample)?;
        let mut two_period = TwoPeriodData::panel(&sample.treated, &sample.change)
            .weights(CaseWeights::new(&sample.weight)?);
        if !covariates.is_empty() {
            two_period =
                two_period.covariates(MatRef::from_column_major_slice(&flat, n, covariates.len()));
        }
        let fitted = self
            .estimator
            .fit_data(&two_period.build()?)
            .map_err(epistat_core::FitError::into_error)?;
        let estimate = fitted.effect().estimate;
        let psi = fitted.influence().column(0);
        let clusters = Clusters::from_labels_first_seen(&sample.cluster)?;
        let se = did_standard_error(psi, &clusters)?;
        let interval = se
            .map(|se| {
                epistat_inference::interval::try_normal(estimate, se, *self.estimator.get_level())
            })
            .transpose()?;
        let influence = Influence::from_values(
            psi.to_vec(),
            Keys::Units(sample.key.clone()),
            1,
            InfluenceScale::PerUnit,
            fitted.influence().rule(),
        )?;
        Ok(Contrast {
            estimate,
            se,
            interval,
            se_unclustered: fitted.effect().se,
            n_clusters: clusters.count(),
            influence,
            covariates,
            columns_dropped: fitted.columns_dropped(),
            total_weight: fitted.total_weight(),
        })
    }
}

/// The position of each row's unit among the panel's distinct units in
/// increasing order.
fn unit_keys(data: &BaselinePanel<'_>) -> Vec<u32> {
    let mut units = data.unit.to_vec();
    units.sort_unstable();
    units.dedup();
    data.unit
        .iter()
        // A built panel has at most u32::MAX rows, so at most as many units.
        .map(|unit| u32::try_from(units.binary_search(unit).unwrap_or(0)).unwrap_or(u32::MAX))
        .collect()
}

/// The units observed at the baseline and at `event_time`, in the order
/// of their baseline rows.
fn sample(
    data: &BaselinePanel<'_>,
    baseline_rows: &[usize],
    row_of: &HashMap<(u64, i64), usize>,
    (key_of, cluster_of): (&[u32], &[u32]),
    event_time: i64,
) -> Sample {
    let mut sample = Sample {
        treated: Vec::new(),
        change: Vec::new(),
        weight: Vec::new(),
        cluster: Vec::new(),
        key: Vec::new(),
        rows: Vec::new(),
    };
    for &row in baseline_rows {
        let Some(&later) = row_of.get(&(data.unit[row], event_time)) else {
            continue;
        };
        sample.treated.push(data.treated[row]);
        sample.change.push(data.outcome[later] - data.outcome[row]);
        sample.weight.push(data.weights.map_or(1.0, |w| w[row]));
        sample.cluster.push(cluster_of[row]);
        sample.key.push(key_of[row]);
        sample.rows.push(row);
    }
    sample
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A contrast whose influence function, on the units `keys`, is `psi`.
    fn contrast(event_time: i64, keys: Vec<u32>, psi: Vec<f64>) -> BaselineContrast {
        let influence = Influence::from_values(
            psi,
            Keys::Units(keys),
            1,
            InfluenceScale::PerUnit,
            ClusterRule::NoSmallSample,
        )
        .expect("influence");
        BaselineContrast {
            event_time,
            n_treated: 1,
            n_control: 1,
            result: Ok(Contrast {
                estimate: 0.0,
                se: None,
                interval: None,
                se_unclustered: None,
                n_clusters: 0,
                influence,
                covariates: Vec::new(),
                columns_dropped: 0,
                total_weight: 0.0,
            }),
        }
    }

    /// An influence function whose mean is not zero, as a fit stopped at its
    /// tolerance leaves it, is centred in its own sample: with the units 0,
    /// 1 and 2 in one sample and 1 to 4 in the other, the standard errors are
    /// those of each sample alone, $\sqrt{14} / 3$ and $\sqrt{2} / 4$.
    #[test]
    fn each_contrast_is_centred_in_its_own_sample() {
        let fit = FixedBaselineFit {
            baseline: -1,
            contrasts: vec![
                contrast(0, vec![0, 1, 2], vec![1.0, 2.0, 6.0]),
                contrast(1, vec![1, 2, 3, 4], vec![0.0, 1.0, 1.0, 2.0]),
            ],
            clusters: None,
        };
        let curve = fit.curve().expect("curve").expect("estimated");
        let se: Vec<f64> = curve
            .standard_errors()
            .expect("standard errors")
            .into_iter()
            .map(|se| se.expect("se"))
            .collect();
        let want = [14.0_f64.sqrt() / 3.0, 2.0_f64.sqrt() / 4.0];
        for (got, want) in se.iter().zip(want) {
            assert!(
                (got - want).abs() <= 4.0 * f64::EPSILON * want,
                "{got} against {want}"
            );
        }
    }
}
