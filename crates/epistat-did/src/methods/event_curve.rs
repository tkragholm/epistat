//! Weighted sums of an event-study curve: window averages with simultaneous
//! bands, cumulative sums over a horizon, and the covariance of the curve.
//!
//! An [`EventCurve`] is a set of event-time estimates with their joint
//! influence function, an [`Influence`] with one column per event time, the
//! number of treated units behind each, and the clusters its standard errors
//! are clustered on. The estimates may come from separate fits on different
//! samples, such as the contrasts of
//! [`FixedBaseline`](crate::fixed_baseline::FixedBaseline), which
//! [`FixedBaselineFit::curve`](crate::fixed_baseline::FixedBaselineFit::curve)
//! places on the union of their units. For the dynamic summary of one
//! [`AttGtFit`](crate::AttGtFit), [`Aggte::combine`](crate::Aggte::combine)
//! gives a weighted sum of its points directly.
//!
//! ```
//! use epistat_core::{Bootstrap, Level, Seed};
//! use epistat_did::Influence;
//! use epistat_did::event_curve::{EventCurve, Window};
//! use epistat_inference::{ClusterRule, InfluenceScale, Keys};
//!
//! // Two event times over four units, column after column.
//! let influence = Influence::from_values(
//!     vec![2.0, -2.0, 2.0, -2.0, 1.0, 1.0, -1.0, -1.0],
//!     Keys::Units(vec![0, 1, 2, 3]),
//!     2,
//!     InfluenceScale::PerUnit,
//!     ClusterRule::NoSmallSample,
//! )?;
//! let curve = EventCurve::new(vec![0, 1], vec![-1.0, -3.0], vec![1, 3], influence, None)?;
//! assert_eq!(curve.standard_errors()?, [Some(1.0), Some(0.5)]);
//! let windows = curve.windows(
//!     &[Window::new(0, 1)],
//!     Level::P95,
//!     Bootstrap::new(200, Seed(7)),
//! )?;
//! // Weights 1/4 and 3/4.
//! assert_eq!(windows.averages()[0].estimate, -2.5);
//! assert_eq!(curve.cumulative(1)?.map(|sum| sum.estimate), Some(-4.0));
//! # Ok::<(), epistat_did::Error>(())
//! ```
//!
//! # Algorithm
//!
//! Let $\hat\theta_e$ be the estimate at event time $e$, $n_e$ the number of
//! treated units behind it, and $\psi_{ie}$ the influence of unit $i$ on it,
//! so that $\hat\theta_e - \theta_e \approx \sum_i \psi_{ie} / n$ over the
//! curve's $n$ units. Every quantity here is a linear combination
//! $\sum_e a_e \hat\theta_e$ with fixed weights, whose influence function is
//! $\sum_e a_e \psi_{ie}$ ([`Influence::combine`]) and whose variance is the
//! cluster-robust variance of that function ([`Influence::variance`]) \[2\],
//! under the curve's own [`ClusterRule`](epistat_inference::ClusterRule).
//! The event times share units and clusters, so this is not a combination of
//! their standard errors.
//!
//! - The covariance of the curve is the variance of all its columns.
//! - A window $W$ of event times averages them with treated-count weights,
//!   $a_e = n_e / N_W$ with $N_W$ the treated count summed over the event
//!   times of $W$, the weighting of the event-time summary of Callaway and
//!   Sant'Anna \[1\]. A window without an event time of the curve, or whose
//!   treated count is zero, has no average.
//! - The cumulative sum to a horizon $H$ has $a_e = 1$ for $e = 0, \dots, H$
//!   and needs an estimate at every one of them. It describes one population
//!   only when every term rests on the same units, as on a panel balanced
//!   through $H$.
//!
//! Pointwise intervals of a window are its estimate plus and minus the
//! normal quantile times its standard error. Simultaneous bands over the
//! windows are those of `did::mboot` \[1\] \[3\], as
//! [`multiplier_bands`] computes them for the summaries of
//! [`AttGt`](crate::AttGt): one Rademacher multiplier per cluster shared
//! across windows, each window's draws scaled by their interquartile range
//! over the normal one, and the critical value $c$ the quantile, at the
//! level, of the largest absolute standardised draw. The band of a window is
//! its estimate plus and minus $c$ times its bootstrap standard error. A
//! window whose draws are degenerate has no band.
//!
//! # References
//!
//! 1. Callaway B, Sant'Anna PHC. Difference-in-differences with multiple time
//!    periods. J Econom 2021;225(2):200-30.
//!    doi:10.1016/j.jeconom.2020.12.001
//! 2. Cameron AC, Miller DL. A practitioner's guide to cluster-robust
//!    inference. J Hum Resour 2015;50(2):317-72. doi:10.3368/jhr.50.2.317
//! 3. Montiel Olea JL, Plagborg-Møller M. Simultaneous confidence bands:
//!    theory, implementation, and an application to SVARs. J Appl Econom
//!    2019;34(1):1-17. doi:10.1002/jae.2656

use epistat_core::{Bootstrap, Covariance, InputError, Interval, Level, check};
use epistat_inference::simultaneous::multiplier_bands;
use epistat_inference::{Clusters, Influence};
use epistat_linalg::MatRef;
use epistat_stats::sum::exact;

use crate::error::Error;

/// The estimates of one event-study curve with their joint influence
/// function.
#[derive(Debug, Clone, PartialEq)]
pub struct EventCurve {
    event_times: Vec<i64>,
    estimates: Vec<f64>,
    treated: Vec<u64>,
    influence: Influence,
    /// One cluster per key of `influence`, or `None` for each unit its own.
    clusters: Option<Clusters>,
}

/// The event times in an inclusive range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// The first event time.
    pub first: i64,
    /// The last event time.
    pub last: i64,
}

impl Window {
    /// The event times from `first` to `last`, both included.
    #[must_use]
    pub const fn new(first: i64, last: i64) -> Self {
        Self { first, last }
    }
}

/// One window's average.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowAverage {
    /// The window's position in the list given.
    pub window: usize,
    /// The event times averaged are `start..end` of the curve's.
    pub start: usize,
    /// One past the last event time averaged.
    pub end: usize,
    /// The treated-count weighted average.
    pub estimate: f64,
    /// Its cluster-robust standard error, `None` when the variance has none.
    pub se: Option<f64>,
    /// The bootstrap standard error the simultaneous band is a multiple of,
    /// `None` when the window's draws are degenerate.
    pub band_se: Option<f64>,
}

/// The window averages of a curve and the critical value of their bands.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Windows {
    averages: Vec<WindowAverage>,
    critical: Option<f64>,
    level: Level,
}

impl Windows {
    /// One average per window with an event time of the curve and a positive
    /// treated count, in the order the windows were given.
    #[must_use]
    pub fn averages(&self) -> &[WindowAverage] {
        &self.averages
    }

    /// The simultaneous critical value, `None` without averages.
    #[must_use]
    pub const fn critical_value(&self) -> Option<f64> {
        self.critical
    }

    /// The pointwise normal interval of `average` at the windows' level,
    /// `None` without a standard error.
    #[must_use]
    pub fn pointwise(&self, average: &WindowAverage) -> Option<Interval> {
        epistat_inference::interval::try_normal(average.estimate, average.se?, self.level).ok()
    }

    /// The simultaneous band of `average`, `None` when it has none.
    #[must_use]
    pub fn simultaneous(&self, average: &WindowAverage) -> Option<(f64, f64)> {
        let critical = self.critical?;
        let se = average.band_se?;
        Some((
            average.estimate - critical * se,
            average.estimate + critical * se,
        ))
    }
}

/// The sum of a curve's estimates over event times 0 to a horizon.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CumulativeSum {
    /// The last event time summed.
    pub horizon: i64,
    /// The event times summed are `start..end` of the curve's.
    pub start: usize,
    /// One past the last event time summed.
    pub end: usize,
    /// The sum.
    pub estimate: f64,
    /// Its cluster-robust standard error, `None` when the variance has none.
    pub se: Option<f64>,
}

impl EventCurve {
    /// A curve of `event_times`, strictly increasing, with the estimate and
    /// treated count of each and `influence`, whose column $j$ is the
    /// influence function of estimate $j$. `clusters` are looked up by the
    /// influence function's keys when they have keys
    /// ([`Clusters::per_unit`]), and are otherwise one per key in key order;
    /// `None` makes each unit its own cluster.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for no event times, lengths that disagree with each
    /// other or with the influence function's columns, event times that are
    /// not strictly increasing, an estimate that is not finite, and clusters
    /// that do not cover the keys.
    pub fn new(
        event_times: Vec<i64>,
        estimates: Vec<f64>,
        treated: Vec<u64>,
        influence: Influence,
        clusters: Option<Clusters>,
    ) -> Result<Self, Error> {
        let columns = event_times.len();
        check::non_empty("event times", columns)?;
        check::same_length("estimates", columns, estimates.len())?;
        check::same_length("treated", columns, treated.len())?;
        check::same_length("influence columns", columns, influence.n_columns())?;
        check::strictly_sorted_by("event times", &event_times, Ord::cmp)?;
        check::finite("estimates", &estimates)?;
        let clusters = match clusters {
            Some(clusters) if clusters.keys().is_some() => {
                Some(clusters.for_keys(influence.keys())?)
            }
            Some(clusters) => {
                check::same_length("clusters", influence.n_units(), clusters.len())?;
                Some(clusters)
            }
            None => None,
        };
        Ok(Self {
            event_times,
            estimates,
            treated,
            influence,
            clusters,
        })
    }

    /// The event times, strictly increasing.
    #[must_use]
    pub fn event_times(&self) -> &[i64] {
        &self.event_times
    }

    /// The estimate at each event time.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.estimates
    }

    /// The treated units behind each estimate.
    #[must_use]
    pub fn treated(&self) -> &[u64] {
        &self.treated
    }

    /// The influence function, one column per event time.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// The cluster of each key of the influence function, `None` when each
    /// unit is its own.
    #[must_use]
    pub const fn clusters(&self) -> Option<&Clusters> {
        self.clusters.as_ref()
    }

    /// The covariance of the estimates, in event-time order.
    ///
    /// # Errors
    ///
    /// As [`Influence::variance`].
    pub fn covariance(&self) -> Result<Covariance, Error> {
        Ok(self.influence.variance(self.clusters.as_ref())?)
    }

    /// The standard error of each estimate.
    ///
    /// # Errors
    ///
    /// As [`Influence::variance`].
    pub fn standard_errors(&self) -> Result<Vec<Option<f64>>, Error> {
        Ok(self.covariance()?.standard_errors())
    }

    /// The positions `start..end` of the event times in `first..=last`.
    fn span(&self, first: i64, last: i64) -> (usize, usize) {
        let start = self.event_times.partition_point(|&t| t < first);
        let end = self.event_times.partition_point(|&t| t <= last);
        (start, end.max(start))
    }

    /// The estimate and influence function of the combination with weights
    /// `weights` on the event times `start..end`.
    fn combination(
        &self,
        start: usize,
        end: usize,
        weights: &[f64],
    ) -> Result<(f64, Influence), Error> {
        let mut all = vec![0.0; self.event_times.len()];
        all[start..end].copy_from_slice(weights);
        let estimate = exact(
            weights
                .iter()
                .zip(&self.estimates[start..end])
                .map(|(weight, value)| weight * value),
        );
        Ok((estimate, self.influence.combine(&all)?))
    }

    /// The standard error of a one-column influence function.
    fn se(&self, influence: &Influence) -> Result<Option<f64>, Error> {
        Ok(influence
            .variance(self.clusters.as_ref())?
            .standard_errors()[0])
    }

    /// Average the curve over each window with treated-count weights, with
    /// pointwise intervals at `level` and simultaneous bands over the
    /// windows from the multiplier bootstrap `bootstrap`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a window whose first event time is after its
    /// last or a bootstrap without replicates.
    pub fn windows(
        &self,
        windows: &[Window],
        level: Level,
        bootstrap: Bootstrap,
    ) -> Result<Windows, Error> {
        for window in windows {
            if window.first > window.last {
                return Err(InputError::Domain {
                    what: "window",
                    value: window.first as f64,
                    domain: "event times up to the window's last",
                    row: None,
                }
                .into());
            }
        }
        let mut averages = Vec::new();
        let mut columns: Vec<f64> = Vec::new();
        for (index, window) in windows.iter().enumerate() {
            let (start, end) = self.span(window.first, window.last);
            let total: u64 = self.treated[start..end].iter().sum();
            if start == end || total == 0 {
                continue;
            }
            let total = total as f64;
            let weights: Vec<f64> = self.treated[start..end]
                .iter()
                .map(|&n| n as f64 / total)
                .collect();
            let (estimate, combined) = self.combination(start, end, &weights)?;
            averages.push(WindowAverage {
                window: index,
                start,
                end,
                estimate,
                se: self.se(&combined)?,
                band_se: None,
            });
            columns.extend_from_slice(combined.column(0));
        }
        if averages.is_empty() {
            return Ok(Windows {
                averages,
                critical: None,
                level,
            });
        }
        let matrix =
            MatRef::from_column_major_slice(&columns, self.influence.n_units(), averages.len());
        // The bands take the level as an alpha, as for the summaries of
        // `AttGt`.
        let alpha = Level::alpha(level.alpha_value())?;
        let bands = multiplier_bands(matrix, self.clusters.as_ref(), alpha, bootstrap)?;
        for (average, &se) in averages.iter_mut().zip(&bands.se) {
            average.band_se = se;
        }
        Ok(Windows {
            averages,
            critical: Some(bands.critical),
            level,
        })
    }

    /// The sum of the estimates over event times 0 to `horizon`, `None` when
    /// any of them has no estimate.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a negative horizon.
    pub fn cumulative(&self, horizon: i64) -> Result<Option<CumulativeSum>, Error> {
        if horizon < 0 {
            return Err(InputError::Domain {
                what: "horizon",
                value: horizon as f64,
                domain: "[0, inf)",
                row: None,
            }
            .into());
        }
        let (start, end) = self.span(0, horizon);
        if i64::try_from(end - start).ok() != Some(horizon + 1) {
            return Ok(None);
        }
        let (estimate, combined) = self.combination(start, end, &vec![1.0; end - start])?;
        Ok(Some(CumulativeSum {
            horizon,
            start,
            end,
            estimate,
            se: self.se(&combined)?,
        }))
    }
}

// Exact comparisons: the values are sums of a few exactly representable
// numbers.
#[cfg(test)]
mod tests {
    use epistat_core::{Bootstrap, Level, Seed};
    use epistat_inference::{ClusterRule, InfluenceScale, Keys};

    use super::*;

    fn influence(values: Vec<f64>, units: u32) -> Influence {
        let columns = values.len() / units as usize;
        Influence::from_values(
            values,
            Keys::Units((0..units).collect()),
            columns,
            InfluenceScale::PerUnit,
            ClusterRule::NoSmallSample,
        )
        .unwrap()
    }

    /// Two event times over four units.
    fn curve(treated: [u64; 2]) -> EventCurve {
        EventCurve::new(
            vec![0, 1],
            vec![-1.0, -3.0],
            treated.to_vec(),
            influence(vec![2.0, -2.0, 2.0, -2.0, 1.0, 1.0, -1.0, -1.0], 4),
            None,
        )
        .unwrap()
    }

    fn draws() -> Bootstrap {
        Bootstrap::new(50, Seed(7))
    }

    #[test]
    fn the_covariance_diagonal_is_the_squared_standard_errors() {
        let covariance = curve([1, 1]).covariance().unwrap();
        assert_eq!(covariance.get(0, 0), Some(1.0));
        assert_eq!(covariance.get(1, 1), Some(0.25));
        assert_eq!(covariance.get(0, 1), Some(0.0));
        assert_eq!(
            curve([1, 1]).standard_errors().unwrap(),
            [Some(1.0), Some(0.5)]
        );
    }

    #[test]
    fn a_window_is_the_treated_count_weighted_average() {
        let curve = curve([1, 3]);
        let out = curve
            .windows(&[Window::new(0, 1)], Level::P95, draws())
            .unwrap();
        let window = out.averages()[0];
        assert_eq!((window.start, window.end), (0, 2));
        assert_eq!(window.estimate, -0.25 - 2.25);
        // 1/4 of the first column plus 3/4 of the second, over n = 4 units.
        let column = [1.25, 0.25, -0.25, -1.25];
        let variance = column.iter().map(|v| v * v).sum::<f64>() / 16.0;
        assert_eq!(window.se, Some(variance.sqrt()));
        assert!(out.critical_value().is_some_and(f64::is_finite));
        let (low, high) = out.simultaneous(&window).unwrap();
        assert!(low < window.estimate && window.estimate < high);
    }

    #[test]
    fn windows_with_no_event_time_or_no_treated_are_left_out() {
        let out = curve([0, 3])
            .windows(
                &[Window::new(5, 9), Window::new(0, 0), Window::new(1, 1)],
                Level::P95,
                draws(),
            )
            .unwrap();
        assert_eq!(out.averages().len(), 1);
        assert_eq!(out.averages()[0].window, 2);
        let none = curve([1, 1])
            .windows(&[Window::new(5, 9)], Level::P95, draws())
            .unwrap();
        assert!(none.averages().is_empty() && none.critical_value().is_none());
    }

    #[test]
    fn a_window_backwards_is_refused() {
        assert!(
            curve([1, 1])
                .windows(&[Window::new(1, 0)], Level::P95, draws())
                .is_err()
        );
    }

    #[test]
    fn singleton_clusters_are_each_unit_its_own() {
        let clustered = EventCurve::new(
            vec![0, 1],
            vec![-1.0, -3.0],
            vec![1, 3],
            curve([1, 3]).influence().clone(),
            Some(Clusters::from_codes(&[10, 20, 30, 40])),
        )
        .unwrap();
        let windows = [Window::new(0, 0), Window::new(0, 1)];
        assert_eq!(
            clustered
                .windows(&windows, Level::P95, draws())
                .unwrap()
                .averages(),
            curve([1, 3])
                .windows(&windows, Level::P95, draws())
                .unwrap()
                .averages()
        );
    }

    #[test]
    fn clusters_keyed_by_unit_are_looked_up() {
        let keyed = Clusters::per_unit(&[3, 2, 1, 0, 9], &[1, 1, 0, 0, 5]).unwrap();
        let curve = EventCurve::new(
            vec![0, 1],
            vec![-1.0, -3.0],
            vec![1, 3],
            curve([1, 3]).influence().clone(),
            Some(keyed),
        )
        .unwrap();
        // Units 0 and 1 form one cluster and 2 and 3 another: the first
        // column sums to zero within each, the second to 2 and -2.
        let covariance = curve.covariance().unwrap();
        assert_eq!(covariance.get(0, 0), Some(0.0));
        assert_eq!(covariance.get(1, 1), Some(0.5));
    }

    #[test]
    fn a_column_of_zeros_has_no_band_of_its_own() {
        let curve = EventCurve::new(
            vec![0, 1],
            vec![1.0, 2.0],
            vec![1, 1],
            influence(vec![2.0, -2.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0], 4),
            None,
        )
        .unwrap();
        let out = curve
            .windows(
                &[Window::new(0, 0), Window::new(1, 1)],
                Level::P95,
                Bootstrap::new(50, Seed(17_431)),
            )
            .unwrap();
        assert!(out.averages()[0].band_se.is_some());
        assert_eq!(out.averages()[1].band_se, None);
        assert_eq!(out.simultaneous(&out.averages()[1]), None);
    }

    #[test]
    fn the_cumulative_sum_needs_every_year_of_its_horizon() {
        let curve = EventCurve::new(
            vec![0, 1],
            vec![-1.0, -3.0],
            vec![1, 1],
            influence(vec![2.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, -2.0], 4),
            None,
        )
        .unwrap();
        let whole = curve.cumulative(1).unwrap().unwrap();
        assert_eq!(whole.estimate, -4.0);
        assert_eq!(whole.se, Some(1.0));
        assert_eq!(curve.cumulative(2).unwrap(), None);
        assert!(curve.cumulative(-1).is_err());
    }

    #[test]
    fn bad_curves_are_refused() {
        let bad = |times: Vec<i64>, estimates: Vec<f64>| {
            EventCurve::new(
                times,
                estimates,
                vec![1, 1],
                influence(vec![1.0, -1.0, 1.0, -1.0], 2),
                None,
            )
        };
        assert!(bad(vec![1, 0], vec![0.0, 0.0]).is_err());
        assert!(bad(vec![0], vec![0.0]).is_err());
        assert!(bad(vec![0, 1], vec![0.0, f64::NAN]).is_err());
        let short = EventCurve::new(
            vec![0, 1],
            vec![0.0, 0.0],
            vec![1, 1],
            influence(vec![1.0, -1.0, 1.0, -1.0], 2),
            Some(Clusters::from_codes(&[0, 1, 2])),
        );
        assert!(short.is_err());
    }
}
