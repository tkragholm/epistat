//! The cumulative incidence of two arms of a table and their difference, over
//! windows of its rows, by column name, with clustered bootstrap intervals.
//!
//! [`ArmIncidence`] is to a time and a cause what
//! [`ArmContrast`](epistat_inference::bootstrap::arms::ArmContrast) is to an
//! outcome: it takes the same [`Windows`], and returns one row per window and
//! horizon with each arm's incidence, the difference, its interval and the
//! rows and events behind it.
//!
//! ```
//! use epistat_core::{Bootstrap, Estimator, Seed, Table};
//! use epistat_survival::{ArmIncidence, Surv};
//!
//! let table = Table::builder()
//!     .col("ill", &[true, true, true, false, false, false][..])
//!     .col("family", &["a", "b", "c", "d", "e", "f"][..])
//!     .col("age", &[2.0, 4.0, 6.0, 3.0, 6.0, 6.0][..])
//!     .col("event", &[1, 1, 0, 1, 0, 0][..])
//!     .build()?;
//! let fit = ArmIncidence::new(Surv::right("age", "event"), [2.0, 5.0])
//!     .treated("ill")
//!     .cluster("family")
//!     .bootstrap(Bootstrap::new(200, Seed(7)))
//!     .fit(&table)?;
//! let at_five = &fit.rows()[1];
//! assert_eq!(at_five.arms[0].events, 2);
//! assert!((at_five.arms[0].incidence.point().unwrap() - 2.0 / 3.0).abs() < 1e-15);
//! assert_eq!(at_five.difference.draws().len(), 200);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Algorithm
//!
//! In arm $a$ of a window, with $d_{aj}(t)$ the weight of the rows with cause
//! $j$ at $t$ and $n_a(t)$ the weight at risk just before it, the incidence of
//! cause $k$ is the Aalen-Johansen estimate \[1\]
//!
//! $$
//! F_{ak}(t) = \sum_{u \le t} S_a(u^-) \frac{d_{ak}(u)}{n_a(u)},
//! \qquad S_a(t) = \prod_{u \le t} \left(1 - \frac{\sum_j d_{aj}(u)}{n_a(u)}\right),
//! $$
//!
//! read at the last step at or before the horizon. An arm whose last exit is
//! a censoring is observed up to that time, and one whose last exit is an
//! event without limit. Past the smaller of the two arms' limits, and in a
//! window where an arm has no row or no row has the cause, the incidences and
//! their difference are undefined.
//!
//! Each replicate multiplies the weights by Dirichlet weights over the
//! clusters \[2\] and gives every horizon of a window; see [`Draw`] for which
//! windows share them. The interval is the percentile interval of the
//! difference, by linear interpolation.
//!
//! # References
//!
//! 1. Aalen OO, Johansen S. An empirical transition matrix for
//!    non-homogeneous Markov chains based on censored observations. Scand J
//!    Stat. 1978;5(3):141-50.
//! 2. Rubin DB. The Bayesian bootstrap. Ann Stat. 1981;9(1):130-4.

use core::fmt;

use epistat_core::role::{Role, Weights};
use epistat_core::{
    Bootstrap, CodeOrder, Diagnostics, Estimator, FitError, Fitted, Glance, Horizon, InputError,
    Interval, Level, Missing, Seed, Table,
};
use epistat_inference::bootstrap::Replicated;
use epistat_inference::bootstrap::arms::Windows;

use super::engine::{BootstrapOptions, Replicates, RowWindows, incidences, window_seeds};
use super::{CellIncidence, Draw};
use crate::bind::{self, Kept, Roles};
use crate::error::{Error, Result};
use crate::surv::Surv;
use crate::timefix::TimeFix;

epistat_core::spec! {
    /// The Aalen-Johansen cumulative incidence of a cause in two arms and
    /// their difference at each horizon, over windows of rows. See the
    /// [module](self).
    ///
    /// Every other nonzero status is a competing event, and everyone is at
    /// risk from the origin: an entry time is refused.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ArmIncidence {
        required {
            /// The outcome: the exit time and the status.
            surv / get_surv: Surv, r "formula";
            /// The horizons, in any order.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
        }
        optional {
            /// The windows the arms are compared in.
            windows / get_windows: Windows = Windows::All, r _;
            /// The event code whose incidence is estimated.
            cause / get_cause: u32 = 1, r _;
            /// How the windows draw the cluster weights.
            draw / get_draw: Draw = Draw::PerCell, r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r "conf.level";
            /// The fewest defined draws an interval is formed from.
            min_draws / get_min_draws: usize = 3, r _;
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r "timefix";
            /// What a null in a column a role reads does. A null in a column
            /// of the windows leaves its row out of them.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the clusters are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The binary column of the treated arm.
            treated / get_treated: String as into, r _;
            /// The column of the weights; without it every row weighs 1.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters the bootstrap draws, which a
            /// bootstrap needs.
            cluster / get_cluster: String as into, r "cluster";
            /// The replicates and the seed; without it there are no
            /// intervals.
            bootstrap / get_bootstrap: Bootstrap, r _;
        }
    }
}

impl ArmIncidence {
    /// [`fit`](Self::fit) with the seed of each window from its label. A
    /// window has the draws it has in a fit of its rows alone with
    /// [`bootstrap`](Self::bootstrap) at that seed, so they do not depend on
    /// which other windows there are.
    ///
    /// # Errors
    ///
    /// Those of [`fit`](Self::fit), without [`bootstrap`](Self::bootstrap),
    /// and under [`Draw::Shared`], whose windows have one seed.
    pub fn fit_seeded(
        &self,
        data: &Table<'_>,
        seed: impl Fn(&str) -> Seed,
    ) -> Result<ArmIncidenceFit> {
        if *self.get_draw() == Draw::Shared {
            return Err(Error::not_applicable(
                "windows that share one draw have no seeds of their own",
            ));
        }
        if self.get_bootstrap().is_none() {
            return Err(InputError::RoleNotSet { role: "bootstrap" }.into());
        }
        self.fit_table(data, Some(&seed))
    }

    fn fit_table(
        &self,
        data: &Table<'_>,
        seed_of: Option<&dyn Fn(&str) -> Seed>,
    ) -> Result<ArmIncidenceFit> {
        let treated = self
            .get_treated()
            .ok_or(InputError::RoleNotSet { role: "treated" })?;
        let bootstrap = self.get_bootstrap().copied();
        let cluster = self.get_cluster().map(String::as_str);
        if bootstrap.is_some() && cluster.is_none() {
            return Err(InputError::RoleNotSet { role: "cluster" }.into());
        }
        let roles = Roles {
            surv: Some(self.get_surv()),
            weights: self.get_weights(),
            cluster,
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let mut columns = roles.columns();
        columns.push(treated.as_str());
        columns.sort_unstable();
        columns.dedup();
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let times = bind::horizon_times(self.get_horizons(), bound.unit())?;
        let arm = Role::new("treated", treated).binary(table)?.into_values();
        let (labels, windows) = self.get_windows().rows(table, &arm)?;
        let rows = RowWindows::of(&windows, table.n_rows())?;
        let replicates = bootstrap.map(|bootstrap| Replicates {
            count: bootstrap.replicates,
            seeds: match seed_of {
                Some(seed) => labels
                    .iter()
                    .map(|label| epistat_rng::replicate_seed(seed(label), 0))
                    .collect(),
                None => window_seeds(bootstrap.seed, labels.len()),
            },
        });
        let options = BootstrapOptions {
            draw: *self.get_draw(),
            timefix: *self.get_timefix(),
        };
        let cause = *self.get_cause();
        let found = incidences(
            &surv,
            &arm,
            &rows,
            replicates.as_ref(),
            &times,
            cause,
            &options,
        )?;
        let status = surv.followup().status();
        let stop = surv.followup().stop();
        let is_cause = |row: usize| u32::try_from(status[row]) == Ok(cause);
        let mut out = Vec::with_capacity(labels.len() * times.len());
        for ((label, rows), cell) in labels.into_iter().zip(&windows).zip(&found) {
            let mut n = [0_usize; 2];
            let mut events = vec![[0_usize; 2]; times.len()];
            for row in rows.iter().map(|&row| row as usize) {
                let side = usize::from(!arm[row]);
                n[side] += 1;
                if is_cause(row) {
                    for (count, &time) in events.iter_mut().zip(&times) {
                        count[side] += usize::from(stop[row] <= time);
                    }
                }
            }
            for (at, &time) in times.iter().enumerate() {
                let [treated, comparison] = replicated(cell, at, time);
                let difference = treated.difference(&comparison)?;
                let arm = |side: usize, incidence| IncidenceArm {
                    rows: n[side],
                    events: events[at][side],
                    incidence,
                };
                out.push(IncidenceContrast {
                    window: label.clone(),
                    time,
                    interval: difference
                        .percentile_interval(*self.get_level(), *self.get_min_draws()),
                    difference,
                    arms: [arm(0, treated), arm(1, comparison)],
                    followed_to: cell.horizon(),
                });
            }
        }
        let mut diagnostics = Diagnostics::default();
        kept.record(&mut diagnostics);
        Ok(ArmIncidenceFit {
            rows: out,
            level: *self.get_level(),
            n_rows: data.n_rows(),
            n_used: table.n_rows(),
            diagnostics,
        })
    }
}

/// Both arms' incidence at the horizon `time`, the one at `at`, undefined
/// past the last time both are observed.
fn replicated(cell: &CellIncidence, at: usize, time: f64) -> [Replicated; 2] {
    let within = cell.horizon().is_some_and(|last| time <= last);
    match cell.arms()[at].filter(|_| within) {
        None => [Replicated::undefined(), Replicated::undefined()],
        Some(points) => [0, 1].map(|side| {
            let draws = cell.draws()[side].get(at).map_or(&[][..], Vec::as_slice);
            Replicated::with_draws(Some(points[side]), draws)
        }),
    }
}

impl Estimator for ArmIncidence {
    type Fit = ArmIncidenceFit;
    type Error = Error;

    /// The incidences of `data` in each window at each horizon.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] for a role that is not set, a column that is
    /// missing, of the wrong kind or null, a cause above the event codes, a
    /// horizon in a unit the outcome does not state, and an entry time.
    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<ArmIncidenceFit, FitError<ArmIncidenceFit, Error>> {
        Ok(self.fit_table(data, None)?)
    }

    /// Refused: the fit is a bootstrap already.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<ArmIncidenceFit, FitError<ArmIncidenceFit, Error>> {
        Err(Error::unsupported(
            "fit_resampled",
            "the arm incidences carry their own cluster bootstrap and are not resampled again",
        )
        .into())
    }
}

/// One arm of an [`IncidenceContrast`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IncidenceArm {
    /// The rows of the arm in the window.
    pub rows: usize,
    /// Those with the cause at or before the horizon, unweighted.
    pub events: usize,
    /// The cumulative incidence of the cause at the horizon, with its draws.
    pub incidence: Replicated,
}

/// The two arms of one window at one horizon.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct IncidenceContrast {
    /// The label of the window.
    pub window: String,
    /// The horizon, in the data's unit.
    pub time: f64,
    /// The treated arm, then the comparison arm.
    pub arms: [IncidenceArm; 2],
    /// The treated incidence minus the comparison incidence, with its draws.
    pub difference: Replicated,
    /// The percentile interval of the difference.
    pub interval: Option<Interval>,
    /// The last time both arms are observed, infinite when the last exit of
    /// each is an event, and `None` when an arm has no row.
    pub followed_to: Option<f64>,
}

/// The incidences of two arms, made by [`ArmIncidence`].
#[derive(Clone, Debug)]
pub struct ArmIncidenceFit {
    rows: Vec<IncidenceContrast>,
    level: Level,
    n_rows: usize,
    n_used: usize,
    diagnostics: Diagnostics,
}

impl ArmIncidenceFit {
    /// One row per window and horizon, the windows in their order and the
    /// horizons in the order given.
    #[must_use]
    pub fn rows(&self) -> &[IncidenceContrast] {
        &self.rows
    }

    /// The rows, taken out of the fit.
    #[must_use]
    pub fn into_rows(self) -> Vec<IncidenceContrast> {
        self.rows
    }

    /// The level of the intervals.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for ArmIncidenceFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    /// One row per window and horizon: `window`, `time`, `estimate`, `lower`
    /// and `upper` of the difference, the incidence of each arm in `treated`
    /// and `comparison`, the rows in `n_treated` and `n_comparison`, the
    /// events in `events_treated` and `events_comparison`, and the number of
    /// `draws`.
    fn to_table(&self) -> Table<'static> {
        let rows = &self.rows;
        let number = |f: &dyn Fn(&IncidenceContrast) -> Option<f64>| -> Vec<Option<f64>> {
            rows.iter().map(f).collect()
        };
        let count = |f: &dyn Fn(&IncidenceContrast) -> usize| -> Vec<i64> {
            let signed = |n| i64::try_from(n).unwrap_or(i64::MAX);
            rows.iter().map(|row| signed(f(row))).collect()
        };
        let window: Vec<String> = rows.iter().map(|row| row.window.clone()).collect();
        let time: Vec<f64> = rows.iter().map(|row| row.time).collect();
        Table::builder()
            .col("window", window)
            .col("time", time)
            .col("estimate", number(&|row| row.difference.point()))
            .col("lower", number(&|row| row.interval?.lower))
            .col("upper", number(&|row| row.interval?.upper))
            .col("treated", number(&|row| row.arms[0].incidence.point()))
            .col("comparison", number(&|row| row.arms[1].incidence.point()))
            .col("n_treated", count(&|row| row.arms[0].rows))
            .col("n_comparison", count(&|row| row.arms[1].rows))
            .col("events_treated", count(&|row| row.arms[0].events))
            .col("events_comparison", count(&|row| row.arms[1].events))
            .col("draws", count(&|row| row.difference.defined().count()))
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for ArmIncidenceFit {
    /// The difference in each window at each horizon with its interval.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Cumulative incidence of two arms, cluster bootstrap, {} intervals",
            self.level
        )?;
        let show = |v: Option<f64>| v.map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}"));
        for row in &self.rows {
            write!(
                f,
                "\n  {} at {}: {} - {} = {} ({}, {})",
                row.window,
                row.time,
                show(row.arms[0].incidence.point()),
                show(row.arms[1].incidence.point()),
                show(row.difference.point()),
                show(row.interval.and_then(|i| i.lower)),
                show(row.interval.and_then(|i| i.upper)),
            )?;
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TREATED: [bool; 10] = [
        true, true, true, true, false, false, false, false, false, false,
    ];
    const AGE: [f64; 10] = [2.0, 4.0, 6.0, 6.0, 3.0, 5.0, 6.0, 6.0, 1.0, 6.0];
    const EVENT: [i32; 10] = [1, 2, 0, 1, 1, 0, 1, 0, 2, 0];
    const WEIGHT: [f64; 10] = [1.0, 1.0, 1.0, 1.0, 0.5, 2.0, 0.5, 1.0, 1.5, 0.5];
    const FAMILY: [&str; 10] = ["a", "a", "b", "c", "d", "d", "e", "f", "g", "b"];
    const SEX: [&str; 10] = ["f", "m", "f", "m", "f", "m", "f", "m", "f", "m"];

    fn table() -> Table<'static> {
        Table::builder()
            .col("ill", TREATED.to_vec())
            .col("age", AGE.to_vec())
            .col("event", EVENT.to_vec())
            .col("weight", WEIGHT.to_vec())
            .col("family", FAMILY.map(str::to_owned).to_vec())
            .col("sex", SEX.map(str::to_owned).to_vec())
            .build()
            .unwrap()
    }

    fn incidence() -> ArmIncidence {
        ArmIncidence::new(Surv::right("age", "event"), [5.0, 6.0])
            .treated("ill")
            .weights(Weights::sampling("weight"))
            .cluster("family")
            .bootstrap(Bootstrap::new(20, Seed(3)))
    }

    #[test]
    fn a_window_seeded_by_its_label_is_a_fit_of_its_rows() {
        let table = table();
        let seed = |label: &str| Seed(if label == "f" { 11 } else { 12 });
        let both = incidence()
            .windows(Windows::levels("sex"))
            .fit_seeded(&table, seed)
            .unwrap();
        for sex in ["f", "m"] {
            let rows: Vec<usize> = (0..10).filter(|&row| SEX[row] == sex).collect();
            let alone = incidence()
                .bootstrap(Bootstrap::new(20, seed(sex)))
                .fit(&table.select(&rows).unwrap())
                .unwrap();
            let of_both: Vec<_> = both.rows().iter().filter(|r| r.window == sex).collect();
            assert_eq!(of_both.len(), 2);
            for (a, b) in of_both.into_iter().zip(alone.rows()) {
                assert_eq!(a.difference, b.difference);
                assert_eq!((&a.arms, a.interval), (&b.arms, b.interval));
            }
        }
    }

    #[test]
    fn the_counts_are_unweighted_and_the_difference_is_of_the_arms() {
        let fit = incidence().fit(&table()).unwrap();
        let [five, six] = fit.rows() else {
            panic!("two horizons")
        };
        assert_eq!(five.arms.each_ref().map(|arm| arm.rows), [4, 6]);
        assert_eq!(five.arms.each_ref().map(|arm| arm.events), [1, 1]);
        assert_eq!(six.arms.each_ref().map(|arm| arm.events), [2, 2]);
        for row in fit.rows() {
            let [on, off] = row.arms.each_ref().map(|arm| &arm.incidence);
            assert_eq!(row.difference, on.difference(off).unwrap());
            assert_eq!(row.difference.draws().len(), 20);
            assert!(row.interval.is_some());
        }
    }

    #[test]
    fn nothing_is_defined_past_the_follow_up_or_without_an_arm() {
        let fit = incidence().horizons([6.0, 7.0]).fit(&table()).unwrap();
        assert!(fit.rows()[0].difference.point().is_some());
        let past = &fit.rows()[1];
        assert_eq!(past.followed_to, Some(6.0));
        assert_eq!(past.arms[0].incidence, Replicated::undefined());
        assert_eq!((past.difference.point(), past.interval), (None, None));
        let treated = table().select(&[0, 1, 2, 3]).unwrap();
        let fit = incidence().fit(&treated).unwrap();
        assert_eq!(fit.rows()[0].followed_to, None);
        assert_eq!(fit.rows()[0].difference, Replicated::undefined());
        assert_eq!(fit.rows()[0].arms[0].rows, 4);
    }

    #[test]
    fn a_fit_without_a_bootstrap_has_points_only() {
        let whole = incidence().fit(&table()).unwrap();
        let points = ArmIncidence::new(Surv::right("age", "event"), [5.0, 6.0])
            .treated("ill")
            .weights(Weights::sampling("weight"))
            .fit(&table())
            .unwrap();
        for (a, b) in points.rows().iter().zip(whole.rows()) {
            assert_eq!(a.difference.point(), b.difference.point());
            assert!(a.difference.draws().is_empty() && a.interval.is_none());
        }
        assert!(
            incidence()
                .draw(Draw::Shared)
                .fit_seeded(&table(), |_| Seed(1))
                .is_err()
        );
    }

    #[test]
    fn windows_share_one_draw_when_asked() {
        let fit = incidence()
            .windows(Windows::levels("sex").only(["m", "f", "x"]))
            .draw(Draw::Shared)
            .fit(&table())
            .unwrap();
        let labels: Vec<&str> = fit.rows().iter().map(|r| r.window.as_str()).collect();
        assert_eq!(labels, ["m", "m", "f", "f", "x", "x"]);
        assert_eq!(fit.rows()[4].arms[0].rows, 0);
        let all = incidence()
            .windows(Windows::levels("sex"))
            .draw(Draw::Shared)
            .fit(&table())
            .unwrap();
        assert_eq!(fit.rows()[0].difference, all.rows()[2].difference);
    }
}
