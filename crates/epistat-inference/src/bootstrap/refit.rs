//! The bootstrap of any estimator, by refitting it on resampled rows or
//! clusters.
//!
//! [`bootstrap`] fits a specification to the table, then refits it once per
//! replicate with each row counted as often as the replicate draws it, through
//! [`Estimator::fit_resampled`], and applies a statistic to every fit.
//! [`Resample`] says what is drawn: rows, or the clusters of a column, all of a
//! cluster's rows together.
//!
//! # Standard error and interval
//!
//! The estimate is the statistic $\hat\theta$ of the fit to the whole table.
//! With $\hat\theta_r^{\ast}$ the statistic of replicate $r$ and $R$ the number of
//! replicates that did not fail, [`Replicates::se`] is their standard deviation
//!
//! $$
//! \mathrm{se} = \sqrt{\frac{1}{R - 1} \sum_{r=1}^{R} \bigl(\hat\theta_r^{\ast} - \bar\theta^{\ast}\bigr)^2},
//! \qquad \bar\theta^{\ast} = \frac{1}{R} \sum_{r=1}^{R} \hat\theta_r^{\ast},
//! $$
//!
//! and [`Replicates::percentile`] reads the percentile interval from them
//! \[1\]\[2\].
//!
//! # Seeds and order
//!
//! Replicate $r$ of a [`Bootstrap`] with root seed $s$ draws $G$ of the $G$
//! units with replacement from `epistat_rng::resample_counts(G,
//! replicate_seed(s, r))`, the counts that [`unit_counts_of`](super::unit_counts_of)
//! gives. Clusters are numbered by the column's labels in the [`CodeOrder`]
//! of the [`Resample`], natural order unless set, so the draws depend on
//! the labels and not on the order of the rows. Replicates run in parallel and
//! are collected in replicate order, so the result is the same, to the bit, on
//! any number of threads.
//!
//! # Failed replicates
//!
//! A replicate whose refit fails, or is refused under the specification's own
//! policy, or whose statistic fails, is a failed replicate. By default one is
//! enough to refuse the whole result: the call returns
//! [`FitError::Refused`] with the replicates inside, the failed ones listed
//! in its diagnostics. With [`CellFailure::Skip`] on the [`Resample`] the
//! failed replicates are left out of [`Replicates::se`] and
//! [`Replicates::percentile`], and the result keeps the list.
//!
//! A model is bootstrapped by its specification, any [`Estimator`]:
//!
//! ```text
//! let reps = bootstrap(&model, &data, Resample::clusters("family"),
//!                      Bootstrap::new(999, Seed(7)), |fit| Ok(fit.estimate("treated")?.estimate))?;
//! ```
//!
//! A statistic of one's own is a closure of the table and the resample
//! counts, here the proportion admitted among the treated with families
//! drawn whole, as `boot::boot(data, statistic, R)` with a cluster
//! resampling:
//!
//! ```
//! use epistat_core::{Bootstrap, CellFailure, InputError, Level, Seed, Table};
//! use epistat_inference::bootstrap::{Resample, bootstrap_with};
//! use epistat_inference::interval::Percentile;
//!
//! let data = Table::builder()
//!     .col("treated", [true, true, false, true, false, true, false, false])
//!     .col("admitted", [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
//!     .col("family", [1, 1, 2, 2, 3, 3, 4, 4])
//!     .build()?;
//! // A replicate that draws no treated person has no proportion: it fails,
//! // and is left out under CellFailure::Skip.
//! let replicates = bootstrap_with(
//!     &data,
//!     Resample::clusters("family").failed(CellFailure::Skip),
//!     Bootstrap::new(199, Seed(20_381)),
//!     |table, counts| -> Result<f64, InputError> {
//!         let treated = table.bool("treated")?;
//!         let admitted = table.f64("admitted")?.values();
//!         let (mut cases, mut n) = (0.0, 0.0);
//!         for row in 0..table.n_rows() {
//!             if treated.get(row) == Some(true) {
//!                 cases += f64::from(counts[row]) * admitted[row];
//!                 n += f64::from(counts[row]);
//!             }
//!         }
//!         if n == 0.0 {
//!             return Err(InputError::Empty { what: "treated rows" });
//!         }
//!         Ok(cases / n)
//!     },
//! )?;
//! assert_eq!(*replicates.point(), 0.75);
//! let se = replicates.se()?;
//! let interval = replicates.percentile(Level::P95, Percentile::Type7)?;
//! assert!(se > 0.0 && interval.lower <= Some(0.75));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # References
//!
//! 1. Efron B. Bootstrap methods: another look at the jackknife. Ann Stat.
//!    1979;7(1):1-26.
//! 2. Efron B, Tibshirani RJ. An introduction to the bootstrap. New York:
//!    Chapman & Hall; 1993.

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{
    Acceptances, Bootstrap, CellFailure, Classify, CodeOrder, Coded, Concept, Diagnostics,
    Estimator, FitError, InputError, Interval, Level, Refusal, SkippedCell, Table,
};
use epistat_rng::{replicate_seed, resample_counts};
use epistat_stats::sum::lanes;
use rayon::prelude::*;

use crate::interval::{self, Percentile};
use crate::{Error, ORIGIN};

/// What a bootstrap draws, and what it does with a replicate that fails.
///
/// ```
/// use epistat_core::{CellFailure, CodeOrder};
/// use epistat_inference::bootstrap::Resample;
///
/// let plan = Resample::clusters("family")
///     .order(CodeOrder::FirstSeen)
///     .failed(CellFailure::Skip);
/// assert_eq!(plan.get_cluster(), Some("family"));
/// assert_eq!(plan.to_string(), "clusters of family");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Resample<'n> {
    cluster: Option<&'n str>,
    order: CodeOrder,
    failed: CellFailure,
}

impl<'n> Resample<'n> {
    /// Rows drawn with replacement, each row its own unit.
    #[must_use]
    pub const fn rows() -> Self {
        Self {
            cluster: None,
            order: CodeOrder::Natural,
            failed: CellFailure::Error,
        }
    }

    /// The clusters of the column `column` drawn with replacement, each
    /// drawn cluster with all its rows. A null in the column is an error.
    #[must_use]
    pub const fn clusters(column: &'n str) -> Self {
        Self {
            cluster: Some(column),
            order: CodeOrder::Natural,
            failed: CellFailure::Error,
        }
    }

    /// The order the clusters are numbered in, which decides which cluster
    /// each draw picks: [`CodeOrder::Natural`] unless set. Another order
    /// reproduces draws made with clusters numbered that way.
    #[must_use]
    pub const fn order(mut self, order: CodeOrder) -> Self {
        self.order = order;
        self
    }

    /// What a failed replicate does: [`CellFailure::Error`], the default,
    /// refuses the result, and [`CellFailure::Skip`] leaves the replicate
    /// out and lists it in the result's diagnostics.
    #[must_use]
    pub const fn failed(mut self, failed: CellFailure) -> Self {
        self.failed = failed;
        self
    }

    /// The cluster column, `None` when rows are drawn.
    #[must_use]
    pub const fn get_cluster(&self) -> Option<&'n str> {
        self.cluster
    }

    /// The order the clusters are numbered in.
    #[must_use]
    pub const fn get_order(&self) -> CodeOrder {
        self.order
    }

    /// What a failed replicate does.
    #[must_use]
    pub const fn get_failed(&self) -> CellFailure {
        self.failed
    }
}

impl fmt::Display for Resample<'_> {
    /// `rows`, or `clusters of family`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.cluster {
            None => f.write_str("rows"),
            Some(column) => write!(f, "clusters of {column}"),
        }
    }
}

/// A statistic at the point fit and in each bootstrap replicate, in replicate
/// order, from [`bootstrap`].
#[derive(Clone, Debug, PartialEq)]
pub struct Replicates<T> {
    point: T,
    draws: Vec<Option<T>>,
    bootstrap: Bootstrap,
    units: usize,
    diagnostics: Diagnostics,
}

impl<T> Replicates<T> {
    /// The statistic of the fit to the whole table.
    #[must_use]
    pub const fn point(&self) -> &T {
        &self.point
    }

    /// The statistic of each replicate, in replicate order, `None` for a
    /// failed replicate.
    #[must_use]
    pub fn draws(&self) -> &[Option<T>] {
        &self.draws
    }

    /// The statistics of the replicates that did not fail, in replicate
    /// order.
    pub fn defined(&self) -> impl Iterator<Item = &T> + '_ {
        self.draws.iter().flatten()
    }

    /// The failed replicates, keyed `replicate r`, with the concept and the
    /// message of each failure.
    #[must_use]
    pub fn skipped(&self) -> &[SkippedCell] {
        self.diagnostics.skipped()
    }

    /// The failed replicates and whether they were accepted.
    #[must_use]
    pub const fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The number of replicates and the root seed.
    #[must_use]
    pub const fn bootstrap(&self) -> Bootstrap {
        self.bootstrap
    }

    /// The number of units each replicate draws: rows, or clusters.
    #[must_use]
    pub const fn units(&self) -> usize {
        self.units
    }

    /// The same replicates with `f` applied to the point and to each draw,
    /// such as one coefficient of a statistic that holds several.
    #[must_use]
    pub fn map<U>(&self, f: impl Fn(&T) -> U) -> Replicates<U> {
        Replicates {
            point: f(&self.point),
            draws: self
                .draws
                .iter()
                .map(|draw| draw.as_ref().map(&f))
                .collect(),
            bootstrap: self.bootstrap,
            units: self.units,
            diagnostics: self.diagnostics.clone(),
        }
    }
}

impl Replicates<f64> {
    /// The bootstrap standard error: the standard deviation of the draws
    /// that did not fail, with the divisor $R - 1$ for $R$ draws, as R's
    /// `sd(boot$t)`.
    ///
    /// # Errors
    ///
    /// [`InputError::NotFinite`] for a draw that is NaN or infinite, at its
    /// replicate, and [`InputError::TooFew`] for fewer than two draws.
    pub fn se(&self) -> Result<f64, Error> {
        let draws = self.finite_draws()?;
        if draws.len() < 2 {
            return Err(Error::Input(InputError::TooFew {
                what: "replicates that did not fail",
                found: draws.len(),
                needed: 2,
            }));
        }
        #[expect(
            clippy::cast_precision_loss,
            reason = "replicate counts are far below 2^53"
        )]
        let r = draws.len() as f64;
        let mean = lanes::sum(&draws) / r;
        Ok((lanes::centred_squares(&draws, mean) / (r - 1.0)).sqrt())
    }

    /// The percentile interval at `level` of the draws that did not fail,
    /// read by `rule`, as [`interval::percentile`].
    ///
    /// # Errors
    ///
    /// [`InputError::NotFinite`] for a draw that is NaN or infinite, at its
    /// replicate, and [`InputError::Empty`] when every replicate failed.
    pub fn percentile(&self, level: Level, rule: Percentile) -> Result<Interval, Error> {
        let mut draws = self.finite_draws()?;
        interval::percentile(&mut draws, level, rule)
    }

    /// The draws that did not fail, each checked finite.
    fn finite_draws(&self) -> Result<Vec<f64>, Error> {
        let mut out = Vec::with_capacity(self.draws.len());
        for (row, draw) in self.draws.iter().enumerate() {
            if let Some(value) = *draw {
                if !value.is_finite() {
                    return Err(InputError::NotFinite {
                        what: "bootstrap replicates",
                        row,
                        column: None,
                    }
                    .into());
                }
                out.push(value);
            }
        }
        Ok(out)
    }
}

impl<T> fmt::Display for Replicates<T> {
    /// `199 replicates from seed 20381 of 3 units`, with a line for the
    /// failed replicates when there are any.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} of {} units", self.bootstrap, self.units)?;
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

/// The bootstrap of `statistic` over refits of `spec`: the statistic of the
/// fit to `data`, and of a refit in each replicate of `bootstrap`, which
/// draws the units `resample` names. See the module for the seeds, the order
/// and failed replicates.
///
/// The point fit is [`Estimator::fit`] of `data`, and each replicate is
/// [`Estimator::fit_resampled`] with the counts of its draw, a row of a
/// cluster drawn $k$ times counted $k$ times. For a statistic that is not
/// the fit of a specification, [`bootstrap_with`] takes the computation
/// itself.
///
/// # Errors
///
/// [`FitError::Failed`] with the specification's error for a table with no
/// rows, a cluster column that is missing, of a kind that is not labels or
/// with a null, a point fit that fails or is refused (fit it with
/// [`Estimator::fit`] to keep the refused fit), and a statistic that fails
/// at the point fit. [`FitError::Refused`], with the replicates, for a
/// failed replicate under [`CellFailure::Error`].
pub fn bootstrap<S, T, F>(
    spec: &S,
    data: &Table<'_>,
    resample: Resample<'_>,
    bootstrap: Bootstrap,
    statistic: F,
) -> Result<Replicates<T>, FitError<Replicates<T>, S::Error>>
where
    S: Estimator + Sync + ?Sized,
    S::Error: From<InputError> + From<Refusal> + Send,
    F: Fn(&S::Fit) -> Result<T, S::Error> + Sync,
    T: Send,
{
    let units = Units::of(data, resample).map_err(|error| FitError::Failed(error.into()))?;
    let point = match spec.fit(data) {
        Ok(fit) => statistic(&fit).map_err(FitError::Failed)?,
        Err(FitError::Refused(refused)) => {
            let (_, refusal) = refused.into_parts();
            return Err(FitError::Failed(refusal.into()));
        }
        Err(FitError::Failed(error)) => return Err(FitError::Failed(error)),
    };
    units.replicate(point, resample, bootstrap, |counts| {
        match spec.fit_resampled(data, counts) {
            Ok(fit) => statistic(&fit).map_err(|error| (error.code(), error.to_string())),
            Err(FitError::Refused(refused)) => {
                Err((refused.refusal().code(), refused.refusal().to_string()))
            }
            Err(FitError::Failed(error)) => Err((error.code(), error.to_string())),
        }
    })
}

/// The bootstrap of a statistic the caller computes from the table and the
/// resample counts, as `boot::boot(data, statistic, R)`: `statistic(data,
/// counts)` with every count 1 at the point, and with the counts of each
/// replicate of `bootstrap`, which draws the units `resample` names. Row
/// `i` is drawn `counts[i]` times. See the module for the seeds, the order
/// and failed replicates, which are as in [`bootstrap`].
///
/// The statistic reads the columns it needs from the table by name and
/// weights each row by its count; a row with a count of 0 is not in the
/// replicate. Its error type is the caller's choice, any error that
/// classifies itself and takes an [`InputError`], such as this crate's
/// [`Error`] or `InputError` itself.
///
/// # Errors
///
/// [`FitError::Failed`] for a table with no rows, a cluster column that is
/// missing, of a kind that is not labels or with a null, and a statistic
/// that fails at the point. [`FitError::Refused`], with the replicates, for
/// a replicate whose statistic fails under [`CellFailure::Error`].
pub fn bootstrap_with<T, E, F>(
    data: &Table<'_>,
    resample: Resample<'_>,
    bootstrap: Bootstrap,
    statistic: F,
) -> Result<Replicates<T>, FitError<Replicates<T>, E>>
where
    F: Fn(&Table<'_>, &[u32]) -> Result<T, E> + Sync,
    E: Classify + From<InputError> + Send,
    T: Send,
{
    let units = Units::of(data, resample).map_err(|error| FitError::Failed(error.into()))?;
    let point = statistic(data, &vec![1; data.n_rows()]).map_err(FitError::Failed)?;
    units.replicate(point, resample, bootstrap, |counts| {
        statistic(data, counts).map_err(|error| (error.code(), error.to_string()))
    })
}

/// The units a bootstrap of a table draws: its rows, or the clusters of a
/// column, with each row's cluster.
struct Units<'t> {
    rows: usize,
    coded: Option<Coded<'t>>,
}

impl<'t> Units<'t> {
    /// The units of `data` that `resample` names.
    fn of(data: &Table<'t>, resample: Resample<'_>) -> Result<Self, InputError> {
        let rows = data.n_rows();
        if rows == 0 {
            return Err(InputError::Empty { what: "data" });
        }
        let coded = resample
            .cluster
            .map(|column| Role::new("cluster", column).code(data, resample.order))
            .transpose()?;
        Ok(Self { rows, coded })
    }

    /// The number of units a replicate draws.
    fn count(&self) -> usize {
        self.coded.as_ref().map_or(self.rows, Coded::n_codes)
    }

    /// The replicates of `bootstrap` around the point statistic `point`,
    /// replicate `r` computed by `refit` from the row counts of its draw,
    /// a failure given as its concept and message. Refused under
    /// [`CellFailure::Error`] when a replicate failed.
    fn replicate<T, E>(
        &self,
        point: T,
        resample: Resample<'_>,
        bootstrap: Bootstrap,
        refit: impl Fn(&[u32]) -> Result<T, (Concept, String)> + Sync,
    ) -> Result<Replicates<T>, FitError<Replicates<T>, E>>
    where
        T: Send,
    {
        let units = self.count();
        let codes = self.coded.as_ref().map(|coded| coded.codes().values());
        let outcomes: Vec<Result<T, SkippedCell>> = (0..bootstrap.replicates)
            .into_par_iter()
            .map(|r| {
                let drawn = resample_counts(units, replicate_seed(bootstrap.seed, r as u64));
                let counts = match codes {
                    None => drawn,
                    Some(codes) => codes.iter().map(|&code| drawn[code as usize]).collect(),
                };
                refit(&counts).map_err(|(concept, reason)| {
                    SkippedCell::new(format!("replicate {r}"), concept, reason)
                })
            })
            .collect();

        let mut diagnostics = Diagnostics::new(Acceptances::none().with_cells(resample.failed));
        let mut draws = Vec::with_capacity(outcomes.len());
        for outcome in outcomes {
            match outcome {
                Ok(value) => draws.push(Some(value)),
                Err(cell) => {
                    draws.push(None);
                    diagnostics = diagnostics.with_skipped(cell);
                }
            }
        }
        let refusal = Refusal::of(ORIGIN, &diagnostics);
        let replicates = Replicates {
            point,
            draws,
            bootstrap,
            units,
            diagnostics,
        };
        match refusal {
            None => Ok(replicates),
            Some(refusal) => Err(FitError::refused(replicates, refusal)),
        }
    }
}
