//! The sensitivity analysis of Rambachan and Roth \[1\], as R's `HonestDiD`
//! 0.2.8 computes it.
//!
//! An event study estimates $\hat\beta = (\hat\beta_{\text{pre}}, \hat\beta_{\text{post}})$
//! with covariance $\Sigma$. The coefficient of the reference period is 0
//! and is not among them. Rambachan and Roth write
//! $\beta = \tau + \delta$: $\tau = (0, \tau_{\text{post}})$ holds the
//! effects of treatment and $\delta$ the deviation from parallel trends,
//! with $\delta_0 = 0$ at the reference period. Under parallel trends
//! $\delta = 0$ and $\hat\beta_{\text{post}}$ estimates
//! $\tau_{\text{post}}$. They let $\delta$ be non-zero within a set
//! $\Delta$ and ask what can be said about a target
//! $\theta = l^\top \tau_{\text{post}}$ then:
//!
//! - [`Restriction::Smoothness`] is $\Delta^{SD}(M)$: the slope of
//!   $\delta$ changes by at most $M$ between adjacent periods,
//!   $\lvert (\delta_{t+1} - \delta_t) - (\delta_t - \delta_{t-1}) \rvert \le M$
//!   for every $t$.
//! - [`Restriction::RelativeMagnitude`] is $\Delta^{RM}(\bar M)$: every
//!   change of $\delta$ between adjacent post-treatment periods is at most
//!   $\bar M$ times the largest such change before treatment
//!   ([`RmBound::ParallelTrends`]),
//!   $\lvert \delta_{t+1} - \delta_t \rvert \le \bar M \max_{s \lt 0} \lvert \delta_{s+1} - \delta_s \rvert$
//!   for $t \ge 0$, or every post-treatment second difference of $\delta$
//!   is at most $\bar M$ times the largest pre-treatment one,
//!   $\Delta^{SDRM}(\bar M)$ ([`RmBound::LinearTrend`]).
//!
//! Either can be combined with a sign restriction on the post-treatment bias
//! or a monotone $\delta$, a [`Shape`]: the `PB`, `NB`, `I` and `D` variants
//! of `HonestDiD`.
//!
//! [`Sensitivity`] gives, for each value of $M$ or $\bar M$, the identified
//! set of $\theta$ (the values consistent with $\beta$ and $\Delta$, by
//! linear programs) or a robust confidence interval: the fixed-length interval
//! (`FLCI`) of Armstrong and Kolesár, the conditional test of Andrews, Roth and
//! Pakes inverted over a grid (`Conditional`), and its hybrids with an FLCI
//! (`C-F`) or least-favourable (`C-LF`) first stage, as
//! `createSensitivityResults` and `createSensitivityResults_relativeMagnitudes`
//! do. [`SensitivitySummary::breakdown`] is the largest value at which the
//! interval still excludes zero. [`Sensitivity::fit_many`] gives one summary
//! per target for several targets at once, sharing the least-favourable
//! draws under the relative-magnitude restriction. [`original`] is the
//! interval under exact parallel trends, `createOriginalCSHonestDiD`.
//!
//! [`JointPath`] gives confidence regions for several targets at once,
//! one robust interval per post-treatment period or per direction, at a
//! pointwise level chosen so that they cover jointly at the requested level:
//! by Bonferroni, or by a max-$\lvert t \rvert$ critical value simulated from the
//! covariance of the targets. These regions are epistat's; `HonestDiD` has no
//! joint regions, and the optimisation surface approximates, without
//! reproducing, the full set of directions.
//!
//! [`smoothness_bound_from_pretrends`] is the largest one-sided upper
//! confidence bound of the second differences of the pre-treatment
//! coefficients, a value of $M$ the pre-trends support.
//!
//! Every entry point refuses a covariance that is not positive semi-definite,
//! with a pivot of its Cholesky factor below `-1e-10` times its largest
//! variance, as [`Error::NotPositiveDefinite`].
//!
//! The programs are solved in unit scale, with the coefficients divided by
//! the largest standard error, and the results are in the units of the
//! outcome.
//!
//! The conic programs are solved by Clarabel. The linear programs of the
//! conditional test are solved in closed form when their moments bound each
//! post-treatment change on both sides, which is the case without a sign or
//! monotonicity restriction, and by epistat-optim's dense simplex otherwise. A
//! program that ends `AlmostSolved`, or needed a retry with tighter settings,
//! is counted in [`SensitivitySummary::solver`] and in the
//! [`SensitivityRow::solver`] of each row that depends on it. A result with a
//! program that ended `AlmostSolved` is refused unless its specification sets
//! [`Solver::AcceptAlmostSolved`]. The least-favourable critical
//! values and the joint calibration are simulated from the caller's seeds, and
//! the results do not depend on the number of threads.
//!
//! # References
//!
//! 1. Rambachan A, Roth J. A more credible approach to parallel trends. Rev
//!    Econ Stud 2023;90(5):2555-91. doi:10.1093/restud/rdad018
//! 2. Andrews I, Roth J, Pakes A. Inference for linear conditional moment
//!    inequalities. Rev Econ Stud 2023;90(6):2763-91.
//!    doi:10.1093/restud/rdad004
//! 3. Armstrong TB, Kolesár M. Optimal inference in a class of regression
//!    models. Econometrica 2018;86(2):655-83. doi:10.3982/ECTA14434

use core::fmt;

use epistat_core::{
    Acceptances, Bootstrap, Col, Diagnostics, Estimate, EventStudy, FitError, FitPolicy, Fitted,
    Glance, InputError, Interval, Level, Seed, Solver, Table,
};
use epistat_linalg::cholesky::{self, Pivot};
use rayon::prelude::*;

use crate::error::{Error, ORIGIN};
pub use crate::sensitivity::SolverCounts;
use crate::sensitivity::{
    self as engine, HonestAssessment, HonestBiasDirection, HonestEventStudyInput,
    HonestJointPathConfig, HonestMonotonicityDirection, HonestOptimizationSurfaceAdaptiveConfig,
    HonestOptimizationSurfaceAdaptiveRunConfig, HonestOptimizationSurfaceConfig,
    HonestRelativeMagnitudeBound, HonestSensitivity, LeastFavorableSimulation,
    RelativeMagnitudeConfidenceSetConfig, RelativeMagnitudeHybrid, SensitivitySummaryMethod,
    SmoothnessFlciConfig,
};
use crate::util::{InferenceConfig, usize_to_f64};

/// The linear combination $\theta = l^\top \tau_{\text{post}}$ of the
/// post-treatment coefficients that the analysis is about.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Target {
    /// $l$, one weight per post-treatment coefficient in the order of
    /// [`EventStudy::post_periods`], at least one of them non-zero. R's
    /// argument `l_vec = .basisVector(index, size)`.
    Weights(Vec<f64>),
    /// The coefficient of one post-treatment period, by its relative period.
    Period(i64),
    /// The average of the post-treatment coefficients whose relative periods
    /// lie in `first..=last`.
    Average {
        /// The first relative period of the window.
        first: i64,
        /// The last relative period of the window.
        last: i64,
    },
}

impl Target {
    /// The weight of each post-treatment coefficient.
    fn weights(&self, study: &EventStudy) -> Result<Vec<f64>, Error> {
        let post = study.post_periods();
        let weights = match self {
            Self::Weights(weights) => {
                if weights.len() != post.len() {
                    return Err(InputError::Length {
                        what: "target weights",
                        expected: post.len(),
                        found: weights.len(),
                    }
                    .into());
                }
                epistat_core::check::finite("target weights", weights)?;
                // The tolerance of `HonestDiD`'s own check of an all-zero `l_vec`.
                if weights.iter().all(|w| w.abs() <= 1e-12) {
                    return Err(InputError::Domain {
                        what: "target weights",
                        value: 0.0,
                        domain: "at least one weight non-zero",
                        row: None,
                    }
                    .into());
                }
                weights.clone()
            }
            Self::Period(period) => {
                let Ok(index) = post.binary_search(period) else {
                    return Err(not_a_post_period(*period));
                };
                let mut weights = vec![0.0; post.len()];
                weights[index] = 1.0;
                weights
            }
            Self::Average { first, last } => {
                let covered: Vec<usize> = post
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| (first..=last).contains(&p).then_some(i))
                    .collect();
                if covered.is_empty() {
                    return Err(not_a_post_period(*first));
                }
                let weight = 1.0 / usize_to_f64(covered.len());
                let mut weights = vec![0.0; post.len()];
                for i in covered {
                    weights[i] = weight;
                }
                weights
            }
        };
        Ok(weights)
    }
}

fn not_a_post_period(period: i64) -> Error {
    InputError::Domain {
        what: "target period",
        value: period as f64,
        domain: "a post-treatment period of the event study",
        row: None,
    }
    .into()
}

/// Which pre-treatment violation the relative-magnitude bound $\bar M$
/// multiplies.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum RmBound {
    /// The largest change of the deviation from parallel trends between
    /// adjacent pre-treatment periods, $\Delta^{RM}$ (`HonestDiD`'s default).
    #[default]
    ParallelTrends,
    /// The largest deviation of the pre-treatment coefficients from a linear
    /// trend, their largest second difference, $\Delta^{SDRM}$.
    LinearTrend,
}

/// The values of $M$ or $\bar M$ a summary reports, R's `Mvec` and
/// `Mbarvec`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Grid {
    /// `HonestDiD`'s default grid: for $M$, ten values from 0 to
    /// [`smoothness_bound_from_pretrends`] at a one-sided level of 0.05 (or
    /// to the standard error of the one pre-treatment coefficient), for
    /// $\bar M$ ten values from 0 to 2. R's `Mvec = NULL`.
    #[default]
    Default,
    /// The given values: at least one, each finite and not negative, and
    /// none smaller than the one before it, so that
    /// [`SensitivitySummary::breakdown`] reads the rows in increasing order.
    Values(Vec<f64>),
}

/// The set of deviations from parallel trends the analysis allows, with the
/// values of its parameter to report.
///
/// $M$ is in the units of the outcome per period per period: the largest
/// change of the slope of the deviation from one period to the next. $\bar M$
/// has no unit, a multiple of the largest pre-treatment violation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Restriction {
    /// $\Delta^{SD}(M)$: the slope of the deviation changes by at most $M$
    /// between adjacent periods. R's `Mvec`.
    Smoothness {
        /// The values of $M$.
        m: Grid,
    },
    /// $\Delta^{RM}(\bar M)$ or $\Delta^{SDRM}(\bar M)$: post-treatment
    /// violations are at most $\bar M$ times the largest pre-treatment one.
    /// R's `Mbarvec`.
    RelativeMagnitude {
        /// The values of $\bar M$.
        mbar: Grid,
        /// Which pre-treatment violation $\bar M$ multiplies.
        bound: RmBound,
    },
}

impl Restriction {
    /// The given values, `None` for the default grid.
    fn values(&self) -> Option<&[f64]> {
        let grid = match self {
            Self::Smoothness { m } => m,
            Self::RelativeMagnitude { mbar, .. } => mbar,
        };
        match grid {
            Grid::Default => None,
            Grid::Values(values) => Some(values),
        }
    }
}

/// A sign restriction on the post-treatment bias.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum BiasDirection {
    /// The bias is non-negative (`PB`, R's `biasDirection = "positive"`).
    Positive,
    /// The bias is non-positive (`NB`, R's `biasDirection = "negative"`).
    Negative,
}

/// A monotone deviation from parallel trends.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Monotonicity {
    /// Non-decreasing in event time (`I`, R's `monotonicityDirection =
    /// "increasing"`).
    Increasing,
    /// Non-increasing in event time (`D`, R's `"decreasing"`).
    Decreasing,
}

/// A restriction on the shape of the deviation from parallel trends, added
/// to the [`Restriction`]: the `PB`, `NB`, `I` and `D` variants of
/// `HonestDiD`. R's `biasDirection` and `monotonicityDirection`, of which R
/// takes at most one.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Shape {
    /// No restriction beyond the [`Restriction`].
    #[default]
    None,
    /// The post-treatment bias has this sign.
    Sign(BiasDirection),
    /// The deviation is monotone in event time.
    Monotone(Monotonicity),
}

impl Shape {
    const fn bias(self) -> Option<BiasDirection> {
        match self {
            Self::Sign(direction) => Some(direction),
            Self::None | Self::Monotone(_) => None,
        }
    }

    const fn monotonicity(self) -> Option<Monotonicity> {
        match self {
            Self::Monotone(direction) => Some(direction),
            Self::None | Self::Sign(_) => None,
        }
    }

    const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }
}

/// How the rows of a [`Sensitivity`] analysis are computed. R's `method`.
///
/// Only [`ConditionalLeastFavourable`](Self::ConditionalLeastFavourable) may
/// draw, and it holds its draws and their seed. `HonestDiD`'s R default is
/// 1,000 draws from seed 0: `Bootstrap::new(1_000, Seed(0))`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum SensitivityMethod {
    /// The identified set, without sampling error.
    IdentifiedSet,
    /// The fixed-length confidence interval (`FLCI`); under the smoothness
    /// restriction without a [`Shape`] only.
    Flci,
    /// The conditional test inverted over a grid, without a first stage
    /// (R's `"Conditional"`, `hybrid_flag = "ARP"`).
    Conditional,
    /// The conditional test with an FLCI first stage (`C-F`); under the
    /// smoothness restriction only.
    ConditionalFlci,
    /// The conditional test with a least-favourable first stage (`C-LF`).
    ///
    /// Its critical value is exact, and the draws are not used, when the
    /// moments come in pairs that bound each change on both sides. That is the
    /// case without a [`Shape`] under the relative-magnitude restriction, and
    /// under the smoothness restriction with more than one post-treatment
    /// period. Otherwise the critical value is simulated from these draws, as
    /// `HonestDiD` always does.
    ConditionalLeastFavourable(Bootstrap),
}

impl SensitivityMethod {
    /// The label `HonestDiD` prints: `"FLCI"`, `"Conditional"`, `"C-F"`,
    /// `"C-LF"`, or `"identified set"`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::IdentifiedSet => "identified set",
            Self::Flci => "FLCI",
            Self::Conditional => "Conditional",
            Self::ConditionalFlci => "C-F",
            Self::ConditionalLeastFavourable(_) => "C-LF",
        }
    }

    const fn engine(self) -> Option<SensitivitySummaryMethod> {
        match self {
            Self::IdentifiedSet => None,
            Self::Flci => Some(SensitivitySummaryMethod::Flci),
            Self::Conditional => Some(SensitivitySummaryMethod::Conditional),
            Self::ConditionalFlci => Some(SensitivitySummaryMethod::ConditionalFlci),
            Self::ConditionalLeastFavourable(_) => {
                Some(SensitivitySummaryMethod::ConditionalLeastFavorable)
            }
        }
    }

    /// The draws, for the one method that may draw.
    const fn draws(self) -> Option<Bootstrap> {
        match self {
            Self::ConditionalLeastFavourable(draws) => Some(draws),
            _ => None,
        }
    }

    /// `HonestDiD`'s method for `restriction` and `shape` when none is
    /// given: the FLCI under the smoothness restriction, `C-F` with a shape
    /// added, and `C-LF` under the relative-magnitude restriction, which
    /// draws and so must be named with its draws.
    fn default_for(restriction: &Restriction, shape: Shape) -> Result<Self, Error> {
        match restriction {
            Restriction::Smoothness { .. } if shape.is_none() => Ok(Self::Flci),
            Restriction::Smoothness { .. } => Ok(Self::ConditionalFlci),
            Restriction::RelativeMagnitude { .. } => Err(Error::Unsupported {
                what: "HonestDiD's default method under the relative-magnitude restriction, \
                       C-LF, without its draws; set \
                       `.method(SensitivityMethod::ConditionalLeastFavourable(\
                       Bootstrap::new(1_000, Seed(0))))` for HonestDiD's draws, or a method \
                       that does not draw",
            }),
        }
    }
}

impl fmt::Display for SensitivityMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConditionalLeastFavourable(draws) => write!(
                f,
                "C-LF, {} draws from seed {}",
                draws.replicates,
                draws.seed.value()
            ),
            other => f.write_str(other.label()),
        }
    }
}

/// The class of restrictions of a summary, by `HonestDiD`'s name for it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delta {
    /// `DeltaSD`.
    Sd,
    /// `DeltaSDPB`.
    SdPositiveBias,
    /// `DeltaSDNB`.
    SdNegativeBias,
    /// `DeltaSDI`.
    SdIncreasing,
    /// `DeltaSDD`.
    SdDecreasing,
    /// `DeltaRM`.
    Rm,
    /// `DeltaRMPB`.
    RmPositiveBias,
    /// `DeltaRMNB`.
    RmNegativeBias,
    /// `DeltaRMI`.
    RmIncreasing,
    /// `DeltaRMD`.
    RmDecreasing,
    /// `DeltaSDRM`.
    SdRm,
    /// `DeltaSDRMPB`.
    SdRmPositiveBias,
    /// `DeltaSDRMNB`.
    SdRmNegativeBias,
    /// `DeltaSDRMI`.
    SdRmIncreasing,
    /// `DeltaSDRMD`.
    SdRmDecreasing,
}

impl Delta {
    /// `HonestDiD`'s name, such as `"DeltaSDPB"`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sd => "DeltaSD",
            Self::SdPositiveBias => "DeltaSDPB",
            Self::SdNegativeBias => "DeltaSDNB",
            Self::SdIncreasing => "DeltaSDI",
            Self::SdDecreasing => "DeltaSDD",
            Self::Rm => "DeltaRM",
            Self::RmPositiveBias => "DeltaRMPB",
            Self::RmNegativeBias => "DeltaRMNB",
            Self::RmIncreasing => "DeltaRMI",
            Self::RmDecreasing => "DeltaRMD",
            Self::SdRm => "DeltaSDRM",
            Self::SdRmPositiveBias => "DeltaSDRMPB",
            Self::SdRmNegativeBias => "DeltaSDRMNB",
            Self::SdRmIncreasing => "DeltaSDRMI",
            Self::SdRmDecreasing => "DeltaSDRMD",
        }
    }

    const fn of(restriction: &Restriction, shape: Shape) -> Self {
        use BiasDirection::{Negative, Positive};
        use Monotonicity::{Decreasing, Increasing};
        let family = match restriction {
            Restriction::Smoothness { .. } => 0,
            Restriction::RelativeMagnitude {
                bound: RmBound::ParallelTrends,
                ..
            } => 1,
            Restriction::RelativeMagnitude {
                bound: RmBound::LinearTrend,
                ..
            } => 2,
        };
        let variant = match shape {
            Shape::None => 0,
            Shape::Sign(Positive) => 1,
            Shape::Sign(Negative) => 2,
            Shape::Monotone(Increasing) => 3,
            Shape::Monotone(Decreasing) => 4,
        };
        [
            [
                Self::Sd,
                Self::SdPositiveBias,
                Self::SdNegativeBias,
                Self::SdIncreasing,
                Self::SdDecreasing,
            ],
            [
                Self::Rm,
                Self::RmPositiveBias,
                Self::RmNegativeBias,
                Self::RmIncreasing,
                Self::RmDecreasing,
            ],
            [
                Self::SdRm,
                Self::SdRmPositiveBias,
                Self::SdRmNegativeBias,
                Self::SdRmIncreasing,
                Self::SdRmDecreasing,
            ],
        ][family][variant]
    }
}

/// The identified set of a target: the values consistent with the
/// coefficients and the restriction. Both ends are `None` when the set is
/// empty, as when a second difference of the pre-treatment coefficients
/// exceeds $M$ in absolute value.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IdentifiedSet {
    /// The smallest value.
    pub lower: Option<f64>,
    /// The largest value.
    pub upper: Option<f64>,
}

impl IdentifiedSet {
    fn from_pair(lower: f64, upper: f64) -> Self {
        Self {
            lower: defined(lower),
            upper: defined(upper),
        }
    }
}

/// How the programs behind a row of a summary ended.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowStatus {
    /// Every program the row depends on was solved to the solver's full
    /// tolerances, or to the tighter ones of a retry.
    Solved,
    /// At least one program the row depends on stopped at the solver's
    /// reduced tolerances (`AlmostSolved`), and its solution was used as it
    /// is. A summary with such a row is refused unless
    /// [`Solver::AcceptAlmostSolved`] is set.
    AlmostSolved,
}

impl RowStatus {
    const fn of(counts: SolverCounts) -> Self {
        if counts.almost_solved > 0 {
            Self::AlmostSolved
        } else {
            Self::Solved
        }
    }

    /// The status as a word: `"solved"` or `"almost solved"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Solved => "solved",
            Self::AlmostSolved => "almost solved",
        }
    }
}

/// One row of a summary: the interval at one value of $M$ or $\bar M$.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct SensitivityRow {
    value: f64,
    interval: Option<Interval>,
    identified: Option<IdentifiedSet>,
    method: SensitivityMethod,
    delta: Delta,
    status: RowStatus,
    solver: SolverCounts,
}

impl SensitivityRow {
    /// The value of $M$ or $\bar M$.
    #[must_use]
    pub const fn value(&self) -> f64 {
        self.value
    }

    /// The robust confidence interval at the analysis' level; `None` under
    /// [`SensitivityMethod::IdentifiedSet`], whose set has no confidence
    /// level and is in [`identified`](Self::identified). An end is `None`
    /// where it is undefined and infinite where the set is unbounded.
    #[must_use]
    pub fn interval(&self) -> Option<&Interval> {
        self.interval.as_ref()
    }

    /// The identified set: under [`SensitivityMethod::IdentifiedSet`], and
    /// under the relative-magnitude restriction, where the interval is built
    /// around it. Both ends are `None` when the set is empty.
    #[must_use]
    pub fn identified(&self) -> Option<&IdentifiedSet> {
        self.identified.as_ref()
    }

    /// How the row was computed.
    #[must_use]
    pub const fn method(&self) -> SensitivityMethod {
        self.method
    }

    /// The class of restrictions.
    #[must_use]
    pub const fn delta(&self) -> Delta {
        self.delta
    }

    /// How the programs behind this row ended.
    #[must_use]
    pub const fn status(&self) -> RowStatus {
        self.status
    }

    /// The programs behind this row that needed a retry or ended
    /// `AlmostSolved`, programs shared with other rows included.
    #[must_use]
    pub const fn solver(&self) -> SolverCounts {
        self.solver
    }
}

/// The result of [`Sensitivity::fit`]: one row per value of the
/// restriction's parameter, in the order given.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct SensitivitySummary {
    original: Estimate,
    rows: Vec<SensitivityRow>,
    solver: SolverCounts,
    level: Level,
    diagnostics: Diagnostics,
}

impl SensitivitySummary {
    /// The estimate of the target under exact parallel trends with its
    /// standard error and Wald interval at the analysis' level, as
    /// [`original`].
    #[must_use]
    pub const fn original(&self) -> &Estimate {
        &self.original
    }

    /// The rows.
    #[must_use]
    pub fn rows(&self) -> &[SensitivityRow] {
        &self.rows
    }

    /// The programs of the whole call that needed a retry or ended
    /// `AlmostSolved`. For [`Sensitivity::fit_many`] the call covers every
    /// target.
    #[must_use]
    pub const fn solver(&self) -> SolverCounts {
        self.solver
    }
}

/// The breakdown value of a summary, [`SensitivitySummary::breakdown`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Breakdown {
    /// The largest value of the grid up to which every row excludes zero.
    pub value: f64,
    /// Whether a later row of the grid includes zero, so that the breakdown
    /// value of the restriction lies between [`value`](Self::value) and the
    /// next value of the grid. When it is `false` every row excludes zero,
    /// and the breakdown value of the restriction is at least `value`.
    pub exact: bool,
}

impl SensitivitySummary {
    /// The breakdown value: the largest $M$ or $\bar M$ of the rows, which are
    /// in increasing order, up to which every interval (or identified set,
    /// under [`SensitivityMethod::IdentifiedSet`]) excludes zero. `None`
    /// when the first row includes zero or has an undefined end.
    #[must_use]
    pub fn breakdown(&self) -> Option<Breakdown> {
        let mut breakdown: Option<Breakdown> = None;
        for row in &self.rows {
            let ends = match (row.interval, row.identified) {
                (Some(interval), _) => (interval.lower, interval.upper),
                (None, Some(set)) => (set.lower, set.upper),
                (None, None) => (None, None),
            };
            match ends {
                (Some(lower), Some(upper)) if lower > 0.0 || upper < 0.0 => {
                    breakdown = Some(Breakdown {
                        value: row.value,
                        exact: false,
                    });
                }
                _ => {
                    if let Some(found) = breakdown.as_mut() {
                        found.exact = true;
                    }
                    break;
                }
            }
        }
        breakdown
    }

    /// The confidence level of the intervals.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for SensitivitySummary {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.rows.len(), self.rows.len())
    }

    /// One row per value, with the columns `value`, `estimate`, `se`,
    /// `lower`, `upper`, `identified_lower`, `identified_upper`, `method`,
    /// `delta` and `status`. The estimate and its standard error are those
    /// of [`original`](SensitivitySummary::original), the same in every row.
    /// An undefined number is a null.
    fn to_table(&self) -> Table<'static> {
        let ends = |f: fn(&SensitivityRow) -> Option<f64>| -> Col<'static, f64> {
            let values: Vec<Option<f64>> = self.rows.iter().map(f).collect();
            Col::from_options(&values)
        };
        let text = |f: fn(&SensitivityRow) -> &'static str| -> Vec<String> {
            self.rows.iter().map(|row| f(row).to_owned()).collect()
        };
        Table::builder()
            .col(
                "value",
                Col::from_vec(self.rows.iter().map(|row| row.value).collect()),
            )
            .col("estimate", vec![self.original.estimate; self.rows.len()])
            .col(
                "se",
                Col::from_options(&vec![self.original.se; self.rows.len()]),
            )
            .col("lower", ends(|row| row.interval.and_then(|i| i.lower)))
            .col("upper", ends(|row| row.interval.and_then(|i| i.upper)))
            .col(
                "identified_lower",
                ends(|row| row.identified.and_then(|s| s.lower)),
            )
            .col(
                "identified_upper",
                ends(|row| row.identified.and_then(|s| s.upper)),
            )
            .col("method", text(|row| row.method.label()))
            .col("delta", text(|row| row.delta.label()))
            .col("status", text(|row| row.status.as_str()))
            .build()
            .expect("the columns of a sensitivity summary have one length and distinct names")
    }
}

impl fmt::Display for SensitivitySummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(first) = self.rows.first() else {
            return f.write_str("HonestDiD sensitivity analysis with no rows");
        };
        writeln!(
            f,
            "HonestDiD sensitivity analysis, {}, {}, {} intervals",
            first.delta.label(),
            first.method,
            self.level
        )?;
        writeln!(f, "{:>10} {:>12} {:>12}  status", "value", "lower", "upper")?;
        let end = |value: Option<f64>| value.map_or_else(|| "NA".to_owned(), |v| format!("{v:.6}"));
        for row in &self.rows {
            let (lower, upper) = match (row.interval, row.identified) {
                (Some(interval), _) => (interval.lower, interval.upper),
                (None, Some(set)) => (set.lower, set.upper),
                (None, None) => (None, None),
            };
            writeln!(
                f,
                "{:>10.4} {:>12} {:>12}  {}",
                row.value,
                end(lower),
                end(upper),
                row.status.as_str()
            )?;
        }
        let lines = self.diagnostics.to_string();
        if !lines.is_empty() {
            write!(f, "{lines}")?;
        }
        Ok(())
    }
}

/// `None` for NaN, the engine's mark of an undefined number.
fn defined(value: f64) -> Option<f64> {
    (!value.is_nan()).then_some(value)
}

fn interval(lower: f64, upper: f64, level: Level) -> Interval {
    Interval::new(defined(lower), defined(upper), level)
}

/// The event study in the engine's form.
///
/// The restrictions compare neighbouring coefficients, so the relative
/// periods with the reference among them must be consecutive.
fn engine_input(study: &EventStudy) -> Result<HonestEventStudyInput, Error> {
    if !study.is_consecutive() {
        let periods = study.relative_periods();
        let mut all: Vec<i64> = periods.to_vec();
        all.push(study.reference());
        all.sort_unstable();
        let after_gap = all
            .windows(2)
            .find(|w| w[1].checked_sub(w[0]) != Some(1))
            .map_or(study.reference(), |w| w[1]);
        return Err(InputError::Domain {
            what: "relative_periods",
            value: after_gap as f64,
            domain: "consecutive relative periods with the reference among them; the \
                     smoothness and relative-magnitude restrictions compare neighbouring \
                     periods, so a gap would be read as two adjacent periods (the value is \
                     the first period after a gap)",
            row: None,
        }
        .into());
    }
    let k = study.coefficients().len();
    let covariance = study.covariance();
    let mut rows = Vec::with_capacity(k);
    for i in 0..k {
        let mut row = Vec::with_capacity(k);
        for j in 0..k {
            let value = covariance.get(i, j).filter(|v| v.is_finite());
            row.push(value.ok_or(InputError::NotFinite {
                what: "covariance",
                row: i * k + j,
                column: None,
            })?);
        }
        rows.push(row);
    }
    // Every interval is built from this covariance and its Cholesky factor,
    // and one that is not positive semi-definite has no meaning as a
    // covariance, so it is refused here rather than factored with a ridge.
    let flat: Vec<f64> = rows.iter().flatten().copied().collect();
    let largest = (0..k).map(|i| rows[i][i].abs()).fold(0.0_f64, f64::max);
    let pivot = Pivot::Semidefinite {
        negative_floor: 1e-10 * largest,
        pivot_floor: 1e-12 * largest,
    };
    if cholesky::cholesky_lower(&flat, k, pivot).is_none() {
        return Err(Error::NotPositiveDefinite {
            what: "event-study covariance",
        });
    }
    let label = |period: i64| {
        i32::try_from(period).map_err(|_| InputError::Domain {
            what: "relative_periods",
            value: period as f64,
            domain: "a 32-bit integer",
            row: None,
        })
    };
    let pre_periods = study
        .pre_periods()
        .iter()
        .map(|&p| label(p))
        .collect::<Result<_, _>>()?;
    let post_periods = study
        .post_periods()
        .iter()
        .map(|&p| label(p))
        .collect::<Result<_, _>>()?;
    if study.n_post() == 0 {
        return Err(InputError::Empty {
            what: "post-treatment coefficients",
        }
        .into());
    }
    Ok(HonestEventStudyInput {
        betahat: study.coefficients().to_vec(),
        covariance: rows,
        pre_periods,
        post_periods,
    })
}

/// An event study in unit scale: the coefficients divided by the largest
/// standard error $s$ of any coefficient, the covariance by $s^2$.
///
/// The linear and cone programs have absolute tolerances, so an outcome in
/// large units, such as an income, would leave them unsolved where the same
/// outcome in small units solves. Every restriction is a cone in $\delta$
/// that scales with it, so the interval of $\theta$ at $M$ is $s$ times the
/// interval of $\theta / s$ at $M / s$; $\bar M$ is a ratio and has no
/// scale.
struct UnitScale {
    input: HonestEventStudyInput,
    scale: f64,
}

impl UnitScale {
    fn of(mut input: HonestEventStudyInput) -> Self {
        let largest = input
            .covariance
            .iter()
            .enumerate()
            .map(|(i, row)| row[i])
            .fold(0.0_f64, f64::max);
        let scale = if largest > 0.0 { largest.sqrt() } else { 1.0 };
        for value in &mut input.betahat {
            *value /= scale;
        }
        for value in input.covariance.iter_mut().flatten() {
            *value /= scale * scale;
        }
        Self { input, scale }
    }

    /// The scale of the parameter of `restriction`.
    const fn of_parameter(&self, restriction: &Restriction) -> f64 {
        match restriction {
            Restriction::Smoothness { .. } => self.scale,
            Restriction::RelativeMagnitude { .. } => 1.0,
        }
    }

    /// The given values of the parameter in unit scale, `None` for the
    /// default grid.
    fn values(&self, restriction: &Restriction) -> Option<Vec<f64>> {
        let scale = self.of_parameter(restriction);
        let values = restriction.values()?;
        Some(values.iter().map(|value| value / scale).collect())
    }

    /// The value of the parameter of row `row`: the one given, or the one of
    /// the default grid in the units of the outcome.
    fn value(&self, restriction: &Restriction, row: usize, unit: f64) -> f64 {
        restriction
            .values()
            .map_or(unit * self.of_parameter(restriction), |values| values[row])
    }

    /// An interval in the units of the outcome.
    fn interval(&self, lower: f64, upper: f64, level: Level) -> Interval {
        interval(lower * self.scale, upper * self.scale, level)
    }

    /// An identified set in the units of the outcome.
    fn identified(&self, lower: f64, upper: f64) -> IdentifiedSet {
        IdentifiedSet::from_pair(lower * self.scale, upper * self.scale)
    }

    /// The estimate and interval of a target under exact parallel trends in
    /// the units of the outcome.
    fn original(&self, estimate: f64, se: f64, ends: (f64, f64), level: Level) -> Estimate {
        Estimate::point(estimate * self.scale)
            .with_se(defined(se * self.scale))
            .with_interval(Some(self.interval(ends.0, ends.1, level)))
    }
}

fn inference(level: Level) -> InferenceConfig {
    InferenceConfig {
        confidence_level: level.confidence_value(),
    }
}

fn simulation(bootstrap: Bootstrap, what: &'static str) -> Result<LeastFavorableSimulation, Error> {
    if bootstrap.replicates == 0 {
        return Err(InputError::Domain {
            what,
            value: 0.0,
            domain: "at least one draw",
            row: None,
        }
        .into());
    }
    Ok(LeastFavorableSimulation::new(
        bootstrap.replicates,
        bootstrap.seed.value(),
    ))
}

fn check_values(restriction: &Restriction) -> Result<(), Error> {
    let what = match restriction {
        Restriction::Smoothness { .. } => "M",
        Restriction::RelativeMagnitude { .. } => "Mbar",
    };
    let Some(values) = restriction.values() else {
        return Ok(());
    };
    epistat_core::check::non_empty(what, values.len())?;
    for (row, &value) in values.iter().enumerate() {
        if !value.is_finite() || value < 0.0 {
            return Err(InputError::Domain {
                what,
                value,
                domain: "finite and non-negative",
                row: Some(row),
            }
            .into());
        }
        if row > 0 && value < values[row - 1] {
            return Err(InputError::Unsorted { what, row }.into());
        }
    }
    Ok(())
}

/// The draws of the least-favourable critical value when there are any,
/// and otherwise a placeholder the engine validates but never reads.
fn least_favourable(draws: Option<Bootstrap>) -> Result<LeastFavorableSimulation, Error> {
    match draws {
        Some(bootstrap) => simulation(bootstrap, "least-favourable draws"),
        None => Ok(LeastFavorableSimulation::new(1, 0)),
    }
}

const fn engine_bias(bias: Option<BiasDirection>) -> Option<HonestBiasDirection> {
    match bias {
        Some(BiasDirection::Positive) => Some(HonestBiasDirection::Positive),
        Some(BiasDirection::Negative) => Some(HonestBiasDirection::Negative),
        None => None,
    }
}

const fn engine_monotonicity(
    monotonicity: Option<Monotonicity>,
) -> Option<HonestMonotonicityDirection> {
    match monotonicity {
        Some(Monotonicity::Increasing) => Some(HonestMonotonicityDirection::Increasing),
        Some(Monotonicity::Decreasing) => Some(HonestMonotonicityDirection::Decreasing),
        None => None,
    }
}

/// The estimate of the target and its Wald interval under exact parallel
/// trends, from the post-treatment block of the covariance, as
/// `HonestDiD::constructOriginalCS`.
///
/// The estimand is $\theta = l^\top \tau_{\text{post}}$, estimated by
/// $\hat\theta = l^\top \hat\beta_{\text{post}}$ with standard error
/// $\mathrm{se}(\hat\theta) = \sqrt{l^\top \Sigma_{\text{post}} l}$, where
/// $\Sigma_{\text{post}}$ is the post-treatment block of the covariance. The
/// interval is $\hat\theta \pm z_{1 - \alpha / 2} \thinspace \mathrm{se}(\hat\theta)$.
/// Reference: Rambachan and Roth, reference 1 of the [module](self).
///
/// # Errors
///
/// [`Error::Input`] for a target that does not fit the event study, a
/// covariance entry that is undefined, or no post-treatment coefficient.
pub fn original(study: &EventStudy, target: &Target, level: Level) -> Result<Estimate, Error> {
    wald(&engine_input(study)?, &target.weights(study)?, level)
}

/// [`original`] of the target with these weights.
fn wald(input: &HonestEventStudyInput, weights: &[f64], level: Level) -> Result<Estimate, Error> {
    let set = engine::compute_original_confidence_set(input, weights, inference(level))
        .map_err(Error::from)?;
    Ok(Estimate::point(set.estimate)
        .with_se(defined(set.se))
        .with_interval(Some(interval(set.ci.0, set.ci.1, level))))
}

epistat_core::spec! {
    /// The sensitivity analysis of Rambachan and Roth: for each value of the
    /// restriction's parameter, the identified set or a robust confidence
    /// interval of a target. R's `createSensitivityResults` and
    /// `createSensitivityResults_relativeMagnitudes`.
    ///
    /// The estimand is $\theta = l^\top \tau_{\text{post}}$, partially
    /// identified when $\delta \in \Delta$: the identified set is the
    /// interval from the smallest to the largest $\theta$ over the
    /// $\delta \in \Delta$ whose pre-treatment part equals
    /// $\beta_{\text{pre}}$, found by linear programs. The confidence
    /// intervals cover every $\theta$ in that set; they take the covariance
    /// $\Sigma$ of the event study as given and estimate no variance of
    /// their own. References: Rambachan and Roth, with the conditional test
    /// of Andrews, Roth and Pakes and the fixed-length interval of Armstrong
    /// and Kolesár, references 1 to 3 of the [module](self).
    ///
    /// ```
    /// use epistat_honestdid::prelude::*;
    ///
    /// let study = EventStudy::new(
    ///     vec![0.01, -0.02, 0.3],
    ///     Covariance::from_values(3, &[0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.02])?,
    ///     vec![-3, -2, 0],
    ///     -1,
    /// )?;
    /// let summary = Sensitivity::new(Restriction::Smoothness {
    ///     m: Grid::Values(vec![0.0, 0.05]),
    /// })
    /// .fit(&study, &Target::Period(0))?;
    /// assert_eq!(summary.rows().len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Sensitivity {
        required {
            /// The deviations from parallel trends allowed, with the values
            /// of their parameter.
            restriction / get_restriction: Restriction, r "Mvec";
        }
        optional {
            /// The confidence level of the intervals.
            level / get_level: Level = Level::P95, r "alpha";
            /// A sign or monotonicity restriction added to the restriction.
            shape / get_shape: Shape = Shape::None, r "biasDirection";
            /// What the analysis accepts of a program that ended almost
            /// solved.
            solver / get_solver: Solver = Solver::Error, r _;
        }
        maybe {
            /// How the rows are computed. Unset, `HonestDiD`'s default: the
            /// FLCI under the smoothness restriction, `C-F` with a shape
            /// added; under the relative-magnitude restriction `HonestDiD`'s
            /// default, `C-LF`, draws, so the method must be set with its
            /// draws.
            method / get_method: SensitivityMethod, r "method";
        }
    }
}

impl Sensitivity {
    /// The sensitivity of `target` to violations of parallel trends in
    /// `study`.
    ///
    /// This is [`fit_many`](Self::fit_many) with one target.
    ///
    /// # Errors
    ///
    /// As [`fit_many`](Self::fit_many).
    pub fn fit(
        &self,
        study: &EventStudy,
        target: &Target,
    ) -> Result<SensitivitySummary, FitError<SensitivitySummary, Error>> {
        self.fit_many(study, std::slice::from_ref(target))
            .map(|mut summaries| summaries.remove(0))
            .map_err(|error| error.map_fit(|mut summaries| summaries.remove(0)))
    }

    /// One summary per target of one event study, in the order given.
    ///
    /// Each summary has the bits of [`fit`](Self::fit) for its target alone.
    /// Under the relative-magnitude restriction the targets share the
    /// least-favourable draws, the part of the simulated statistic that does
    /// not depend on the target and the constraint systems, which are
    /// computed once, so the call costs less than one fit per target. The
    /// targets and the values of $\bar M$ or $M$ run in parallel. The
    /// [`solver`](SensitivitySummary::solver) counts of every summary cover
    /// the whole call.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`], holding the summaries, when a program ended
    /// `AlmostSolved` and [`solver`](Self::solver) does not accept it.
    /// Otherwise [`FitError::Failed`] with: [`Error::Input`] for no target,
    /// a target that does not fit the event study, a sensitivity value that
    /// is negative or not finite, an undefined covariance entry, no draws,
    /// or too few pre-treatment coefficients for the default grid;
    /// [`Error::Unsupported`] for a method the restriction does not have
    /// (the FLCI and `C-F` under the relative-magnitude restriction, the
    /// FLCI with a shape) and for no method under the relative-magnitude
    /// restriction; [`Error::Solver`] when a program does not solve, and the
    /// other numerical variants of [`Error`] when a critical value cannot be
    /// found, a target is degenerate or the conditional test accepts no
    /// value of its grid.
    pub fn fit_many(
        &self,
        study: &EventStudy,
        targets: &[Target],
    ) -> Result<Vec<SensitivitySummary>, FitError<Vec<SensitivitySummary>, Error>> {
        let summaries = self.summaries(study, targets)?;
        let solver = summaries
            .first()
            .map_or_else(SolverCounts::default, |summary| summary.solver);
        let diagnostics = Diagnostics::new(Acceptances::none().with_solver(self.solver))
            .with_almost_solved(solver.almost_solved);
        FitError::check_with(summaries, ORIGIN, &diagnostics)
    }

    fn summaries(
        &self,
        study: &EventStudy,
        targets: &[Target],
    ) -> Result<Vec<SensitivitySummary>, Error> {
        let input = engine_input(study)?;
        if targets.is_empty() {
            return Err(InputError::Empty { what: "targets" }.into());
        }
        let weights = targets
            .iter()
            .map(|target| target.weights(study))
            .collect::<Result<Vec<_>, Error>>()?;
        let restriction = &self.restriction;
        check_values(restriction)?;
        let originals = weights
            .iter()
            .map(|weights| wald(&input, weights, self.level))
            .collect::<Result<Vec<_>, Error>>()?;
        let unit = UnitScale::of(input);
        let input = &unit.input;
        let method = match self.method {
            Some(method) => method,
            None => SensitivityMethod::default_for(restriction, self.shape)?,
        };
        let inference = inference(self.level);
        let bias = engine_bias(self.shape.bias());
        let monotonicity = engine_monotonicity(self.shape.monotonicity());
        let delta = Delta::of(restriction, self.shape);
        let values = unit.values(restriction);
        let values = values.as_deref();
        let simulation = least_favourable(method.draws())?;
        let counter = engine::SolverCounter::new();
        let engine_method = method.engine();
        let summaries = match (engine_method, restriction) {
            (None, _) => {
                return self.identified_sets(&unit, &weights, originals, method, delta);
            }
            (Some(engine_method), Restriction::Smoothness { .. }) => {
                if engine_method == SensitivitySummaryMethod::Flci && !self.shape.is_none() {
                    return Err(Error::Unsupported {
                        what: "the FLCI with a sign or monotonicity restriction",
                    });
                }
                if values.is_none() && input.num_pre_periods() == 0 {
                    return Err(InputError::Empty {
                        what: "pre-treatment coefficients",
                    }
                    .into());
                }
                simulation.validate().map_err(Error::from)?;
                weights
                    .par_iter()
                    .map(|weights| {
                        engine::summarize_smoothness_sensitivity_counted(
                            input,
                            inference,
                            weights,
                            Some(engine_method),
                            values,
                            bias,
                            monotonicity,
                            simulation,
                            &counter,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()
            }
            (Some(engine_method), Restriction::RelativeMagnitude { bound, .. }) => {
                if matches!(
                    engine_method,
                    SensitivitySummaryMethod::Flci | SensitivitySummaryMethod::ConditionalFlci
                ) {
                    return Err(Error::Unsupported {
                        what: "the FLCI and C-F under the relative-magnitude restriction",
                    });
                }
                simulation.validate().map_err(Error::from)?;
                let functionals: Vec<&[f64]> = weights.iter().map(Vec::as_slice).collect();
                engine::summarize_relative_magnitude_sensitivity_many_counted(
                    input,
                    inference,
                    &functionals,
                    Some(engine_method),
                    values,
                    Some(engine_bound(*bound)),
                    bias,
                    monotonicity,
                    simulation,
                    &counter,
                )
            }
        }
        .map_err(Error::from)?;
        let solver = counter.counts();
        let level = self.level;
        let accepted = Acceptances::none().with_solver(self.solver);
        Ok(summaries
            .into_iter()
            .zip(originals)
            .map(|(summary, original)| {
                let rows: Vec<SensitivityRow> = summary
                    .rows
                    .into_iter()
                    .enumerate()
                    .map(|(at, row)| SensitivityRow {
                        value: unit.value(restriction, at, row.sensitivity_value),
                        interval: Some(unit.interval(row.lb, row.ub, level)),
                        identified: row.identified.map(|set| unit.identified(set.lb, set.ub)),
                        method,
                        delta,
                        status: RowStatus::of(row.solver),
                        solver: row.solver,
                    })
                    .collect();
                summary_of(original, rows, solver, level, accepted)
            })
            .collect())
    }

    /// The rows of [`SensitivityMethod::IdentifiedSet`], one summary per
    /// target.
    fn identified_sets(
        &self,
        unit: &UnitScale,
        weights: &[Vec<f64>],
        originals: Vec<Estimate>,
        method: SensitivityMethod,
        delta: Delta,
    ) -> Result<Vec<SensitivitySummary>, Error> {
        let restriction = &self.restriction;
        let input = &unit.input;
        let values = match unit.values(restriction) {
            Some(values) => values,
            None => match restriction {
                Restriction::Smoothness { .. } => {
                    engine::default_smoothness_m_values(input).map_err(Error::from)?
                }
                Restriction::RelativeMagnitude { .. } => {
                    engine::default_relative_magnitude_mbar_values()
                }
            },
        };
        let counter = engine::SolverCounter::new();
        let bias = engine_bias(self.shape.bias());
        let monotonicity = engine_monotonicity(self.shape.monotonicity());
        let rows = weights
            .iter()
            .map(|weights| {
                values
                    .iter()
                    .enumerate()
                    .map(|(at, &value)| {
                        let counter = counter.child();
                        let set = match restriction {
                            Restriction::Smoothness { .. } => engine::smoothness_identified_set(
                                input,
                                weights,
                                value,
                                bias,
                                monotonicity,
                                &counter,
                            ),
                            Restriction::RelativeMagnitude { bound, .. } => {
                                engine::relative_magnitude_identified_set(
                                    input,
                                    weights,
                                    value,
                                    engine_bound(*bound),
                                    bias,
                                    monotonicity,
                                    &counter,
                                )
                            }
                        }
                        .map_err(Error::from)?;
                        let solver = counter.counts();
                        Ok(SensitivityRow {
                            value: unit.value(restriction, at, value),
                            interval: None,
                            identified: Some(unit.identified(set.lb, set.ub)),
                            method,
                            delta,
                            status: RowStatus::of(solver),
                            solver,
                        })
                    })
                    .collect::<Result<Vec<_>, Error>>()
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let solver = counter.counts();
        let accepted = Acceptances::none().with_solver(self.solver);
        Ok(rows
            .into_iter()
            .zip(originals)
            .map(|(rows, original)| summary_of(original, rows, solver, self.level, accepted))
            .collect())
    }
}

/// A summary with its diagnostics: the programs of the call that ended
/// almost solved, and the acceptance in force.
fn summary_of(
    original: Estimate,
    rows: Vec<SensitivityRow>,
    solver: SolverCounts,
    level: Level,
    accepted: Acceptances,
) -> SensitivitySummary {
    SensitivitySummary {
        original,
        rows,
        solver,
        level,
        diagnostics: Diagnostics::new(accepted).with_almost_solved(solver.almost_solved),
    }
}

const fn engine_bound(bound: RmBound) -> HonestRelativeMagnitudeBound {
    match bound {
        RmBound::ParallelTrends => HonestRelativeMagnitudeBound::ParallelTrendsDeviation,
        RmBound::LinearTrend => HonestRelativeMagnitudeBound::LinearTrendDeviation,
    }
}

/// A one-sided confidence level: an upper bound at `OneSided(level)` uses the
/// quantile $z_{1 - \alpha}$ of `level`'s $\alpha$, where a two-sided
/// interval at the same level uses $z_{1 - \alpha / 2}$.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OneSided(pub Level);

/// The largest one-sided upper confidence bound, at the one-sided level
/// `level`, of the absolute second differences of the pre-treatment
/// coefficients: a value of $M$ that the pre-trends support. With
/// $\hat\beta_{-K}, \dots, \hat\beta_{-1}$ the pre-treatment coefficients
/// and the reference coefficient $\hat\beta_0 = 0$ after them, $d_j$ the
/// $K - 1$ second differences
/// $\hat\beta_{j+1} - 2 \hat\beta_j + \hat\beta_{j-1}$,
/// $j = -K + 1, \dots, -1$, and
/// $\mathrm{se}(d_j)$ their standard errors from the pre-treatment block of
/// the covariance, it is
///
/// $$
/// \max\Bigl(0, \max_j \bigl(\lvert d_j \rvert + z_{1 - \alpha} \thinspace \mathrm{se}(d_j)\bigr)\Bigr),
/// $$
///
/// R's `DeltaSD_upperBound_Mpre`. With
/// `OneSided(Level::alpha(0.05)?)` it is the upper end of `HonestDiD`'s
/// default grid of $M$.
///
/// # Errors
///
/// [`Error::Input`] for fewer than two pre-treatment coefficients, relative
/// periods that are not consecutive, or an undefined covariance entry.
pub fn smoothness_bound_from_pretrends(
    study: &EventStudy,
    OneSided(level): OneSided,
) -> Result<f64, Error> {
    let input = engine_input(study)?;
    if input.num_pre_periods() < 2 {
        return Err(InputError::Length {
            what: "pre-treatment coefficients, at least",
            expected: 2,
            found: input.num_pre_periods(),
        }
        .into());
    }
    engine::estimate_smoothness_upper_bound_from_pretrends(&input, level.alpha_value())
        .map_err(Error::from)
}

/// How the pointwise level of a joint region is chosen.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum JointCalibration {
    /// Each of the $k$ intervals at level $1 - \alpha / k$.
    #[default]
    Bonferroni,
    /// The pointwise level of a max-$\lvert t \rvert$ critical value simulated from a
    /// normal distribution with the covariance of the $k$ targets, with the
    /// given draws and seed.
    Gaussian(Bootstrap),
}

/// The targets of a joint region.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Directions {
    /// The coefficient of each post-treatment period: the path.
    #[default]
    Periods,
    /// The given weights over the post-treatment coefficients, one target
    /// each.
    Weights(Vec<Vec<f64>>),
    /// The optimisation surface: the unit directions, their pairwise
    /// contrasts and random unit directions, the highest-variance ones
    /// refined by Nelder-Mead.
    Surface(Surface),
    /// The optimisation surface, with random directions added in batches
    /// until the pointwise level changes by less than a tolerance.
    AdaptiveSurface(Surface, Adaptive),
}

/// The directions of the optimisation surface.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Surface {
    /// Include the unit direction of each post-treatment period.
    pub basis: bool,
    /// Include the pairwise contrasts of the post-treatment periods.
    pub pairwise_contrasts: bool,
    /// The number of random unit directions and their seed.
    pub random: Bootstrap,
}

impl Surface {
    /// The unit directions and the pairwise contrasts, with `random` random
    /// unit directions drawn from `seed`.
    #[must_use]
    pub const fn new(random: usize, seed: Seed) -> Self {
        Self {
            basis: true,
            pairwise_contrasts: true,
            random: Bootstrap::new(random, seed),
        }
    }
}

/// The growth of the adaptive optimisation surface.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Adaptive {
    /// Random directions added per iteration, positive.
    pub batch: usize,
    /// Random directions needed before the surface can count as converged.
    pub min_random: usize,
    /// The change of the pointwise level below which the surface has
    /// converged, finite and non-negative.
    pub tolerance: f64,
    /// Iterations at most, positive.
    pub max_iterations: usize,
}

impl Default for Adaptive {
    fn default() -> Self {
        let defaults = HonestOptimizationSurfaceAdaptiveConfig::default_for_production();
        Self {
            batch: defaults.random_batch_size,
            min_random: defaults.min_random_for_convergence,
            tolerance: defaults.pointwise_tolerance,
            max_iterations: defaults.max_iterations,
        }
    }
}

/// How each target's interval in a joint region is computed.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum JointMethod {
    /// The conditional interval of each target: with the region's
    /// [`FirstStage`] under the relative-magnitude restriction, `C-F` under
    /// the smoothness restriction.
    #[default]
    Conditional,
    /// The fixed-length interval of each target, for [`Directions::Periods`]
    /// and [`Directions::Weights`].
    Flci,
}

/// The first stage of the conditional test under the relative-magnitude
/// restriction. R's `hybrid_flag`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum FirstStage {
    /// The conditional test alone (`"ARP"`).
    None,
    /// The least-favourable first stage (`C-LF`, `"LF"`). Its critical value
    /// is exact or simulated from these draws, as for
    /// [`SensitivityMethod::ConditionalLeastFavourable`]. `HonestDiD`'s R
    /// default is 1,000 draws from seed 0.
    LeastFavourable(Bootstrap),
}

epistat_core::spec! {
    /// A joint confidence region for several targets under a restriction
    /// at one value of its parameter: one robust interval per target at a
    /// pointwise level that makes them cover jointly at the requested
    /// level, by Bonferroni or by a simulated max-$\lvert t \rvert$ critical
    /// value.
    /// These regions are epistat's; `HonestDiD` has no joint regions, and
    /// the optimisation surface approximates, without reproducing, the full
    /// set of directions.
    ///
    /// The restriction has exactly one value. Under [`RmBound::LinearTrend`]
    /// the targets are the periods or given weights, and each interval is the
    /// one [`Sensitivity`] gives at the pointwise level.
    ///
    /// The estimands are the targets $\theta_k = l_k^\top \tau_{\text{post}}$,
    /// $k = 1, \dots, K$. Each interval is the robust interval of one target
    /// at the pointwise level $1 - \alpha_{\text{pw}}$. Under Bonferroni
    /// $\alpha_{\text{pw}} = \alpha / K$. Under the simulated calibration
    /// $c$ is the $1 - \alpha$ quantile of $\max_k \lvert Z_k \rvert$ over
    /// draws of $Z \sim N(0, R)$, with $R$ the correlation matrix of the
    /// targets' estimates $l_k^\top \hat\beta_{\text{post}}$, and
    /// $1 - \alpha_{\text{pw}} = 2 \Phi(c) - 1$. The covariance $\Sigma$ of
    /// the event study is taken as given. Reference: Rambachan and Roth,
    /// reference 1 of the [module](self), for each interval; the joint
    /// calibration is epistat's.
    #[derive(Clone, Debug, PartialEq)]
    pub struct JointPath {
        required {
            /// The deviations from parallel trends allowed, with exactly one
            /// value of their parameter.
            restriction / get_restriction: Restriction, r _;
        }
        optional {
            /// The joint confidence level of the region.
            level / get_level: Level = Level::P95, r _;
            /// The value each target is tested against.
            null / get_null: f64 = 0.0, r _;
            /// The targets.
            directions / get_directions: Directions = Directions::Periods, r _;
            /// How each interval is computed.
            method / get_method: JointMethod = JointMethod::Conditional, r _;
            /// How the pointwise level is chosen.
            calibration / get_calibration: JointCalibration = JointCalibration::Bonferroni, r _;
            /// What the region accepts of an adaptive surface that did not
            /// settle within its iterations; by default nothing, and the
            /// region is refused with the fit inside.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What the region accepts of a program that ended almost
            /// solved.
            solver / get_solver: Solver = Solver::Error, r _;
        }
        maybe {
            /// The first stage of the conditional test under the
            /// relative-magnitude restriction, required there; refused under
            /// the smoothness restriction, whose conditional intervals are
            /// `C-F`.
            first_stage / get_first_stage: FirstStage, r "hybrid_flag";
        }
    }
}

/// One target of a joint region.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct JointPathPoint {
    period: Option<i64>,
    weights: Vec<f64>,
    original: Estimate,
    robust: Interval,
    identified: IdentifiedSet,
    robustly_significant: bool,
}

impl JointPathPoint {
    /// The relative period, for [`Directions::Periods`].
    #[must_use]
    pub const fn period(&self) -> Option<i64> {
        self.period
    }

    /// The weights of the target over the post-treatment coefficients.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The estimate under exact parallel trends, with its standard error and
    /// its interval at the pointwise level.
    #[must_use]
    pub const fn original(&self) -> &Estimate {
        &self.original
    }

    /// The robust interval at the pointwise level.
    #[must_use]
    pub const fn robust(&self) -> &Interval {
        &self.robust
    }

    /// The identified set.
    #[must_use]
    pub const fn identified(&self) -> &IdentifiedSet {
        &self.identified
    }

    /// Whether [`JointPath::null`] lies outside the robust interval.
    #[must_use]
    pub const fn robustly_significant(&self) -> bool {
        self.robustly_significant
    }
}

/// What the optimisation surface did.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceDiagnostics {
    directions: usize,
    random: usize,
    iterations: usize,
    converged: bool,
}

impl SurfaceDiagnostics {
    /// The directions of the region.
    #[must_use]
    pub const fn directions(&self) -> usize {
        self.directions
    }

    /// How many of them are random.
    #[must_use]
    pub const fn random(&self) -> usize {
        self.random
    }

    /// Iterations run.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the pointwise level settled within the tolerance.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

/// The result of [`JointPath::fit`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct JointPathRegion {
    level: Level,
    pointwise_level: Level,
    critical_value: f64,
    value: f64,
    points: Vec<JointPathPoint>,
    surface: Option<SurfaceDiagnostics>,
    solver: SolverCounts,
    diagnostics: Diagnostics,
}

impl JointPathRegion {
    /// The joint level asked for.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }

    /// The pointwise confidence level of each interval.
    #[must_use]
    pub const fn pointwise_level(&self) -> Level {
        self.pointwise_level
    }

    /// The critical value of each interval at the pointwise level: the
    /// simulated max-$\lvert t \rvert$ critical value under
    /// [`JointCalibration::Gaussian`], and $z_{1 - \alpha / (2 k)}$ for $k$
    /// targets under [`JointCalibration::Bonferroni`], the normal quantile of
    /// the pointwise level. With one target it is $z_{1 - \alpha / 2}$ under
    /// either.
    #[must_use]
    pub const fn critical_value(&self) -> f64 {
        self.critical_value
    }

    /// The value of $M$ or $\bar M$.
    #[must_use]
    pub const fn value(&self) -> f64 {
        self.value
    }

    /// One point per target.
    #[must_use]
    pub fn points(&self) -> &[JointPathPoint] {
        &self.points
    }

    /// For the optimisation surfaces.
    #[must_use]
    pub fn surface(&self) -> Option<&SurfaceDiagnostics> {
        self.surface.as_ref()
    }

    /// The programs of the call that needed a retry or ended
    /// `AlmostSolved`.
    #[must_use]
    pub const fn solver(&self) -> SolverCounts {
        self.solver
    }
}

impl Fitted for JointPathRegion {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.points.len(), self.points.len())
    }

    /// One row per target, with the columns `period`, `estimate`, `se`,
    /// `robust_lower`, `robust_upper`, `identified_lower`,
    /// `identified_upper` and `robustly_significant`. An undefined number is
    /// a null.
    fn to_table(&self) -> Table<'static> {
        let numbers = |f: &dyn Fn(&JointPathPoint) -> Option<f64>| -> Col<'static, f64> {
            let values: Vec<Option<f64>> = self.points.iter().map(f).collect();
            Col::from_options(&values)
        };
        let periods: Vec<Option<i64>> = self.points.iter().map(|point| point.period).collect();
        Table::builder()
            .col("period", Col::from_options(&periods))
            .col("estimate", numbers(&|point| Some(point.original.estimate)))
            .col("se", numbers(&|point| point.original.se))
            .col("robust_lower", numbers(&|point| point.robust.lower))
            .col("robust_upper", numbers(&|point| point.robust.upper))
            .col("identified_lower", numbers(&|point| point.identified.lower))
            .col("identified_upper", numbers(&|point| point.identified.upper))
            .col(
                "robustly_significant",
                self.points
                    .iter()
                    .map(|point| point.robustly_significant)
                    .collect::<Vec<bool>>(),
            )
            .build()
            .expect("the columns of a joint region have one length and distinct names")
    }
}

impl fmt::Display for JointPathRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Joint region at {} (pointwise {}), value {}",
            self.level, self.pointwise_level, self.value
        )?;
        let end = |value: Option<f64>| value.map_or_else(|| "NA".to_owned(), |v| format!("{v:.6}"));
        for (i, point) in self.points.iter().enumerate() {
            let label = point.period.map_or_else(
                || format!("direction {}", i + 1),
                |period| format!("period {period}"),
            );
            writeln!(
                f,
                "{label:>14} {:>12} {:>12}{}",
                end(point.robust.lower),
                end(point.robust.upper),
                if point.robustly_significant {
                    "  *"
                } else {
                    ""
                }
            )?;
        }
        let lines = self.diagnostics.to_string();
        if !lines.is_empty() {
            write!(f, "{lines}")?;
        }
        Ok(())
    }
}

impl JointPath {
    /// The joint region of `study`'s targets.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`], holding the region, when a program ended
    /// `AlmostSolved` and [`solver`](Self::solver) does not accept it, or an
    /// adaptive surface did not settle and
    /// [`policy`](Self::policy) does not accept it.
    /// Otherwise [`FitError::Failed`] with: [`Error::Input`] for a
    /// restriction without exactly one value, a value that is negative or
    /// not finite, directions of the wrong length or all zero, no draws, or
    /// an undefined covariance entry; [`Error::Unsupported`] for the
    /// FLCI and the optimisation surface under the linear-trend bound, the
    /// FLCI on the optimisation surface, no first
    /// stage under the relative-magnitude restriction or one under the
    /// smoothness restriction; [`Error::Solver`] when a program does not
    /// solve, and the other numerical variants of [`Error`] when a critical
    /// value cannot be found or a direction is degenerate.
    pub fn fit(
        &self,
        study: &EventStudy,
    ) -> Result<JointPathRegion, FitError<JointPathRegion, Error>> {
        let region = self.region(study)?;
        let diagnostics = region.diagnostics.clone();
        FitError::check_with(region, ORIGIN, &diagnostics)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one dispatch over the directions and the method, each arm short"
    )]
    fn region(&self, study: &EventStudy) -> Result<JointPathRegion, Error> {
        let unit = UnitScale::of(engine_input(study)?);
        let input = &unit.input;
        let null = self.null / unit.scale;
        let restriction = &self.restriction;
        check_values(restriction)?;
        let Some(&[value]) = restriction.values() else {
            return Err(InputError::Length {
                what: "values of the restriction",
                expected: 1,
                found: restriction.values().map_or(0, <[f64]>::len),
            }
            .into());
        };
        let sensitivity = match restriction {
            Restriction::Smoothness { .. } => HonestSensitivity::Smoothness(value / unit.scale),
            Restriction::RelativeMagnitude {
                bound: RmBound::ParallelTrends,
                ..
            } => HonestSensitivity::RelativeMagnitude(value),
            Restriction::RelativeMagnitude {
                bound: RmBound::LinearTrend,
                ..
            } => return self.linear_trend_region(study, value),
        };
        let (hybrid, draws) = match (sensitivity, self.first_stage) {
            (HonestSensitivity::Smoothness(_), None) => (RelativeMagnitudeHybrid::ArpOnly, None),
            (HonestSensitivity::Smoothness(_), Some(_)) => {
                return Err(Error::Unsupported {
                    what: "a first stage under the smoothness restriction, whose conditional \
                           intervals in a joint region are C-F",
                });
            }
            (HonestSensitivity::RelativeMagnitude(_), Some(FirstStage::None)) => {
                (RelativeMagnitudeHybrid::ArpOnly, None)
            }
            (HonestSensitivity::RelativeMagnitude(_), Some(FirstStage::LeastFavourable(b))) => {
                (RelativeMagnitudeHybrid::LeastFavorable, Some(b))
            }
            (HonestSensitivity::RelativeMagnitude(_), None) => {
                return Err(Error::Unsupported {
                    what: "a joint region under the relative-magnitude restriction without a \
                           first stage; set `.first_stage(FirstStage::LeastFavourable(\
                           Bootstrap::new(1_000, Seed(0))))` for HonestDiD's C-LF draws, or \
                           `FirstStage::None` for the conditional test alone",
                });
            }
        };
        let inference = inference(self.level);
        let rm_config = RelativeMagnitudeConfidenceSetConfig {
            hybrid,
            ..RelativeMagnitudeConfidenceSetConfig::from_inference(
                inference,
                least_favourable(draws)?,
            )
        };
        let joint_config = joint_config(self.calibration)?;
        let counter = engine::SolverCounter::new();
        let n_post = input.num_post_periods();
        let level = self.level;
        let accepted = Acceptances::none()
            .with_policy(self.policy)
            .with_solver(self.solver);
        let finish = |points: Vec<JointPathPoint>,
                      pointwise_level: Level,
                      critical_value: f64,
                      surface: Option<SurfaceDiagnostics>| {
            let solver = counter.counts();
            let mut diagnostics =
                Diagnostics::new(accepted).with_almost_solved(solver.almost_solved);
            if let Some(surface) = surface {
                diagnostics = diagnostics.with_convergence(surface.converged, surface.iterations);
            }
            JointPathRegion {
                level,
                pointwise_level,
                critical_value,
                value,
                points,
                surface,
                solver,
                diagnostics,
            }
        };
        let directions = match &self.directions {
            Directions::Weights(weights) => {
                for direction in weights {
                    Target::Weights(direction.clone()).weights(study)?;
                }
                if weights.is_empty() {
                    return Err(InputError::Empty { what: "directions" }.into());
                }
                Some(weights.clone())
            }
            Directions::Periods | Directions::Surface(_) | Directions::AdaptiveSurface(..) => None,
        };
        if self.method == JointMethod::Flci {
            let sets = directions.unwrap_or_else(|| unit_directions(n_post));
            let periods = matches!(self.directions, Directions::Periods);
            if !matches!(
                self.directions,
                Directions::Periods | Directions::Weights(_)
            ) {
                return Err(Error::Unsupported {
                    what: "the FLCI on the optimisation surface",
                });
            }
            let result = match sensitivity {
                HonestSensitivity::RelativeMagnitude(mbar) => {
                    let problem = engine::build_relative_magnitude_multi_flci_problem(
                        input, &sets, mbar, inference, &counter,
                    )
                    .map_err(Error::from)?;
                    engine::compute_relative_magnitude_multi_flci_with_config(
                        &problem,
                        rm_config,
                        joint_config,
                        &counter,
                    )
                }
                HonestSensitivity::Smoothness(m) => {
                    let problem = engine::build_smoothness_multi_flci_problem(
                        input, &sets, m, inference, &counter,
                    )
                    .map_err(Error::from)?;
                    engine::compute_smoothness_multi_flci_with_config(
                        &problem,
                        SmoothnessFlciConfig::default_for_production(),
                        joint_config,
                        &counter,
                    )
                }
            }
            .map_err(Error::from)?;
            let pointwise = pointwise_level(result.pointwise_confidence_level)?;
            let points = result
                .points
                .into_iter()
                .enumerate()
                .map(|(i, point)| {
                    let original = engine::compute_original_confidence_set(
                        input,
                        &point.post_weights,
                        inference,
                    )
                    .map_err(Error::from)?;
                    Ok(JointPathPoint {
                        period: periods.then(|| study.post_periods()[i]),
                        original: unit.original(
                            original.estimate,
                            original.se,
                            point.original_ci,
                            pointwise,
                        ),
                        robust: unit.interval(point.flci.0, point.flci.1, pointwise),
                        identified: unit.identified(point.identified_set.0, point.identified_set.1),
                        robustly_significant: point.robustly_significant,
                        weights: point.post_weights,
                    })
                })
                .collect::<Result<_, Error>>()?;
            return Ok(finish(
                points,
                pointwise,
                result.calibrated_max_t_critical_value,
                None,
            ));
        }
        let region = match &self.directions {
            Directions::Periods => {
                let region = engine::assess_honest_event_study_joint_path_region_with_config(
                    input,
                    sensitivity,
                    inference,
                    null,
                    rm_config,
                    joint_config,
                    &counter,
                )
                .map_err(Error::from)?;
                let pointwise = pointwise_level(region.pointwise_confidence_level)?;
                let points = region
                    .points
                    .into_iter()
                    .enumerate()
                    .map(|(i, point)| {
                        let mut weights = vec![0.0; n_post];
                        weights[i] = 1.0;
                        joint_point(
                            &unit,
                            Some(i64::from(point.post_period)),
                            weights,
                            &point.assessment,
                            pointwise,
                        )
                    })
                    .collect();
                return Ok(finish(
                    points,
                    pointwise,
                    region.calibrated_max_t_critical_value,
                    None,
                ));
            }
            Directions::Weights(_) => {
                engine::assess_honest_event_study_directional_region_with_config(
                    input,
                    directions.as_deref().unwrap_or_default(),
                    sensitivity,
                    inference,
                    null,
                    rm_config,
                    joint_config,
                    &counter,
                )
            }
            Directions::Surface(surface) => {
                engine::assess_honest_event_study_optimization_surface_region_with_config(
                    input,
                    sensitivity,
                    inference,
                    null,
                    rm_config,
                    joint_config,
                    engine_surface(*surface),
                    &counter,
                )
            }
            Directions::AdaptiveSurface(surface, adaptive) => {
                engine::assess_honest_event_study_optimization_surface_region_adaptive_with_config(
                    input,
                    sensitivity,
                    inference,
                    null,
                    HonestOptimizationSurfaceAdaptiveRunConfig {
                        relative_magnitude: rm_config,
                        joint: joint_config,
                        surface: engine_surface(*surface),
                        adaptive: HonestOptimizationSurfaceAdaptiveConfig {
                            random_batch_size: adaptive.batch,
                            min_random_for_convergence: adaptive.min_random,
                            pointwise_tolerance: adaptive.tolerance,
                            max_iterations: adaptive.max_iterations,
                        },
                    },
                    &counter,
                )
            }
        }
        .map_err(Error::from)?;
        let pointwise = pointwise_level(region.pointwise_confidence_level)?;
        let diagnostics = region.diagnostics;
        let surface = match &self.directions {
            Directions::Surface(_) | Directions::AdaptiveSurface(..) => Some(SurfaceDiagnostics {
                directions: diagnostics.direction_count,
                random: diagnostics.random_direction_count,
                iterations: diagnostics.iterations_run,
                converged: diagnostics.converged,
            }),
            Directions::Periods | Directions::Weights(_) => None,
        };
        let points = region
            .points
            .into_iter()
            .map(|point| {
                joint_point(
                    &unit,
                    None,
                    point.post_weights,
                    &point.assessment,
                    pointwise,
                )
            })
            .collect();
        Ok(finish(
            points,
            pointwise,
            region.calibrated_max_t_critical_value,
            surface,
        ))
    }
}

impl JointPath {
    /// The region under [`RmBound::LinearTrend`]: the interval of each
    /// target from [`Sensitivity`] at the pointwise level.
    fn linear_trend_region(
        &self,
        study: &EventStudy,
        value: f64,
    ) -> Result<JointPathRegion, Error> {
        let unsupported = |what| Err(Error::Unsupported { what });
        if self.method == JointMethod::Flci {
            return unsupported("the FLCI under the linear-trend bound");
        }
        let method = match self.first_stage {
            Some(FirstStage::None) => SensitivityMethod::Conditional,
            Some(FirstStage::LeastFavourable(draws)) => {
                SensitivityMethod::ConditionalLeastFavourable(draws)
            }
            None => {
                return unsupported(
                    "a joint region under the relative-magnitude restriction without a first \
                     stage",
                );
            }
        };
        let (targets, periods): (Vec<Target>, Vec<Option<i64>>) = match &self.directions {
            Directions::Periods => (study.post_periods().iter())
                .map(|&period| (Target::Period(period), Some(period)))
                .unzip(),
            Directions::Weights(weights) => (weights.iter())
                .map(|weights| (Target::Weights(weights.clone()), None))
                .unzip(),
            Directions::Surface(_) | Directions::AdaptiveSurface(..) => {
                return unsupported("the optimisation surface under the linear-trend bound");
            }
        };
        let weights = (targets.iter())
            .map(|target| target.weights(study))
            .collect::<Result<Vec<_>, Error>>()?;
        let calibration = joint_config(self.calibration)?;
        let input = engine_input(study)?;
        let (confidence, critical_value) = engine::calibrate_directional_region(
            &input,
            &weights,
            inference(self.level),
            calibration,
        )
        .map_err(Error::from)?;
        let pointwise_level = pointwise_level(confidence)?;
        let summaries = Sensitivity::new(Restriction::RelativeMagnitude {
            mbar: Grid::Values(vec![value]),
            bound: RmBound::LinearTrend,
        })
        .method(method)
        .level(pointwise_level)
        .summaries(study, &targets)?;
        let solver = (summaries.first()).map_or_else(SolverCounts::default, |first| first.solver);
        let points = (summaries.into_iter().zip(weights).zip(periods))
            .map(|((summary, weights), period)| {
                let row = &summary.rows[0];
                let robust = row.interval.ok_or(Error::Unsupported {
                    what: "a joint region without intervals",
                })?;
                let outside = |lower: Option<f64>, upper: Option<f64>| {
                    lower.is_some_and(|lower| lower > self.null)
                        || upper.is_some_and(|upper| upper < self.null)
                };
                Ok(JointPathPoint {
                    period,
                    weights,
                    robustly_significant: outside(robust.lower, robust.upper),
                    identified: row.identified.unwrap_or(IdentifiedSet {
                        lower: None,
                        upper: None,
                    }),
                    robust,
                    original: summary.original,
                })
            })
            .collect::<Result<_, Error>>()?;
        let accepted = Acceptances::none()
            .with_policy(self.policy)
            .with_solver(self.solver);
        Ok(JointPathRegion {
            level: self.level,
            pointwise_level,
            critical_value,
            value,
            points,
            surface: None,
            solver,
            diagnostics: Diagnostics::new(accepted).with_almost_solved(solver.almost_solved),
        })
    }
}

/// The engine's configuration of a joint calibration.
fn joint_config(calibration: JointCalibration) -> Result<HonestJointPathConfig, Error> {
    Ok(match calibration {
        JointCalibration::Bonferroni => HonestJointPathConfig::bonferroni(),
        JointCalibration::Gaussian(bootstrap) => {
            HonestJointPathConfig::gaussian(simulation(bootstrap, "calibration draws")?)
        }
    })
}

fn unit_directions(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect()
}

const fn engine_surface(surface: Surface) -> HonestOptimizationSurfaceConfig {
    HonestOptimizationSurfaceConfig {
        include_basis: surface.basis,
        include_pairwise_contrasts: surface.pairwise_contrasts,
        random_unit_directions: surface.random.replicates,
        random_seed: surface.random.seed.value(),
    }
}

fn pointwise_level(confidence: f64) -> Result<Level, Error> {
    Level::confidence(confidence).map_err(|_| Error::CriticalValue {
        what: "pointwise confidence level of the joint region",
    })
}

fn joint_point(
    unit: &UnitScale,
    period: Option<i64>,
    weights: Vec<f64>,
    assessment: &HonestAssessment,
    pointwise: Level,
) -> JointPathPoint {
    JointPathPoint {
        period,
        weights,
        original: unit.original(
            assessment.estimate,
            assessment.se,
            assessment.original_ci,
            pointwise,
        ),
        robust: unit.interval(assessment.robust_ci.0, assessment.robust_ci.1, pointwise),
        identified: unit.identified(assessment.identified_set.0, assessment.identified_set.1),
        robustly_significant: assessment.robustly_significant,
    }
}
