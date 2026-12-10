//! Cox regression with time-transform covariates, as `coxph(..., tt = )`.
//!
//! A covariate whose effect depends on time enters the partial likelihood as a
//! function $g(x, t)$ of its value and of the event time $t$ at which it is
//! evaluated, for example $x \log t$ for a hazard ratio that drifts with log
//! time \[1\]. The value of $g$ is not a property of the row, so the data cannot
//! be fitted as they stand. [`fit_tt`] expands them as `coxph` does and fits the
//! expansion with [`Cox::fit`](crate::cox::Cox::fit).
//!
//! # Algorithm
//!
//! Take the weighted rows, apply the tie rule to the times, and work within
//! each stratum. For each distinct time $t$ at which a row of the stratum has
//! the event, the risk set is $R(t)$, the rows with $a_j < t \le t_j$ (every row
//! with $t_j \ge t$ when there is no entry time). Each row $j$ of $R(t)$ gives one
//! row of the expansion, with
//!
//! - exit time $t$,
//! - status 1 if the row has the event at $t$, otherwise 0,
//! - covariates $g_k(x_{jk}, t)$ for a transformed column $k$, $x_{jk}$ otherwise,
//! - weight, cluster and offset of row $j$,
//! - stratum the risk set (stratum, $t$).
//!
//! The expansion is fitted as right-censored data in which every risk set is a
//! stratum. A stratum with one event time has the partial likelihood term
//! $\sum_{j \in D(t)} (\beta^\top x_j - \log S_0(t))$ of that time and no other, so the
//! sum over the risk sets is the partial likelihood of the original data with
//! the covariates evaluated at each event time \[2\]. Ties among events at one
//! time are handled inside the risk set by the rule of `Cox::ties`, so
//! Breslow and Efron are as in a fit without a transform. Rows of weight zero
//! are left out. A row with another status code than the cause modelled is
//! censored in the risk sets and not an event.
//!
//! The model-based and robust variances, the tests and the iteration are those
//! of the fit of the expansion. With a cluster, the robust variance sums the
//! score residuals of the expanded rows within the cluster, so a subject
//! appears once for each event time it is at risk at, as in `coxph`.
//!
//! # The transform
//!
//! `coxph` takes an R function of the covariate, the time, the risk set and the
//! weights. A closure cannot cross a binding to R or Python, so
//! [`TimeTransform`] has the transforms that a binding can name:
//! $x t$, $x \log t$, $x \mathbf{1}(t > \text{cut})$ and the default of `coxph`,
//! $(r - 1/2) / (m - r + 1/2)$ with $r$ the rank of `x` among the $m$ rows of
//! the risk set, the odds of the rank where O'Brien's transform \[3\] takes
//! their logit. It
//! also takes a closure of `(x, t)` and a closure of a whole risk set, which
//! the transforms that look across rows need. The closures see one column at
//! a time, as `coxph`'s `tt` does, and cannot depend on other covariates.
//!
//! # Size of the expansion
//!
//! The expansion has one row for each pair of an event time and a row at risk
//! at it. With $n$ rows and $m$ distinct event times it is about $n m / 2$ rows
//! when nobody is censored early, which is $10^{12}$ rows for $10^7$ rows and $10^5$
//! times. [`fit_tt`] counts the rows first, in one sort and $m$ binary
//! searches, and refuses when `TtOptions::max_expanded_rows` is exceeded or the
//! count is more than a `u32` addresses. Each row of the expansion takes
//! $8 p + 8$ bytes for the covariates and the exit time, 4 for its stratum, 4
//! for the index of its source row, 4 for the status, and 8 more for each of a
//! weight, a cluster code and an offset when present. The expansion is built in
//! memory and not streamed, because [`Cox::fit`](crate::cox::Cox::fit) reads its design matrix many times.
//! At register scale, coarsen the times first (by calendar month, for
//! example) or sample the risk sets, which this function does not do.
//!
//! The rows of a stratum with entry times are found by a scan of the rows with
//! $t_j \ge t$, which costs the rows that have not yet entered as well, so a
//! stratum with long delayed entry costs more than its expansion.
//!
//! # References
//!
//! 1. Therneau TM, Grambsch PM. Modeling survival data: extending the Cox
//!    model. New York: Springer; 2000. Section 6.2, time-dependent
//!    coefficients, and the survival vignette "Using time dependent covariates
//!    and time dependent coefficients in the Cox model".
//! 2. Cox DR. Regression models and life-tables. J R Stat Soc B
//!    1972;34(2):187-220.
//! 3. O'Brien PC. A non-parametric test for association with a censored
//!    variable. Biometrics 1978;34(2):243-50. doi:10.2307/2530013

use std::cmp::Ordering;
use std::fmt;

use epistat_core::InputError;
use epistat_linalg::{Mat, MatRef};

use super::design::{Cox, CoxModelFit, fit};
use crate::check::{check_lengths, check_row_count, refuse_non_finite_matrix};
use crate::error::{Error, Result};
use crate::order::sort_by_key;
use crate::surv::{SurvBuf, SurvData};
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;
use epistat_kernels::math;

/// A function of the values of one covariate in a risk set. It receives the
/// event time, the covariate values and the case weights of the risk set, and
/// writes one transformed value per row into the last argument. The three
/// slices have the same length. Closures are `Sync` so that the transforms can
/// be shared across the threads of a caller.
pub type RiskSetTransform<'a> = dyn Fn(f64, &[f64], &[f64], &mut [f64]) + Sync + 'a;

/// How one covariate is transformed at an event time `t`.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum TimeTransform<'a> {
    /// $x t$.
    Product,
    /// $x \log t$. The event times must be positive.
    LogProduct,
    /// $x \mathbf{1}(t > \text{cut})$, a hazard ratio that changes at `cut`.
    Step {
        /// The time after which the covariate has its value.
        cut: f64,
    },
    /// The transform of `coxph` when no `tt` is given: for the $r$-th smallest
    /// of the $m$ values in the risk set, with the rank of tied values the
    /// mean of their positions, $(r - 1/2) / (m - r + 1/2)$.
    OBrien,
    /// A closure of the covariate value and the event time.
    Function(&'a (dyn Fn(f64, f64) -> f64 + Sync + 'a)),
    /// A closure of a whole risk set.
    RiskSet(&'a RiskSetTransform<'a>),
}

impl fmt::Debug for TimeTransform<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Product => f.write_str("Product"),
            Self::LogProduct => f.write_str("LogProduct"),
            Self::Step { cut } => f.debug_struct("Step").field("cut", cut).finish(),
            Self::OBrien => f.write_str("OBrien"),
            Self::Function(_) => f.write_str("Function(..)"),
            Self::RiskSet(_) => f.write_str("RiskSet(..)"),
        }
    }
}

/// A column of the design matrix and the transform that replaces it. Columns
/// without an entry keep their values. To use both a covariate and its
/// transform, give the matrix the column twice.
#[derive(Debug, Clone, Copy)]
pub struct TtColumn<'a> {
    /// The column, counted from 0.
    pub column: usize,
    /// The transform applied to it.
    pub transform: TimeTransform<'a>,
}

impl Default for TtOptions {
    /// The Cox fit's defaults, and no limit on the rows.
    fn default() -> Self {
        Self {
            cox: Cox::engine(),
            max_expanded_rows: None,
        }
    }
}

/// A Cox fit with time-transform covariates.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CoxTtFit {
    pub(crate) fit: CoxModelFit,
    pub(crate) n_expanded: usize,
    pub(crate) n_risk_sets: usize,
}

impl CoxTtFit {
    /// The fit of the expansion. `n_rows` and `n_used` count the rows of the
    /// data, not of the expansion. `n_events` and every other field is as in
    /// [`Cox::fit`](crate::cox::Cox::fit).
    #[must_use]
    pub const fn fit(&self) -> &CoxModelFit {
        &self.fit
    }

    /// The rows of the expansion, one for each event time and row at risk.
    #[must_use]
    pub const fn n_expanded(&self) -> usize {
        self.n_expanded
    }

    /// The risk sets: the distinct event times within strata.
    #[must_use]
    pub const fn n_risk_sets(&self) -> usize {
        self.n_risk_sets
    }
}

/// One risk set: where its rows start among the rows of the stratum sorted by
/// exit time, where that stratum ends, its time and its number of rows.
struct Plan {
    first: usize,
    end: usize,
    time: f64,
    size: usize,
}

/// Write the transform of column `j` for every row of the expansion.
fn transform_column(
    design: &mut Mat<f64>,
    j: usize,
    transform: TimeTransform<'_>,
    x: MatRef<'_, f64>,
    source: &[u32],
    time: &[f64],
    plans: &[Plan],
    weight: Option<&[f64]>,
) {
    let each = |design: &mut Mat<f64>, g: &dyn Fn(f64, f64) -> f64| {
        for (k, (&row, &t)) in source.iter().zip(time).enumerate() {
            design[(k, j)] = g(x[(row as usize, j)], t);
        }
    };
    match transform {
        TimeTransform::Product => each(design, &|v, t| v * t),
        TimeTransform::LogProduct => each(design, &|v, t| v * math::ln(t)),
        TimeTransform::Step { cut } => each(design, &|v, t| if t > cut { v } else { 0.0 }),
        TimeTransform::Function(g) => each(design, g),
        TimeTransform::OBrien | TimeTransform::RiskSet(_) => {
            let mut at = 0;
            let (mut values, mut weights, mut out) = (Vec::new(), Vec::new(), Vec::new());
            for plan in plans {
                let rows = &source[at..at + plan.size];
                values.clear();
                values.extend(rows.iter().map(|&r| x[(r as usize, j)]));
                weights.clear();
                weights.extend(rows.iter().map(|&r| weight.map_or(1.0, |w| w[r as usize])));
                out.clear();
                out.resize(plan.size, 0.0);
                match transform {
                    TimeTransform::RiskSet(g) => g(plan.time, &values, &weights, &mut out),
                    _ => obrien(&values, &mut out),
                }
                for (k, v) in out.iter().enumerate() {
                    design[(at + k, j)] = *v;
                }
                at += plan.size;
            }
        }
    }
}

/// $(r - 1/2) / (m - r + 1/2)$ for the rank $r$ of each value among $m$, tied
/// values sharing the mean of their positions.
#[expect(
    clippy::float_cmp,
    reason = "values are tied when they are the same number"
)]
fn obrien(values: &[f64], out: &mut [f64]) {
    let m = values.len();
    let mut idx: Vec<usize> = (0..m).collect();
    sort_by_key(&mut idx, |i| values[i]);
    let mut i = 0;
    while i < m {
        let mut j = i + 1;
        while j < m && values[idx[j]] == values[idx[i]] {
            j += 1;
        }
        // Positions i+1 ..= j, so their mean is (i + 1 + j) / 2.
        let r = (i + 1 + j) as f64 / 2.0;
        let value = (r - 0.5) / (0.5 + m as f64 - r);
        for &k in &idx[i..j] {
            out[k] = value;
        }
        i = j;
    }
}
