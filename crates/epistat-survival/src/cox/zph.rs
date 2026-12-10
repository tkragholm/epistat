//! The test of proportional hazards of a Cox fit, as `cox.zph` of `survival`
//! 3.x.
//!
//! [`zph`] tests, for each term of the model and for the model as a whole,
//! whether the coefficients change with a transform `g` of time. It is the
//! score test of Grambsch and Therneau \[1\] and not the correlation test of
//! earlier versions of `cox.zph`: for each term the model is extended by the
//! term times `g(t)`, and the score of the added coefficients at zero, with the
//! information of the extended model at the estimate of the original, gives a
//! chi-square statistic. It returns the scaled Schoenfeld residuals against the
//! transformed times, which are what the plot of `cox.zph` shows.
//!
//! # The test
//!
//! Let $x_i$ be the covariates of an event row, $\bar x(t)$ the mean over the risk
//! set at its time, as for the Schoenfeld residual of [`residuals`](mod@super::residuals),
//! and $g(t)$ the transformed time, centred at its mean over the event rows. The
//! score for the coefficient of $g(t) x$ is
//!
//! $$
//! u = \sum_{i \text{ an event}} g(t_i) w_i (x_i - \bar x(t_i)).
//! $$
//!
//! With $V(t)$ the weighted covariance of $x$ over the risk set at an event
//! time, summed over the terms of Breslow's or Efron's likelihood as in
//! [`Cox::fit`](crate::cox::Cox::fit), the information of the extended model at its null is the
//! $2p$ by $2p$ matrix with blocks
//!
//! $$
//! \begin{pmatrix}
//! \sum V(t) & \sum g V(t) \cr
//! \sum g V(t) & \sum g^2 V(t)
//! \end{pmatrix},
//! $$
//!
//! the sums running over the event times.
//!
//! The statistic of a term with columns $J$ is $u_J^\top (I^{-1})_ {JJ} u_J$, the
//! quadratic form of the score on the columns of $J$ in the inverse of the
//! information of the model with the columns of all terms, with $\lvert J \rvert$ degrees
//! of freedom. The statistic of the model is the same over every column, with
//! $p$ degrees of freedom. With `singledf`, a term of several columns is tested
//! as the one linear predictor of its columns: with $b$ its coefficients,
//! $(b^\top u_J)^2 / (b^\top (I^{-1})_ {JJ} b)$ on one degree of freedom, where $b$ is the
//! estimate. Columns whose coefficient is `None` are left out of everything.
//!
//! # The transforms of time
//!
//! `Km` is one minus the left-continuous Kaplan-Meier estimate of survival at
//! the time, `Rank` the rank of the time with ties averaged, `Identity` the
//! time, and `Log` its logarithm. They are computed over the rows of positive
//! weight, ignoring weights, strata and clusters, as in `cox.zph`, and the
//! Kaplan-Meier risk set has delayed entry.
//!
//! # Scaled residuals
//!
//! `y` holds, for each event and each term, the Schoenfeld residual scaled as
//! `cox.zph` does: within a stratum, by the inverse of the information of the
//! model divided by the number of events of the stratum, and shifted by the
//! coefficient. For a term of several columns it is the residual of the linear
//! predictor of the term's columns, shifted by 1. A term whose columns do not
//! vary in a stratum has `None` in that stratum. `variance` is the inverse of
//! the matrix that scales them.
//!
//! # Terms
//!
//! A term is a set of columns of the design, as the columns of a factor.
//! `ZphOptions::groups` lists them. The default is one term for each column.
//!
//! # Differences from R
//!
//! Rows of weight zero are dropped, as in the fit, so they are not events of the
//! test, not in the transforms and not in the rows returned. A test that cannot
//! be computed, because the information of the extended model is singular or
//! the statistic is negative, is `None` where `cox.zph` fails or reports it. A
//! stratum with events in which no column varies has `None` in every term of
//! `y`. Penalised and frailty terms, a transform given as a function, and the
//! exact ties of `coxph` are not covered.
//!
//! # References
//!
//! 1. Grambsch PM, Therneau TM. Proportional hazards tests and diagnostics based
//!    on weighted residuals. Biometrika 1994;81(3):515-26. doi:10.1093/biomet/81.3.515
//! 2. Therneau TM, Grambsch PM. Modeling survival data: extending the Cox
//!    model. New York: Springer; 2000. Section 6.2.

use epistat_core::{Covariance, Test};
use epistat_linalg::MatRef;
use epistat_stats::sum::compensated;

use super::design::{Cox, CoxModelFit, chi_square_test};
use super::moments;
use super::residuals::{Prepared, prepare, schoenfeld_rows};
use super::sweep::Sums;
use crate::check::check_lengths;
use crate::error::{Error, Result};
use crate::step::Steps;
use crate::surv::SurvData;

pub(crate) mod engine;
pub(crate) use engine::*;
use epistat_kernels::math;

/// The transform of time that the coefficients are tested against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ZphTransform {
    /// One minus the left-continuous Kaplan-Meier survival, `transform = "km"`.
    #[default]
    Km,
    /// The rank of the time, ties averaged, `"rank"`.
    Rank,
    /// The time itself, `"identity"`.
    Identity,
    /// The natural logarithm of the time, `"log"`. Event times must be
    /// positive.
    Log,
}

impl Default for ZphOptions {
    fn default() -> Self {
        Self {
            cox: Cox::engine(),
            transform: ZphTransform::Km,
            groups: None,
            singledf: false,
        }
    }
}

/// The result of [`zph`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CoxZph {
    pub(crate) transform: ZphTransform,
    pub(crate) terms: Vec<Vec<usize>>,
    pub(crate) tests: Vec<Option<Test>>,
    pub(crate) global: Option<Test>,
    pub(crate) time: Vec<f64>,
    pub(crate) x: Vec<f64>,
    pub(crate) rows: Vec<u32>,
    pub(crate) stratum: Vec<u32>,
    pub(crate) y: Vec<Vec<Option<f64>>>,
    pub(crate) covariance: Covariance,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl CoxZph {
    /// The transform that was used.
    #[must_use]
    pub const fn transform(&self) -> ZphTransform {
        self.transform
    }

    /// The columns of the design in each term, aliased columns left out and
    /// terms with no column left dropped.
    #[must_use]
    pub fn terms(&self) -> &[Vec<usize>] {
        &self.terms
    }

    /// The test of each term, `None` when it cannot be computed.
    #[must_use]
    pub fn tests(&self) -> &[Option<Test>] {
        &self.tests
    }

    /// The test of the model.
    #[must_use]
    pub const fn global(&self) -> Option<Test> {
        self.global
    }

    /// The time of each event, in order of stratum, time and then the row of the
    /// data.
    #[must_use]
    pub fn time(&self) -> &[f64] {
        &self.time
    }

    /// The transformed time of each event.
    #[must_use]
    pub fn x(&self) -> &[f64] {
        &self.x
    }

    /// The row of the data of each event.
    #[must_use]
    pub fn rows(&self) -> &[u32] {
        &self.rows
    }

    /// The stratum code of each event as the caller gave it, empty without
    /// strata.
    #[must_use]
    pub fn stratum(&self) -> &[u32] {
        &self.stratum
    }

    /// The scaled Schoenfeld residuals, one vector per term with one value per
    /// event, `None` where the term plays no part in the stratum.
    #[must_use]
    pub fn y(&self) -> &[Vec<Option<f64>>] {
        &self.y
    }

    /// The inverse of the matrix that scaled `y`, `terms` by `terms`, with
    /// `None` in every entry when it cannot be inverted.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The rows of the data.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The rows with a weight above zero.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}

/// The transform of time at a time.
enum Transformer {
    Identity,
    Log,
    Rank(Vec<f64>),
    /// The Kaplan-Meier curve over the event times, read just before a time.
    Km(Steps),
}

impl Transformer {
    fn new(kind: ZphTransform, prep: &Prepared) -> Self {
        match kind {
            ZphTransform::Identity => Self::Identity,
            ZphTransform::Log => Self::Log,
            ZphTransform::Rank => {
                let mut stops: Vec<f64> = prep
                    .strata
                    .iter()
                    .flat_map(|s| s.stop.iter().copied())
                    .collect();
                stops.sort_unstable_by(f64::total_cmp);
                Self::Rank(stops)
            }
            ZphTransform::Km => {
                let mut stops: Vec<f64> = Vec::with_capacity(prep.n_used);
                let mut starts: Vec<f64> = Vec::new();
                let mut events: Vec<f64> = Vec::with_capacity(prep.n_events);
                for s in &prep.strata {
                    stops.extend_from_slice(&s.stop);
                    if s.start.iter().any(|&a| a != f64::NEG_INFINITY) {
                        starts.extend(s.start.iter().copied());
                    }
                    for (&t, &e) in s.stop.iter().zip(&s.is_event) {
                        if e {
                            events.push(t);
                        }
                    }
                }
                stops.sort_unstable_by(f64::total_cmp);
                starts.sort_unstable_by(f64::total_cmp);
                events.sort_unstable_by(f64::total_cmp);
                let mut times = Vec::new();
                let mut survival = Vec::new();
                let mut i = 0;
                while i < events.len() {
                    let t = events[i];
                    let mut j = i;
                    while j < events.len() && events[j].total_cmp(&t).is_eq() {
                        j += 1;
                    }
                    let deaths = (j - i) as f64;
                    let at_risk_stop = (stops.len() - stops.partition_point(|&s| s < t)) as f64;
                    let entered_later = (starts.len() - starts.partition_point(|&a| a < t)) as f64;
                    let at_risk = at_risk_stop - entered_later;
                    let last = survival.last().copied().unwrap_or(1.0);
                    times.push(t);
                    survival.push(last * ((at_risk - deaths) / at_risk));
                    i = j;
                }
                Self::Km(Steps {
                    time: times,
                    first: 1.0,
                    value: survival,
                })
            }
        }
    }

    fn at(&self, t: f64) -> f64 {
        match self {
            Self::Identity => t,
            Self::Log => math::ln(t),
            Self::Rank(sorted) => {
                let below = sorted.partition_point(|&s| s < t) as f64;
                let through = sorted.partition_point(|&s| s <= t) as f64;
                (below + through + 1.0) / 2.0
            }
            Self::Km(curve) => 1.0 - curve.before(t),
        }
    }
}

/// The LU factorisation of a symmetric matrix after scaling its diagonal to 1,
/// with partial pivoting.
struct Factor {
    n: usize,
    lu: Vec<f64>,
    pivot: Vec<usize>,
    scale: Vec<f64>,
}

impl Factor {
    /// `None` when a diagonal entry is not positive or a pivot of the scaled
    /// matrix, whose diagonal is 1, is at most `n` times the machine epsilon.
    fn new(a: &[f64], n: usize) -> Option<Self> {
        let scale: Vec<f64> = (0..n)
            .map(|i| {
                let d = a[i * n + i];
                (d > 0.0 && d.is_finite()).then(|| 1.0 / d.sqrt())
            })
            .collect::<Option<_>>()?;
        let mut lu: Vec<f64> = (0..n * n)
            .map(|k| a[k] * scale[k / n] * scale[k % n])
            .collect();
        let mut pivot = Vec::with_capacity(n);
        for c in 0..n {
            let mut best = c;
            for r in c + 1..n {
                if lu[r * n + c].abs() > lu[best * n + c].abs() {
                    best = r;
                }
            }
            let size = lu[best * n + c].abs();
            if size.is_nan() || size <= n as f64 * f64::EPSILON {
                return None;
            }
            if best != c {
                for k in 0..n {
                    lu.swap(c * n + k, best * n + k);
                }
            }
            pivot.push(best);
            for r in c + 1..n {
                let f = lu[r * n + c] / lu[c * n + c];
                lu[r * n + c] = f;
                for k in c + 1..n {
                    lu[r * n + k] -= f * lu[c * n + k];
                }
            }
        }
        Some(Self {
            n,
            lu,
            pivot,
            scale,
        })
    }

    /// Solve `A x = b` in place.
    fn solve(&self, b: &mut [f64]) {
        let n = self.n;
        for (v, s) in b.iter_mut().zip(&self.scale) {
            *v *= s;
        }
        for c in 0..n {
            b.swap(c, self.pivot[c]);
            for r in c + 1..n {
                b[r] -= self.lu[r * n + c] * b[c];
            }
        }
        for c in (0..n).rev() {
            for k in c + 1..n {
                b[c] -= self.lu[c * n + k] * b[k];
            }
            b[c] /= self.lu[c * n + c];
        }
        for (v, s) in b.iter_mut().zip(&self.scale) {
            *v *= s;
        }
    }
}

/// The terms as positions among the kept columns, and as columns of the design.
type Terms = (Vec<Vec<usize>>, Vec<Vec<usize>>);

/// The terms as sets of positions among the kept columns, and as the columns
/// of the design.
fn terms_of(groups: Option<&[Vec<usize>]>, keep: &[usize], columns: usize) -> Result<Terms> {
    let position = |j: usize| keep.iter().position(|&k| k == j);
    let groups: Vec<Vec<usize>> = groups.map_or_else(
        || keep.iter().map(|&j| vec![j]).collect(),
        <[Vec<usize>]>::to_vec,
    );
    let mut seen = vec![false; columns];
    let mut by_position = Vec::new();
    let mut by_column = Vec::new();
    for group in &groups {
        if group.is_empty() {
            return Err(Error::no_information("groups: a term has no column"));
        }
        for &j in group {
            if j >= columns {
                return Err(Error::out_of_range(format!(
                    "groups: column {j} is outside the {columns} columns of x"
                )));
            }
            if std::mem::replace(&mut seen[j], true) {
                return Err(Error::inconsistent(format!(
                    "groups: column {j} is in more than one term, or twice in one"
                )));
            }
        }
        let kept: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&j| position(j).is_some())
            .collect();
        if !kept.is_empty() {
            by_position.push(kept.iter().filter_map(|&j| position(j)).collect());
            by_column.push(kept);
        }
    }
    Ok((by_position, by_column))
}
