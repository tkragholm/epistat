//! Linear quantile regression, as `quantreg::rq`, with the standard errors of
//! `summary.rq`.
//!
//! # Model
//!
//! The estimand is the coefficient vector $\beta(\tau)$ of the conditional
//! $\tau$-quantile of $y$ given $x$, $Q_\tau(y \mid x) = x^\top \beta(\tau)$,
//! estimated by minimising
//!
//! $$
//! \sum_i w_i \rho_\tau(y_i - x_i^\top \beta), \qquad
//! \rho_\tau(u) = u \big(\tau - \mathbf{1}(u \lt 0)\big)
//! $$
//!
//! with prior weights $w$ (Koenker and Bassett \[1\]). Weights enter as `rq` takes
//! them, by scaling the rows of $x$ and $y$, which gives the same objective;
//! rows of weight 0 are left out.
//!
//! # Algorithm
//!
//! The problem is a linear programme whose dual is
//!
//! $$
//! \max_a \thickspace y^\top a \quad \text{subject to} \quad
//! X^\top a = (1 - \tau) X^\top \mathbf{1}, \quad 0 \le a \le 1
//! $$
//!
//! and $\beta$ is its vector of multipliers. The Frisch-Newton interior point
//! method of Portnoy and Koenker \[3\] solves it: a primal-dual path-following
//! method with Mehrotra's predictor-corrector step, from $a = (1 - \tau) \mathbf{1}$ and
//! the dual start of the least-squares fit. Each iteration solves two systems
//! in $X^\top \operatorname{diag}(q) X$, $q = 1 / \big(z/a + v/(1 - a)\big)$ for the
//! dual slacks $z$, $v$ of the bounds, formed by the deterministic weighted Gram of
//! epistat-linalg and solved by Cholesky, so it costs $O(n p^2)$ and the
//! number of iterations grows slowly with $n$ (20 to 40 here). Steps go 0.99995
//! of the way to the boundary. The iteration stops when the duality gap
//! $z^\top a + v^\top (1 - a)$ is below the tolerance times $\sum_i w_i \lvert y_i \rvert$.
//!
//! An optimum of the linear programme lies at a vertex, where $p$ residuals
//! are 0. From the interior solution the first $p$ linearly independent rows
//! in the order of their absolute residuals are taken as a basis $h$, $\beta$ solving
//! $x_h^\top \beta = y_h$ on them with the rows in row order, and
//! kept when the subgradient condition below holds there, or when its
//! objective is no larger than that of the interior solution to the rounding
//! of the sums, $n \varepsilon$ relative.
//! The vertex is optimal, and then the solution `rq(method = "br")` finds,
//! when the subgradient condition holds: with $g = \sum_{i \notin h} x_i \psi(r_i)$,
//! $\psi(r) = \tau - \mathbf{1}(r \lt 0)$, the solution $d$ of $X_h^\top d = -g$ lies in
//! $\lbrack \tau - 1, \tau \rbrack^p$. [`QuantRegFit::unique`] is true when it lies strictly
//! inside, with no other residual 0; otherwise other solutions with the same
//! objective may exist (`rq`'s "Solution may be nonunique"), and only the
//! objective is determined.
//!
//! # Preprocessing
//!
//! Above 5,000 rows the interior point method runs on a reduced problem, by
//! the preprocessing of Portnoy and Koenker (`rq.fit.pfn`). A fit to
//! $m = \operatorname{round}(\sqrt{p} \thinspace n^{2/3})$ rows, every $n / m$-th, gives
//! residuals $r_i$, scaled by $\sqrt{x_i^\top (X^\top X)^{-1} x_i}$. The rows whose
//! scaled residuals lie below their quantile at $\tau - 0.4 m / n$ are fixed below
//! the fit, those above their quantile at $\tau + 0.4 m / n$ above it, and each set
//! of fixed rows enters the reduced problem as one row, the sum of its rows of $x$
//! and $y$. As $\rho_\tau$ is subadditive the reduced objective is no larger than the
//! full one, and equal to it where every fixed row lies on its side, so a
//! reduced solution that leaves them there solves the full problem. Fixed
//! rows on the wrong side return to the middle and the reduced problem is
//! solved again. When they number more than a tenth of $0.8 m$, after 8
//! rounds, or when a subsample or reduced problem cannot be solved, $m$ is
//! doubled, and from $m \ge n$ on the full problem is solved. The fits at
//! $\tau \pm h$ of the `nid` standard errors set their fixed rows from the fit at
//! $\tau$ in place of a subsample, and the two run in parallel. The vertex step
//! then runs on all rows, so a unique solution has the same bits whether or
//! not the problem was reduced.
//!
//! # Standard errors
//!
//! With $X$ and $y$ scaled by the weights, $n$ rows and $p$ columns, as
//! `summary.rq` computes them \[2\]:
//!
//! $$
//! \begin{aligned}
//! V_{\text{iid}} &= \tau (1 - \tau) s^2 (X^\top X)^{-1} \cr
//! V_{\text{nid}} &= \tau (1 - \tau) (X^\top F X)^{-1} X^\top X (X^\top F X)^{-1}, \qquad
//! f_i = \max\Big(0, \frac{2h}{x_i^\top (\hat\beta_{\tau+h} - \hat\beta_{\tau-h}) - \varepsilon}\Big) \cr
//! V_{\text{ker}} &= \text{the same sandwich with } f_i = \phi(u_i / k) / k
//! \end{aligned}
//! $$
//!
//! with $F = \operatorname{diag}(f)$. The bandwidth $h$ is Hall and Sheather's \[4\],
//!
//! $$
//! h = n^{-1/3} z_{0.975}^{2/3} \Big(\frac{1.5 \thinspace \phi(\Phi^{-1}(\tau))^2}{2 \Phi^{-1}(\tau)^2 + 1}\Big)^{1/3},
//! $$
//!
//! or Bofinger's,
//!
//! $$
//! h = n^{-1/5} \Big(\frac{4.5 \thinspace \phi(\Phi^{-1}(\tau))^4}{(2 \Phi^{-1}(\tau)^2 + 1)^2}\Big)^{1/5},
//! $$
//!
//! halved for `nid` and `ker` until $\tau \pm h$ lies in $(0, 1)$;
//! $\varepsilon = \sqrt{\epsilon_{\text{machine}}}$. For `iid` the
//! sparsity $s$ is the slope of the median regression of the sorted residuals
//! ranked $k + 1$ to $k + m + 1$ in absolute value on their ranks over
//! $n - p$, with $k$ the residuals below $\varepsilon$ in absolute value and
//! $m = \max(p + 1, \lceil n h \rceil)$, $h$ not halved.
//! For `ker` the residuals $u$ give the bandwidth
//! $k = \big(\Phi^{-1}(\tau + h) - \Phi^{-1}(\tau - h)\big) \min\big(\operatorname{sd}(u), \operatorname{IQR}(u) / 1.34\big)$.
//! `nid` refits at $\tau \pm h$. Rank inversion intervals, the bootstrap and
//! clustered standard errors are not offered.
//!
//! Fitted quantiles of several $\tau$ can cross; [`QuantReg::fit_quantiles`]
//! reports the fits as they are.
//!
//! # References
//!
//! 1. Koenker R, Bassett G. Regression quantiles. Econometrica.
//!    1978;46(1):33-50.
//! 2. Koenker R. Quantile Regression. Cambridge: Cambridge University Press;
//!    2005. Sections 3.4 and 6.4.
//! 3. Portnoy S, Koenker R. The Gaussian hare and the Laplacian tortoise:
//!    computability of squared-error versus absolute-error estimators. Stat
//!    Sci. 1997;12(4):279-300.
//! 4. Hall P, Sheather SJ. On the distribution of a studentized quantile.
//!    J R Stat Soc B. 1988;50(3):381-91.

use epistat_core::{
    CodeOrder, Coefficients, Covariance, EffectScale, Estimator, FitError, FitPolicy, Glance,
    Level, Missing, OpenProbability, Table, Tidy, VarianceKind, WeightKind, Weights,
};
use epistat_kernels::math;
use epistat_linalg::design::{Intercept, Terms};
use epistat_linalg::{Attempt, Factor, Mat, MatRef, weighted_gram, xtv};
use epistat_stats::dist::normal;
use epistat_stats::moments::{Divisor, mean_sd};
use epistat_stats::quantile::type7;
use rayon::prelude::*;

use crate::bind::{self, Roles, Settle, settle};
use crate::columns::rows::{self, CHUNK};
use crate::columns::{column_slices, contiguous_copy, linear_predictor_into};
use crate::{Error, GlmData};

/// The step length toward the boundary of the interior point method.
const STEP: f64 = 0.99995;

settle!(QuantRegFit);

/// The bandwidth rule of the `nid` and `ker` standard errors.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Bandwidth {
    /// Hall and Sheather, `summary.rq`'s default (`hs = TRUE`).
    #[default]
    HallSheather,
    /// Bofinger (`hs = FALSE`).
    Bofinger,
}

/// The standard errors of a quantile regression.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum QrVariance {
    /// None: the fit has no covariance.
    None,
    /// Independent, identically distributed errors (`se = "iid"`).
    Iid(Bandwidth),
    /// Errors whose density at the quantile varies with `x`, from the
    /// difference quotient of fits at $\tau \pm h$ (`se = "nid"`).
    Nid(Bandwidth),
    /// Powell's kernel estimate of the density (`se = "ker"`).
    Kernel(Bandwidth),
}

epistat_core::spec! {
    /// A linear quantile regression, as `quantreg::rq` with the standard
    /// errors of `summary.rq`: the quantile, the outcome and weights by
    /// name, the terms, and the controls of the fit.
    #[derive(Clone, Debug, PartialEq)]
    pub struct QuantReg {
        optional {
            /// The quantile $\tau$.
            tau / get_tau: OpenProbability = OpenProbability::HALF, r "tau";
            /// The covariates, built into the design.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// The standard errors to compute: the `nid` errors with the
            /// Hall-Sheather bandwidth, `summary.rq`'s default above 1000
            /// rows, unless set.
            variance / get_variance: QrVariance = QrVariance::Nid(Bandwidth::HallSheather), r "se";
            /// The duality gap, relative to $\sum w |y|$, at which the
            /// interior point method stops.
            tolerance / get_tolerance: f64 = 1e-12, r "eps";
            /// The most interior point iterations.
            max_iterations / get_max_iterations: usize = 100, r _;
            /// What the fit accepts of a result it flags: non-convergence is
            /// refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "alpha";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the outcome.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the prior weights.
            weights / get_weights: Weights as into, r "weights";
        }
    }
}

impl Default for QuantReg {
    fn default() -> Self {
        Self::new()
    }
}

/// A fitted quantile regression.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct QuantRegFit {
    /// The quantile.
    pub(crate) tau: f64,
    /// The coefficients.
    pub(crate) coefficients: Vec<f64>,
    /// $\sum_i w_i \rho_\tau(y_i - x_i^\top \beta)$ at the coefficients.
    pub(crate) objective: f64,
    /// Whether the coefficients are a vertex at which the subgradient
    /// condition holds strictly, so that no other solution exists.
    pub(crate) unique: bool,
    /// Whether the coefficients are a vertex, as `rq(method = "br")`
    /// returns, rather than the interior point solution.
    pub(crate) vertex: bool,
    /// The covariance the options asked for; every entry undefined for
    /// [`QrVariance::None`] or where a density estimate leaves it singular.
    pub(crate) covariance: Covariance,
    /// The fitted quantiles $x_i^\top \hat\beta$ of the rows.
    pub(crate) fitted: Vec<f64>,
    /// The interior point iterations, summed over the subsample and reduced
    /// problems when the preprocessing solved the fit.
    pub(crate) iterations: usize,
    /// Whether the duality gap fell below the tolerance.
    pub(crate) converged: bool,
    names: Vec<String>,
    n_used: usize,
    /// How the fit was reached and what it accepts.
    pub(crate) diagnostics: epistat_core::Diagnostics,
    pub(crate) level: Level,
}

impl QuantRegFit {
    /// The covariance of the coefficients.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The quantile.
    #[must_use]
    pub const fn tau(&self) -> f64 {
        self.tau
    }

    /// The coefficients.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// $\sum_i w_i \rho_\tau(y_i - x_i^\top \beta)$ at the coefficients.
    #[must_use]
    pub const fn objective(&self) -> f64 {
        self.objective
    }

    /// Whether the coefficients are a vertex at which the subgradient
    /// condition holds strictly, so that no other solution exists.
    #[must_use]
    pub const fn unique(&self) -> bool {
        self.unique
    }

    /// Whether the coefficients are a vertex, as `rq(method = "br")`
    /// returns, rather than the interior point solution.
    #[must_use]
    pub const fn vertex(&self) -> bool {
        self.vertex
    }

    /// The fitted quantiles $x_i^\top \hat\beta$ of the rows.
    #[must_use]
    pub fn fitted(&self) -> &[f64] {
        &self.fitted
    }

    /// The interior point iterations, summed over the subsample and reduced
    /// problems when the preprocessing solved the fit.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the duality gap fell below the tolerance.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

/// The weighted rows of the problem: `X` and `y` scaled by `w`, rows of
/// weight 0 dropped.
struct Scaled {
    x: Mat<f64>,
    y: Vec<f64>,
}

fn scaled(data: &GlmData<'_>) -> Scaled {
    let (x, y) = (data.x(), data.y());
    let rows: Vec<(usize, f64)> = (0..y.len())
        .map(|i| (i, data.weights().map_or(1.0, |w| w[i])))
        .filter(|&(_, w)| w > 0.0)
        .collect();
    Scaled {
        x: Mat::from_fn(rows.len(), x.ncols(), |k, j| rows[k].1 * x[(rows[k].0, j)]),
        y: rows.iter().map(|&(i, w)| w * y[i]).collect(),
    }
}

/// $X \beta$, each row added in column order.
fn predict(x: MatRef<'_, f64>, beta: &[f64]) -> Vec<f64> {
    let copy = contiguous_copy(x);
    let columns = column_slices(x, &copy);
    let mut out = vec![0.0; x.nrows()];
    linear_predictor_into(&columns, beta, None, &mut out);
    out
}

fn rho(u: f64, tau: f64) -> f64 {
    if u < 0.0 { u * (tau - 1.0) } else { u * tau }
}

fn objective(x: MatRef<'_, f64>, y: &[f64], beta: &[f64], tau: f64) -> f64 {
    let fitted = predict(x, beta);
    y.iter().zip(&fitted).map(|(yi, f)| rho(yi - f, tau)).sum()
}

/// $M^{-1} b$ for the symmetric positive definite $M$.
fn solve(m: &Mat<f64>, b: &Mat<f64>) -> Result<Vec<f64>, Error> {
    let s = Factor::new(m.as_ref(), &Attempt::SYMMETRIC)?.solve(b.as_ref())?;
    Ok((0..s.nrows()).map(|i| s[(i, 0)]).collect())
}

/// The values of one row in the interior point method: the dual variable
/// `a`, its slack `s` from the upper bound, the dual slacks `z` and `v` of
/// the bounds, and the Newton directions of `a`, `z` and `v`. The direction
/// of `s` is `-da`.
#[derive(Clone, Copy, Debug)]
struct Point {
    a: f64,
    s: f64,
    z: f64,
    v: f64,
    da: f64,
    dz: f64,
    dv: f64,
}

/// The largest steps in `[0, 1e20]` that keep the primal values `a`, `s`
/// and the dual values `z`, `v` nonnegative along their directions.
#[derive(Clone, Copy, Debug)]
struct Lengths {
    primal: f64,
    dual: f64,
}

impl Lengths {
    const NONE: Self = Self {
        primal: 1e20,
        dual: 1e20,
    };

    fn min(self, other: Self) -> Self {
        Self {
            primal: self.primal.min(other.primal),
            dual: self.dual.min(other.dual),
        }
    }

    /// Takes in the limits of one row's directions.
    fn row(&mut self, p: &Point) {
        let limit = |value: f64, d: f64, length: &mut f64| {
            if d < 0.0 {
                *length = length.min(-value / d);
            }
        };
        limit(p.a, p.da, &mut self.primal);
        limit(p.s, -p.da, &mut self.primal);
        limit(p.v, p.dv, &mut self.dual);
        limit(p.z, p.dz, &mut self.dual);
    }

    /// The step lengths, 0.99995 of the way to the boundary and at most 1.
    fn steps(self) -> (f64, f64) {
        ((STEP * self.primal).min(1.0), (STEP * self.dual).min(1.0))
    }
}

/// The values of the rows in the interior point method: each row's
/// [`Point`], its weight `q` and right-hand side in the Newton system, `X dy`,
/// and the step lengths each chunk of rows found.
struct Rows {
    points: Vec<Point>,
    q: Vec<f64>,
    rhs: Vec<f64>,
    xdy: Vec<f64>,
    chunks: Vec<Lengths>,
}

impl Rows {
    /// Calls `f(point, q, rhs, xdy, lengths)` on every row, in chunks of
    /// [`CHUNK`] rows that run in parallel when there are several, and
    /// returns the smallest lengths, taken over the chunks in order.
    fn pass(
        &mut self,
        f: impl Fn(&mut Point, &mut f64, &mut f64, f64, &mut Lengths) + Sync,
    ) -> Lengths {
        let run = |points: &mut [Point], q: &mut [f64], rhs: &mut [f64], xdy: &[f64]| {
            let mut lengths = Lengths::NONE;
            for (((p, q), rhs), &xdy) in points.iter_mut().zip(q).zip(rhs).zip(xdy) {
                f(p, q, rhs, xdy, &mut lengths);
            }
            lengths
        };
        if self.points.len() <= CHUNK {
            return run(&mut self.points, &mut self.q, &mut self.rhs, &self.xdy);
        }
        (
            self.points.par_chunks_mut(CHUNK),
            self.q.par_chunks_mut(CHUNK),
            self.rhs.par_chunks_mut(CHUNK),
            self.xdy.par_chunks(CHUNK),
            self.chunks.par_iter_mut(),
        )
            .into_par_iter()
            .for_each(|(points, q, rhs, xdy, out)| *out = run(points, q, rhs, xdy));
        self.chunks.iter().fold(Lengths::NONE, |a, &b| a.min(b))
    }
}

/// `q = 1 / (z/a + v/s)` and `q (z - v)`, the weight and the right-hand
/// side of a row in the Newton system.
fn weight(p: &Point, q: &mut f64, rhs: &mut f64) {
    *q = 1.0 / (p.z / p.a + p.v / p.s);
    *rhs = *q * (p.z - p.v);
}

/// The duality gap $z^\top a + v^\top (1 - a)$, each inner product summed in row
/// order.
fn duality_gap(points: &[Point]) -> f64 {
    let (mut za, mut vs) = (-0.0, -0.0);
    for p in points {
        za += p.z * p.a;
        vs += p.v * p.s;
    }
    za + vs
}

/// The Frisch-Newton interior point solution of the scaled problem, with its
/// iterations and whether the gap met the tolerance.
///
/// Each iteration makes three passes over the rows besides the products
/// with `X`: the directions with their step lengths, the update together
/// with the next iteration's weights, and the gap; the corrector adds the
/// centring sum, the corrected right-hand side and the corrected directions.
/// The passes that compute row by row run in parallel chunks; the sums run
/// in row order. Every buffer is allocated once per call.
fn frisch_newton(
    x: MatRef<'_, f64>,
    y: &[f64],
    tau: f64,
    tolerance: f64,
    max_iterations: usize,
) -> Result<(Vec<f64>, usize, bool), Error> {
    let n = y.len();
    let copy = contiguous_copy(x);
    let columns = column_slices(x, &copy);
    let c: Vec<f64> = y.iter().map(|v| -v).collect();
    let gram = weighted_gram(x, &vec![1.0; n])?;
    let mut dual = solve(&gram, &xtv(x, &c))?;
    let mut xdy = vec![0.0; n];
    linear_predictor_into(&columns, &dual, None, &mut xdy);
    let points: Vec<Point> = (0..n)
        .map(|i| {
            let r = c[i] - xdy[i];
            let z = r.max(0.0);
            Point {
                a: 1.0 - tau,
                s: tau,
                z,
                v: z - r,
                da: 0.0,
                dz: 0.0,
                dv: 0.0,
            }
        })
        .collect();
    drop(c);
    let mut rows = Rows {
        points,
        q: vec![0.0; n],
        rhs: vec![0.0; n],
        xdy,
        chunks: vec![Lengths::NONE; n.div_ceil(CHUNK)],
    };
    rows.pass(|p, q, rhs, _, _| weight(p, q, rhs));
    let mut gap = duality_gap(&rows.points);
    let scale = y
        .iter()
        .map(|v| v.abs())
        .sum::<f64>()
        .max(f64::MIN_POSITIVE);
    let small = tolerance * scale;
    let mut iterations = 0;
    while gap > small && iterations < max_iterations {
        iterations += 1;
        let m = weighted_gram(x, &rows.q)?;
        let mut dy = solve(&m, &xtv(x, &rows.rhs))?;
        linear_predictor_into(&columns, &dy, None, &mut rows.xdy);
        let lengths = rows.pass(|p, q, _, xdy, l| {
            p.da = *q * (xdy - (p.z - p.v));
            let ds = -p.da;
            p.dz = -p.z * (p.da / p.a + 1.0);
            p.dv = -p.v * (ds / p.s + 1.0);
            l.row(p);
        });
        let (mut fp, mut fd) = lengths.steps();
        if fp.min(fd) < 1.0 {
            // Mehrotra's corrector, centred at mu (g / mu)^3 / (2n).
            let mu0 = gap;
            let mut g = 0.0;
            for p in &rows.points {
                let ds = -p.da;
                g += (p.z + fd * p.dz) * (p.a + fp * p.da) + (p.v + fd * p.dv) * (p.s + fp * ds);
            }
            let mu = mu0 * math::powi(g / mu0, 3) / (2.0 * n as f64);
            let xi = |p: &Point| mu * (1.0 / p.a - 1.0 / p.s);
            rows.pass(|p, q, rhs, _, _| {
                let (dadz, dsdv) = (p.da * p.dz, -p.da * p.dv);
                *rhs += *q * (dadz - dsdv - xi(p));
            });
            dy = solve(&m, &xtv(x, &rows.rhs))?;
            linear_predictor_into(&columns, &dy, None, &mut rows.xdy);
            let lengths = rows.pass(|p, q, _, xdy, l| {
                let (dadz, dsdv) = (p.da * p.dz, -p.da * p.dv);
                p.da = *q * (xdy + xi(p) - (p.z - p.v) - dadz + dsdv);
                let ds = -p.da;
                p.dz = mu / p.a - p.z - p.z * p.da / p.a - dadz;
                p.dv = mu / p.s - p.v - p.v * ds / p.s - dsdv;
                l.row(p);
            });
            (fp, fd) = lengths.steps();
        }
        rows.pass(|p, q, rhs, _, _| {
            p.a += fp * p.da;
            p.s += fp * -p.da;
            p.z += fd * p.dz;
            p.v += fd * p.dv;
            weight(p, q, rhs);
        });
        for (d, step) in dual.iter_mut().zip(&dy) {
            *d += fd * step;
        }
        gap = duality_gap(&rows.points);
        if !gap.is_finite() {
            return Err(Error::Undefined(
                "the duality gap of the interior point method",
            ));
        }
    }
    let beta = dual.iter().map(|d| -d).collect();
    Ok((beta, iterations, gap <= small))
}

/// Rows above which a problem is solved with the preprocessing of Portnoy
/// and Koenker. On benchmark data of three columns it takes a quarter to
/// two thirds of the time of the full solve from 5,000 rows on; below, a fit
/// takes a few milliseconds.
const PREPROCESS_ABOVE: usize = 5_000;

/// The share of the subsample size kept between the fixed rows, and the
/// share of it that rows fixed on the wrong side may reach before the
/// subsample is doubled (`Mm.factor` and the fixup limit of `rq.fit.pfn`).
const KEEP: f64 = 0.8;
const MOST_WRONG: f64 = 0.1;

/// The reduced problems solved with one subsample size before it is doubled.
const MOST_FIXUPS: usize = 8;

/// Where a row lies against the current fit of the preprocessing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Below,
    Middle,
    Above,
}

/// $\operatorname{round}(\sqrt{p} \thinspace n^{2/3})$, the subsample size of `rq.fit.pfn`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a positive size below the rows"
)]
fn subsample_size(n: usize, p: usize) -> usize {
    ((p as f64).sqrt() * math::pow(n as f64, 2.0 / 3.0)).round() as usize
}

/// The scaled problem on the rows `middle`, in order, with each nonempty
/// set of fixed rows added as one row: the sum of their rows of `x` and of
/// their `y`.
fn reduced(columns: &[&[f64]], y: &[f64], side: &[Side], middle: &[usize]) -> (Mat<f64>, Vec<f64>) {
    let p = columns.len();
    let mut globs = [(vec![0.0; p], 0.0, false), (vec![0.0; p], 0.0, false)];
    for (i, s) in side.iter().enumerate() {
        let glob = match s {
            Side::Below => &mut globs[0],
            Side::Above => &mut globs[1],
            Side::Middle => continue,
        };
        for (g, column) in glob.0.iter_mut().zip(columns) {
            *g += column[i];
        }
        glob.1 += y[i];
        glob.2 = true;
    }
    let globs: Vec<_> = globs.into_iter().filter(|g| g.2).collect();
    let k = middle.len();
    let x = Mat::from_fn(k + globs.len(), p, |r, j| {
        if r < k {
            columns[j][middle[r]]
        } else {
            globs[r - k].0[j]
        }
    });
    let y = middle
        .iter()
        .map(|&i| y[i])
        .chain(globs.iter().map(|g| g.1))
        .collect();
    (x, y)
}

/// The interior point solution of `x`, `y` on the $m$ rows $\lfloor k n / m \rfloor$.
fn subsample_fit(
    columns: &[&[f64]],
    y: &[f64],
    m: usize,
    tau: f64,
    tolerance: f64,
    max_iterations: usize,
) -> Result<(Vec<f64>, usize, bool), Error> {
    let n = y.len();
    let rows: Vec<usize> = (0..m).map(|k| k * n / m).collect();
    let xs = Mat::from_fn(m, columns.len(), |r, j| columns[j][rows[r]]);
    let ys: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
    frisch_newton(xs.as_ref(), &ys, tau, tolerance, max_iterations)
}

/// The interior point solution of the scaled problem by the preprocessing
/// of Portnoy and Koenker, with the iterations of every solve and whether
/// the last met the tolerance. The first fit that sets the fixed rows is
/// `start` when it is given. See the module documentation.
fn preprocessed(
    x: MatRef<'_, f64>,
    y: &[f64],
    tau: f64,
    start: Option<&[f64]>,
    tolerance: f64,
    max_iterations: usize,
) -> Result<(Vec<f64>, usize, bool), Error> {
    let (n, p) = (x.nrows(), x.ncols());
    let copy = contiguous_copy(x);
    let columns = column_slices(x, &copy);
    // The spread of x_i'b, sqrt(x_i' (X'X)^-1 x_i), up to a factor that the
    // quantiles of the scaled residuals absorb.
    let inverse = Factor::new(
        weighted_gram(x, &vec![1.0; n])?.as_ref(),
        &Attempt::SYMMETRIC,
    )?
    .solve(Mat::<f64>::identity(p, p).as_ref())?;
    let mut band = vec![0.0; n];
    rows::each(&mut band, |i, b| {
        let mut total = 0.0;
        for (j, cj) in columns.iter().enumerate() {
            for (k, ck) in columns.iter().enumerate() {
                total += cj[i] * inverse[(j, k)] * ck[i];
            }
        }
        *b = total.max(0.0).sqrt().max(f64::MIN_POSITIVE);
    });
    let mut fitted = vec![0.0; n];
    let mut scores = vec![0.0; n];
    let mut order = vec![0.0; n];
    let mut side = vec![Side::Middle; n];
    let nf = n as f64;
    let mut start = start.map(<[f64]>::to_vec);
    let mut m = subsample_size(n, p);
    let mut iterations = 0;
    // A subsample or reduced problem that cannot be solved, such as one
    // whose rows miss a rare category, doubles the subsample, and at the
    // full size the interior point method solves the whole problem.
    'sizes: while m < n {
        let beta = if let Some(beta) = start.take() {
            beta
        } else {
            let Ok((beta, used, _)) = subsample_fit(&columns, y, m, tau, tolerance, max_iterations)
            else {
                m *= 2;
                continue;
            };
            iterations += used;
            beta
        };
        // The rows whose scaled residuals at beta lie outside their
        // quantiles at tau -+ kept / 2n are fixed below and above the fit.
        linear_predictor_into(&columns, &beta, None, &mut fitted);
        rows::each(&mut scores, |i, u| *u = (y[i] - fitted[i]) / band[i]);
        let kept = KEEP * m as f64;
        let lo = (tau - kept / (2.0 * nf)).max(1.0 / nf);
        let hi = (tau + kept / (2.0 * nf)).min((nf - 1.0) / nf);
        let (k_lo, k_hi) = (floor((nf - 1.0) * lo), ceiling((nf - 1.0) * hi));
        order.copy_from_slice(&scores);
        let upper = *order.select_nth_unstable_by(k_hi, f64::total_cmp).1;
        let lower = *order[..=k_hi]
            .select_nth_unstable_by(k_lo, f64::total_cmp)
            .1;
        for (s, &u) in side.iter_mut().zip(&scores) {
            *s = if u < lower {
                Side::Below
            } else if u > upper {
                Side::Above
            } else {
                Side::Middle
            };
        }
        for _ in 0..MOST_FIXUPS {
            let middle: Vec<usize> = (0..n).filter(|&i| side[i] == Side::Middle).collect();
            if middle.len() <= p {
                break;
            }
            let (xr, yr) = reduced(&columns, y, &side, &middle);
            let Ok((beta, used, converged)) =
                frisch_newton(xr.as_ref(), &yr, tau, tolerance, max_iterations)
            else {
                break;
            };
            iterations += used;
            // The reduced objective is no larger than the full one and equal
            // to it where every fixed row lies on its side, so a solution
            // that leaves them there solves the full problem. Rows on the
            // wrong side return to the middle.
            linear_predictor_into(&columns, &beta, None, &mut fitted);
            let mut wrong = 0_usize;
            for (s, (yi, f)) in side.iter_mut().zip(y.iter().zip(&fitted)) {
                let r = yi - f;
                if (*s == Side::Below && r > 0.0) || (*s == Side::Above && r < 0.0) {
                    *s = Side::Middle;
                    wrong += 1;
                }
            }
            if wrong == 0 {
                return Ok((beta, iterations, converged));
            }
            if wrong as f64 > MOST_WRONG * kept {
                m *= 2;
                continue 'sizes;
            }
        }
        m *= 2;
    }
    let (beta, used, converged) = frisch_newton(x, y, tau, tolerance, max_iterations)?;
    Ok((beta, iterations + used, converged))
}

/// The vertex at the `p` rows with the smallest residuals of `beta`, with
/// whether the subgradient condition holds strictly there; `None` when the
/// rows are not a basis.
fn vertex(x: MatRef<'_, f64>, y: &[f64], beta: &[f64], tau: f64) -> Option<(Vec<f64>, bool)> {
    let (n, p) = (x.nrows(), x.ncols());
    let fitted = predict(x, beta);
    let size: Vec<f64> = y
        .iter()
        .zip(&fitted)
        .map(|(yi, f)| (yi - f).abs())
        .collect();
    let by_size = |i: &usize, j: &usize| size[*i].total_cmp(&size[*j]).then(i.cmp(j));
    // The rows in the order of their absolute residuals: the first 4p by a
    // selection, all of them only when those hold no basis.
    let mut order: Vec<usize> = (0..n).collect();
    let first = (4 * p).min(n);
    if first < n {
        order.select_nth_unstable_by(first, by_size);
    }
    order[..first].sort_unstable_by(by_size);
    let mut basis = independent_rows(x, &order[..first]).or_else(|| {
        order.sort_unstable_by(by_size);
        independent_rows(x, &order)
    })?;
    // The system is solved on the basis rows in row order, so that the
    // vertex does not depend on the interior point that led to it.
    basis.sort_unstable();
    let basis = &basis;
    let xh = Mat::from_fn(p, p, |k, j| x[(basis[k], j)]);
    let yh = Mat::from_fn(p, 1, |k, _| y[basis[k]]);
    let factor = Factor::new(
        xh.as_ref(),
        &[Attempt::plain(epistat_linalg::Method::FullPivLu)],
    )
    .ok()?;
    if factor.rcond() < f64::EPSILON {
        return None;
    }
    let solution = factor.solve(yh.as_ref()).ok()?;
    let b: Vec<f64> = (0..p).map(|j| solution[(j, 0)]).collect();
    let fitted = predict(x, &b);
    let in_basis = {
        let mut flag = vec![false; n];
        for &i in basis {
            flag[i] = true;
        }
        flag
    };
    let zero = 1e-12 * y.iter().map(|v| v.abs()).fold(1.0, f64::max);
    let mut degenerate = false;
    let mut g = vec![0.0; p];
    for i in 0..n {
        if in_basis[i] {
            continue;
        }
        let r = y[i] - fitted[i];
        degenerate |= r.abs() <= zero;
        let psi = if r < 0.0 { tau - 1.0 } else { tau };
        for (j, gj) in g.iter_mut().enumerate() {
            *gj += psi * x[(i, j)];
        }
    }
    let xht = Mat::from_fn(p, p, |k, j| xh[(j, k)]);
    let rhs = Mat::from_fn(p, 1, |k, _| -g[k]);
    let d = Factor::new(
        xht.as_ref(),
        &[Attempt::plain(epistat_linalg::Method::FullPivLu)],
    )
    .ok()?
    .solve(rhs.as_ref())
    .ok()?;
    let slack = 1e-9;
    let strict = (0..p).all(|k| d[(k, 0)] > tau - 1.0 + slack && d[(k, 0)] < tau - slack);
    Some((b, strict && !degenerate))
}

/// The first `p` rows in `order` that are linearly independent, by
/// Gram-Schmidt on the rows; `None` when fewer exist.
fn independent_rows(x: MatRef<'_, f64>, order: &[usize]) -> Option<Vec<usize>> {
    let p = x.ncols();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(p);
    let mut rows = Vec::with_capacity(p);
    for &i in order {
        let mut v: Vec<f64> = (0..p).map(|j| x[(i, j)]).collect();
        let norm0 = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        for q in &basis {
            let c: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
            for (a, b) in v.iter_mut().zip(q) {
                *a -= c * b;
            }
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 1e-10 * norm0 && norm0 > 0.0 {
            basis.push(v.iter().map(|a| a / norm).collect());
            rows.push(i);
            if rows.len() == p {
                return Some(rows);
            }
        }
    }
    None
}

/// The solution of the scaled problem at `tau`: coefficients, objective,
/// uniqueness, whether a vertex, iterations, convergence.
struct Solution {
    beta: Vec<f64>,
    objective: f64,
    unique: bool,
    vertex: bool,
    iterations: usize,
    converged: bool,
}

/// The solution from the interior point `(beta, iterations, converged)`:
/// the vertex it leads to when that is optimal, or else the interior point.
fn at_vertex(
    x: MatRef<'_, f64>,
    y: &[f64],
    tau: f64,
    (beta, iterations, converged): (Vec<f64>, usize, bool),
) -> Solution {
    let interior = objective(x, y, &beta, tau);
    if let Some((b, unique)) = vertex(x, y, &beta, tau) {
        let objective_b = objective(x, y, &b, tau);
        // A vertex where the subgradient condition holds is optimal;
        // another is kept when its objective is no larger, to the
        // rounding of a sum of n terms, than the interior solution's.
        let slack = y.len() as f64 * f64::EPSILON;
        if unique || objective_b <= interior * (1.0 + slack) {
            return Solution {
                beta: b,
                objective: objective_b,
                unique,
                vertex: true,
                iterations,
                converged,
            };
        }
    }
    Solution {
        beta,
        objective: interior,
        unique: false,
        vertex: false,
        iterations,
        converged,
    }
}

impl QuantReg {
    /// The solution at `tau`, with the preprocessing above
    /// [`PREPROCESS_ABOVE`] rows started from `start` when it is given.
    fn solve_scaled(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        tau: f64,
        start: Option<&[f64]>,
    ) -> Result<Solution, Error> {
        let interior = if y.len() > PREPROCESS_ABOVE {
            preprocessed(x, y, tau, start, self.tolerance, self.max_iterations)?
        } else {
            frisch_newton(x, y, tau, self.tolerance, self.max_iterations)?
        };
        Ok(at_vertex(x, y, tau, interior))
    }

    /// The roles of the specification.
    fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: self.outcome.as_deref(),
            weights: self.weights.as_ref(),
            offset: None,
            exposure: None,
            cluster: None,
            cluster_order: CodeOrder::Natural,
            terms: &self.terms,
            intercept: self.intercept,
        }
    }

    /// Fits the quantile of the specification to `data`: the outcome and
    /// prior weights read from the columns the specification names, and the
    /// design built from its terms.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when the interior point method
    /// did not converge and the policy does not accept it;
    /// [`FitError::Failed`] with the errors of reading the roles and
    /// building the design, as in [`Glm::fit`](crate::Glm::fit), and of
    /// [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<QuantRegFit, FitError<QuantRegFit, Error>> {
        let mut fits = self.fit_counted(data, None, &[self.tau])?;
        Ok(fits.remove(0))
    }

    /// Fits each of `taus`, in order, to `data` bound once, as
    /// `rq(tau = c(..))`. The fits run in parallel and do not depend on the
    /// number of threads.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), for the first `tau` that fails.
    pub fn fit_quantiles(
        &self,
        data: &Table<'_>,
        taus: &[OpenProbability],
    ) -> Result<Vec<QuantRegFit>, FitError<QuantRegFit, Error>> {
        self.fit_counted(data, None, taus)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
        taus: &[OpenProbability],
    ) -> Result<Vec<QuantRegFit>, FitError<QuantRegFit, Error>> {
        let roles = self.roles();
        let kept = bind::Kept::rows(data, &roles.columns(), self.missing, counts)?;
        let mut bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        // Resample counts multiply prior weights and give the same
        // objective, so they enter as prior weights.
        if counts.is_some() && self.weights.is_none() {
            bound.weight_kind = WeightKind::Prior;
        }
        let names = bound.names();
        let view = bind::view(&bound, &names, None)?;
        let fits = self.fit_quantiles_data(&view, taus);
        let mut out = Vec::with_capacity(taus.len());
        for fit in fits {
            out.push(bind::finish(fit, |mut fit| {
                kept.record(&mut fit.diagnostics);
                Ok(fit)
            })?);
        }
        Ok(out)
    }

    /// Fits the quantile of the specification to the response of `data` on
    /// its design, with its prior weights, and the standard errors the
    /// specification asks for: the engine of [`fit`](Self::fit). The
    /// specification's roles and terms are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when the interior point method
    /// did not converge and the policy does not accept it.
    /// [`FitError::Failed`] with [`Error::Input`] for a control out of
    /// range, [`Error::Unsupported`] for an offset or weights that are not
    /// prior weights, [`Error::Undefined`] with fewer rows of positive
    /// weight than columns, and [`Error::Solve`] for a design without full
    /// column rank.
    pub fn fit_data(
        &self,
        data: &GlmData<'_>,
    ) -> Result<QuantRegFit, FitError<QuantRegFit, Error>> {
        self.fit_tau(data, self.tau.value())
    }

    /// [`fit_data`](Self::fit_data) at each of `taus`, in order, the fits
    /// run in parallel; one result per quantile.
    #[must_use]
    pub fn fit_quantiles_data(
        &self,
        data: &GlmData<'_>,
        taus: &[OpenProbability],
    ) -> Vec<Result<QuantRegFit, FitError<QuantRegFit, Error>>> {
        taus.par_iter()
            .map(|&tau| self.fit_tau(data, tau.value()))
            .collect()
    }

    /// The fit at `tau` under the policy.
    fn fit_tau(
        &self,
        data: &GlmData<'_>,
        tau: f64,
    ) -> Result<QuantRegFit, FitError<QuantRegFit, Error>> {
        let mut fit = self.fit_unchecked(data, tau)?;
        fit.level = self.level;
        fit.settle(self.policy)
    }

    fn check(&self, data: &GlmData<'_>, tau: f64) -> Result<(), Error> {
        crate::error::tolerance("tolerance", self.tolerance)?;
        crate::error::iterations("max_iterations", self.max_iterations)?;
        data.prior_weights_only("frequency or sampling weights for a quantile regression")?;
        if data.offset().is_some() {
            return Err(Error::Unsupported {
                what: "an offset in a quantile regression",
            });
        }
        if !(tau > 0.0 && tau < 1.0) {
            return Err(epistat_core::InputError::Domain {
                what: "tau",
                value: tau,
                domain: "(0, 1)",
                row: None,
            }
            .into());
        }
        Ok(())
    }

    /// The `tau`-quantile fit of `data` before the policy is applied.
    fn fit_unchecked(&self, data: &GlmData<'_>, tau: f64) -> Result<QuantRegFit, Error> {
        self.check(data, tau)?;
        let sc = scaled(data);
        let p = data.n_columns();
        if sc.y.len() <= p {
            return Err(Error::Undefined(
                "a quantile regression with no more rows than columns",
            ));
        }
        let solution = self.solve_scaled(sc.x.as_ref(), &sc.y, tau, None)?;
        let covariance = self.covariance(&sc, tau, &solution.beta)?;
        Ok(QuantRegFit {
            tau,
            fitted: predict(data.x(), &solution.beta),
            coefficients: solution.beta,
            objective: solution.objective,
            unique: solution.unique,
            vertex: solution.vertex,
            covariance,
            iterations: solution.iterations,
            converged: solution.converged,
            names: crate::tidy::names_of(data.names(), p),
            n_used: sc.y.len(),
            diagnostics: crate::fitted::iterative(solution.converged, solution.iterations),
            level: Level::P95,
        })
    }

    /// The covariance of `beta` on the scaled rows.
    fn covariance(&self, sc: &Scaled, tau: f64, beta: &[f64]) -> Result<Covariance, Error> {
        let (x, y) = (sc.x.as_ref(), sc.y.as_slice());
        let (n, p) = (y.len(), x.ncols());
        let undefined = || Covariance::new(p, vec![None; p * p]);
        let halved = |rule: Bandwidth| {
            let mut h = bandwidth(tau, n, rule);
            while tau - h < 0.0 || tau + h > 1.0 {
                h /= 2.0;
            }
            h
        };
        let xx = weighted_gram(x, &vec![1.0; n])?;
        let identity = Mat::<f64>::identity(p, p);
        let sandwich = |f: &[f64]| -> Result<Covariance, Error> {
            let fxx = weighted_gram(x, f)?;
            let Ok(factor) = Factor::new(fxx.as_ref(), &Attempt::SYMMETRIC) else {
                return Ok(undefined()?);
            };
            let inverse = factor.solve(identity.as_ref())?;
            let mut values = vec![None; p * p];
            for a in 0..p {
                for b in 0..p {
                    let mut total = 0.0;
                    for k in 0..p {
                        for l in 0..p {
                            total += inverse[(a, k)] * xx[(k, l)] * inverse[(l, b)];
                        }
                    }
                    values[a * p + b] = Some(tau * (1.0 - tau) * total);
                }
            }
            crate::fit::covariance(p, values)
        };
        match self.variance {
            QrVariance::None => Ok(undefined()?),
            QrVariance::Nid(rule) => {
                let h = halved(rule);
                let (hi, lo) = rayon::join(
                    || self.solve_scaled(x, y, tau + h, Some(beta)),
                    || self.solve_scaled(x, y, tau - h, Some(beta)),
                );
                let (hi, lo) = (hi?.beta, lo?.beta);
                let diff: Vec<f64> = hi.iter().zip(&lo).map(|(a, b)| a - b).collect();
                let dyhat = predict(x, &diff);
                let eps = f64::EPSILON.sqrt();
                let f: Vec<f64> = dyhat
                    .iter()
                    .map(|d| (2.0 * h / (d - eps)).max(0.0))
                    .collect();
                sandwich(&f)
            }
            QrVariance::Kernel(rule) => {
                let h = halved(rule);
                let fitted = predict(x, beta);
                let u: Vec<f64> = (0..n).map(|i| y[i] - fitted[i]).collect();
                let mut sorted = u.clone();
                sorted.sort_by(f64::total_cmp);
                let (_, sd) = mean_sd(&u, Divisor::NMinusOne)
                    .ok_or(Error::Undefined("the residual standard deviation"))?;
                let iqr = type7(&sorted, 0.75)
                    .zip(type7(&sorted, 0.25))
                    .map(|(a, b)| a - b);
                let spread = sd.min(iqr.unwrap_or(f64::INFINITY) / 1.34);
                let k = (normal::quantile(tau + h) - normal::quantile(tau - h)) * spread;
                let f: Vec<f64> = u.iter().map(|ui| normal::pdf(ui / k) / k).collect();
                sandwich(&f)
            }
            QrVariance::Iid(rule) => {
                let fitted = predict(x, beta);
                let resid: Vec<f64> = (0..n).map(|i| y[i] - fitted[i]).collect();
                let eps = f64::EPSILON.sqrt();
                let pz = resid.iter().filter(|r| r.abs() < eps).count();
                let h = ceiling(n as f64 * bandwidth(tau, n, rule)).max(p + 1);
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&i, &j| resid[i].abs().total_cmp(&resid[j].abs()).then(i.cmp(&j)));
                let last = (h + pz).min(n - 1);
                let ranks: Vec<usize> = (pz..=last).collect();
                let mut ordered: Vec<f64> = ranks.iter().map(|&k| resid[order[k]]).collect();
                ordered.sort_by(f64::total_cmp);
                let m = ranks.len();
                let design = Mat::from_fn(m, 2, |k, j| {
                    if j == 0 {
                        1.0
                    } else {
                        (ranks[k] + 1) as f64 / (n - p) as f64
                    }
                });
                let line = self.solve_scaled(design.as_ref(), &ordered, 0.5, None)?;
                let sparsity = line.beta[1];
                let inverse =
                    Factor::new(xx.as_ref(), &Attempt::SYMMETRIC)?.solve(identity.as_ref())?;
                let values = (0..p * p)
                    .map(|e| {
                        Some(sparsity * sparsity * inverse[(e / p, e % p)] * tau * (1.0 - tau))
                    })
                    .collect();
                crate::fit::covariance(p, values)
            }
        }
    }
}

/// $\lceil v \rceil$ of a bandwidth or a quantile level times the rows, a nonnegative
/// number below the rows.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the product is nonnegative and below the rows"
)]
fn ceiling(v: f64) -> usize {
    v.ceil() as usize
}

/// $\lfloor v \rfloor$ of a quantile level times the rows, a nonnegative number below the
/// rows.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the level times the rows is nonnegative and below the rows"
)]
fn floor(v: f64) -> usize {
    v.floor() as usize
}

/// The bandwidth of `summary.rq` before it is halved into `(0, 1)`.
fn bandwidth(tau: f64, n: usize, rule: Bandwidth) -> f64 {
    let x0 = normal::quantile(tau);
    let f0 = normal::pdf(x0);
    let n = n as f64;
    match rule {
        Bandwidth::HallSheather => {
            let z = normal::quantile(0.975);
            math::pow(n, -1.0 / 3.0)
                * math::pow(z, 2.0 / 3.0)
                * math::pow(1.5 * f0 * f0 / (2.0 * x0 * x0 + 1.0), 1.0 / 3.0)
        }
        Bandwidth::Bofinger => {
            let d = 2.0 * x0 * x0 + 1.0;
            math::pow(n, -0.2) * math::pow(4.5 * math::powi(f0, 4) / (d * d), 0.2)
        }
    }
}

/// The coefficients with the covariance of the options and $t$ statistics
/// on $n - p$ degrees of freedom, as `summary.rq`.
impl Tidy for QuantRegFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        if variance != VarianceKind::ModelBased {
            return Err(Error::Unsupported {
                what: "a robust covariance, which this fit does not have",
            });
        }
        let estimates: Vec<Option<f64>> = self.coefficients.iter().map(|&b| Some(b)).collect();
        let df = self
            .n_used
            .checked_sub(self.coefficients.len())
            .filter(|&d| d > 0);
        epistat_stats::coefficients(
            self.names.clone(),
            &estimates,
            self.covariance.clone(),
            level,
            variance,
            EffectScale::Identity,
            df.map(|d| d as f64),
        )
        .map_err(Error::Table)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Estimator for QuantReg {
    type Fit = QuantRegFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<QuantRegFit, FitError<QuantRegFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<QuantRegFit, FitError<QuantRegFit, Error>> {
        let mut fits = self.fit_counted(data, Some(counts), &[self.tau])?;
        Ok(fits.remove(0))
    }
}

impl epistat_core::Fitted for QuantRegFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.fitted.len(), self.n_used).with_iterations(Some(self.iterations))
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for QuantRegFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "QuantRegFit", f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_testkit::{POOLS, SplitMix64, assert_same_on_pools};

    /// `n` rows of an intercept, a uniform covariate and a dummy, which is 1
    /// on the rows `rare` when they are given and on two rows in five
    /// otherwise, and an outcome whose spread grows with the covariate,
    /// rounded to `digits` decimals.
    fn sample(n: usize, rare: Option<&[usize]>, digits: i32) -> (Mat<f64>, Vec<f64>) {
        let mut rng = SplitMix64::new(1997);
        let mut x = Mat::from_fn(n, 3, |_, j| if j == 0 { 1.0 } else { 0.0 });
        let mut y = vec![0.0; n];
        let scale = math::powi(10_f64, digits);
        for i in 0..n {
            let u = 4.0 * rng.unit();
            let d = match rare {
                Some(rows) => f64::from(u8::from(rows.contains(&i))),
                None => f64::from(u8::from(rng.unit() < 0.4)),
            };
            let (a, b) = (1.0 - rng.unit(), rng.unit());
            let z = (-2.0 * math::ln(a)).sqrt() * math::sin_cos_turns(b).1;
            x[(i, 1)] = u;
            x[(i, 2)] = d;
            y[i] = ((1.0 + 0.5 * u - 0.3 * d + (0.5 + 0.4 * u) * z) * scale).round() / scale;
        }
        (x, y)
    }

    fn solution(x: &Mat<f64>, y: &[f64], tau: f64, reduce: bool) -> Solution {
        let control = QuantReg::new();
        let (tolerance, most) = (control.tolerance, control.max_iterations);
        let interior = if reduce {
            preprocessed(x.as_ref(), y, tau, None, tolerance, most)
        } else {
            frisch_newton(x.as_ref(), y, tau, tolerance, most)
        };
        at_vertex(x.as_ref(), y, tau, interior.unwrap())
    }

    /// The preprocessing finds the solution of the full problem: with the
    /// same bits where it is unique, and otherwise the same objective to the
    /// rounding of a sum of n terms, the tolerance of the comparison with
    /// `rq`. The dummy on three rows makes every subsample miss them until
    /// it is doubled three times; the outcome rounded to one decimal has
    /// ties.
    #[test]
    fn preprocessing_finds_the_solution_of_the_full_problem() {
        let n = 30_000;
        let rare = [1, 2, 3];
        for (rows, digits) in [(None, 12), (Some(&rare[..]), 12), (None, 1)] {
            let (x, y) = sample(n, rows, digits);
            for tau in [0.1, 0.5, 0.9] {
                let full = solution(&x, &y, tau, false);
                let reduced = solution(&x, &y, tau, true);
                let d = (full.objective - reduced.objective).abs() / full.objective;
                assert!(d < 1e-12, "tau {tau}, digits {digits}: objective {d:e}");
                assert_eq!(full.unique, reduced.unique, "tau {tau}, digits {digits}");
                if full.unique {
                    let bits = |b: &[f64]| b.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&full.beta), bits(&reduced.beta), "tau {tau}");
                }
            }
        }
    }

    /// The interior point method, whose row passes run in chunks in
    /// parallel, gives the same bits on every pool.
    #[test]
    fn interior_point_does_not_depend_on_the_number_of_threads() {
        let (x, y) = sample(3 * CHUNK + 100, None, 12);
        assert_same_on_pools(&POOLS, || {
            frisch_newton(x.as_ref(), &y, 0.3, 1e-12, 100).unwrap().0
        });
    }
}
