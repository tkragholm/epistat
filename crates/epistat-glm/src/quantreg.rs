//! Linear quantile regression, as `quantreg::rq`, with the standard errors of
//! `summary.rq`.
//!
//! # Model
//!
//! The `τ`-quantile of `y` given `x` is `x'β`, estimated by minimising
//!
//! ```text
//! Σ w ρ_τ(y - x'β),      ρ_τ(u) = u (τ - 1{u < 0})
//! ```
//!
//! with prior weights `w` (Koenker and Bassett). Weights enter as `rq` takes
//! them, by scaling the rows of `x` and `y`, which gives the same objective;
//! rows of weight 0 are left out.
//!
//! # Algorithm
//!
//! The problem is a linear programme whose dual is
//!
//! ```text
//! max  y'a   subject to   X'a = (1 - τ) X'1,   0 <= a <= 1
//! ```
//!
//! and `β` is its vector of multipliers. The Frisch-Newton interior point
//! method of Portnoy and Koenker solves it: a primal-dual path-following
//! method with Mehrotra's predictor-corrector step, from `a = (1 - τ) 1` and
//! the dual start of the least-squares fit. Each iteration solves two systems
//! in `X' diag(q) X`, `q = 1 / (z/a + v/(1 - a))` for the dual slacks `z`, `v`
//! of the bounds, formed by the deterministic weighted Gram of
//! epistat-linalg and solved by Cholesky, so it costs `O(n p^2)` and the
//! number of iterations grows slowly with `n` (20 to 40 here). Steps go 0.99995
//! of the way to the boundary. The iteration stops when the duality gap
//! `z'a + v'(1 - a)` is below the tolerance times `Σ w |y|`.
//!
//! An optimum of the linear programme lies at a vertex, where `p` residuals
//! are 0. From the interior solution the first `p` linearly independent rows
//! in the order of their absolute residuals are taken as a basis, `β` solving
//! `x_h'β = y_h` on them with the rows in row order, and
//! kept when the subgradient condition below holds there, or when its
//! objective is no larger than that of the interior solution to the rounding
//! of the sums, `n ε` relative.
//! The vertex is optimal, and then the solution `rq(method = "br")` finds,
//! when the subgradient condition holds: with `g = Σ_{i not in h} x_i ψ(r_i)`,
//! `ψ(r) = τ - 1{r < 0}`, the solution `d` of `X_h' d = -g` lies in
//! `[τ - 1, τ]^p`. [`QuantRegFit::unique`] is true when it lies strictly
//! inside, with no other residual 0; otherwise other solutions with the same
//! objective may exist (`rq`'s "Solution may be nonunique"), and only the
//! objective is determined.
//!
//! # Standard errors
//!
//! With `X` and `y` scaled by the weights, `n` rows and `p` columns, as
//! `summary.rq` computes them:
//!
//! ```text
//! iid:  V = τ (1 - τ) s² (X'X)^-1
//! nid:  V = τ (1 - τ) (X'FX)^-1 X'X (X'FX)^-1,   f_i = max(0, 2h / (x_i'(β_{τ+h} - β_{τ-h}) - ε))
//! ker:  the same sandwich with f_i = φ(u_i / k) / k
//! ```
//!
//! The bandwidth `h` is Hall and Sheather's,
//! `n^(-1/3) z_{0.975}^(2/3) (1.5 φ(Φ^-1(τ))² / (2 Φ^-1(τ)² + 1))^(1/3)`, or
//! Bofinger's, `n^(-1/5) (4.5 φ(Φ^-1(τ))⁴ / (2 Φ^-1(τ)² + 1)²)^(1/5)`, halved
//! until `τ ± h` lies in `(0, 1)`; `ε = sqrt(machine epsilon)`. For `iid` the
//! sparsity `s` is the slope of the median regression of the sorted residuals
//! ranked `k + 1` to `k + m + 1` in absolute value on their ranks over
//! `n - p`, with `k` the residuals that are 0 and `m = max(p + 1, ⌈n h⌉)`.
//! For `ker` the residuals `u` give the bandwidth
//! `k = (Φ^-1(τ + h) - Φ^-1(τ - h)) min(sd(u), IQR(u) / 1.34)`. `nid`
//! refits at `τ ± h`. Rank inversion intervals, the bootstrap and clustered
//! standard errors are not offered.
//!
//! Fitted quantiles of several `τ` can cross; [`QuantReg::fit_quantiles`]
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
    Coefficients, Covariance, EffectScale, Extensible, Glance, Level, Tidy, VarianceKind,
};
use epistat_linalg::{Attempt, Factor, Mat, MatRef, weighted_gram, xtv};
use epistat_stats::dist::normal;
use epistat_stats::moments::{Divisor, mean_sd};
use epistat_stats::quantile::type7;
use rayon::prelude::*;

use crate::columns::rows::CHUNK;
use crate::columns::{column_slices, contiguous_copy, linear_predictor_into};
use crate::{Error, GlmData};

/// The step length toward the boundary of the interior point method.
const STEP: f64 = 0.99995;

/// The bandwidth rule of the `nid` and `ker` standard errors.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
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
pub enum QrVariance {
    /// None: the fit has no covariance.
    None,
    /// Independent, identically distributed errors (`se = "iid"`).
    Iid(Bandwidth),
    /// Errors whose density at the quantile varies with `x`, from the
    /// difference quotient of fits at `τ ± h` (`se = "nid"`).
    Nid(Bandwidth),
    /// Powell's kernel estimate of the density (`se = "ker"`).
    Kernel(Bandwidth),
}

/// The controls of a quantile regression.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantReg {
    /// The duality gap, relative to `Σ w |y|`, at which the interior point
    /// method stops.
    pub tolerance: f64,
    /// The most interior point iterations.
    pub max_iterations: usize,
    /// The standard errors to compute.
    pub variance: QrVariance,
    #[doc(hidden)]
    pub _extensible: Extensible,
}

impl QuantReg {
    /// Tolerance `1e-12`, 100 iterations and the `nid` standard errors with
    /// the Hall-Sheather bandwidth, `summary.rq`'s default above 1000 rows.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tolerance: 1e-12,
            max_iterations: 100,
            variance: QrVariance::Nid(Bandwidth::HallSheather),
            _extensible: Extensible::NEW,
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
#[must_use = "a fit can stop without converging: check `converged` or call `require_converged()`"]
pub struct QuantRegFit {
    /// The quantile.
    pub tau: f64,
    /// The coefficients.
    pub coefficients: Vec<f64>,
    /// `Σ w ρ_τ(y - x'β)` at the coefficients.
    pub objective: f64,
    /// Whether the coefficients are a vertex at which the subgradient
    /// condition holds strictly, so that no other solution exists.
    pub unique: bool,
    /// Whether the coefficients are a vertex, as `rq(method = "br")`
    /// returns, rather than the interior point solution.
    pub vertex: bool,
    /// The covariance the options asked for; every entry undefined for
    /// [`QrVariance::None`] or where a density estimate leaves it singular.
    pub covariance: Covariance,
    /// The fitted quantiles `x'β` of the rows.
    pub fitted: Vec<f64>,
    /// The interior point iterations.
    pub iterations: usize,
    /// Whether the duality gap fell below the tolerance.
    pub converged: bool,
    names: Vec<String>,
    n_used: usize,
}

impl QuantRegFit {
    /// The fit, if it converged.
    ///
    /// # Errors
    ///
    /// [`Error::NotConverged`] with the iterations run.
    pub fn require_converged(self) -> Result<Self, Error> {
        if self.converged {
            Ok(self)
        } else {
            Err(Error::NotConverged {
                iterations: self.iterations,
                column: None,
            })
        }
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

/// `X β`, each row added in column order.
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

/// `M^-1 b` for the symmetric positive definite `M`.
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

/// The duality gap `z'a + v'(1 - a)`, each inner product summed in row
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
            let mu = mu0 * (g / mu0).powi(3) / (2.0 * n as f64);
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

impl QuantReg {
    fn solve_scaled(&self, x: MatRef<'_, f64>, y: &[f64], tau: f64) -> Result<Solution, Error> {
        let (beta, iterations, converged) =
            frisch_newton(x, y, tau, self.tolerance, self.max_iterations)?;
        let interior = objective(x, y, &beta, tau);
        if let Some((b, unique)) = vertex(x, y, &beta, tau) {
            let at_vertex = objective(x, y, &b, tau);
            // A vertex where the subgradient condition holds is optimal;
            // another is kept when its objective is no larger, to the
            // rounding of a sum of n terms, than the interior solution's.
            let slack = y.len() as f64 * f64::EPSILON;
            if unique || at_vertex <= interior * (1.0 + slack) {
                return Ok(Solution {
                    beta: b,
                    objective: at_vertex,
                    unique,
                    vertex: true,
                    iterations,
                    converged,
                });
            }
        }
        Ok(Solution {
            beta,
            objective: interior,
            unique: false,
            vertex: false,
            iterations,
            converged,
        })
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

    /// Fits the `tau`-quantile of the response of `data` on its design, with
    /// its prior weights, and the standard errors the options ask for.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for `tau` outside `(0, 1)` or a control out of range,
    /// [`Error::Unsupported`] for an offset or weights that are not prior
    /// weights, [`Error::Undefined`] with fewer rows of positive weight than
    /// columns, and [`Error::Solve`] for a design without full column rank.
    pub fn fit(&self, data: &GlmData<'_>, tau: f64) -> Result<QuantRegFit, Error> {
        self.check(data, tau)?;
        let sc = scaled(data);
        let p = data.n_columns();
        if sc.y.len() <= p {
            return Err(Error::Undefined(
                "a quantile regression with no more rows than columns",
            ));
        }
        let solution = self.solve_scaled(sc.x.as_ref(), &sc.y, tau)?;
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
        })
    }

    /// Fits each of `taus`, in order. The fits run in parallel and do not
    /// depend on the number of threads.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), for the first `tau` that fails.
    pub fn fit_quantiles(
        &self,
        data: &GlmData<'_>,
        taus: &[f64],
    ) -> Result<Vec<QuantRegFit>, Error> {
        taus.par_iter().map(|&tau| self.fit(data, tau)).collect()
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
                let hi = self.solve_scaled(x, y, tau + h)?.beta;
                let lo = self.solve_scaled(x, y, tau - h)?.beta;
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
                let line = self.solve_scaled(design.as_ref(), &ordered, 0.5)?;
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

/// `⌈v⌉` of a bandwidth times the rows, a positive number below the rows.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "n h is positive and below n"
)]
fn ceiling(v: f64) -> usize {
    v.ceil() as usize
}

/// The bandwidth of `summary.rq` before it is halved into `(0, 1)`.
fn bandwidth(tau: f64, n: usize, rule: Bandwidth) -> f64 {
    let x0 = normal::quantile(tau);
    let f0 = normal::pdf(x0);
    let n = n as f64;
    match rule {
        Bandwidth::HallSheather => {
            let z = normal::quantile(0.975);
            n.powf(-1.0 / 3.0)
                * z.powf(2.0 / 3.0)
                * (1.5 * f0 * f0 / (2.0 * x0 * x0 + 1.0)).powf(1.0 / 3.0)
        }
        Bandwidth::Bofinger => {
            let d = 2.0 * x0 * x0 + 1.0;
            n.powf(-0.2) * (4.5 * f0.powi(4) / (d * d)).powf(0.2)
        }
    }
}

/// The coefficients with the covariance of the options and `t` statistics
/// on `n - p` degrees of freedom, as `summary.rq`.
impl Tidy for QuantRegFit {
    type Error = Error;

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

    fn glance(&self) -> Glance {
        Glance::new(self.fitted.len(), self.n_used, self.converged)
            .with_iterations(Some(self.iterations))
    }
}
