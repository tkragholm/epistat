//! Ridge-penalised least squares on the probability simplex by the
//! Frank-Wolfe method with an exact line search, the solver of the unit and
//! time weights of synthetic control and synthetic difference-in-differences.
//!
//! Solves
//!
//! $$
//! \min_x \thinspace f(x) = \frac{1}{m} \bigl( \lVert A x - b \rVert^2 +
//!   \eta \lVert x \rVert^2 \bigr)
//! \quad \text{subject to} \quad x \ge 0, \quad \textstyle\sum_j x_j = 1,
//! $$
//!
//! with $A$ a dense $m \times n$ matrix stored by column, $b$ of length $m$ and
//! $\eta \ge 0$ (`eta`). With $\eta > 0$ the objective is strongly convex and
//! the minimiser is unique.
//!
//! # Algorithm
//!
//! One step from $x$, as `fw.step` of the R package `synthdid` \[3\]:
//!
//! 1. The half gradient $g = A^\top (A x - b) + \eta x$, which is
//!    $\tfrac{m}{2} \nabla f(x)$.
//! 2. The vertex $e_i$ of the simplex with the smallest $g_i$, the first such
//!    index on ties. It minimises the linearisation $g^\top (e_i - x)$ over the
//!    simplex \[1\] \[2\].
//! 3. The direction $d = e_i - x$. When $d$ is zero, $x$ is the vertex $e_i$
//!    and the step leaves it unchanged.
//! 4. The exact line search along $d$. With $r = A e_i - A x = A d$, the
//!    objective along the segment is a parabola in the step $s$ with minimum at
//!
//!    $$
//!    s^{\ast} = -\frac{g^\top d}{\lVert r \rVert^2 + \eta \lVert d \rVert^2},
//!    $$
//!
//!    which is clamped to $[0, 1]$ so that $x + s d$ stays on the simplex. A
//!    zero denominator makes the objective linear along $d$, and the step is
//!    then 1 when $g^\top d < 0$ and 0 otherwise.
//! 5. $x \leftarrow x + s d$, and $A x \leftarrow A x + s r$.
//!
//! Every sum over rows or columns (the dot products of the gradient, the
//! norms, the objective) runs over eight fixed lanes in a fixed order, the
//! sums of `epistat_simd::lanes`, so that it vectorises and has the same bits
//! on every target and thread count. The dot products of the gradient,
//! $A^\top r$, are formed four columns per pass over $r$ with the instruction
//! set of the CPU chosen at run time.
//!
//! The product $A x$ is carried from step to step by the update in 5 rather
//! than formed again. The update is a convex combination of $A x$ and a column
//! of $A$, so its rounding error grows at most linearly in the number of
//! steps, by about one unit in the last place of $\max_{kj} \lvert A_{kj} \rvert$
//! per step.
//!
//! The half gradient's product $h = A^\top (A x - b)$ is carried in the same
//! way. With $c_i = A^\top (a_i - b)$ for the vertex $i$ of the step and $a_i$
//! the column $i$ of $A$, $A x - b$ moves to $(1 - s)(A x - b) + s (a_i - b)$,
//! so
//!
//! $$
//! h \leftarrow h + s (c_i - h), \qquad g = h + \eta x.
//! $$
//!
//! $c_i$ is formed once per vertex the search meets and kept, so a step to a
//! vertex met before costs $O(m + n)$ and reads none of $A$. The first step
//! forms $h$ from $A x$, as does every 256th update after it, which bounds the
//! rounding the updates carry, and so does a step to a vertex whose $c_i$ is
//! not kept. The products kept take at most as much memory as $A$ itself, or
//! 1 MiB when $A$ is smaller, room for 128 vertices of 1,024 columns; the
//! vertices met after that are not kept. Callers solve many problems at once
//! on all threads, so the cap is kept small.
//!
//! [`SimplexLeastSquares::solve`] repeats the step and records $f$ after each
//! one. With $f_t$ the objective after step $t$, it stops after step
//! $t \ge 2$ when $f_{t-1} - f_t \le$ `tolerance`, or after `max_iterations`
//! steps, which is the loop of `synthdid`'s `sc.weight.fw`: that package passes
//! `tolerance = min.decrease^2`. A step that does not lower $f$ (to rounding)
//! therefore ends the search too. A search that ends at `max_iterations` is
//! refused unless its [`FitPolicy`] accepts non-convergence (see
//! [`crate::termination`]); `synthdid` returns such a result without a warning.
//!
//! # Convergence
//!
//! With the exact line search the gap $f(x_t) - f^{\ast}$ falls as $O(C / t)$,
//! with $C$ the curvature constant \[1\] \[2\],
//!
//! $$
//! C \le \frac{2 \bigl(\lambda_{\max}(A^\top A) + \eta\bigr)}{m}
//!   \operatorname{diam}^2, \qquad \operatorname{diam}^2 = 2
//! $$
//!
//! on the simplex. The iterates are sparse: after $t$ steps from a vertex at
//! most $t + 1$ coordinates are positive.
//!
//! # Cost
//!
//! $O(m n)$ for the first step, for a step to a vertex not met before and for
//! a refresh of $h$, $O(m + n)$ for the rest. Nothing is allocated inside the
//! loop but the products of a new vertex, and every sum has a fixed order, so
//! the result does not depend on the number of threads. A step of a problem of
//! $10^6$ entries takes tens of microseconds, too little to share between
//! threads; callers run independent problems in parallel instead.
//!
//! # References
//!
//! 1. Frank M, Wolfe P. An algorithm for quadratic programming. Nav Res Logist
//!    Q 1956;3(1-2):95-110. doi:10.1002/nav.3800030109
//! 2. Jaggi M. Revisiting Frank-Wolfe: projection-free sparse convex
//!    optimization. Proc 30th Int Conf Mach Learn, PMLR 2013;28(1):427-35.
//! 3. Arkhangelsky D, Athey S, Hirshberg DA, Imbens GW, Wager S. Synthetic
//!    difference-in-differences. Am Econ Rev 2021;111(12):4088-118.
//!    doi:10.1257/aer.20190159. R package `synthdid` 0.0.9, functions
//!    `fw.step` and `sc.weight.fw`.

use epistat_core::{Diagnostics, FitError, FitPolicy, check};
use epistat_simd::lanes;

use crate::Termination;
use crate::error::{Error, domain};
use crate::termination::{diagnostics, settle};

epistat_core::spec! {
    /// When [`SimplexLeastSquares::solve`] stops.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct FrankWolfe {
        optional {
            /// Stop after step $t \ge 2$ when the objective fell by no more
            /// than this. The default, $10^{-6}$, is the square of
            /// `sc.weight.fw`'s `min.decrease = 1e-3` in `synthdid`;
            /// `synthdid_estimate` passes a `min.decrease` scaled by the noise
            /// level of the outcome instead.
            tolerance / get_tolerance: f64 = 1e-6, r "min.decrease";
            /// The largest number of steps, by default `sc.weight.fw`'s 1000.
            max_iterations / get_max_iterations: usize = 1000, r "max.iter";
            /// What the search accepts of a result that did not converge.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
        }
    }
}

impl Default for FrankWolfe {
    fn default() -> Self {
        Self::new()
    }
}

/// The result of [`SimplexLeastSquares::solve`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FrankWolfeSolution {
    /// The last iterate, on the simplex.
    pub x: Vec<f64>,
    /// The objective after each step, `values.len()` steps in all.
    pub values: Vec<f64>,
    /// [`Termination::CostTolerance`] or [`Termination::MaxIterations`].
    pub termination: Termination,
    diagnostics: Diagnostics,
}

impl FrankWolfeSolution {
    /// Whether the decrease fell to the tolerance before `max_iterations`.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.termination.is_converged()
    }

    /// The convergence, with the steps as iterations, and the acceptances in
    /// force.
    #[must_use]
    pub const fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
}

/// An iterate with the products $A x$ and $A^\top (A x - b)$ that the steps
/// update.
///
/// [`SimplexLeastSquares::step`] takes `x` and `A x` as [`start`] or the last
/// step left them; a state whose `x` or `ax` is changed in between gives a
/// step from a stale gradient.
///
/// [`start`]: SimplexLeastSquares::start
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FrankWolfeState {
    /// The iterate.
    pub x: Vec<f64>,
    /// $A x$.
    pub ax: Vec<f64>,
    gradient: Vec<f64>,
    residual: Vec<f64>,
    carried: Carried,
}

/// Updates of $h$ between two refreshes from $A x$.
const REFRESH_EVERY: usize = 256;

/// The memory the kept vertex products may take when $A$ takes less.
const KEPT_FLOOR_BYTES: usize = 1 << 20;

/// $h = A^\top (A x - b)$, carried from step to step, and the products
/// $c_i = A^\top (a_i - b)$ of the vertices met.
#[derive(Debug, Clone, PartialEq)]
struct Carried {
    /// $h$, when `current`.
    product: Vec<f64>,
    /// Whether `product` is $h$ at $x$, the last step's update aside.
    current: bool,
    /// Updates of `product` since it was formed from $A x$.
    updates: usize,
    /// The vertex and step size of the last step, not yet applied to
    /// `product`, so that a caller that takes one step does not pay for the
    /// vertex's products.
    pending: Option<(usize, f64)>,
    /// Where each column's $c_i$ starts in `kept`, or `usize::MAX`.
    at: Vec<usize>,
    /// The $c_i$ kept, $n$ values each, in the order they were met.
    kept: Vec<f64>,
    /// The most vertices whose $c_i$ is kept.
    cap: usize,
}

/// The program $\min_x (\lVert A x - b \rVert^2 + \eta \lVert x \rVert^2) / m$
/// over the simplex. See the module documentation.
#[derive(Debug, Clone, Copy)]
pub struct SimplexLeastSquares<'a> {
    a: &'a [f64],
    b: &'a [f64],
    rows: usize,
    cols: usize,
    eta: f64,
}

impl<'a> SimplexLeastSquares<'a> {
    /// The program with $A$ of `rows` by `cols` stored by column (column $j$
    /// is `a[j * rows..(j + 1) * rows]`), target `b` and penalty `eta`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when $A$ has no rows or columns, `a` or `b` has the
    /// wrong length, an entry is not finite, or `eta` is negative or not
    /// finite.
    pub fn new(
        a: &'a [f64],
        rows: usize,
        cols: usize,
        b: &'a [f64],
        eta: f64,
    ) -> Result<Self, Error> {
        check::non_empty("rows", rows)?;
        check::non_empty("cols", cols)?;
        check::same_length("a", rows.saturating_mul(cols), a.len())?;
        check::same_length("b", rows, b.len())?;
        if !(eta.is_finite() && eta >= 0.0) {
            return Err(domain("eta", eta, "[0, inf)"));
        }
        check::finite("a", a)?;
        check::finite("b", b)?;
        Ok(Self {
            a,
            b,
            rows,
            cols,
            eta,
        })
    }

    /// Number of rows of $A$.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns of $A$, the length of $x$.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    fn column(&self, j: usize) -> &'a [f64] {
        &self.a[j * self.rows..(j + 1) * self.rows]
    }

    /// The state at $x$, with $A x$ formed column by column.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `x` has the wrong length, an entry that is not
    /// finite, or is not on the simplex: a negative entry, or a sum further
    /// than `1e-8` from 1.
    pub fn start(&self, x: Vec<f64>) -> Result<FrankWolfeState, Error> {
        check::same_length("x", self.cols, x.len())?;
        check::finite("x", &x)?;
        if let Some(&negative) = x.iter().find(|&&value| value < 0.0) {
            return Err(domain("x", negative, "[0, inf)"));
        }
        let total: f64 = x.iter().sum();
        if (total - 1.0).abs() > 1e-8 {
            return Err(domain("sum of x", total, "within 1e-8 of 1"));
        }
        let mut ax = vec![0.0; self.rows];
        for (j, &xj) in x.iter().enumerate() {
            if xj != 0.0 {
                for (out, &value) in ax.iter_mut().zip(self.column(j)) {
                    *out += xj * value;
                }
            }
        }
        let column_bytes = self.cols * std::mem::size_of::<f64>();
        let budget = std::mem::size_of_val(self.a).max(KEPT_FLOOR_BYTES);
        Ok(FrankWolfeState {
            x,
            ax,
            gradient: vec![0.0; self.cols],
            residual: vec![0.0; self.rows],
            carried: Carried {
                product: vec![0.0; self.cols],
                current: false,
                updates: 0,
                pending: None,
                at: vec![usize::MAX; self.cols],
                kept: Vec::new(),
                cap: (budget / column_bytes).min(self.cols),
            },
        })
    }

    /// The objective $(\lVert A x - b \rVert^2 + \eta \lVert x \rVert^2) / m$ at
    /// the state.
    #[must_use]
    pub fn value(&self, state: &FrankWolfeState) -> f64 {
        let fit = lanes::sum_map2(&state.ax, self.b, |ax, b| (ax - b) * (ax - b));
        let penalty = lanes::dot(&state.x, &state.x);
        (self.eta * penalty + fit) / self.rows as f64
    }

    /// Brings $h$ to the state's $x$: the last step's update when the
    /// vertex's $c_i$ is kept or can be, otherwise $h$ formed again from
    /// $A x$, each $a_j^\top r$ the lane dot of `epistat_simd::lanes`.
    fn carry(&self, state: &mut FrankWolfeState) {
        let FrankWolfeState {
            ax,
            residual,
            carried,
            ..
        } = state;
        if let Some((vertex, step)) = carried.pending.take() {
            carried.current &= carried.updates < REFRESH_EVERY;
            if carried.current {
                match self.vertex_products(carried, vertex, residual) {
                    Some(at) => {
                        let products = &carried.kept[at..at + self.cols];
                        for (h, &c) in carried.product.iter_mut().zip(products) {
                            *h += step * (c - *h);
                        }
                        carried.updates += 1;
                    }
                    None => carried.current = false,
                }
            }
        }
        if !carried.current {
            for ((r, &axv), &b) in residual.iter_mut().zip(ax.iter()).zip(self.b) {
                *r = axv - b;
            }
            lanes::column_dots(self.a, residual, &mut carried.product);
            carried.current = true;
            carried.updates = 0;
        }
    }

    /// Where $c_i = A^\top (a_i - b)$ of `vertex` starts in the kept products,
    /// formed now if it is new and there is room, or `None`.
    fn vertex_products(
        &self,
        carried: &mut Carried,
        vertex: usize,
        residual: &mut [f64],
    ) -> Option<usize> {
        if carried.at[vertex] != usize::MAX {
            return Some(carried.at[vertex]);
        }
        let at = carried.kept.len();
        if at / self.cols >= carried.cap {
            return None;
        }
        for ((r, &a), &b) in residual.iter_mut().zip(self.column(vertex)).zip(self.b) {
            *r = a - b;
        }
        carried.kept.resize(at + self.cols, 0.0);
        lanes::column_dots(self.a, residual, &mut carried.kept[at..]);
        carried.at[vertex] = at;
        Some(at)
    }

    /// One step, described in the module documentation.
    pub fn step(&self, state: &mut FrankWolfeState) {
        self.carry(state);
        let FrankWolfeState {
            x,
            gradient,
            carried,
            ..
        } = state;
        for ((g, &h), &xj) in gradient.iter_mut().zip(&carried.product).zip(x.iter()) {
            *g = h + self.eta * xj;
        }
        self.move_along(state);
    }

    /// Steps 2 to 5 of the module documentation from the gradient in the
    /// state, and the update of `h` left pending.
    fn move_along(&self, state: &mut FrankWolfeState) {
        let FrankWolfeState {
            x,
            ax,
            gradient,
            residual,
            carried,
        } = state;
        let mut best = 0;
        for (j, &g) in gradient.iter().enumerate() {
            if g < gradient[best] {
                best = j;
            }
        }
        // d = e_best - x
        let mut slope = 0.0;
        let mut d_norm = 0.0;
        let mut moves = false;
        for (j, (&xj, &gj)) in x.iter().zip(gradient.iter()).enumerate() {
            let dj = if j == best { 1.0 - xj } else { -xj };
            moves |= dj != 0.0;
            slope += gj * dj;
            d_norm += dj * dj;
        }
        if !moves {
            return;
        }
        let column = self.column(best);
        for (residual_out, (&a, &axv)) in residual.iter_mut().zip(column.iter().zip(ax.iter())) {
            *residual_out = a - axv;
        }
        let r_norm = lanes::dot(residual, residual);
        let curvature = r_norm + self.eta * d_norm;
        let step = if curvature > 0.0 {
            (-slope / curvature).clamp(0.0, 1.0)
        } else if slope < 0.0 {
            1.0
        } else {
            0.0
        };
        for (j, xj) in x.iter_mut().enumerate() {
            let dj = if j == best { 1.0 - *xj } else { -*xj };
            *xj += step * dj;
        }
        for (axv, &r) in ax.iter_mut().zip(residual.iter()) {
            *axv += step * r;
        }
        if step != 0.0 {
            carried.pending = Some((best, step));
        }
    }

    /// Steps from `x0` until the stopping rule of the module documentation.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of
    /// [`SimplexLeastSquares::start`]. [`FitError::Refused`], with the
    /// solution inside, when the search ended at `max_iterations` and the
    /// policy does not accept it.
    pub fn solve(
        &self,
        x0: Vec<f64>,
        options: &FrankWolfe,
    ) -> Result<FrankWolfeSolution, FitError<FrankWolfeSolution, Error>> {
        let mut state = self.start(x0)?;
        let mut values = Vec::with_capacity(options.max_iterations.min(1 << 14));
        let mut converged = false;
        while values.len() < options.max_iterations {
            self.step(&mut state);
            values.push(self.value(&state));
            let t = values.len();
            if t >= 2 && values[t - 2] - values[t - 1] <= options.tolerance {
                converged = true;
                break;
            }
        }
        let termination = if converged {
            Termination::CostTolerance
        } else {
            Termination::MaxIterations
        };
        let diagnostics = diagnostics(options.policy, termination, values.len());
        let solution = FrankWolfeSolution {
            x: state.x,
            values,
            termination,
            diagnostics: diagnostics.clone(),
        };
        settle(solution, &diagnostics)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::InputError;

    /// Two columns, so the minimiser on the segment is a parabola's vertex.
    #[test]
    fn two_columns_reach_the_vertex_of_the_parabola() {
        // With A = I, b = (0.3, 0.7) and eta = 0, b lies on the simplex and is
        // the minimiser.
        let a = [1.0, 0.0, 0.0, 1.0];
        let b = [0.3, 0.7];
        let problem = SimplexLeastSquares::new(&a, 2, 2, &b, 0.0).unwrap();
        let solution = problem
            .solve(
                vec![0.5, 0.5],
                FrankWolfeOptions {
                    tolerance: 0.0,
                    max_iterations: 50,
                    ..FrankWolfeOptions::default()
                },
            )
            .unwrap();
        // One exact line search along the only direction lands on the minimum.
        assert!((solution.x[0] - 0.3).abs() < 1e-15, "{:?}", solution.x);
        assert!((solution.x[1] - 0.7).abs() < 1e-15, "{:?}", solution.x);
        assert!(solution.converged);
    }

    /// A step with the gradient formed from $A x$, as every step did before
    /// $h$ was carried.
    fn formed_step(problem: &SimplexLeastSquares<'_>, state: &mut FrankWolfeState) {
        for ((r, &axv), &b) in state.residual.iter_mut().zip(&state.ax).zip(problem.b) {
            *r = axv - b;
        }
        lanes::column_dots(problem.a, &state.residual, &mut state.gradient);
        for (g, &xj) in state.gradient.iter_mut().zip(&state.x) {
            *g += problem.eta * xj;
        }
        problem.move_along(state);
    }

    /// Columns from three factors with noise, as synthdid's centred outcomes.
    fn factor_problem(rows: usize, cols: usize, seed: u64) -> (Vec<f64>, Vec<f64>, f64) {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let f: Vec<f64> = (0..rows * 3).map(|_| next()).collect();
        let a = (0..rows * cols)
            .map(|k| {
                let (i, j) = (k % rows, k / rows);
                let l = [(j % 7) as f64 * 0.1, (j % 3) as f64 * 0.2, 0.3];
                l[0] * f[i] + l[1] * f[rows + i] + l[2] * f[2 * rows + i] + 0.3 * next()
            })
            .collect();
        let b = (0..rows)
            .map(|i| 0.2 * f[i] + 0.1 * f[rows + i] + 0.1 * next())
            .collect();
        (a, b, rows as f64 * 0.05)
    }

    /// The carried `h` takes the same vertices as the formed gradient and
    /// stays within the rounding the parity tests allow against R,
    /// $k (m + n) u$ after $k$ steps with $u$ the unit roundoff, with every
    /// vertex's products kept, with room for two, and with none.
    #[test]
    fn the_carried_gradient_follows_the_formed_one() {
        for (rows, cols) in [(16, 90), (40, 30), (90, 16), (8, 300)] {
            let (a, b, eta) = factor_problem(rows, cols, (rows * 1_000 + cols) as u64);
            let problem = SimplexLeastSquares::new(&a, rows, cols, &b, eta).unwrap();
            let x0 = vec![1.0 / cols as f64; cols];
            for cap in [cols, 2, 0] {
                let mut formed = problem.start(x0.clone()).unwrap();
                let mut carried = problem.start(x0.clone()).unwrap();
                carried.carried.cap = cap;
                for k in 1..=600 {
                    formed_step(&problem, &mut formed);
                    problem.step(&mut carried);
                    if k == 1 {
                        assert_eq!(formed.x, carried.x, "the first step forms h");
                    }
                    let bound = f64::from(k) * (rows + cols) as f64 * f64::EPSILON / 2.0;
                    for (u, v) in formed.x.iter().zip(&carried.x) {
                        assert_eq!(*u == 0.0, *v == 0.0, "{rows} x {cols}, cap {cap}, step {k}");
                        assert!(
                            (u - v).abs() <= bound,
                            "{rows} x {cols}, cap {cap}, step {k}"
                        );
                    }
                }
                let kept = carried.carried.kept.len() / cols;
                assert!(
                    kept <= cap && (cap == 0 || kept > 0),
                    "{kept} kept, cap {cap}"
                );
            }
        }
    }

    #[test]
    fn a_vertex_start_on_the_minimiser_does_not_move() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [1.0, 2.0];
        let problem = SimplexLeastSquares::new(&a, 2, 2, &b, 0.0).unwrap();
        let mut state = problem.start(vec![1.0, 0.0]).unwrap();
        problem.step(&mut state);
        assert_eq!(state.x, vec![1.0, 0.0]);
    }

    #[test]
    fn refuses_bad_input() {
        let a = [1.0, 2.0];
        let b = [1.0];
        assert_eq!(
            SimplexLeastSquares::new(&a, 1, 3, &b, 0.0).unwrap_err(),
            Error::Input(InputError::Length {
                what: "a",
                expected: 3,
                found: 2
            })
        );
        assert_eq!(
            SimplexLeastSquares::new(&a, 1, 2, &b, -1.0).unwrap_err(),
            Error::Input(InputError::Domain {
                what: "eta",
                value: -1.0,
                domain: "[0, inf)",
                row: None
            })
        );
        let problem = SimplexLeastSquares::new(&a, 1, 2, &b, 0.0).unwrap();
        assert_eq!(
            problem.start(vec![0.6, 0.6]).unwrap_err(),
            Error::Input(InputError::Domain {
                what: "sum of x",
                value: 1.2,
                domain: "within 1e-8 of 1",
                row: None
            })
        );
    }
}
