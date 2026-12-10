//! BFGS minimisation with the line search of Moré and Thuente.
//!
//! [`Bfgs`] minimises a smooth function $f : \mathbb{R}^n \to \mathbb{R}$ from
//! its value and gradient, keeping an estimate of the inverse Hessian.
//! [`MoreThuente`] chooses the step along each direction. Both are written for
//! the small problems of statistical estimation, where $n$ is a few dozen at
//! most and the inverse Hessian is stored densely.
//!
//! # Algorithm
//!
//! The iterate is $x$, the gradient $g$, and $H$ the inverse Hessian estimate.
//! $H$ starts as the identity, or as the matrix passed to [`Bfgs::minimise`].
//! Each iteration takes the direction
//!
//! $$
//! d = -H g
//! $$
//!
//! and asks the line search for a step $a$ along $d$ with initial trial $a = 1$.
//! With $s = a d$ and $y = g(x + s) - g(x)$, and when $y^\top s > 0$, the update
//! of Nocedal and Wright \[2\] (eq. 6.17) is
//!
//! $$
//! H_{+} = (I - r s y^\top) H (I - r y s^\top) + r s s^\top,
//! \qquad r = \frac{1}{y^\top s}.
//! $$
//!
//! When $y^\top s \le 0$ the update is skipped and $H$ is kept, so $H$ stays
//! positive definite as long as it started so \[2\]. If $d$ is not a descent
//! direction, $g^\top d \ge 0$, the search fails with [`Error::NotDescent`].
//! This can happen when an inverse Hessian passed by the caller is not positive
//! definite.
//!
//! # Stopping rules
//!
//! [`Bfgs`] checks, in this order:
//!
//! 1. At the start of an iteration, the Euclidean norm $\lVert g \rVert$ is
//!    below `gradient_tolerance`. The result is converged,
//!    [`Termination::GradientTolerance`]. This also holds at iteration 0.
//! 2. After the step, the absolute change $\lvert f_{\text{old}} -
//!    f_{\text{new}} \rvert$ is below `cost_tolerance`. The result is
//!    converged, [`Termination::CostTolerance`].
//!    This holds also for a step whose value is above the current one by less
//!    than `cost_tolerance`: the cost has stopped changing beyond rounding, and
//!    the result is the current point.
//! 3. A step whose value is not finite, whose gradient is not finite, or whose
//!    value is above the current one by `cost_tolerance` or more ends the
//!    search at the current point, which is not converged,
//!    [`Termination::StepRejected`].
//! 4. After `max_iterations` iterations the loop ends. The result is converged
//!    only if the gradient at the last point has norm below
//!    `gradient_tolerance`, and is [`Termination::MaxIterations`] otherwise.
//!
//! A result that is not converged is refused, where R's `optim` returns it
//! with `convergence = 1`: the call returns [`FitError::Refused`] with the
//! result inside, unless [`Bfgs::policy`] accepts non-convergence (see
//! [`crate::termination`]).
//!
//! The defaults are 100 iterations, a `gradient_tolerance` of
//! $\sqrt{\varepsilon}$ and a `cost_tolerance` of $\varepsilon$, with
//! $\varepsilon$ = `f64::EPSILON`. Because rule 3 refuses a step that raises
//! the cost, the costs of the iterates do not increase and the returned
//! [`Minimum`] is the last iterate, with its value and gradient.
//!
//! # Line search
//!
//! [`MoreThuente`] follows the algorithm of Moré and Thuente \[1\] as it is
//! implemented in MINPACK (`cvsrch` and `cstep`). Write $\phi(a) = f(x + a d)$,
//! so that $\phi(0) = f(x)$ and $\phi^{\prime}(0) = g^\top d$. The search looks
//! for a step that satisfies the strong Wolfe conditions
//!
//! $$
//! \begin{aligned}
//! \phi(a) &\le \phi(0) + c_1 a \thinspace g^\top d
//!   && \text{sufficient decrease,} \cr
//! \lvert \phi^{\prime}(a) \rvert &\le c_2 \lvert g^\top d \rvert,
//!   \quad \phi^{\prime}(a) = g(x + a d)^\top d
//!   && \text{curvature,}
//! \end{aligned}
//! $$
//!
//! with $0 < c_1 < c_2 < 1$. The defaults are $c_1 = 10^{-4}$ and $c_2 = 0.9$,
//! the usual choice for quasi-Newton directions \[2\] \[3\]. The step is kept
//! in $[a_{\min}, a_{\max}]$ (`step_min`, `step_max`), by default
//! $[\sqrt{\varepsilon}, \infty)$.
//!
//! The search keeps an interval of uncertainty with end points $l$ and $u$,
//! each a step with its value and derivative, and a trial step $t$. Until a
//! step has been found whose derivative has the opposite sign to the end
//! point's, the interval is not bracketed and the trial is extrapolated. While
//! it is not bracketed, the trial is limited to
//!
//! $$
//! [ l, \thickspace t + 4 (t - l) ]
//! $$
//!
//! so the step grows by a factor of at most 4 beyond the last trial. In the
//! first stage the search works on the modified function
//!
//! $$
//! \psi(a) = \phi(a) - c_1 a \thinspace g^\top d,
//! \qquad \psi^{\prime}(a) = \phi^{\prime}(a) - c_1 g^\top d
//! $$
//!
//! whenever the trial has $\phi(t) \le \phi(l)$ but fails sufficient decrease.
//! A minimiser of $\psi$ that is bracketed this way lies in an interval that
//! contains steps satisfying both conditions \[1\]. The first stage ends when
//! $\phi(t)$ satisfies sufficient decrease and
//! $\phi^{\prime}(t) \ge \min(c_1, c_2) \thinspace g^\top d$. After that the
//! search uses $\phi$ itself.
//!
//! Each trial is evaluated, tested against the termination rules below, and
//! otherwise passed to a safeguarded step `cstep` that updates the interval and
//! proposes the next trial. Write $l$ for the end point with the lowest value,
//! and $\phi$ and $\phi^{\prime}$ for values and derivatives. The four cases of
//! `cstep` are:
//!
//! 1. $\phi(t) > \phi(l)$. The minimum is bracketed. The cubic through $l$ and
//!    $t$ that matches both values and derivatives gives $a_c$, and the
//!    quadratic through $\phi(l)$, $\phi(t)$ and $\phi^{\prime}(l)$ gives $a_q$.
//!    The next trial is $a_c$ when it is closer to $l$ than $a_q$, and the
//!    midpoint $(a_c + a_q) / 2$ otherwise. The interval becomes $[l, t]$.
//! 2. $\phi(t) \le \phi(l)$ and $\phi^{\prime}(t)$ has the opposite sign to
//!    $\phi^{\prime}(l)$. The minimum is bracketed. The cubic $a_c$ and the
//!    secant step $a_s$ on the derivatives are formed, and the one farther from
//!    $t$ is the next trial. The interval becomes $[t, l]$.
//! 3. $\phi(t) \le \phi(l)$, the derivatives have the same sign, and
//!    $\lvert \phi^{\prime}(t) \rvert < \lvert \phi^{\prime}(l) \rvert$.
//!    The cubic is computed with its discriminant clamped at 0. It is used when
//!    its extrapolation parameter is negative and the discriminant is not zero,
//!    and otherwise the step limit in the direction of the search, $a_{\max}$
//!    or $a_{\min}$, is used. The secant step $a_s$ is also formed. If the
//!    minimum is bracketed the nearer of the two to $t$ is taken, and otherwise
//!    the farther. The interval becomes $[t, u]$.
//! 4. $\phi(t) \le \phi(l)$, the derivatives have the same sign, and
//!    $\lvert \phi^{\prime}(t) \rvert \ge \lvert \phi^{\prime}(l) \rvert$.
//!    If the minimum is bracketed, the next trial is the cubic through $t$ and
//!    $u$. Otherwise it is $a_{\max}$ or $a_{\min}$, whichever lies in the
//!    direction of descent. The interval becomes $[t, u]$.
//!
//! The proposal is then clamped to the current interval. In cases 1 and 3, where
//! the step is bounded, and when the minimum is bracketed, it is also limited to
//!
//! $$
//! l + 0.66 \thinspace (u - l)
//! $$
//!
//! so the next trial stays well inside the interval. After `cstep`, if the
//! minimum is bracketed and the interval has not shrunk to below 0.66 times the
//! width two trials ago, the next trial is the midpoint of the interval. This
//! bisection guarantees that the width falls geometrically \[1\].
//!
//! `cstep` changes nothing and reports failure when its inputs are inconsistent:
//! the trial lies outside a bracketed interval, the derivative at $l$ does not
//! point toward $t$, or the step limits cross. The next trial is then $l$, and
//! the search ends after evaluating it.
//!
//! # Termination of the line search
//!
//! The search ends, returning the last point evaluated, when any of these holds:
//!
//! - the trial satisfies both strong Wolfe conditions;
//! - the interval is bracketed and the trial lies on its boundary, or the interval
//!   is narrower than `x_tolerance` times its upper end, by default $10^{-10}$;
//! - the trial is at $a_{\max}$ and still decreasing enough, or at $a_{\min}$
//!   and still not decreasing enough;
//! - `cstep` failed;
//! - the cost at the trial is not finite;
//! - `max_evaluations` evaluations have been made, by default 40.
//!
//! The point returned need not satisfy the Wolfe conditions. In particular a
//! non-finite point is returned as it is.
//!
//! # References
//!
//! 1. Moré JJ, Thuente DJ. Line search algorithms with guaranteed sufficient
//!    decrease. ACM Trans Math Softw. 1994;20(3):286-307.
//! 2. Nocedal J, Wright SJ. Numerical Optimization. 2nd ed. New York: Springer;
//!    2006. Chapters 3 and 6.
//! 3. Fletcher R. Practical Methods of Optimization. 2nd ed. Chichester: Wiley;
//!    1987. Chapter 3.

use epistat_core::{Diagnostics, FitError, FitPolicy, check};

use crate::Termination;
use crate::error::{Error, domain};
use crate::termination::{diagnostics, settle};

epistat_core::spec! {
    /// The Moré-Thuente line search: finds a step that satisfies the strong
    /// Wolfe conditions $f(x + a d) \le f(x) + c_1 a \thinspace g^\top d$ and
    /// $\lvert g(x + a d)^\top d \rvert \le c_2 \lvert g^\top d \rvert$.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct MoreThuente {
        optional {
            /// Sufficient decrease, in $(0, c_2)$.
            c1 / get_c1: f64 = 1e-4, r _;
            /// Curvature, in $(c_1, 1)$.
            c2 / get_c2: f64 = 0.9, r _;
            /// The smallest step the search accepts.
            step_min / get_step_min: f64 = f64::EPSILON.sqrt(), r _;
            /// The largest step the search tries.
            step_max / get_step_max: f64 = f64::INFINITY, r _;
            /// Relative width of the interval of uncertainty at which the
            /// search stops.
            x_tolerance / get_x_tolerance: f64 = 1e-10, r _;
            /// The most cost and gradient evaluations in one search.
            max_evaluations / get_max_evaluations: usize = 40, r _;
        }
    }
}

impl Default for MoreThuente {
    fn default() -> Self {
        Self::new()
    }
}

epistat_core::spec! {
    /// BFGS on the inverse Hessian, starting from the identity unless told
    /// otherwise, with a [`MoreThuente`] search of initial step 1 along each
    /// direction.
    ///
    /// Stops when the gradient norm is below `gradient_tolerance`, when the
    /// cost changes by less than `cost_tolerance` in an iteration, or after
    /// `max_iterations` iterations.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Bfgs {
        optional {
            /// The most iterations.
            max_iterations / get_max_iterations: usize = 100, r "maxit";
            /// Stop when the gradient norm falls below this.
            gradient_tolerance / get_gradient_tolerance: f64 = f64::EPSILON.sqrt(), r _;
            /// Stop when an iteration changes the cost by less than this.
            cost_tolerance / get_cost_tolerance: f64 = f64::EPSILON, r _;
            /// The line search used along each direction.
            line_search / get_line_search: MoreThuente = MoreThuente::new(), r _;
            /// What the search accepts of a result that did not converge.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
        }
    }
}

impl Default for Bfgs {
    fn default() -> Self {
        Self::new()
    }
}

/// The best point found.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Minimum {
    /// The point.
    pub x: Vec<f64>,
    /// The cost at the point.
    pub value: f64,
    /// The gradient at the point.
    pub gradient: Vec<f64>,
    /// The number of iterations used.
    pub iterations: usize,
    /// The number of evaluations of the cost and gradient, the line searches'
    /// included.
    pub evaluations: usize,
    /// The stopping rule that ended the search, one of
    /// [`Termination::GradientTolerance`], [`Termination::CostTolerance`],
    /// [`Termination::StepRejected`] and [`Termination::MaxIterations`].
    pub termination: Termination,
    diagnostics: Diagnostics,
}

impl Minimum {
    /// Whether a tolerance was met before the iteration limit.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.termination.is_converged()
    }

    /// The convergence and the acceptances in force.
    #[must_use]
    pub const fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
}

impl Bfgs {
    /// Minimises `f`, which returns the cost and the gradient at a point,
    /// from `x0`. `inverse_hessian`, row-major, replaces the identity as the
    /// starting inverse Hessian.
    ///
    /// An iteration whose step does not satisfy the curvature condition
    /// $y^\top s > 0$ keeps the previous inverse Hessian.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for an empty start or one
    /// that is not finite, an inverse Hessian or gradient of the wrong length,
    /// a cost or gradient that is not finite at the start, or a line search
    /// with no evaluations, and with [`Error::NotDescent`] when a direction
    /// does not descend. [`FitError::Refused`], with the result inside, when
    /// no tolerance was met and the policy does not accept it.
    pub fn minimise(
        &self,
        x0: &[f64],
        mut f: impl FnMut(&[f64]) -> (f64, Vec<f64>),
        inverse_hessian: Option<Vec<f64>>,
    ) -> Result<Minimum, FitError<Minimum, Error>> {
        let mut evaluations = 0;
        let mut minimum = self.search_from(
            x0,
            |x| {
                evaluations += 1;
                f(x)
            },
            inverse_hessian,
        )?;
        minimum.evaluations = evaluations;
        minimum.diagnostics = diagnostics(self.policy, minimum.termination, minimum.iterations);
        let diagnostics = minimum.diagnostics.clone();
        settle(minimum, &diagnostics)
    }

    fn search_from(
        &self,
        x0: &[f64],
        mut f: impl FnMut(&[f64]) -> (f64, Vec<f64>),
        inverse_hessian: Option<Vec<f64>>,
    ) -> Result<Minimum, Error> {
        let n = x0.len();
        let mut h = inverse_hessian.unwrap_or_else(|| identity(n));
        check::non_empty("x0", n)?;
        check::finite("x0", x0)?;
        check::same_length("inverse_hessian", n * n, h.len())?;
        let mut x = x0.to_vec();
        let (mut cost, mut grad) = f(&x);
        check::same_length("gradient", n, grad.len())?;
        if !cost.is_finite() {
            return Err(domain("cost at x0", cost, "finite"));
        }
        check::finite("gradient at x0", &grad)?;
        let mut best = Minimum {
            x: x.clone(),
            value: cost,
            gradient: grad.clone(),
            iterations: 0,
            evaluations: 0,
            termination: Termination::MaxIterations,
            diagnostics: Diagnostics::default(),
        };
        for iteration in 1..=self.max_iterations {
            if norm(&grad) < self.gradient_tolerance {
                best.termination = Termination::GradientTolerance;
                return Ok(best);
            }
            let direction: Vec<f64> = (0..n)
                .map(|i| -dot(&h[i * n..(i + 1) * n], &grad))
                .collect();
            let step = self
                .line_search
                .search(&x, cost, &grad, &direction, &mut f)?;
            let s: Vec<f64> = step.x.iter().zip(&x).map(|(a, b)| a - b).collect();
            let y: Vec<f64> = step
                .gradient
                .iter()
                .zip(&grad)
                .map(|(a, b)| a - b)
                .collect();
            // A step that raises the cost by less than the cost tolerance is a
            // change of the cost within its rounding: the search has
            // converged, at the current point, which is the best.
            if step.value.is_finite()
                && step.gradient.iter().all(|g| g.is_finite())
                && (cost - step.value).abs() < self.cost_tolerance
                && step.value > cost
            {
                best.iterations = iteration;
                best.termination = Termination::CostTolerance;
                return Ok(best);
            }
            // A step that leaves the finite region or does not decrease the
            // cost ends the search at the current point, which is the best.
            if !step.value.is_finite()
                || step.value > cost
                || step.gradient.iter().any(|g| !g.is_finite())
            {
                best.iterations = iteration;
                best.termination = Termination::StepRejected;
                return Ok(best);
            }
            let previous = cost;
            (x, cost, grad) = (step.x, step.value, step.gradient);
            best = Minimum {
                x: x.clone(),
                value: cost,
                gradient: grad.clone(),
                iterations: iteration,
                evaluations: 0,
                termination: Termination::MaxIterations,
                diagnostics: Diagnostics::default(),
            };
            if (previous - cost).abs() < self.cost_tolerance {
                best.termination = Termination::CostTolerance;
                return Ok(best);
            }
            let ys = dot(&y, &s);
            if ys > 0.0 {
                h = bfgs_update(&h, &s, &y, 1.0 / ys);
            }
        }
        if norm(&best.gradient) < self.gradient_tolerance {
            best.termination = Termination::GradientTolerance;
        }
        Ok(best)
    }
}

/// $(I - r s y^\top) H (I - r y s^\top) + r s s^\top$.
fn bfgs_update(h: &[f64], s: &[f64], y: &[f64], r: f64) -> Vec<f64> {
    let n = s.len();
    // left[i][j] = delta_ij - r s_i y_j, right = left'.
    let left = |i: usize, j: usize| f64::from(u8::from(i == j)) - r * s[i] * y[j];
    let mut inner = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            inner[i * n + j] = (0..n).map(|k| h[i * n + k] * left(j, k)).sum();
        }
    }
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let product: f64 = (0..n).map(|k| left(i, k) * inner[k * n + j]).sum();
            out[i * n + j] = product + r * s[i] * s[j];
        }
    }
    out
}

struct Point {
    x: Vec<f64>,
    value: f64,
    gradient: Vec<f64>,
}

/// One end of an interval in the line search: step, value, derivative.
#[derive(Clone, Copy)]
struct End {
    step: f64,
    value: f64,
    slope: f64,
}

impl MoreThuente {
    /// Searches from `x` along `direction`, returning the last point
    /// evaluated.
    #[expect(
        clippy::float_cmp,
        reason = "the step is clamped, so reaching a bound is an exact equality"
    )]
    fn search(
        &self,
        x: &[f64],
        value: f64,
        gradient: &[f64],
        direction: &[f64],
        f: &mut impl FnMut(&[f64]) -> (f64, Vec<f64>),
    ) -> Result<Point, Error> {
        let slope0 = dot(gradient, direction);
        if slope0 >= 0.0 {
            return Err(Error::NotDescent);
        }
        let test = self.c1 * slope0;
        let mut width = self.step_max - self.step_min;
        let mut width_before = 2.0 * width;
        let mut bracketed = false;
        let mut stage1 = true;
        let mut ok = true;
        let mut lower = End {
            step: 0.0,
            value,
            slope: slope0,
        };
        let mut upper = lower;
        let mut step = 1.0_f64;
        let mut last = None;
        for evaluation in 0..self.max_evaluations {
            let (step_lo, step_hi) = if bracketed {
                (lower.step.min(upper.step), lower.step.max(upper.step))
            } else {
                (lower.step, step + 4.0 * (step - lower.step))
            };
            step = step.clamp(self.step_min, self.step_max);
            if (bracketed
                && (step <= step_lo
                    || step >= step_hi
                    || step_hi - step_lo <= self.x_tolerance * step_hi))
                || !ok
            {
                step = lower.step;
            }
            let trial: Vec<f64> = x
                .iter()
                .zip(direction)
                .map(|(xi, di)| xi + step * di)
                .collect();
            let (trial_value, trial_gradient) = f(&trial);
            let slope = dot(&trial_gradient, direction);
            let sufficient = value + step * test;
            let done = (bracketed && (step <= step_lo || step >= step_hi))
                || !ok
                || (step == self.step_max && trial_value <= sufficient && slope <= test)
                || (step == self.step_min && (trial_value > sufficient || slope >= test))
                || (bracketed && step_hi - step_lo <= self.x_tolerance * step_hi)
                || (trial_value <= sufficient && slope.abs() <= self.c2 * -slope0)
                || evaluation + 1 == self.max_evaluations
                || !trial_value.is_finite();
            last = Some(Point {
                x: trial,
                value: trial_value,
                gradient: trial_gradient,
            });
            if done {
                break;
            }
            if stage1 && trial_value <= sufficient && slope >= self.c1.min(self.c2) * slope0 {
                stage1 = false;
            }
            let trial_end = End {
                step,
                value: trial_value,
                slope,
            };
            if stage1 && trial_value <= lower.value && trial_value > sufficient {
                // The modified function f(a) - test * a, whose minimum the
                // search brackets first.
                let modify = |e: End| End {
                    step: e.step,
                    value: e.value - e.step * test,
                    slope: e.slope - test,
                };
                let (mut l, mut u, mut t) = (modify(lower), modify(upper), modify(trial_end));
                (bracketed, ok) = cstep(&mut l, &mut u, &mut t, bracketed, step_lo, step_hi);
                lower = End {
                    step: l.step,
                    value: l.value + l.step * test,
                    slope: l.slope + test,
                };
                upper = End {
                    step: u.step,
                    value: u.value + u.step * test,
                    slope: u.slope + test,
                };
                step = t.step;
            } else {
                let mut t = trial_end;
                (bracketed, ok) =
                    cstep(&mut lower, &mut upper, &mut t, bracketed, step_lo, step_hi);
                step = t.step;
            }
            if bracketed {
                if (upper.step - lower.step).abs() >= 0.66 * width_before {
                    step = lower.step + 0.5 * (upper.step - lower.step);
                }
                width_before = width;
                width = (upper.step - lower.step).abs();
            }
        }
        last.ok_or_else(|| domain("max_evaluations", 0.0, "[1, inf)"))
    }
}

/// One safeguarded step of Moré and Thuente: updates the interval $[x, y]$
/// with the trial $t$ and replaces `t.step` by the next trial step. Returns
/// whether the minimum is bracketed and whether the step was taken (`false`
/// when the inputs were inconsistent and nothing changed).
fn cstep(
    x: &mut End,
    y: &mut End,
    t: &mut End,
    bracketed: bool,
    step_min: f64,
    step_max: f64,
) -> (bool, bool) {
    if (bracketed && (t.step <= x.step.min(y.step) || t.step >= x.step.max(y.step)))
        || x.slope * (t.step - x.step) >= 0.0
        || step_max < step_min
    {
        return (bracketed, false);
    }
    let mut bracketed = bracketed;
    let sign = t.slope * (x.slope / x.slope.abs());
    let cubic_gamma = |theta: f64, a: f64, b: f64, clamp: bool| {
        let s = theta.abs().max(a.abs()).max(b.abs());
        let radicand = (theta / s) * (theta / s) - (a / s) * (b / s);
        s * if clamp { radicand.max(0.0) } else { radicand }.sqrt()
    };
    let bound;
    let mut next;
    if t.value > x.value {
        // A higher value: the minimum is bracketed.
        bound = true;
        let theta = 3.0 * (x.value - t.value) / (t.step - x.step) + x.slope + t.slope;
        let mut gamma = cubic_gamma(theta, x.slope, t.slope, false);
        if t.step < x.step {
            gamma = -gamma;
        }
        let p = (gamma - x.slope) + theta;
        let q = ((gamma - x.slope) + gamma) + t.slope;
        let cubic = x.step + p / q * (t.step - x.step);
        let quadratic = x.step
            + x.slope / ((x.value - t.value) / (t.step - x.step) + x.slope) / 2.0
                * (t.step - x.step);
        next = if (cubic - x.step).abs() < (quadratic - x.step).abs() {
            cubic
        } else {
            cubic + (quadratic - cubic) / 2.0
        };
        bracketed = true;
    } else if sign < 0.0 {
        // A lower value and derivatives of opposite sign: bracketed.
        bound = false;
        let theta = 3.0 * (x.value - t.value) / (t.step - x.step) + x.slope + t.slope;
        let mut gamma = cubic_gamma(theta, x.slope, t.slope, false);
        if t.step > x.step {
            gamma = -gamma;
        }
        let p = (gamma - t.slope) + theta;
        let q = ((gamma - t.slope) + gamma) + x.slope;
        let cubic = t.step + p / q * (x.step - t.step);
        let secant = t.step + t.slope / (t.slope - x.slope) * (x.step - t.step);
        next = if (cubic - t.step).abs() > (secant - t.step).abs() {
            cubic
        } else {
            secant
        };
        bracketed = true;
    } else if t.slope.abs() < x.slope.abs() {
        // A lower value, derivatives of the same sign, and a smaller slope.
        bound = true;
        let theta = 3.0 * (x.value - t.value) / (t.step - x.step) + x.slope + t.slope;
        let mut gamma = cubic_gamma(theta, x.slope, t.slope, true);
        if t.step > x.step {
            gamma = -gamma;
        }
        let p = (gamma - t.slope) + theta;
        let q = (gamma + (x.slope - t.slope)) + gamma;
        let r = p / q;
        let cubic = if r < 0.0 && gamma != 0.0 {
            t.step + r * (x.step - t.step)
        } else if t.step > x.step {
            step_max
        } else {
            step_min
        };
        let secant = t.step + t.slope / (t.slope - x.slope) * (x.step - t.step);
        let (to_cubic, to_secant) = ((t.step - cubic).abs(), (t.step - secant).abs());
        // Bracketed, take the nearer step; otherwise the farther.
        let take_cubic = if bracketed {
            to_cubic < to_secant
        } else {
            to_cubic > to_secant
        };
        next = if take_cubic { cubic } else { secant };
    } else {
        // A lower value, derivatives of the same sign, and no smaller slope.
        bound = false;
        next = if bracketed {
            let theta = 3.0 * (t.value - y.value) / (y.step - t.step) + y.slope + t.slope;
            let mut gamma = cubic_gamma(theta, y.slope, t.slope, false);
            if t.step > y.step {
                gamma = -gamma;
            }
            let p = (gamma - t.slope) + theta;
            let q = ((gamma - t.slope) + gamma) + y.slope;
            t.step + p / q * (y.step - t.step)
        } else if t.step > x.step {
            step_max
        } else {
            step_min
        };
    }
    if t.value > x.value {
        *y = *t;
    } else {
        if sign < 0.0 {
            *y = *x;
        }
        *x = *t;
    }
    next = next.clamp(step_min, step_max);
    if bracketed && bound {
        let limit = x.step + 0.66 * (y.step - x.step);
        next = if y.step > x.step {
            next.min(limit)
        } else {
            next.max(limit)
        };
    }
    t.step = next;
    (bracketed, true)
}

fn identity(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| f64::from(u8::from(k % (n + 1) == 0)))
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::{Classify, Concept, Concern, InputError};
    use epistat_kernels::math;

    /// The error of a search that failed, or of one refused.
    fn error(result: Result<Minimum, FitError<Minimum, Error>>) -> Error {
        Error::from(result.unwrap_err())
    }

    fn rosenbrock(p: &[f64]) -> (f64, Vec<f64>) {
        let (x, y) = (p[0], p[1]);
        let value = (1.0 - x) * (1.0 - x) + 100.0 * (y - x * x) * (y - x * x);
        let gradient = vec![
            -2.0 * (1.0 - x) - 400.0 * x * (y - x * x),
            200.0 * (y - x * x),
        ];
        (value, gradient)
    }

    #[test]
    fn a_rise_of_the_cost_within_its_tolerance_is_convergence() {
        // Every point but the start has a cost 1e-12 above x'x, as if the
        // cost were rounded up. No step lowers the cost, and the rise is below
        // the cost tolerance, so the search has converged at the start.
        let start = [1e-8, 1e-8];
        let rounded_up = |p: &[f64]| {
            let bump = if p == start { 0.0 } else { 1e-12 };
            let value: f64 = p.iter().map(|x| x * x).sum::<f64>() + bump;
            let gradient = p.iter().map(|x| 2.0 * x).collect();
            (value, gradient)
        };
        let solver = Bfgs::new().gradient_tolerance(1e-30).cost_tolerance(1e-9);
        let minimum = solver.minimise(&start, rounded_up, None).unwrap();
        assert!(minimum.converged());
        assert_eq!(minimum.termination, Termination::CostTolerance);
        assert_eq!(minimum.x, start);
    }

    #[test]
    fn rosenbrock_converges() {
        let solver = Bfgs::new().max_iterations(200);
        let minimum = solver.minimise(&[-1.2, 1.0], rosenbrock, None).unwrap();
        assert!(minimum.converged());
        assert!(minimum.termination.is_converged());
        assert_eq!(minimum.diagnostics().unaccepted(), None);
        assert!(
            (minimum.x[0] - 1.0).abs() < 1e-6 && (minimum.x[1] - 1.0).abs() < 1e-6,
            "{:?}",
            minimum.x
        );
    }

    #[test]
    fn evaluations_count_every_call() {
        let mut calls = 0;
        let minimum = Bfgs::new()
            .max_iterations(200)
            .minimise(
                &[-1.2, 1.0],
                |p| {
                    calls += 1;
                    rosenbrock(p)
                },
                None,
            )
            .unwrap();
        assert_eq!(minimum.evaluations, calls);
        assert!(minimum.evaluations > minimum.iterations);
    }

    #[test]
    fn a_quadratic_is_solved_in_few_iterations() {
        // f = 0.5 x'Ax - b'x with A = [[3, 1], [1, 2]], b = [1, 1].
        let f = |p: &[f64]| {
            let ax = [3.0 * p[0] + p[1], p[0] + 2.0 * p[1]];
            (
                f64::midpoint(p[0] * ax[0], p[1] * ax[1]) - p[0] - p[1],
                vec![ax[0] - 1.0, ax[1] - 1.0],
            )
        };
        let minimum = Bfgs::default().minimise(&[5.0, -3.0], f, None).unwrap();
        assert!((minimum.x[0] - 0.2).abs() < 1e-8 && (minimum.x[1] - 0.4).abs() < 1e-8);
        assert!(minimum.iterations <= 10);
    }

    #[test]
    fn a_given_inverse_hessian_is_used() {
        let f = |p: &[f64]| (4.0 * p[0] * p[0], vec![8.0 * p[0]]);
        let minimum = Bfgs::default()
            .minimise(&[1.0], f, Some(vec![0.125]))
            .unwrap();
        assert!(minimum.x[0].abs() < 1e-12);
        assert_eq!(minimum.iterations, 1);
    }

    #[test]
    fn a_step_into_nan_stops_at_the_last_finite_point() {
        // Finite only on x > -1; from x = 0 a full Newton-like step overshoots.
        let f = |p: &[f64]| {
            if p[0] <= -1.0 {
                (f64::NAN, vec![f64::NAN])
            } else {
                (
                    -math::ln(p[0] + 1.0) + 0.01 * p[0] * p[0],
                    vec![-1.0 / (p[0] + 1.0) + 0.02 * p[0]],
                )
            }
        };
        let minimum = Bfgs::default()
            .minimise(&[5.0], f, Some(vec![1e6]))
            .unwrap();
        assert!(minimum.value.is_finite() && minimum.x[0] > -1.0);
        eprintln!(
            "TERMINATION {:?} {}",
            minimum.termination,
            minimum.converged()
        );
    }

    #[test]
    fn a_step_to_minus_infinity_is_rejected_not_converged() {
        // A quadratic with its minimum at 2, and -inf from 2.5 on with a
        // gradient of 0 there. The first step, to 4, reaches -inf; taking it
        // would report convergence at a cost of -inf. R's optim(method =
        // "BFGS") backtracks and returns 2.
        let f = |x: &[f64]| {
            if x[0] >= 2.5 {
                (f64::NEG_INFINITY, vec![0.0])
            } else {
                (x[0] * x[0] - 4.0 * x[0], vec![2.0 * x[0] - 4.0])
            }
        };
        let error = Bfgs::new().minimise(&[0.0], f, None).unwrap_err();
        let FitError::Refused(refused) = error else {
            panic!("expected a refusal, got {error:?}");
        };
        let minimum = refused.fit();
        assert_eq!(minimum.termination, Termination::StepRejected);
        assert!(minimum.value.is_finite());
        assert_eq!(minimum.x, [0.0]);
    }

    #[test]
    fn an_iteration_limit_is_refused_unless_accepted() {
        let accept = FitPolicy::strict().accept_non_convergence();
        let solver = Bfgs::new().max_iterations(2);
        let refused = solver.minimise(&[-1.2, 1.0], rosenbrock, None).unwrap_err();
        let fit = refused.fit().expect("the minimum inside the refusal");
        assert_eq!(fit.termination, Termination::MaxIterations);
        assert_eq!(refused.code(), Concept::NotConverged);
        assert_eq!(
            refused.to_string(),
            "the fit did not converge after 2 iterations; \
             FitPolicy::accept_non_convergence() accepts it"
        );
        let minimum = solver
            .policy(accept)
            .minimise(&[-1.2, 1.0], rosenbrock, None)
            .unwrap();
        assert!(!minimum.converged());
        assert_eq!(minimum.termination, Termination::MaxIterations);
        assert_eq!(minimum.x, fit.x);
        assert!(minimum.diagnostics().flags(Concern::NonConvergence));
        // A gradient that points the wrong way: every step raises the cost.
        let wrong = |p: &[f64]| (p[0] * p[0], vec![-1.0]);
        let rejected = Bfgs::new()
            .policy(accept)
            .minimise(&[1.0], wrong, None)
            .unwrap();
        assert_eq!(rejected.termination, Termination::StepRejected);
        assert!(!rejected.converged());
        assert_eq!(rejected.x, [1.0]);
    }

    #[test]
    fn errors() {
        let f = |p: &[f64]| (p[0], vec![1.0]);
        assert_eq!(
            error(Bfgs::default().minimise(&[], f, None)),
            Error::Input(InputError::Empty { what: "x0" })
        );
        assert_eq!(
            error(Bfgs::default().minimise(&[1.0], f, Some(vec![1.0, 0.0]))),
            Error::Input(InputError::Length {
                what: "inverse_hessian",
                expected: 1,
                found: 2
            })
        );
        let nan = |_: &[f64]| (f64::NAN, vec![0.0]);
        assert!(matches!(
            error(Bfgs::default().minimise(&[1.0], nan, None)),
            Error::Input(InputError::Domain {
                what: "cost at x0",
                ..
            })
        ));
        // A negative definite starting inverse Hessian points uphill.
        let g = |p: &[f64]| (p[0] * p[0], vec![2.0 * p[0]]);
        assert_eq!(
            error(Bfgs::default().minimise(&[1.0], g, Some(vec![-1.0]))),
            Error::NotDescent
        );
    }
}
