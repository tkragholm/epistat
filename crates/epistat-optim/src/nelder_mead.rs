// The algorithm follows argmin's NelderMead (MIT OR Apache-2.0).
//! Nelder-Mead simplex minimiser.
//!
//! The caller supplies the starting simplex of $n + 1$ vertices in $n$
//! dimensions. Each iteration replaces the worst vertex by a reflected, expanded
//! or contracted point, or shrinks the whole simplex toward the best vertex.
//! The method needs only function values \[1\]. Its convergence to a minimiser is
//! proved only for strictly convex functions in one and two dimensions \[2\].
//!
//! # Algorithm
//!
//! Order the vertices so that $f_0 \le f_1 \le \dots \le f_n$, with
//! $f_i = f(x_i)$. Let $c$ be the centroid of every vertex but the worst:
//!
//! $$
//! c = \frac{1}{n} \sum_{i=0}^{n-1} x_i.
//! $$
//!
//! The coefficients are $\alpha$ for reflection, $\gamma$ for expansion, $\rho$
//! for contraction and $\sigma$ for shrinkage, set by
//! [`NelderMead::reflection`], [`NelderMead::expansion`],
//! [`NelderMead::contraction`] and [`NelderMead::shrink`], with defaults 1, 2,
//! 0.5 and 0.5, the standard values \[1\] \[2\]. The reflected point is
//!
//! $$
//! x_r = c + \alpha (c - x_n).
//! $$
//!
//! The tests are made in this order, with $f_r = f(x_r)$:
//!
//! 1. $f_0 \le f_r < f_{n-1}$: $x_r$ replaces $x_n$.
//! 2. $f_r < f_0$: the expanded point $x_e = c + \gamma (x_r - c)$ is evaluated.
//!    It replaces $x_n$ if $f_e < f_r$, and otherwise $x_r$ does.
//! 3. $f_r \ge f_{n-1}$: a contraction is tried.
//!    - If $f_r < f_n$, the outside contraction $x_c = c + \rho (x_r - c)$
//!      replaces $x_n$ when $f_c \le f_r$.
//!    - Otherwise the inside contraction $x_c = c + \rho (x_n - c)$ replaces
//!      $x_n$ when $f_c < f_n$.
//!    - If the contraction is not accepted, the simplex shrinks: every vertex
//!      but the best moves to $x_0 + \sigma (x_i - x_0)$ and is evaluated again.
//! 4. Otherwise $f_r$ cannot be ordered, as when it is NaN, and the search fails
//!    with [`Error::Unordered`].
//!
//! The vertices are sorted again after every step. The sort treats NaN costs of
//! the starting vertices as equal to every other value.
//!
//! # Stopping rules
//!
//! Before each iteration the sample standard deviation of the $n + 1$ vertex
//! costs, with divisor $n$,
//!
//! $$
//! s_f = \sqrt{\frac{1}{n} \sum_{i=0}^{n} (f_i - \bar f)^2},
//! \qquad \bar f = \frac{1}{n + 1} \sum_{i=0}^{n} f_i,
//! $$
//!
//! is compared with `sd_tolerance`, by default `f64::EPSILON`. Below it the
//! search stops and is converged. It also stops, not converged, after
//! `max_iterations` iterations, by default 1000, or when the best cost is
//! $-\infty$. The test is made before the first iteration, so a simplex whose
//! vertices have equal costs returns at once with 0 iterations. A search that
//! did not converge is refused unless its [`FitPolicy`] accepts
//! non-convergence (see [`crate::termination`]).
//!
//! The standard deviation measures the spread of the costs and not of the
//! vertices, so a simplex on a flat ridge can stop while the vertices are far
//! apart.
//!
//! # Result
//!
//! [`Minimum`] holds the best point seen. It is replaced only when a vertex has a
//! strictly lower cost, so on ties the earlier point is kept. Infinite costs are
//! handled so that the first vertex is accepted when every cost is $+\infty$.
//!
//! # References
//!
//! 1. Nelder JA, Mead R. A simplex method for function minimization. Comput J.
//!    1965;7(4):308-13. doi:10.1093/comjnl/7.4.308
//! 2. Lagarias JC, Reeds JA, Wright MH, Wright PE. Convergence properties of the
//!    Nelder-Mead simplex method in low dimensions. SIAM J Optim.
//!    1998;9(1):112-47. doi:10.1137/S1052623496303470

use epistat_core::{Diagnostics, FitError, FitPolicy, check};

use crate::termination::{diagnostics, settle};
use crate::{Error, Termination};

epistat_core::spec! {
    /// Settings for the Nelder-Mead method.
    #[derive(Debug, Clone, PartialEq)]
    pub struct NelderMead {
        optional {
            /// Stop when the sample standard deviation of the vertex costs is
            /// below this value.
            sd_tolerance / get_sd_tolerance: f64 = f64::EPSILON, r _;
            /// The most iterations.
            max_iterations / get_max_iterations: usize = 1000, r "maxit";
            /// The reflection coefficient $\alpha$.
            reflection / get_reflection: f64 = 1.0, r "alpha";
            /// The expansion coefficient $\gamma$.
            expansion / get_expansion: f64 = 2.0, r "gamma";
            /// The contraction coefficient $\rho$.
            contraction / get_contraction: f64 = 0.5, r "beta";
            /// The shrink coefficient $\sigma$.
            shrink / get_shrink: f64 = 0.5, r _;
            /// What the search accepts of a result that did not converge.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
        }
    }
}

impl Default for NelderMead {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of a minimisation.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Minimum {
    /// Best point found.
    pub x: Vec<f64>,
    /// Objective value at `x`.
    pub value: f64,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Number of evaluations of the objective, the starting vertices
    /// included.
    pub evaluations: usize,
    /// The stopping rule that ended the search,
    /// [`Termination::SpreadTolerance`], [`Termination::MaxIterations`] or
    /// [`Termination::UnboundedBelow`].
    pub termination: Termination,
    diagnostics: Diagnostics,
}

impl Minimum {
    /// Whether the standard deviation criterion was met.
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

struct Vertex {
    x: Vec<f64>,
    cost: f64,
}

/// The point $a + k (b - a)$.
fn toward(a: &[f64], b: &[f64], k: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(&a, &b)| a + (b - a) * k).collect()
}

fn sort_by_cost(vertices: &mut [Vertex]) {
    vertices.sort_by(|a, b| {
        a.cost
            .partial_cmp(&b.cost)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

/// Sample standard deviation of the vertex costs.
fn cost_sd(vertices: &[Vertex]) -> f64 {
    let n = vertices.len() as f64;
    let mean = vertices.iter().map(|v| v.cost).sum::<f64>() / n;
    let squares = vertices
        .iter()
        .map(|v| (v.cost - mean) * (v.cost - mean))
        .sum::<f64>();
    ((1.0 / (n - 1.0)) * squares).sqrt()
}

/// Best point seen so far, replaced only by a strictly lower cost.
struct Best {
    x: Vec<f64>,
    cost: f64,
}

impl Best {
    fn offer(&mut self, vertex: &Vertex) {
        if vertex.cost < self.cost
            || (self.cost.is_infinite()
                && vertex.cost.is_infinite()
                && self.cost.is_sign_positive() == vertex.cost.is_sign_positive())
        {
            self.x.clone_from(&vertex.x);
            self.cost = vertex.cost;
        }
    }
}

impl NelderMead {
    /// Minimises `f` starting from `simplex`, which must hold $n + 1$
    /// vertices of length $n$.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] if the simplex is empty, ragged, has the wrong
    /// number of vertices or a coordinate that is not finite, or if the
    /// objective returns NaN at a trial point. [`FitError::Refused`], with the
    /// result inside, when the search did not converge and the policy does
    /// not accept it.
    pub fn minimise(
        &self,
        simplex: Vec<Vec<f64>>,
        mut f: impl FnMut(&[f64]) -> f64,
    ) -> Result<Minimum, FitError<Minimum, Error>> {
        let mut evaluations = 0;
        let mut minimum = self.search_from(simplex, |x| {
            evaluations += 1;
            f(x)
        })?;
        minimum.evaluations = evaluations;
        minimum.diagnostics = diagnostics(self.policy, minimum.termination, minimum.iterations);
        let diagnostics = minimum.diagnostics.clone();
        settle(minimum, &diagnostics)
    }

    fn search_from(
        &self,
        simplex: Vec<Vec<f64>>,
        mut f: impl FnMut(&[f64]) -> f64,
    ) -> Result<Minimum, Error> {
        let dimension = simplex.first().map_or(0, Vec::len);
        check::non_empty("simplex", dimension)?;
        for (i, vertex) in simplex.iter().enumerate() {
            check::same_length("vertex", dimension, vertex.len())?;
            check::finite_column("simplex", i, vertex)?;
        }
        check::same_length("simplex", dimension + 1, simplex.len())?;

        let mut vertices: Vec<Vertex> = simplex
            .into_iter()
            .map(|x| {
                let cost = f(&x);
                Vertex { x, cost }
            })
            .collect();
        sort_by_cost(&mut vertices);
        let mut best = Best {
            x: vertices[0].x.clone(),
            cost: f64::INFINITY,
        };
        best.offer(&vertices[0]);

        let mut iterations = 0;
        let termination = loop {
            if cost_sd(&vertices) < self.sd_tolerance {
                break Termination::SpreadTolerance;
            }
            if best.cost <= f64::NEG_INFINITY {
                break Termination::UnboundedBelow;
            }
            if iterations >= self.max_iterations {
                break Termination::MaxIterations;
            }

            self.step(&mut vertices, &mut f)?;
            sort_by_cost(&mut vertices);
            best.offer(&vertices[0]);
            iterations += 1;
        };

        Ok(Minimum {
            x: best.x,
            value: best.cost,
            iterations,
            evaluations: 0,
            termination,
            diagnostics: Diagnostics::default(),
        })
    }

    /// One iteration: replaces the worst vertex, or shrinks toward the best.
    /// The vertices must be sorted by cost on entry.
    fn step(
        &self,
        vertices: &mut [Vertex],
        f: &mut impl FnMut(&[f64]) -> f64,
    ) -> Result<(), Error> {
        // Centroid of every vertex but the worst.
        let last = vertices.len() - 1;
        let scale = 1.0 / (last as f64);
        let mut centroid = vertices[0].x.clone();
        for v in &vertices[1..last] {
            for (c, &x) in centroid.iter_mut().zip(&v.x) {
                *c += x;
            }
        }
        for c in &mut centroid {
            *c *= scale;
        }

        let best_cost = vertices[0].cost;
        let second_worst_cost = vertices[last - 1].cost;
        let worst_cost = vertices[last].cost;

        let reflected: Vec<f64> = centroid
            .iter()
            .zip(&vertices[last].x)
            .map(|(&c, &w)| c + (c - w) * self.reflection)
            .collect();
        let reflected_cost = f(&reflected);

        if reflected_cost < second_worst_cost && reflected_cost >= best_cost {
            vertices[last] = Vertex {
                x: reflected,
                cost: reflected_cost,
            };
        } else if reflected_cost < best_cost {
            let expanded = toward(&centroid, &reflected, self.expansion);
            let expanded_cost = f(&expanded);
            vertices[last] = if expanded_cost < reflected_cost {
                Vertex {
                    x: expanded,
                    cost: expanded_cost,
                }
            } else {
                Vertex {
                    x: reflected,
                    cost: reflected_cost,
                }
            };
        } else if reflected_cost >= second_worst_cost {
            // Outside contraction toward the reflected point, or inside
            // contraction toward the worst vertex.
            let outside = reflected_cost < worst_cost;
            let (from, reference) = if outside {
                (&reflected, reflected_cost)
            } else {
                (&vertices[last].x, worst_cost)
            };
            let contracted = toward(&centroid, from, self.contraction);
            let contracted_cost = f(&contracted);
            let accepted = if outside {
                contracted_cost <= reference
            } else {
                contracted_cost < reference
            };
            if accepted {
                vertices[last] = Vertex {
                    x: contracted,
                    cost: contracted_cost,
                };
            } else {
                let origin = vertices[0].x.clone();
                for v in &mut vertices[1..] {
                    v.x = toward(&origin, &v.x, self.shrink);
                    v.cost = f(&v.x);
                }
            }
        } else {
            return Err(Error::Unordered);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::{Classify, Concept, InputError};

    /// The error of a search that failed, or of one refused.
    fn error(result: Result<Minimum, FitError<Minimum, Error>>) -> Error {
        Error::from(result.unwrap_err())
    }

    fn rosenbrock(p: &[f64]) -> f64 {
        let (x, y) = (p[0], p[1]);
        (1.0 - x) * (1.0 - x) + 100.0 * (y - x * x) * (y - x * x)
    }

    #[test]
    fn rosenbrock_converges_near_one() {
        let nm = NelderMead::new().sd_tolerance(1e-12).max_iterations(2000);
        let simplex = vec![vec![-1.2, 1.0], vec![-1.0, 1.0], vec![-1.2, 1.2]];
        let m = nm.minimise(simplex, rosenbrock).unwrap();
        assert!(m.converged());
        assert!((m.x[0] - 1.0).abs() < 1e-4, "{:?}", m.x);
        assert!((m.x[1] - 1.0).abs() < 1e-4, "{:?}", m.x);
    }

    #[test]
    fn quadratic_in_three_dimensions() {
        let target = [1.0, -2.0, 3.0];
        let simplex = vec![
            vec![0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        let nm = NelderMead::new().sd_tolerance(1e-14);
        let m = nm
            .minimise(simplex, |p| {
                p.iter().zip(&target).map(|(a, b)| (a - b) * (a - b)).sum()
            })
            .unwrap();
        assert!(m.converged());
        for (a, b) in m.x.iter().zip(&target) {
            assert!((a - b).abs() < 1e-5, "{:?}", m.x);
        }
    }

    #[test]
    fn iteration_cap_stops_early() {
        let nm = NelderMead::new().max_iterations(3).sd_tolerance(1e-12);
        let simplex = vec![vec![-1.2, 1.0], vec![-1.0, 1.0], vec![-1.2, 1.2]];
        let refused = nm.minimise(simplex.clone(), rosenbrock).unwrap_err();
        assert_eq!(refused.code(), Concept::NotConverged);
        assert_eq!(
            refused.fit().map(|m| (m.termination, m.iterations)),
            Some((Termination::MaxIterations, 3))
        );
        let mut calls = 0;
        let m = nm
            .policy(FitPolicy::strict().accept_non_convergence())
            .minimise(simplex, |p| {
                calls += 1;
                rosenbrock(p)
            })
            .unwrap();
        assert!(!m.converged());
        assert_eq!(m.termination, Termination::MaxIterations);
        assert_eq!(m.iterations, 3);
        assert_eq!(m.evaluations, calls);
        assert!(m.evaluations >= 3 + 3);
    }

    #[test]
    fn rejects_bad_simplices() {
        let nm = NelderMead::default();
        let f = |p: &[f64]| p[0];
        let empty = Error::Input(InputError::Empty { what: "simplex" });
        assert_eq!(error(nm.minimise(vec![], f)), empty);
        assert_eq!(error(nm.minimise(vec![vec![], vec![]], f)), empty);
        assert_eq!(
            error(nm.minimise(vec![vec![0.0, 1.0], vec![1.0], vec![2.0, 2.0]], f)),
            Error::Input(InputError::Length {
                what: "vertex",
                expected: 2,
                found: 1
            })
        );
        assert_eq!(
            error(nm.minimise(vec![vec![0.0, 1.0], vec![1.0, 0.0]], f)),
            Error::Input(InputError::Length {
                what: "simplex",
                expected: 3,
                found: 2
            })
        );
    }
}
