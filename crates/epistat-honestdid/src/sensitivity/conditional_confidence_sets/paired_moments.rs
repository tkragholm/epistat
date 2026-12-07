//! The programs of the conditional test for moments that come in pairs.
//!
//! The moment inequalities of a restriction that bounds a change of the
//! violation on both sides come in pairs of opposite rows. For such a design
//! the feasible set of the dual program has one vertex per pair and two more,
//! which can be written down, so the programs of the test need no solver.
//!
//! # Formulas
//!
//! With `T` post-treatment periods, let row `t` of the `T x T` matrix `D` be
//! the change of the violation that pair `t` bounds, first or second
//! differences, and let moments `t+` and `t-` have the post-treatment
//! coefficients `D_t` and `-D_t`. `D` is lower triangular. For the target
//! `θ = l'τ` the test statistic is
//!
//! ```text
//! η*(y) = min η   s.t.  y_i - x_i'δ ≤ η sd_i
//!       = max y'λ s.t.  sd'λ = 1,  X'λ = 0,  λ ≥ 0
//! ```
//!
//! with the columns of `X` spanning `(D, -D)'` applied to the `τ` with
//! `l'τ = 0`. Then `X'λ = 0` says that `λ_{t+} - λ_{t-} = μ w_t` for one
//! number `μ`, where `D'w = l`. Writing `λ_{t±} = (μ w_t)^± + ρ_t`, with
//! `ρ_t ≥ 0`, leaves
//!
//! ```text
//! |μ| S_sign(μ) + Σ_t ρ_t (sd_{t+} + sd_{t-}) = 1
//! S_+ = Σ_{w_t>0} w_t sd_{t+} + Σ_{w_t<0} |w_t| sd_{t-}
//! S_- = Σ_{w_t>0} w_t sd_{t-} + Σ_{w_t<0} |w_t| sd_{t+}
//! ```
//!
//! so that the vertices are the `T` points with one `ρ_t > 0`, which put
//! `1 / (sd_{t+} + sd_{t-})` on both moments of a pair, and the two points
//! with `ρ = 0`, which put `|w_t| / S_±` on one moment of each pair. A linear
//! function attains its maximum over the set at one of these `T + 2` vertices.
//! The first `T` do not depend on the target.
//!
//! # Algorithm
//!
//! 1. The statistic at `θ` is the largest of the `T + 2` values
//!    `v_k'(y - aθ)`, each affine in `θ`. The moments of a pair have opposite
//!    target coefficients, so the first `T` values are constant.
//! 2. The conditional test at the vertex `γ` that attains it needs the `c`
//!    with `max_k v_k'(s + c Σγ / γ'Σγ) = c`, `s = y - Σγ γ'y / γ'Σγ`. The
//!    `v_k'Σγ / γ'Σγ` do not depend on `θ` and are kept per vertex. Each
//!    vertex then excludes a half-line of `c`.
//! 3. The least-favourable critical value is a quantile of `η*(-ξ)` over draws
//!    `ξ = Lz ~ N(0, Σ)`, and `v_k'(-ξ) = -(L'v_k)'z`. The normals `z` are the
//!    same for every covariance of one dimension, and the largest of the first
//!    `T` values of a draw is the same for every target.
//!
//! # References
//!
//! - Andrews, I., Roth, J., and Pakes, A. (2023). "Inference for Linear
//!   Conditional Moment Inequalities". *Review of Economic Studies* 90(6),
//!   2763-2791.
//! - Rambachan, A. and Roth, J. (2023). "A More Credible Approach to Parallel
//!   Trends". *Review of Economic Studies* 90(5), 2555-2591.

use super::dual_geometry::DualAcceptanceRegion;
use super::dual_geometry::{DUAL_FEASIBILITY_TOL, dual_bounds};
use crate::sensitivity::EngineError;

/// A standard deviation below this share of the largest one leaves a vertex
/// badly determined, and the program to the simplex.
const SMALLEST_SD_SHARE: f64 = 1e-8;

/// A vertex of the dual set: its nonzero multipliers, as `(moment, value)`.
pub(in crate::sensitivity) type Vertex = Vec<(usize, f64)>;

/// The moments `t+` and `t-` of each post-treatment period, with the rows of
/// `D`.
pub(in crate::sensitivity) struct PairedRows {
    pairs: Vec<(usize, usize)>,
    steps: Vec<Vec<f64>>,
}

impl PairedRows {
    /// The pairs of `rows`, the post-treatment coefficients of each moment.
    /// `None` when the rows are not `T` pairs of opposite rows that form a
    /// lower-triangular `D`.
    pub(in crate::sensitivity) fn find(rows: &[Vec<f64>]) -> Option<Self> {
        let periods = rows.first()?.len();
        if periods == 0 || rows.len() != 2 * periods {
            return None;
        }
        let mut first = vec![None; periods];
        let mut second = vec![None; periods];
        for (index, row) in rows.iter().enumerate() {
            let last = row.iter().rposition(|value| *value != 0.0)?;
            let slot = if first[last].is_none() {
                &mut first[last]
            } else {
                &mut second[last]
            };
            if slot.replace(index).is_some() {
                return None;
            }
        }
        let pairs = first
            .into_iter()
            .zip(second)
            .map(|(plus, minus)| plus.zip(minus))
            .collect::<Option<Vec<_>>>()?;
        let opposite = pairs.iter().all(|&(plus, minus)| {
            rows[plus]
                .iter()
                .zip(&rows[minus])
                .all(|(left, right)| left + right == 0.0)
        });
        opposite.then(|| Self {
            steps: pairs.iter().map(|&(plus, _)| rows[plus].clone()).collect(),
            pairs,
        })
    }

    /// The `T` vertices that do not depend on the target. `None` when a pair
    /// has next to no variance.
    pub(in crate::sensitivity) fn pair_vertices(&self, sd: &[f64]) -> Option<Vec<Vertex>> {
        let smallest = SMALLEST_SD_SHARE * sd.iter().copied().fold(0.0, f64::max);
        self.pairs
            .iter()
            .map(|&(plus, minus)| {
                let total = sd[plus] + sd[minus];
                (total.is_finite() && total > smallest)
                    .then(|| vec![(plus, 1.0 / total), (minus, 1.0 / total)])
            })
            .collect()
    }

    /// The two vertices of the target with weights `target`. `None` when the
    /// moments on one of them have next to no variance.
    pub(in crate::sensitivity) fn target_vertices(
        &self,
        target: &[f64],
        sd: &[f64],
    ) -> Option<[Vertex; 2]> {
        // D'w = l by back substitution.
        let periods = self.steps.len();
        let mut w = target.to_vec();
        for t in (0..periods).rev() {
            w[t] /= self.steps[t][t];
            let solved = w[t];
            for (value, step) in w[..t].iter_mut().zip(&self.steps[t]) {
                *value -= solved * step;
            }
        }
        let smallest = SMALLEST_SD_SHARE * sd.iter().copied().fold(0.0, f64::max);
        let total_weight: f64 = w.iter().map(|value| value.abs()).sum();
        let vertex = |sign: f64| {
            let mut vertex: Vertex = self
                .pairs
                .iter()
                .zip(&w)
                .filter(|(_, weight)| **weight != 0.0)
                .map(|(&(plus, minus), &weight)| {
                    let moment = if sign * weight > 0.0 { plus } else { minus };
                    (moment, weight.abs())
                })
                .collect();
            let total: f64 = vertex
                .iter()
                .map(|&(moment, weight)| weight * sd[moment])
                .sum();
            if !(total.is_finite() && total > smallest * total_weight) {
                return None;
            }
            for (_, weight) in &mut vertex {
                *weight /= total;
            }
            Some(vertex)
        };
        Some([vertex(1.0)?, vertex(-1.0)?])
    }
}

fn apply(vertex: &Vertex, moments: &[f64]) -> f64 {
    vertex
        .iter()
        .map(|&(moment, value)| value * moments[moment])
        .sum()
}

/// `v_k'Σγ / γ'Σγ` over the vertices `k`, for the vertex `γ`.
struct Conditioning {
    sigma_b2: f64,
    slopes: Vec<f64>,
}

/// The test of one target on paired moments, at any value `θ` of the target.
pub(in crate::sensitivity) struct VertexProgram<'a> {
    sigma: &'a [Vec<f64>],
    pairs: &'a [Vertex],
    target: &'a [Vertex; 2],
    /// `v_k'y` and `-v_k'a`.
    levels: Vec<f64>,
    slopes: Vec<f64>,
    best_pair: usize,
    conditioning: Vec<Option<Conditioning>>,
    /// The `θ`, the vertex and the statistic of the last solve.
    solved: (f64, usize, f64),
}

impl<'a> VertexProgram<'a> {
    pub(in crate::sensitivity) fn new(
        y: &[f64],
        a_target: &[f64],
        sigma: &'a [Vec<f64>],
        pairs: &'a [Vertex],
        target: &'a [Vertex; 2],
    ) -> Self {
        let all = || pairs.iter().chain(target);
        let levels: Vec<f64> = all().map(|vertex| apply(vertex, y)).collect();
        let slopes = all().map(|vertex| -apply(vertex, a_target)).collect();
        let mut best_pair = 0;
        for k in 1..pairs.len() {
            if levels[k] > levels[best_pair] {
                best_pair = k;
            }
        }
        Self {
            sigma,
            pairs,
            target,
            conditioning: levels.iter().map(|_| None).collect(),
            levels,
            slopes,
            best_pair,
            solved: (0.0, best_pair, 0.0),
        }
    }

    fn vertex(&self, k: usize) -> &'a Vertex {
        let pairs = self.pairs.len();
        if k < pairs {
            &self.pairs[k]
        } else {
            &self.target[k - pairs]
        }
    }

    fn value(&self, k: usize, theta: f64) -> f64 {
        self.levels[k] + self.slopes[k] * theta
    }

    /// The statistic at `theta`.
    pub(in crate::sensitivity) fn solve(&mut self, theta: f64) -> f64 {
        let mut best = self.best_pair;
        let mut eta = self.value(best, theta);
        for k in self.pairs.len()..self.levels.len() {
            let value = self.value(k, theta);
            if value > eta {
                eta = value;
                best = k;
            }
        }
        self.solved = (theta, best, eta);
        eta
    }

    /// The multipliers of the last solve, one per moment.
    pub(in crate::sensitivity) fn multipliers_into(&self, out: &mut Vec<f64>) {
        out.clear();
        out.resize(self.sigma.len(), 0.0);
        for &(moment, value) in self.vertex(self.solved.1) {
            out[moment] = value;
        }
    }

    /// The region of the conditional test at the last solve, `None` when the
    /// statistic has no variance there.
    ///
    /// # Errors
    /// Returns an error for a negative variance.
    pub(in crate::sensitivity) fn acceptance_region(
        &mut self,
    ) -> Result<Option<DualAcceptanceRegion>, EngineError> {
        let (theta, k, eta) = self.solved;
        if self.conditioning[k].is_none() {
            let gamma = self.vertex(k);
            let sigma_gamma: Vec<f64> = self.sigma.iter().map(|row| apply(gamma, row)).collect();
            let sigma_b2 = apply(gamma, &sigma_gamma);
            let slopes = self
                .pairs
                .iter()
                .chain(self.target)
                .map(|vertex| apply(vertex, &sigma_gamma) / sigma_b2)
                .collect();
            self.conditioning[k] = Some(Conditioning { sigma_b2, slopes });
        }
        let Some(Conditioning { sigma_b2, slopes }) = self.conditioning[k].as_ref() else {
            return Err(EngineError::Internal("a vertex without its covariances"));
        };
        let sigma_b2 = *sigma_b2;
        if sigma_b2.abs() < f64::EPSILON {
            return Ok(None);
        }
        if sigma_b2 < 0.0 {
            return Err(EngineError::Degenerate(
                "a negative variance in the dual of the conditional test",
            ));
        }
        // Vertex j allows the c with
        // v_j's + c slope_j <= c + tolerance, v_j's = v_j'y - slope_j eta.
        let (mut lowest, mut highest) = (f64::NEG_INFINITY, f64::INFINITY);
        for (j, slope) in slopes.iter().enumerate() {
            if j == k {
                continue;
            }
            let room = DUAL_FEASIBILITY_TOL - (self.value(j, theta) - slope * eta);
            let excess = slope - 1.0;
            if excess > 0.0 {
                highest = highest.min(room / excess);
            } else if excess < 0.0 {
                lowest = lowest.max(room / excess);
            } else if room < 0.0 {
                lowest = f64::INFINITY;
            }
        }
        let sigma_b = sigma_b2.sqrt();
        let (vlo, vup) = dual_bounds(eta, sigma_b, |c| Ok(lowest <= c && c <= highest))?;
        Ok(Some(DualAcceptanceRegion {
            sigma_b,
            maxstat: eta / sigma_b,
            vlo,
            vup,
        }))
    }
}
