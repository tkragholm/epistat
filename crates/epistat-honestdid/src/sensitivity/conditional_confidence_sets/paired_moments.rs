//! The programs of the conditional test for moments that come in pairs.
//!
//! The moment inequalities of a restriction that bounds a change of the
//! violation on both sides come in pairs of opposite rows. For such a design
//! the feasible set of the dual program has one vertex per pair and two more,
//! which can be written down, so the programs of the test need no solver.
//!
//! # Formulas
//!
//! With $T$ post-treatment periods, let row $t$ of the $T \times T$ matrix
//! $D$ be the change of the violation that pair $t$ bounds, first or second
//! differences, and let moments $t+$ and $t-$ have the post-treatment
//! coefficients $D_t$ and $-D_t$. $D$ is lower triangular. For the target
//! $\theta = l^\top \tau$ the test statistic is
//!
//! $$
//! \begin{aligned}
//! \eta^\ast(y) &= \min \eta \quad \text{s.t.} \quad y_i - x_i^\top \delta \le \eta \thinspace \mathrm{sd}_ i \cr
//! &= \max y^\top \lambda \quad \text{s.t.} \quad \mathrm{sd}^\top \lambda = 1, \quad X^\top \lambda = 0, \quad \lambda \ge 0
//! \end{aligned}
//! $$
//!
//! with the columns of $X$ spanning $(D, -D)^\top$ applied to the $\tau$
//! with $l^\top \tau = 0$. Then $X^\top \lambda = 0$ says that
//! $\lambda_{t+} - \lambda_{t-} = \mu w_t$ for one number $\mu$, where
//! $D^\top w = l$. Writing $\lambda_{t\pm} = (\mu w_t)^{\pm} + \rho_t$, with
//! $\rho_t \ge 0$, leaves
//!
//! $$
//! \begin{aligned}
//! \lvert \mu \rvert S_{\operatorname{sign}(\mu)} + \sum_t \rho_t (\mathrm{sd}_ {t+} + \mathrm{sd}_ {t-}) &= 1, \cr
//! S_+ &= \sum_{w_t > 0} w_t \thinspace \mathrm{sd}_ {t+} + \sum_{w_t \lt 0} \lvert w_t \rvert \thinspace \mathrm{sd}_ {t-}, \cr
//! S_- &= \sum_{w_t > 0} w_t \thinspace \mathrm{sd}_ {t-} + \sum_{w_t \lt 0} \lvert w_t \rvert \thinspace \mathrm{sd}_ {t+},
//! \end{aligned}
//! $$
//!
//! so that the vertices are the $T$ points with one $\rho_t > 0$, which put
//! $1 / (\mathrm{sd}_ {t+} + \mathrm{sd}_ {t-})$ on both moments of a pair, and
//! the two points with $\rho = 0$, which put $\lvert w_t \rvert / S_\pm$ on
//! one moment of each pair. A linear function attains its maximum over the
//! set at one of these $T + 2$ vertices. The first $T$ do not depend on the
//! target.
//!
//! # Algorithm
//!
//! 1. The statistic at $\theta$ is the largest of the $T + 2$ values
//!    $v_k^\top (y - a\theta)$, each affine in $\theta$. The moments of a
//!    pair have opposite target coefficients, so the first $T$ values are
//!    constant.
//! 2. The conditional test at the vertex $\gamma$ that attains it needs the
//!    $c$ with
//!    $\max_k v_k^\top (s + c \thinspace \Sigma\gamma / \gamma^\top \Sigma \gamma) = c$,
//!    $s = y - \Sigma\gamma \thinspace \gamma^\top y / \gamma^\top \Sigma \gamma$.
//!    The $v_k^\top \Sigma \gamma / \gamma^\top \Sigma \gamma$ do not depend
//!    on $\theta$ and are kept per vertex. Each vertex then excludes a
//!    half-line of $c$.
//! 3. The least-favourable critical value is a quantile of
//!    $\max_k v_k^\top \xi$ over $\xi \sim N(0, \Sigma)$. The bound on the
//!    change in each period is a multiple of one number, the pre-period change
//!    or a constant, so $\xi_{t+} + \xi_{t-}$ is a multiple of one normal $u$
//!    and so are the first $T$ values. The last two are, up to their scale,
//!    $\pm l^\top \xi_\tau$ plus a multiple of $u$. All $T + 2$ lie in the
//!    plane of two normals, where the quantile needs no draws
//!    ([`super::planar_quantile`]). Moments whose pairs do not share $u$ are
//!    left to the simplex and the simulation.
//!
//! # References
//!
//! 1. Andrews I, Roth J, Pakes A. Inference for linear conditional moment
//!    inequalities. Rev Econ Stud 2023;90(6):2763-91.
//!    doi:10.1093/restud/rdad004
//! 2. Rambachan A, Roth J. A more credible approach to parallel trends. Rev
//!    Econ Stud 2023;90(5):2555-91. doi:10.1093/restud/rdad018

use super::dual_geometry::DualAcceptanceRegion;
use super::dual_geometry::{DUAL_FEASIBILITY_TOL, dual_bounds};
use super::planar_quantile::upper_quantile;
use crate::sensitivity::EngineError;

/// A standard deviation below this share of the largest one leaves a vertex
/// badly determined, and the program to the simplex.
const SMALLEST_SD_SHARE: f64 = 1e-8;

/// The pairs share one direction when the variance that each vertex value has
/// outside it is below this. A vertex value has a variance of at most one,
/// since $\mathrm{sd}^\top \lambda = 1$, so this is a share of the largest
/// possible one, and leaves room for the rounding of a covariance that cancels
/// to a ten-thousandth of its terms.
const OUTSIDE_VARIANCE: f64 = 1e-10;

/// A vertex of the dual set: its nonzero multipliers, as `(moment, value)`.
pub(in crate::sensitivity) type Vertex = Vec<(usize, f64)>;

/// The moments $t+$ and $t-$ of each post-treatment period, with the rows
/// of $D$.
pub(in crate::sensitivity) struct PairedRows {
    pairs: Vec<(usize, usize)>,
    steps: Vec<Vec<f64>>,
}

impl PairedRows {
    /// The pairs of `rows`, the post-treatment coefficients of each moment.
    /// `None` when the rows are not $T$ pairs of opposite rows that form a
    /// lower-triangular $D$.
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

    /// The $T$ vertices that do not depend on the target. `None` when a pair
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

/// The direction that the values $v_k^\top \xi$ of the pair vertices share.
pub(in crate::sensitivity) struct SharedDirection {
    /// The covariance of each moment with the unit normal $u$ of the direction,
    /// zero when the pairs have no variance.
    with_moments: Vec<f64>,
    /// The smallest and the largest coefficient of $u$ over the pairs.
    ends: [f64; 2],
}

impl SharedDirection {
    /// `None` when the pairs do not share a direction.
    pub(in crate::sensitivity) fn find(pairs: &[Vertex], sigma: &[Vec<f64>]) -> Option<Self> {
        let variances: Vec<f64> = pairs
            .iter()
            .map(|vertex| apply(vertex, &covariances(vertex, sigma)))
            .collect();
        let widest = (0..pairs.len())
            .max_by(|left, right| variances[*left].total_cmp(&variances[*right]))?;
        if !variances[widest].is_finite() {
            return None;
        }
        if variances[widest] <= OUTSIDE_VARIANCE {
            return Some(Self {
                with_moments: vec![0.0; sigma.len()],
                ends: [0.0; 2],
            });
        }
        let sd = variances[widest].sqrt();
        let mut with_moments = covariances(&pairs[widest], sigma);
        for value in &mut with_moments {
            *value /= sd;
        }
        let mut ends = [f64::INFINITY, f64::NEG_INFINITY];
        for (vertex, variance) in pairs.iter().zip(&variances) {
            let coefficient = apply(vertex, &with_moments);
            if (variance - coefficient * coefficient).abs() > OUTSIDE_VARIANCE {
                return None;
            }
            ends = [ends[0].min(coefficient), ends[1].max(coefficient)];
        }
        Some(Self { with_moments, ends })
    }

    /// The least-favourable critical value of a target: the $1 - \kappa$
    /// quantile of the largest vertex value.
    ///
    /// # Errors
    /// Returns an error if the covariance is not finite.
    pub(in crate::sensitivity) fn critical_value(
        &self,
        [plus, minus]: &[Vertex; 2],
        sigma: &[Vec<f64>],
        hybrid_kappa: f64,
    ) -> Result<f64, EngineError> {
        let with_plus = covariances(plus, sigma);
        let (along, along_minus) = (
            apply(plus, &self.with_moments),
            apply(minus, &self.with_moments),
        );
        let across = (apply(plus, &with_plus) - along * along).max(0.0).sqrt();
        let across_minus = if across > 0.0 {
            (apply(minus, &with_plus) - along * along_minus) / across
        } else {
            0.0
        };
        upper_quantile(
            &[
                (self.ends[0], 0.0),
                (self.ends[1], 0.0),
                (along, across),
                (along_minus, across_minus),
            ],
            hybrid_kappa,
        )
    }
}

/// $\Sigma v$.
fn covariances(vertex: &Vertex, sigma: &[Vec<f64>]) -> Vec<f64> {
    sigma.iter().map(|row| apply(vertex, row)).collect()
}

/// $v_k^\top \Sigma \gamma / \gamma^\top \Sigma \gamma$ over the vertices
/// $k$, for the vertex $\gamma$.
struct Conditioning {
    sigma_b2: f64,
    slopes: Vec<f64>,
}

/// The test of one target on paired moments, at any value $\theta$ of the target.
pub(in crate::sensitivity) struct VertexProgram<'a> {
    sigma: &'a [Vec<f64>],
    pairs: &'a [Vertex],
    target: &'a [Vertex; 2],
    /// $v_k^\top y$ and $-v_k^\top a$.
    levels: Vec<f64>,
    slopes: Vec<f64>,
    best_pair: usize,
    conditioning: Vec<Option<Conditioning>>,
    /// The $\theta$, the vertex and the statistic of the last solve.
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
            let sigma_gamma = covariances(gamma, self.sigma);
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
