//! The moment inequalities of one restriction and the conditional test of a
//! target on them.
//!
//! [`Moments`] holds what the moments share over the targets, [`TargetMoments`]
//! what a target adds and [`MomentProgram`] solves the programs of the test at a
//! value of the target. Moments that come in pairs are solved over the vertices
//! of the dual set ([`super::paired_moments`]), others by the simplex method
//! ([`super::dense_workspaces`]).

use crate::sensitivity::EngineError;

use super::super::linear_algebra::{diag_sqrt, drop_zero_columns};
use super::super::relative_magnitude::geometry::{
    RelativeMagnitudePreparedFunctionalTransform, build_target_and_design_from_transform,
};
use super::dual_geometry::{DualAcceptanceRegion, dual_acceptance_region};
use super::least_favorable_critical_value::{NormalDraws, least_favorable_cv};
use super::paired_moments::{PairedRows, SharedDirection, Vertex, VertexProgram};
use super::{ConditionalMomentLpWorkspace, DualMaxLpWorkspace};

struct Paired {
    rows: PairedRows,
    vertices: Vec<Vertex>,
    direction: SharedDirection,
}

/// The moments $y \sim N(A\beta - d, \Sigma_y)$ of a restriction, with
/// $\Sigma_y$ in `sigma` and `a_post` the post-treatment columns of $A$.
pub(in crate::sensitivity) struct Moments {
    a_post: Vec<Vec<f64>>,
    y: Vec<f64>,
    sigma: Vec<Vec<f64>>,
    sd: Vec<f64>,
    paired: Option<Paired>,
}

/// The coefficients of a target in the moments and the design of the
/// post-treatment coefficients it leaves free.
pub(in crate::sensitivity) struct TargetMoments {
    a_target: Vec<f64>,
    design: Design,
}

enum Design {
    Vertices([Vertex; 2]),
    /// The design `x` and `(sd, x)`, one row per moment.
    Simplex {
        x: Vec<Vec<f64>>,
        sd_and_x: Vec<Vec<f64>>,
    },
}

impl Moments {
    pub(in crate::sensitivity) fn new(
        a_post: Vec<Vec<f64>>,
        y: Vec<f64>,
        sigma: Vec<Vec<f64>>,
    ) -> Self {
        let sd = diag_sqrt(&sigma);
        let paired = PairedRows::find(&a_post).and_then(|rows| {
            let vertices = rows.pair_vertices(&sd)?;
            let direction = SharedDirection::find(&vertices, &sigma)?;
            Some(Paired {
                rows,
                vertices,
                direction,
            })
        });
        Self {
            a_post,
            y,
            sigma,
            sd,
            paired,
        }
    }

    /// The number of moments.
    pub(in crate::sensitivity) const fn len(&self) -> usize {
        self.y.len()
    }

    pub(in crate::sensitivity) fn target(
        &self,
        post_weights: &[f64],
        transform: &RelativeMagnitudePreparedFunctionalTransform,
    ) -> TargetMoments {
        let (a_target, x) = build_target_and_design_from_transform(&self.a_post, transform);
        let vertices = self.paired.as_ref().and_then(|paired| match transform {
            RelativeMagnitudePreparedFunctionalTransform::Basis { target_idx } => {
                let mut unit = vec![0.0; post_weights.len()];
                unit[*target_idx] = 1.0;
                paired.rows.target_vertices(&unit, &self.sd)
            }
            RelativeMagnitudePreparedFunctionalTransform::General { .. } => {
                paired.rows.target_vertices(post_weights, &self.sd)
            }
        });
        let design = vertices.map_or_else(
            || {
                let x = drop_zero_columns(&x, 1e-12);
                let sd_and_x = x
                    .iter()
                    .zip(&self.sd)
                    .map(|(row, sd)| std::iter::once(*sd).chain(row.iter().copied()).collect())
                    .collect();
                Design::Simplex { x, sd_and_x }
            },
            Design::Vertices,
        );
        TargetMoments { a_target, design }
    }

    /// Whether the least-favorable critical value of a target is simulated.
    pub(in crate::sensitivity) fn simulates(targets: &[TargetMoments]) -> bool {
        targets
            .iter()
            .any(|target| matches!(target.design, Design::Simplex { .. }))
    }

    /// The least-favorable critical value of `target`. `normals` are the draws
    /// for moments that [simulate](Self::simulates) it.
    ///
    /// # Errors
    /// Returns an error if the simulation fails or has no draws, or the
    /// covariance is not finite.
    pub(in crate::sensitivity) fn least_favorable_cv(
        &self,
        target: &TargetMoments,
        hybrid_kappa: f64,
        normals: Option<&NormalDraws>,
    ) -> Result<f64, EngineError> {
        match (&target.design, &self.paired, normals) {
            (Design::Vertices(vertices), Some(paired), _) => {
                paired
                    .direction
                    .critical_value(vertices, &self.sigma, hybrid_kappa)
            }
            (Design::Vertices(_), None, _) => {
                Err(EngineError::Internal("vertices of moments without pairs"))
            }
            (Design::Simplex { x, .. }, _, Some(normals)) => {
                least_favorable_cv(x, &self.sigma, hybrid_kappa, normals)
            }
            (Design::Simplex { .. }, _, None) => Err(EngineError::Internal(
                "a simulated critical value without draws",
            )),
        }
    }

    /// The programs of the test of `target`.
    ///
    /// # Errors
    /// Returns an error if the simplex cannot be built.
    pub(in crate::sensitivity) fn program<'a>(
        &'a self,
        target: &'a TargetMoments,
    ) -> Result<MomentProgram<'a>, EngineError> {
        Ok(match (&target.design, &self.paired) {
            (Design::Vertices(vertices), Some(paired)) => {
                MomentProgram::Vertices(VertexProgram::new(
                    &self.y,
                    &target.a_target,
                    &self.sigma,
                    &paired.vertices,
                    vertices,
                ))
            }
            (Design::Vertices(_), None) => {
                return Err(EngineError::Internal("vertices of moments without pairs"));
            }
            (Design::Simplex { x, sd_and_x }, _) => {
                MomentProgram::Simplex(Box::new(SimplexProgram {
                    y: &self.y,
                    a_target: &target.a_target,
                    sigma: &self.sigma,
                    workspace: ConditionalMomentLpWorkspace::new(x, &self.sigma)?,
                    dual_workspace: DualMaxLpWorkspace::new(sd_and_x)?,
                    shifted: vec![0.0; self.y.len()],
                    sigma_gamma: Vec::with_capacity(self.y.len()),
                    s: Vec::with_capacity(self.y.len()),
                }))
            }
        })
    }
}

/// The programs of the conditional test of one target.
pub(in crate::sensitivity) enum MomentProgram<'a> {
    Vertices(VertexProgram<'a>),
    Simplex(Box<SimplexProgram<'a>>),
}

pub(in crate::sensitivity) struct SimplexProgram<'a> {
    y: &'a [f64],
    a_target: &'a [f64],
    sigma: &'a [Vec<f64>],
    workspace: ConditionalMomentLpWorkspace,
    dual_workspace: DualMaxLpWorkspace<'a>,
    shifted: Vec<f64>,
    sigma_gamma: Vec<f64>,
    s: Vec<f64>,
}

impl SimplexProgram<'_> {
    fn shift_to(&mut self, theta: f64) {
        for ((out, y), a) in self.shifted.iter_mut().zip(self.y).zip(self.a_target) {
            *out = y - a * theta;
        }
    }
}

impl MomentProgram<'_> {
    /// The test statistic at `theta`, and nothing else. It is convex in
    /// `theta`: the largest of functions affine in it.
    ///
    /// # Errors
    /// Returns an error if the program has no bounded optimum.
    pub(in crate::sensitivity) fn statistic(&mut self, theta: f64) -> Result<f64, EngineError> {
        match self {
            Self::Vertices(program) => Ok(program.solve(theta)),
            Self::Simplex(program) => {
                program.shift_to(theta);
                program.workspace.solve_eta_only(&program.shifted)
            }
        }
    }

    /// The test statistic at `theta`, with the multipliers that
    /// [`acceptance_region`](Self::acceptance_region) and
    /// [`multipliers_into`](Self::multipliers_into) read.
    ///
    /// # Errors
    /// As [`statistic`](Self::statistic).
    pub(in crate::sensitivity) fn solve(&mut self, theta: f64) -> Result<f64, EngineError> {
        match self {
            Self::Vertices(program) => Ok(program.solve(theta)),
            Self::Simplex(program) => {
                program.shift_to(theta);
                program.workspace.solve_in_place(&program.shifted)?;
                Ok(program.workspace.eta_star())
            }
        }
    }

    /// The region of the conditional test at the last solve, `None` when the
    /// statistic has no variance there.
    ///
    /// # Errors
    /// Returns an error for a negative variance or a program that fails.
    pub(in crate::sensitivity) fn acceptance_region(
        &mut self,
        counter: &crate::sensitivity::SolverCounter,
    ) -> Result<Option<DualAcceptanceRegion>, EngineError> {
        match self {
            Self::Vertices(program) => program.acceptance_region(),
            Self::Simplex(program) => dual_acceptance_region(
                &program.shifted,
                program.sigma,
                program.workspace.eta_star(),
                program.workspace.lambda(),
                &mut program.dual_workspace,
                &mut program.sigma_gamma,
                &mut program.s,
                counter,
            ),
        }
    }

    /// The multipliers of the last solve, one per moment.
    pub(in crate::sensitivity) fn multipliers_into(&self, out: &mut Vec<f64>) {
        match self {
            Self::Vertices(program) => program.multipliers_into(out),
            Self::Simplex(program) => {
                out.clear();
                out.extend_from_slice(program.workspace.lambda());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use epistat_rng::Stream;

    use super::super::super::linear_algebra::sandwich_covariance;
    use super::super::super::relative_magnitude::geometry::prepare_relative_magnitude_functional_transform;
    use super::*;
    use crate::sensitivity::SolverCounter;

    /// Pairs of opposite rows of first or second differences, with moments that
    /// share `periods + 2` errors and bounds that are multiples of one
    /// pre-period change. The negated rows follow their pair or come after all
    /// the others.
    fn paired(
        periods: usize,
        second: bool,
        adjacent: bool,
        rng: &mut Stream,
    ) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
        let difference = |t: usize, sign: f64| -> Vec<f64> {
            let coefficients: &[f64] = if second {
                &[1.0, -2.0, 1.0]
            } else {
                &[1.0, -1.0]
            };
            (0..periods)
                .map(|s| t.checked_sub(s).and_then(|lag| coefficients.get(lag)))
                .map(|coefficient| sign * coefficient.copied().unwrap_or(0.0))
                .collect()
        };
        let a_post: Vec<Vec<f64>> = if adjacent {
            (0..periods)
                .flat_map(|t| [difference(t, 1.0), difference(t, -1.0)])
                .collect()
        } else {
            [1.0, -1.0]
                .into_iter()
                .flat_map(|sign| (0..periods).map(move |t| difference(t, sign)))
                .collect()
        };
        let mut normals = |n: usize| {
            let mut values = vec![0.0; n];
            rng.fill_normals(&mut values);
            values
        };
        let errors = periods + 2;
        let change = normals(2);
        let pre: Vec<Vec<f64>> = (0..a_post.len())
            .map(|moment| {
                let period = if adjacent {
                    moment / 2
                } else {
                    moment % periods
                };
                let bound = 0.3 + 0.1 * period as f64;
                change.iter().map(|value| bound * value).collect()
            })
            .collect();
        let rows: Vec<Vec<f64>> = pre
            .into_iter()
            .zip(&a_post)
            .map(|(pre, post)| pre.into_iter().chain(post.iter().copied()).collect())
            .collect();
        let factor: Vec<Vec<f64>> = (0..errors).map(|_| normals(errors)).collect();
        let covariance: Vec<Vec<f64>> = factor
            .iter()
            .map(|left| {
                factor
                    .iter()
                    .map(|right| left.iter().zip(right).map(|(l, r)| l * r).sum())
                    .collect()
            })
            .collect();
        let y = normals(a_post.len());
        (a_post, y, sandwich_covariance(&rows, &covariance))
    }

    fn targets(periods: usize) -> Vec<Vec<f64>> {
        let mut first = vec![0.0; periods];
        first[0] = 1.0;
        let mut last = vec![0.0; periods];
        last[periods - 1] = 1.0;
        let average = (0..periods).map(|t| 1.0 / (t as f64 + 1.5)).collect();
        let contrast = (0..periods)
            .map(|t| if t % 2 == 0 { 1.0 } else { -0.7 })
            .collect();
        vec![first, last, average, contrast]
    }

    fn close(left: f64, right: f64, tolerance: f64) -> bool {
        left.to_bits() == right.to_bits() || (left - right).abs() <= tolerance * (1.0 + left.abs())
    }

    #[test]
    fn the_vertices_solve_the_programs_the_simplex_solves() {
        let mut rng = Stream::seeded(epistat_core::Seed(17));
        let counter = SolverCounter::new();
        for (periods, second, adjacent) in [
            (1, false, true),
            (2, true, false),
            (3, false, true),
            (6, true, true),
            (9, false, false),
            (13, false, true),
            (13, true, false),
        ] {
            let (a_post, y, sigma) = paired(periods, second, adjacent, &mut rng);
            let vertices = Moments::new(a_post, y, sigma);
            assert!(vertices.paired.is_some());
            let simplex = Moments {
                a_post: vertices.a_post.clone(),
                y: vertices.y.clone(),
                sigma: vertices.sigma.clone(),
                sd: vertices.sd.clone(),
                paired: None,
            };
            let weights = targets(periods);
            let prepare = |moments: &Moments| -> Vec<TargetMoments> {
                weights
                    .iter()
                    .map(|weights| {
                        let transform = prepare_relative_magnitude_functional_transform(weights)
                            .expect("weights that are not all zero");
                        moments.target(weights, &transform)
                    })
                    .collect()
            };
            let (of_vertices, of_simplex) = (prepare(&vertices), prepare(&simplex));
            // The simulated value lies between the exact ones at kappa plus
            // and minus four standard errors of a simulated share.
            let (kappa, draws) = (0.05, 4_000);
            let room = 4.0 * (kappa * (1.0 - kappa) / draws as f64).sqrt();
            let normals = NormalDraws::new(vertices.len(), draws, 11);
            for (exact, simulated) in of_vertices.iter().zip(&of_simplex) {
                let exact = |kappa: f64| {
                    vertices
                        .least_favorable_cv(exact, kappa, None)
                        .expect("critical value")
                };
                let simulated = simplex
                    .least_favorable_cv(simulated, kappa, Some(&normals))
                    .expect("critical value");
                assert!(
                    exact(kappa + room) < simulated && simulated < exact(kappa - room),
                    "{simulated} and {}",
                    exact(kappa)
                );
            }
            for (left, right) in of_vertices.iter().zip(&of_simplex) {
                let mut left = vertices.program(left).expect("program");
                let mut right = simplex.program(right).expect("program");
                for step in -20..=20 {
                    let theta = 0.4 * f64::from(step) + 0.013;
                    let eta = left.solve(theta).expect("vertices");
                    assert!(close(eta, right.solve(theta).expect("simplex"), 1e-10));
                    assert!(close(eta, right.statistic(theta).expect("simplex"), 1e-10));
                    let (mut gamma, mut reference) = (Vec::new(), Vec::new());
                    left.multipliers_into(&mut gamma);
                    right.multipliers_into(&mut reference);
                    for (value, reference) in gamma.iter().zip(&reference) {
                        assert!(close(*value, *reference, 1e-9));
                    }
                    let region = left.acceptance_region(&counter).expect("region");
                    let reference = right.acceptance_region(&counter).expect("region");
                    let (Some(region), Some(reference)) = (region, reference) else {
                        panic!("a statistic without variance");
                    };
                    assert!(close(region.sigma_b, reference.sigma_b, 1e-10));
                    assert!(close(region.maxstat, reference.maxstat, 1e-9));
                    // Each end is a bisection to 1e-4.
                    assert!(close(region.vlo, reference.vlo, 2e-4));
                    assert!(close(region.vup, reference.vup, 2e-4));
                }
            }
        }
    }

    #[test]
    fn rows_without_opposites_are_left_to_the_simplex() {
        let mut rng = Stream::seeded(epistat_core::Seed(23));
        let (a_post, y, sigma) = paired(4, false, true, &mut rng);
        let mut unpaired = a_post.clone();
        unpaired[3][0] += 0.5;
        assert!(
            Moments::new(unpaired, y.clone(), sigma.clone())
                .paired
                .is_none()
        );
        let mut extra = a_post.clone();
        extra.push(vec![-1.0, 0.0, 0.0, 0.0]);
        assert!(PairedRows::find(&extra).is_none());
        let mut without_post = a_post.clone();
        without_post[0] = vec![0.0; 4];
        assert!(PairedRows::find(&without_post).is_none());
        // Pairs whose bounds move with different errors.
        let mut apart = sigma.clone();
        apart[0][0] += 0.5;
        assert!(
            Moments::new(a_post.clone(), y.clone(), apart)
                .paired
                .is_none()
        );
        let mut flat = sigma;
        for moment in [2, 3] {
            for other in 0..flat.len() {
                flat[moment][other] = 0.0;
                flat[other][moment] = 0.0;
            }
        }
        assert!(Moments::new(a_post, y, flat).paired.is_none());
    }
}
