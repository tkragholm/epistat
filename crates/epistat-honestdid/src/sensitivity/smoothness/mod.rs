//! Smoothness-based `HonestDiD` sensitivity analysis for event-study designs.
//!
//! The smoothness class $\Delta^{SD}(M)$ bounds adjacent changes in slope of
//! the latent parallel-trends violation. Equivalently, if $\delta_t$ denotes
//! the violation path over event time, then the class constrains discrete
//! second differences:
//!
//! $$
//! \lvert \delta_t - 2 \delta_{t-1} + \delta_{t-2} \rvert \le M.
//! $$
//!
//! This module exposes both identified sets and conditional confidence sets
//! for linear functionals of post-treatment coefficients, together with the
//! auxiliary moment-system builders needed for ARP, least-favorable, and
//! conditional-FLCI hybrids.
//!
//! # References
//!
//! 1. Rambachan A, Roth J. A more credible approach to parallel trends. Rev
//!    Econ Stud 2023;90(5):2555-91. doi:10.1093/restud/rdad018
//! 2. Andrews I, Roth J, Pakes A. Inference for linear conditional moment
//!    inequalities. Rev Econ Stud 2023;90(6):2763-91.
//!    doi:10.1093/restud/rdad004

pub mod least_favorable_intervals;

use crate::sensitivity::EngineError;
use clarabel::algebra::CscMatrix;
use clarabel::solver::SupportedConeT;
use epistat_stats::sum::lanes;

use self::least_favorable_intervals::{FlciFrontier, SmoothnessFlciConfig};
#[cfg(test)]
use super::adaptive_grid::compute_accepted_grid_range_full_grid;
use super::adaptive_grid::{AcceptedGridRange, compute_outermost_accepted_range};
use super::conditional_confidence_sets::{MomentProgram, Moments, NormalDraws, TargetMoments};
use super::conic::ConicWorkspace;
use super::linear_algebra::{
    build_clarabel_matrix, dot, linear_grid, mat_vec_mul_into, sandwich_covariance, select_rows,
    solve_square_linear_system, subset_square_matrix, truncated_normal_quantile,
};
use super::relative_magnitude::geometry::{
    build_target_and_design_from_transform, prepare_relative_magnitude_functional_transform,
};
use super::relative_magnitude::{
    compute_original_confidence_set, grid_bounds_around_identified_set,
};
use super::{
    HonestBiasDirection, HonestConditionalConfidenceSet, HonestEventStudyInput,
    HonestIdentifiedSet, HonestMonotonicityDirection, LeastFavorableSimulation,
    SmoothnessConfidenceSetConfig, SmoothnessHybrid,
};
use crate::util::InferenceConfig;

#[derive(Debug, Clone, PartialEq)]
pub struct SmoothnessMomentSystem {
    pub(crate) constraint_matrix: Vec<Vec<f64>>,
    pub(crate) constraint_bounds: Vec<f64>,
    pub(crate) rows_for_arp: Vec<usize>,
}

#[derive(Debug, Clone)]
struct SmoothnessFlciHybridData {
    vbar: Vec<f64>,
    optimal_half_length: f64,
    vbar_dot_d: f64,
    vbar_dot_a_target: f64,
}

pub fn build_smoothness_constraint_matrix(
    num_pre_periods: usize,
    num_post_periods: usize,
    post_period_moments_only: bool,
) -> Vec<Vec<f64>> {
    let rows = num_pre_periods + num_post_periods - 1;
    let cols = num_pre_periods + num_post_periods + 1;
    let mut second_difference_rows = vec![vec![0.0; cols]; rows];
    for (row_idx, row) in second_difference_rows.iter_mut().enumerate() {
        row[row_idx] = 1.0;
        row[row_idx + 1] = -2.0;
        row[row_idx + 2] = 1.0;
    }
    for row in &mut second_difference_rows {
        row.remove(num_pre_periods);
    }
    if post_period_moments_only {
        let post_start = num_pre_periods;
        second_difference_rows.retain(|row| {
            row[post_start..]
                .iter()
                .any(|value| *value > 1e-12 || *value < -1e-12)
        });
    }
    let mut constraint_matrix = second_difference_rows.clone();
    constraint_matrix.extend(
        second_difference_rows
            .into_iter()
            .map(|row| row.into_iter().map(|value| -value).collect()),
    );
    constraint_matrix
}

pub fn build_smoothness_constraint_bounds(
    num_pre_periods: usize,
    num_post_periods: usize,
    m: f64,
    post_period_moments_only: bool,
) -> Vec<f64> {
    vec![
        m;
        build_smoothness_constraint_matrix(
            num_pre_periods,
            num_post_periods,
            post_period_moments_only
        )
        .len()
    ]
}

pub fn build_bias_sign_restriction_matrix(
    num_pre_periods: usize,
    num_post_periods: usize,
    bias_direction: HonestBiasDirection,
) -> Vec<Vec<f64>> {
    let total = num_pre_periods + num_post_periods;
    let mut rows = Vec::with_capacity(num_post_periods);
    for post_idx in 0..num_post_periods {
        let mut row = vec![0.0; total];
        row[num_pre_periods + post_idx] = match bias_direction {
            HonestBiasDirection::Positive => -1.0,
            HonestBiasDirection::Negative => 1.0,
        };
        rows.push(row);
    }
    rows
}

pub fn build_monotonicity_restriction_matrix(
    num_pre_periods: usize,
    num_post_periods: usize,
    monotonicity_direction: HonestMonotonicityDirection,
    post_period_moments_only: bool,
) -> Vec<Vec<f64>> {
    let total = num_pre_periods + num_post_periods;
    let mut monotonicity_rows = vec![vec![0.0; total]; total];
    for (row_idx, row) in monotonicity_rows
        .iter_mut()
        .enumerate()
        .take(num_pre_periods.saturating_sub(1))
    {
        row[row_idx] = 1.0;
        row[row_idx + 1] = -1.0;
    }
    if num_pre_periods > 0 {
        monotonicity_rows[num_pre_periods - 1][num_pre_periods - 1] = 1.0;
    }
    if num_post_periods > 0 {
        monotonicity_rows[num_pre_periods][num_pre_periods] = -1.0;
        for row_idx in (num_pre_periods + 1)..total {
            monotonicity_rows[row_idx][row_idx - 1] = 1.0;
            monotonicity_rows[row_idx][row_idx] = -1.0;
        }
    }
    if post_period_moments_only {
        monotonicity_rows.retain(|row| {
            row[num_pre_periods..]
                .iter()
                .any(|value| f64::abs(*value) > 1e-12)
        });
    }
    if matches!(
        monotonicity_direction,
        HonestMonotonicityDirection::Decreasing
    ) {
        for row in &mut monotonicity_rows {
            for value in row {
                *value = -*value;
            }
        }
    }
    monotonicity_rows
}

pub fn find_post_period_constraint_rows(
    a_matrix: &[Vec<f64>],
    num_pre_periods: usize,
) -> Vec<usize> {
    a_matrix
        .iter()
        .enumerate()
        .filter_map(|(row_idx, row)| {
            row[num_pre_periods..]
                .iter()
                .any(|value| value.abs() > 1e-12)
                .then_some(row_idx)
        })
        .collect()
}

pub fn build_smoothness_moment_system(
    num_pre_periods: usize,
    num_post_periods: usize,
    m: f64,
    post_period_moments_only: bool,
) -> SmoothnessMomentSystem {
    let constraint_matrix =
        build_smoothness_constraint_matrix(num_pre_periods, num_post_periods, false);
    let constraint_bounds =
        build_smoothness_constraint_bounds(num_pre_periods, num_post_periods, m, false);
    let rows_for_arp = if post_period_moments_only && num_post_periods > 1 {
        find_post_period_constraint_rows(&constraint_matrix, num_pre_periods)
    } else {
        (0..constraint_matrix.len()).collect()
    };
    SmoothnessMomentSystem {
        constraint_matrix,
        constraint_bounds,
        rows_for_arp,
    }
}

pub fn build_signed_smoothness_moment_system(
    num_pre_periods: usize,
    num_post_periods: usize,
    m: f64,
    bias_direction: HonestBiasDirection,
    post_period_moments_only: bool,
) -> SmoothnessMomentSystem {
    let constraint_matrix =
        build_smoothness_constraint_matrix(num_pre_periods, num_post_periods, false);
    let constraint_bounds =
        build_smoothness_constraint_bounds(num_pre_periods, num_post_periods, m, false);
    let mut full_constraint_matrix = constraint_matrix;
    full_constraint_matrix.extend(build_bias_sign_restriction_matrix(
        num_pre_periods,
        num_post_periods,
        bias_direction,
    ));
    let mut full_constraint_bounds = constraint_bounds;
    full_constraint_bounds.extend(std::iter::repeat_n(0.0, num_post_periods));
    let rows_for_arp = if post_period_moments_only && num_post_periods > 1 {
        find_post_period_constraint_rows(&full_constraint_matrix, num_pre_periods)
    } else {
        (0..full_constraint_matrix.len()).collect()
    };
    SmoothnessMomentSystem {
        constraint_matrix: full_constraint_matrix,
        constraint_bounds: full_constraint_bounds,
        rows_for_arp,
    }
}

pub fn build_monotone_smoothness_moment_system(
    num_pre_periods: usize,
    num_post_periods: usize,
    m: f64,
    monotonicity_direction: HonestMonotonicityDirection,
    post_period_moments_only: bool,
) -> SmoothnessMomentSystem {
    let constraint_matrix =
        build_smoothness_constraint_matrix(num_pre_periods, num_post_periods, false);
    let constraint_bounds =
        build_smoothness_constraint_bounds(num_pre_periods, num_post_periods, m, false);
    let monotonicity_rows = build_monotonicity_restriction_matrix(
        num_pre_periods,
        num_post_periods,
        monotonicity_direction,
        false,
    );
    let mut full_constraint_matrix = constraint_matrix;
    full_constraint_matrix.extend(monotonicity_rows);
    let mut full_constraint_bounds = constraint_bounds;
    full_constraint_bounds.extend(std::iter::repeat_n(0.0, num_pre_periods + num_post_periods));
    let rows_for_arp = if post_period_moments_only && num_post_periods > 1 {
        find_post_period_constraint_rows(&full_constraint_matrix, num_pre_periods)
    } else {
        (0..full_constraint_matrix.len()).collect()
    };
    SmoothnessMomentSystem {
        constraint_matrix: full_constraint_matrix,
        constraint_bounds: full_constraint_bounds,
        rows_for_arp,
    }
}

fn create_pre_period_equality_matrix(
    num_pre_periods: usize,
    num_post_periods: usize,
) -> Vec<Vec<f64>> {
    let cols = num_pre_periods + num_post_periods;
    (0..num_pre_periods)
        .map(|row_idx| {
            let mut row = vec![0.0; cols];
            row[row_idx] = 1.0;
            row
        })
        .collect()
}

struct SmoothnessLpWorkspace {
    program: ConicWorkspace,
    objective: Vec<f64>,
}

impl SmoothnessLpWorkspace {
    fn new(
        quadratic: &CscMatrix<f64>,
        inequalities: &[Vec<f64>],
        equalities: &[Vec<f64>],
        rhs: &[f64],
        objective: &[f64],
    ) -> Result<Self, EngineError> {
        let constraint_matrix = build_clarabel_matrix(inequalities, equalities);
        let cones = vec![
            SupportedConeT::NonnegativeConeT(inequalities.len()),
            SupportedConeT::ZeroConeT(equalities.len()),
        ];
        Ok(Self {
            program: ConicWorkspace::new(
                "smoothness LP",
                quadratic,
                &constraint_matrix,
                rhs,
                &cones,
                objective,
            )?,
            objective: objective.to_vec(),
        })
    }

    fn smoothness_solve_with_q(
        &mut self,
        q: &[f64],
        counter: &crate::sensitivity::SolverCounter,
    ) -> Result<Option<f64>, EngineError> {
        Ok(self
            .program
            .solve_with_q(q, counter)?
            .map(|solution| lanes::dot(&self.objective, solution)))
    }
}

fn solve_vbar_projection(
    constraint_matrix: &[Vec<f64>],
    optimal_vec: &[f64],
) -> Result<Vec<f64>, EngineError> {
    let rows = constraint_matrix.len();
    let mut normal = vec![vec![0.0; rows]; rows];
    let mut rhs = vec![0.0; rows];
    for left in 0..rows {
        rhs[left] = dot(&constraint_matrix[left], optimal_vec);
        for right in 0..rows {
            normal[left][right] = dot(&constraint_matrix[left], &constraint_matrix[right]);
        }
        normal[left][left] += 1e-8;
    }
    let out = solve_square_linear_system(&normal, &rhs)?;
    if out.iter().any(|value| !value.is_finite()) {
        return Err(EngineError::Degenerate(
            "the projection of the fixed-length interval for vbar",
        ));
    }
    Ok(out)
}

fn flci_dbar(data: &SmoothnessFlciHybridData, theta: f64) -> (f64, f64) {
    let theta_scale = (1.0 - data.vbar_dot_a_target) * theta;
    (
        data.optimal_half_length - data.vbar_dot_d + theta_scale,
        data.optimal_half_length + data.vbar_dot_d - theta_scale,
    )
}

fn flci_hybrid_rejects(y_full: &[f64], data: &SmoothnessFlciHybridData, theta: f64) -> bool {
    let dbar = flci_dbar(data, theta);
    let vbar_y = dot(&data.vbar, y_full);
    vbar_y > dbar.0 || -vbar_y > dbar.1
}

fn flci_vlo_vup(
    data: &SmoothnessFlciHybridData,
    theta: f64,
    s_full: &[f64],
    sigma_gamma_full: &[f64],
) -> (f64, f64) {
    let dbar = flci_dbar(data, theta);
    let vbar_s = dot(&data.vbar, s_full);
    let vbar_c = dot(&data.vbar, sigma_gamma_full);
    let mut vlo = f64::NEG_INFINITY;
    let mut vup = f64::INFINITY;

    if vbar_c < -1e-12 {
        vlo = vlo.max((dbar.0 - vbar_s) / vbar_c);
    } else if vbar_c > 1e-12 {
        vup = vup.min((dbar.0 - vbar_s) / vbar_c);
    }

    let neg_vbar_c = -vbar_c;
    let neg_vbar_s = -vbar_s;
    if neg_vbar_c < -1e-12 {
        vlo = vlo.max((dbar.1 - neg_vbar_s) / neg_vbar_c);
    } else if neg_vbar_c > 1e-12 {
        vup = vup.min((dbar.1 - neg_vbar_s) / neg_vbar_c);
    }

    (vlo, vup)
}

fn fill_gamma_full(rows_for_arp: &[usize], gamma_arp: &[f64], full_len: usize, out: &mut Vec<f64>) {
    out.clear();
    out.resize(full_len, 0.0);
    for (&row_idx, &value) in rows_for_arp.iter().zip(gamma_arp.iter()) {
        out[row_idx] = value;
    }
}

fn fill_sigma_projection(
    sigma_full: &[Vec<f64>],
    gamma_full: &[f64],
    sigma_b2: f64,
    out: &mut Vec<f64>,
) {
    out.clear();
    out.resize(sigma_full.len(), 0.0);
    for (row_idx, sigma_row) in sigma_full.iter().enumerate() {
        out[row_idx] = dot(sigma_row, gamma_full) / sigma_b2;
    }
}

fn build_smoothness_flci_hybrid_data(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    hybrid_kappa: f64,
    constraint_matrix: &[Vec<f64>],
    constraint_bounds: &[f64],
    a_target: &[f64],
    frontier: Option<&FlciFrontier>,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<(SmoothnessFlciHybridData, (f64, f64)), EngineError> {
    let own;
    let frontier = if let Some(frontier) = frontier {
        frontier
    } else {
        own = FlciFrontier::new(
            input,
            post_weights,
            SmoothnessFlciConfig::default_for_production(),
            counter,
        )?;
        &own
    };
    let (optimal_vec, optimal_half_length) = frontier.shortest(m, 1.0 - hybrid_kappa)?;
    let center = dot(&optimal_vec, &input.betahat);
    let vbar = solve_vbar_projection(constraint_matrix, &optimal_vec)?;
    Ok((
        SmoothnessFlciHybridData {
            vbar_dot_d: dot(&vbar, constraint_bounds),
            vbar_dot_a_target: dot(&vbar, a_target),
            vbar,
            optimal_half_length,
        },
        (center - optimal_half_length, center + optimal_half_length),
    ))
}

/// The moments of a smoothness restriction for one functional, with the first
/// stage of the test and the grid it is inverted on.
struct SmoothnessInversion<'a> {
    system: &'a SmoothnessMomentSystem,
    /// `A beta - d`, its covariance and the coefficients of the functional, over
    /// every row of the restriction.
    y_full: Vec<f64>,
    sigma_full: Vec<Vec<f64>>,
    a_target_full: Vec<f64>,
    /// The rows the test uses.
    moments: Moments,
    target: TargetMoments,
    lf_cv: f64,
    flci_hybrid: Option<SmoothnessFlciHybridData>,
    grid: Vec<f64>,
    hybrid: SmoothnessHybrid,
    /// Size of the second stage, given that the first accepts.
    mod_size: f64,
}

impl<'a> SmoothnessInversion<'a> {
    fn new(
        input: &HonestEventStudyInput,
        post_weights: &[f64],
        m: f64,
        inference: InferenceConfig,
        config: SmoothnessConfidenceSetConfig,
        simulation: LeastFavorableSimulation,
        system: &'a SmoothnessMomentSystem,
        identified: Option<&HonestIdentifiedSet>,
        frontier: Option<&FlciFrontier>,
        counter: &crate::sensitivity::SolverCounter,
    ) -> Result<Self, EngineError> {
        let original = compute_original_confidence_set(input, post_weights, inference)?;
        let num_pre = input.num_pre_periods();
        let rows = &system.rows_for_arp;
        let a_post: Vec<Vec<f64>> = system
            .constraint_matrix
            .iter()
            .map(|row| row[num_pre..].to_vec())
            .collect();
        let transform = prepare_relative_magnitude_functional_transform(post_weights)?;
        let (a_target_full, _) = build_target_and_design_from_transform(&a_post, &transform);
        let mut y_full = Vec::with_capacity(system.constraint_matrix.len());
        mat_vec_mul_into(&system.constraint_matrix, &input.betahat, &mut y_full);
        for (y_value, d_value) in y_full.iter_mut().zip(&system.constraint_bounds) {
            *y_value -= d_value;
        }
        let sigma_full = sandwich_covariance(&system.constraint_matrix, &input.covariance);
        let moments = Moments::new(
            select_rows(&a_post, rows),
            rows.iter().map(|row| y_full[*row]).collect(),
            subset_square_matrix(&sigma_full, rows),
        );
        let target = moments.target(post_weights, &transform);
        let lf_cv = match config.hybrid {
            SmoothnessHybrid::LeastFavorable => moments
                .least_favorable_cvs(
                    std::slice::from_ref(&target),
                    config.hybrid_kappa,
                    &NormalDraws::new(moments.len(), simulation.draws, simulation.seed),
                )
                .pop()
                .ok_or(EngineError::Internal("a target without its critical value"))??,
            SmoothnessHybrid::Flci | SmoothnessHybrid::ArpOnly => f64::INFINITY,
        };
        let (flci_hybrid, (lower, upper)) = match config.hybrid {
            SmoothnessHybrid::Flci => {
                let (data, interval) = build_smoothness_flci_hybrid_data(
                    input,
                    post_weights,
                    m,
                    config.hybrid_kappa,
                    &system.constraint_matrix,
                    &system.constraint_bounds,
                    &a_target_full,
                    frontier,
                    counter,
                )?;
                (Some(data), interval)
            }
            SmoothnessHybrid::LeastFavorable | SmoothnessHybrid::ArpOnly => (
                None,
                grid_bounds_around_identified_set(
                    &original,
                    identified.ok_or(EngineError::Internal("a missing identified set"))?,
                ),
            ),
        };
        let alpha = 1.0 - inference.confidence_level;
        Ok(Self {
            system,
            y_full,
            sigma_full,
            a_target_full,
            moments,
            target,
            lf_cv,
            flci_hybrid,
            grid: linear_grid(lower, upper, config.grid_points),
            hybrid: config.hybrid,
            mod_size: match config.hybrid {
                SmoothnessHybrid::ArpOnly => alpha,
                SmoothnessHybrid::LeastFavorable | SmoothnessHybrid::Flci => {
                    (alpha - config.hybrid_kappa) / (1.0 - config.hybrid_kappa)
                }
            },
        })
    }

    fn test(&self) -> Result<SmoothnessTest<'_>, EngineError> {
        let rows = self.y_full.len();
        Ok(SmoothnessTest {
            inversion: self,
            program: self.moments.program(&self.target)?,
            shifted_y_full: vec![0.0; rows],
            gamma: Vec::with_capacity(self.moments.len()),
            gamma_full: Vec::with_capacity(rows),
            sigma_gamma_full: Vec::with_capacity(rows),
            s_full: Vec::with_capacity(rows),
        })
    }

    fn interval(
        &self,
        accepted: Option<AcceptedGridRange>,
    ) -> Result<HonestConditionalConfidenceSet, EngineError> {
        let range = accepted.ok_or(EngineError::NoAcceptedValues)?;
        Ok(HonestConditionalConfidenceSet {
            lb: self.grid[range.lower_idx],
            ub: self.grid[range.upper_idx],
        })
    }
}

struct SmoothnessTest<'a> {
    inversion: &'a SmoothnessInversion<'a>,
    program: MomentProgram<'a>,
    shifted_y_full: Vec<f64>,
    gamma: Vec<f64>,
    gamma_full: Vec<f64>,
    sigma_gamma_full: Vec<f64>,
    s_full: Vec<f64>,
}

impl SmoothnessTest<'_> {
    fn accepts(
        &mut self,
        theta: f64,
        counter: &crate::sensitivity::SolverCounter,
    ) -> Result<bool, EngineError> {
        self.rejects(theta, counter).map(|rejected| !rejected)
    }

    fn rejects(
        &mut self,
        theta: f64,
        counter: &crate::sensitivity::SolverCounter,
    ) -> Result<bool, EngineError> {
        let inversion = self.inversion;
        // A value whose program does not solve is not accepted.
        let Ok(eta) = self.program.solve(theta) else {
            return Ok(true);
        };
        let flci_hybrid = match inversion.hybrid {
            SmoothnessHybrid::Flci => {
                let data = inversion.flci_hybrid.as_ref().ok_or(EngineError::Internal(
                    "missing smoothness fixed-length interval hybrid data",
                ))?;
                for ((out, y), a) in self
                    .shifted_y_full
                    .iter_mut()
                    .zip(&inversion.y_full)
                    .zip(&inversion.a_target_full)
                {
                    *out = y - a * theta;
                }
                if flci_hybrid_rejects(&self.shifted_y_full, data, theta) {
                    return Ok(true);
                }
                Some(data)
            }
            SmoothnessHybrid::LeastFavorable if eta > inversion.lf_cv => return Ok(true),
            SmoothnessHybrid::LeastFavorable | SmoothnessHybrid::ArpOnly => None,
        };
        let Some(region) = self.program.acceptance_region(counter)? else {
            return Ok(eta > 0.0);
        };
        let (vlo, vup) = match flci_hybrid {
            Some(data) => {
                let (flci_vlo, flci_vup) = self.flci_bounds(data, theta, region.sigma_b);
                (region.vlo.max(flci_vlo), region.vup.min(flci_vup))
            }
            // The critical value is infinite without the least-favorable first
            // stage.
            None => (region.vlo, region.vup.min(inversion.lf_cv)),
        };
        let (zlo, zup) = (vlo / region.sigma_b, vup / region.sigma_b);
        if !(zlo <= region.maxstat && region.maxstat <= zup) {
            return Ok(false);
        }
        let cval = truncated_normal_quantile(1.0 - inversion.mod_size, zlo, zup)?;
        Ok(region.maxstat > cval.max(0.0))
    }

    /// The values of the statistic at which the fixed-length interval accepts,
    /// at the last solve.
    fn flci_bounds(
        &mut self,
        data: &SmoothnessFlciHybridData,
        theta: f64,
        sigma_b: f64,
    ) -> (f64, f64) {
        let inversion = self.inversion;
        let y_full = &self.shifted_y_full;
        self.program.multipliers_into(&mut self.gamma);
        fill_gamma_full(
            &inversion.system.rows_for_arp,
            &self.gamma,
            y_full.len(),
            &mut self.gamma_full,
        );
        fill_sigma_projection(
            &inversion.sigma_full,
            &self.gamma_full,
            sigma_b * sigma_b,
            &mut self.sigma_gamma_full,
        );
        let gamma_y = dot(&self.gamma_full, y_full);
        self.s_full.clear();
        self.s_full.resize(y_full.len(), 0.0);
        let (s_full, sigma_gamma_full) = (&mut self.s_full, &self.sigma_gamma_full);
        // Under the CPU's instruction set, where `mul_add` is one fused
        // instruction rather than a call into the C library.
        epistat_kernels::run(
            epistat_kernels::level(),
            #[inline(always)]
            || {
                for ((out, &sigma_gamma), &y) in s_full.iter_mut().zip(sigma_gamma_full).zip(y_full)
                {
                    *out = sigma_gamma.mul_add(-gamma_y, y);
                }
            },
        );
        flci_vlo_vup(data, theta, &self.s_full, &self.sigma_gamma_full)
    }
}

fn compute_honest_linear_sensitivity_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    inequalities: &[Vec<f64>],
    d_vec: &[f64],
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    let num_pre = input.num_pre_periods();
    let num_post = input.num_post_periods();
    let objective = {
        let mut out = vec![0.0; num_pre + num_post];
        out[num_pre..].copy_from_slice(post_weights);
        out
    };
    let equalities = create_pre_period_equality_matrix(num_pre, num_post);
    let mut rhs = d_vec.to_vec();
    rhs.extend_from_slice(&input.betahat[..num_pre]);
    let quadratic = CscMatrix::<f64>::zeros((num_pre + num_post, num_pre + num_post));
    let mut workspace =
        SmoothnessLpWorkspace::new(&quadratic, inequalities, &equalities, &rhs, &objective)?;
    let max_q: Vec<f64> = objective.iter().map(|value| -*value).collect();
    let max_delta = workspace.smoothness_solve_with_q(&max_q, counter)?;
    let min_delta = workspace.smoothness_solve_with_q(&objective, counter)?;
    let estimate = dot(post_weights, &input.betahat[num_pre..]);
    match (max_delta, min_delta) {
        (Some(maximum), Some(minimum)) => Ok(HonestIdentifiedSet {
            lb: estimate - maximum,
            ub: estimate - minimum,
        }),
        _ => Ok(HonestIdentifiedSet {
            lb: f64::NAN,
            ub: f64::NAN,
        }),
    }
}

/// Whether the grid of the test is laid around the identified set. With the
/// fixed-length first stage it covers the fixed-length interval.
const fn reads_identified_set(config: SmoothnessConfidenceSetConfig) -> bool {
    !matches!(config.hybrid, SmoothnessHybrid::Flci)
}

fn compute_honest_linear_sensitivity_conditional_cs(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    inference: InferenceConfig,
    config: SmoothnessConfidenceSetConfig,
    simulation: LeastFavorableSimulation,
    moments: &SmoothnessMomentSystem,
    identified: Option<&HonestIdentifiedSet>,
    frontier: Option<&FlciFrontier>,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    let inversion = SmoothnessInversion::new(
        input,
        post_weights,
        m,
        inference,
        config,
        simulation,
        moments,
        identified,
        frontier,
        counter,
    )?;
    let mut test = inversion.test()?;
    inversion.interval(compute_outermost_accepted_range(
        &inversion.grid,
        |theta| test.accepts(theta, counter),
    )?)
}

#[cfg(test)]
pub(in crate::sensitivity) fn compute_honest_linear_sensitivity_conditional_cs_full_grid(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    inference: InferenceConfig,
    config: SmoothnessConfidenceSetConfig,
    simulation: LeastFavorableSimulation,
    moments: &SmoothnessMomentSystem,
    identified: Option<&HonestIdentifiedSet>,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    let counter = crate::sensitivity::SolverCounter::new();
    let inversion = SmoothnessInversion::new(
        input,
        post_weights,
        m,
        inference,
        config,
        simulation,
        moments,
        identified,
        None,
        &counter,
    )?;
    let mut test = inversion.test()?;
    inversion.interval(compute_accepted_grid_range_full_grid(
        &inversion.grid,
        |theta| test.accepts(theta, &counter),
    )?)
}

/// Compute the exact identified set under the smoothness restriction
/// $\Delta^{SD}(M)$.
///
/// The set is the range of
/// $l^\top (\hat\beta_{\text{post}} - \delta_{\text{post}})$ over the
/// violation paths whose pre-period part equals the pre-period coefficients
/// and whose second differences, with $\delta_0 = 0$, are at most $M$ in
/// absolute value. When a second difference of the pre-period coefficients
/// and the reference period's 0 exceeds $M$ in absolute value no path
/// qualifies, the set is empty and both bounds are NaN.
/// `HonestDiD`'s `.compute_IDset_DeltaSD` returns the point estimate there,
/// with a warning that its solver found no optimum.
///
/// # Errors
/// Returns an error if the event-study input or post weights are invalid, or
/// if the underlying linear identified-set solve fails.
#[cfg(test)]
pub fn compute_smoothness_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_smoothness_identified_set_counted(
        input,
        post_weights,
        m,
        &crate::sensitivity::SolverCounter::new(),
    )
}

pub(in crate::sensitivity) fn compute_smoothness_identified_set_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    input.validate()?;
    if post_weights.len() != input.num_post_periods() {
        return Err(EngineError::length(
            "target weights",
            input.num_post_periods(),
            post_weights.len(),
        ));
    }
    let num_pre = input.num_pre_periods();
    compute_honest_linear_sensitivity_identified_set(
        input,
        post_weights,
        &build_smoothness_constraint_matrix(num_pre, input.num_post_periods(), false),
        &build_smoothness_constraint_bounds(num_pre, input.num_post_periods(), m, false),
        counter,
    )
}

/// Compute a $\Delta^{SD}(M)$ conditional confidence set using the default
/// conditional-FLCI hybrid path.
///
/// # Errors
/// Returns an error if `input` is inconsistent, `post_weights` is invalid, or the
/// underlying conditional solve fails.
#[cfg(test)]
pub fn compute_smoothness_confidence_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    inference: InferenceConfig,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    compute_smoothness_confidence_set_counted(
        input,
        post_weights,
        m,
        inference,
        &crate::sensitivity::SolverCounter::new(),
    )
}

#[cfg(test)]
pub(in crate::sensitivity) fn compute_smoothness_confidence_set_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    inference: InferenceConfig,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    compute_smoothness_confidence_set_with_config_counted(
        input,
        post_weights,
        m,
        inference,
        SmoothnessConfidenceSetConfig::from_inference(inference),
        crate::sensitivity::LeastFavorableSimulation::new(1_000, 0),
        None,
        counter,
    )
}

/// Compute a $\Delta^{SD}(M)$ conditional confidence set with an explicit hybrid
/// configuration.
///
/// # Errors
/// Returns an error if `input` is inconsistent, `post_weights` is invalid, or the
/// underlying conditional solve fails.
#[cfg(test)]
pub(crate) fn compute_smoothness_confidence_set_with_config(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    inference: InferenceConfig,
    config: SmoothnessConfidenceSetConfig,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    compute_smoothness_confidence_set_with_config_counted(
        input,
        post_weights,
        m,
        inference,
        config,
        crate::sensitivity::LeastFavorableSimulation::new(1_000, 0),
        None,
        &crate::sensitivity::SolverCounter::new(),
    )
}

/// Compute a $\Delta^{SD}(M)$ conditional confidence set with an explicit hybrid
/// configuration and explicit least-favorable simulation settings.
///
/// # Errors
/// Returns an error if the inputs or `simulation` are invalid, or the
/// underlying conditional solve fails.
#[cfg(test)]
pub(crate) fn compute_smoothness_confidence_set_with_simulation(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    inference: InferenceConfig,
    config: SmoothnessConfidenceSetConfig,
    simulation: LeastFavorableSimulation,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    simulation.validate()?;
    compute_smoothness_confidence_set_with_config_counted(
        input,
        post_weights,
        m,
        inference,
        config,
        simulation,
        None,
        &crate::sensitivity::SolverCounter::new(),
    )
}

pub(in crate::sensitivity) fn compute_smoothness_confidence_set_with_config_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    inference: InferenceConfig,
    config: SmoothnessConfidenceSetConfig,
    simulation: LeastFavorableSimulation,
    frontier: Option<&FlciFrontier>,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    input.validate()?;
    if !m.is_finite() || m < 0.0 {
        return Err(EngineError::domain("M", m, "finite and non-negative"));
    }
    if post_weights.len() != input.num_post_periods() {
        return Err(EngineError::length(
            "target weights",
            input.num_post_periods(),
            post_weights.len(),
        ));
    }
    EngineError::check_finite("target weights", post_weights)?;
    if post_weights.iter().all(|weight| weight.abs() <= 1e-12) {
        return Err(EngineError::all_zero("target weights"));
    }
    config.validate(inference)?;

    let identified = reads_identified_set(config)
        .then(|| compute_smoothness_identified_set_counted(input, post_weights, m, counter))
        .transpose()?;

    let num_pre = input.num_pre_periods();
    let moments = build_smoothness_moment_system(
        num_pre,
        input.num_post_periods(),
        m,
        config.post_period_moments_only,
    );
    compute_honest_linear_sensitivity_conditional_cs(
        input,
        post_weights,
        m,
        inference,
        config,
        simulation,
        &moments,
        identified.as_ref(),
        frontier,
        counter,
    )
}

/// Compute the exact identified set under the sign-restricted smoothness class.
///
/// Both bounds are NaN when the set is empty, as in
/// [`compute_smoothness_identified_set`].
///
/// # Errors
/// Returns an error if the event-study input or post weights are invalid, or
/// if the underlying linear identified-set solve fails.
#[cfg(test)]
pub fn compute_signed_smoothness_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    bias_direction: HonestBiasDirection,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_signed_smoothness_identified_set_counted(
        input,
        post_weights,
        m,
        bias_direction,
        &crate::sensitivity::SolverCounter::new(),
    )
}

pub(in crate::sensitivity) fn compute_signed_smoothness_identified_set_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    bias_direction: HonestBiasDirection,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    input.validate()?;
    if !m.is_finite() || m < 0.0 {
        return Err(EngineError::domain("M", m, "finite and non-negative"));
    }
    if post_weights.len() != input.num_post_periods() {
        return Err(EngineError::length(
            "target weights",
            input.num_post_periods(),
            post_weights.len(),
        ));
    }
    let num_pre = input.num_pre_periods();
    let moments = build_signed_smoothness_moment_system(
        num_pre,
        input.num_post_periods(),
        m,
        bias_direction,
        false,
    );
    compute_honest_linear_sensitivity_identified_set(
        input,
        post_weights,
        &moments.constraint_matrix,
        &moments.constraint_bounds,
        counter,
    )
}

pub(in crate::sensitivity) fn compute_signed_smoothness_confidence_set_with_config_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    bias_direction: HonestBiasDirection,
    inference: InferenceConfig,
    config: SmoothnessConfidenceSetConfig,
    simulation: LeastFavorableSimulation,
    frontier: Option<&FlciFrontier>,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    input.validate()?;
    if !m.is_finite() || m < 0.0 {
        return Err(EngineError::domain("M", m, "finite and non-negative"));
    }
    if post_weights.len() != input.num_post_periods() {
        return Err(EngineError::length(
            "target weights",
            input.num_post_periods(),
            post_weights.len(),
        ));
    }
    EngineError::check_finite("target weights", post_weights)?;
    if post_weights.iter().all(|weight| weight.abs() <= 1e-12) {
        return Err(EngineError::all_zero("target weights"));
    }
    config.validate(inference)?;
    let identified = reads_identified_set(config)
        .then(|| {
            compute_signed_smoothness_identified_set_counted(
                input,
                post_weights,
                m,
                bias_direction,
                counter,
            )
        })
        .transpose()?;
    let moments = build_signed_smoothness_moment_system(
        input.num_pre_periods(),
        input.num_post_periods(),
        m,
        bias_direction,
        config.post_period_moments_only,
    );
    compute_honest_linear_sensitivity_conditional_cs(
        input,
        post_weights,
        m,
        inference,
        config,
        simulation,
        &moments,
        identified.as_ref(),
        frontier,
        counter,
    )
}

/// Compute the exact identified set under the monotone smoothness class.
///
/// Both bounds are NaN when the set is empty, which also happens when the
/// pre-period coefficients are not monotone in the given direction.
///
/// # Errors
/// Returns an error if the event-study input or post weights are invalid, or
/// if the underlying linear identified-set solve fails.
#[cfg(test)]
pub fn compute_monotone_smoothness_identified_set(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    monotonicity_direction: HonestMonotonicityDirection,
) -> Result<HonestIdentifiedSet, EngineError> {
    compute_monotone_smoothness_identified_set_counted(
        input,
        post_weights,
        m,
        monotonicity_direction,
        &crate::sensitivity::SolverCounter::new(),
    )
}

pub(in crate::sensitivity) fn compute_monotone_smoothness_identified_set_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    monotonicity_direction: HonestMonotonicityDirection,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestIdentifiedSet, EngineError> {
    input.validate()?;
    if !m.is_finite() || m < 0.0 {
        return Err(EngineError::domain("M", m, "finite and non-negative"));
    }
    if post_weights.len() != input.num_post_periods() {
        return Err(EngineError::length(
            "target weights",
            input.num_post_periods(),
            post_weights.len(),
        ));
    }
    let num_pre = input.num_pre_periods();
    let moments = build_monotone_smoothness_moment_system(
        num_pre,
        input.num_post_periods(),
        m,
        monotonicity_direction,
        false,
    );
    compute_honest_linear_sensitivity_identified_set(
        input,
        post_weights,
        &moments.constraint_matrix,
        &moments.constraint_bounds,
        counter,
    )
}

pub(in crate::sensitivity) fn compute_monotone_smoothness_confidence_set_with_config_counted(
    input: &HonestEventStudyInput,
    post_weights: &[f64],
    m: f64,
    monotonicity_direction: HonestMonotonicityDirection,
    inference: InferenceConfig,
    config: SmoothnessConfidenceSetConfig,
    simulation: LeastFavorableSimulation,
    frontier: Option<&FlciFrontier>,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<HonestConditionalConfidenceSet, EngineError> {
    input.validate()?;
    if !m.is_finite() || m < 0.0 {
        return Err(EngineError::domain("M", m, "finite and non-negative"));
    }
    if post_weights.len() != input.num_post_periods() {
        return Err(EngineError::length(
            "target weights",
            input.num_post_periods(),
            post_weights.len(),
        ));
    }
    EngineError::check_finite("target weights", post_weights)?;
    if post_weights.iter().all(|weight| weight.abs() <= 1e-12) {
        return Err(EngineError::all_zero("target weights"));
    }
    config.validate(inference)?;
    let identified = reads_identified_set(config)
        .then(|| {
            compute_monotone_smoothness_identified_set_counted(
                input,
                post_weights,
                m,
                monotonicity_direction,
                counter,
            )
        })
        .transpose()?;
    let moments = build_monotone_smoothness_moment_system(
        input.num_pre_periods(),
        input.num_post_periods(),
        m,
        monotonicity_direction,
        config.post_period_moments_only,
    );
    compute_honest_linear_sensitivity_conditional_cs(
        input,
        post_weights,
        m,
        inference,
        config,
        simulation,
        &moments,
        identified.as_ref(),
        frontier,
        counter,
    )
}
