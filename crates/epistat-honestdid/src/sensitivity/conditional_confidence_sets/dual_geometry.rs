//! Dual geometry for `HonestDiD` conditional confidence sets.
//!
//! This module implements the step after the ARP program has been solved: from
//! its nonnegative multipliers it computes the truncated-normal acceptance region
//! of the conditional `HonestDiD` test.

use crate::sensitivity::EngineError;
use clarabel::algebra::CscMatrix;
use clarabel::solver::SupportedConeT;

use super::super::conic;
use super::super::linear_algebra::{build_clarabel_matrix, dot};

pub(in crate::sensitivity) use super::dense_workspaces::DualMaxLpWorkspace;

pub(super) const DUAL_FEASIBILITY_TOL: f64 = 1e-6;
const DUAL_BOUNDARY_TOL: f64 = 1e-4;

pub(in crate::sensitivity) struct DualAcceptanceRegion {
    pub(in crate::sensitivity) sigma_b: f64,
    pub(in crate::sensitivity) maxstat: f64,
    pub(in crate::sensitivity) vlo: f64,
    pub(in crate::sensitivity) vup: f64,
}

pub(in crate::sensitivity) fn dual_acceptance_region(
    y_arp: &[f64],
    sigma_arp: &[Vec<f64>],
    eta_star: f64,
    gamma_tilde: &[f64],
    dual_workspace: &mut DualMaxLpWorkspace,
    sigma_gamma_scratch: &mut Vec<f64>,
    s_t_scratch: &mut Vec<f64>,
    counter: &crate::sensitivity::SolverCounter,
) -> Result<Option<DualAcceptanceRegion>, EngineError> {
    sigma_gamma_scratch.resize(y_arp.len(), 0.0);
    for (row_idx, sigma_row) in sigma_arp.iter().enumerate() {
        sigma_gamma_scratch[row_idx] = dot(sigma_row, gamma_tilde);
    }
    let sigma_b2 = dot(gamma_tilde, sigma_gamma_scratch);
    if sigma_b2.abs() < f64::EPSILON {
        return Ok(None);
    }
    if sigma_b2 < 0.0 {
        return Err(EngineError::Degenerate(
            "a negative variance in the dual of the conditional test",
        ));
    }
    let sigma_b = sigma_b2.sqrt();
    let maxstat = eta_star / sigma_b;
    s_t_scratch.resize(y_arp.len(), 0.0);
    let gamma_y = dot(gamma_tilde, y_arp);
    for (idx, out) in s_t_scratch.iter_mut().enumerate() {
        *out = y_arp[idx] - sigma_gamma_scratch[idx] * gamma_y / sigma_b2;
    }
    let (vlo, vup) = dual_bounds(eta_star, sigma_b, |c| {
        let optimum =
            dual_workspace.solve_for_c(s_t_scratch, sigma_gamma_scratch, sigma_b2, c, counter)?;
        Ok((c - optimum).abs() <= DUAL_FEASIBILITY_TOL)
    })?;
    Ok(Some(DualAcceptanceRegion {
        sigma_b,
        maxstat,
        vlo,
        vup,
    }))
}

/// The ends of the `c` around `eta` at which `is_solution` holds, each by
/// bisection to `1e-4`, infinite when it holds 20 standard deviations and 100
/// units away.
pub(super) fn dual_bounds(
    eta: f64,
    sigma_b: f64,
    mut is_solution: impl FnMut(f64) -> Result<bool, EngineError>,
) -> Result<(f64, f64), EngineError> {
    let low_initial = (-100.0_f64).min(20.0f64.mul_add(-sigma_b, eta));
    let high_initial = 100.0f64.max(20.0f64.mul_add(sigma_b, eta));
    if !is_solution(eta)? {
        return Ok((eta, f64::INFINITY));
    }
    let vup = if is_solution(high_initial)? {
        f64::INFINITY
    } else {
        bisect_dual_boundary(high_initial, eta, true, &mut is_solution)?
    };
    let vlo = if is_solution(low_initial)? {
        f64::NEG_INFINITY
    } else {
        bisect_dual_boundary(eta, low_initial, false, &mut is_solution)?
    };
    Ok((vlo, vup))
}

fn bisect_dual_boundary(
    mut high: f64,
    mut low: f64,
    low_is_solution: bool,
    is_solution: &mut impl FnMut(f64) -> Result<bool, EngineError>,
) -> Result<f64, EngineError> {
    for _ in 0..10_000 {
        if (high - low).abs() <= DUAL_BOUNDARY_TOL {
            break;
        }
        let mid = f64::midpoint(high, low);
        if is_solution(mid)? == low_is_solution {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(f64::midpoint(high, low))
}

pub(super) fn solve_dual_max_with_clarabel_fallback(
    w_t: &[Vec<f64>],
    f: &[f64],
    counter: &crate::sensitivity::SolverCounter,
) -> Result<f64, EngineError> {
    let dim = w_t.len();
    let width = w_t.first().map_or(0, Vec::len);
    let inequalities: Vec<Vec<f64>> = (0..dim)
        .map(|idx| {
            let mut row = vec![0.0; dim];
            row[idx] = -1.0;
            row
        })
        .collect();
    let mut equalities = Vec::with_capacity(width);
    for col_idx in 0..width {
        equalities.push(w_t.iter().map(|row| row[col_idx]).collect());
    }
    let constraint_matrix = build_clarabel_matrix(&inequalities, &equalities);
    let mut rhs = vec![0.0; dim];
    rhs.push(1.0);
    rhs.extend(std::iter::repeat_n(0.0, width.saturating_sub(1)));
    let cones = vec![
        SupportedConeT::NonnegativeConeT(dim),
        SupportedConeT::ZeroConeT(width),
    ];
    let quadratic = CscMatrix::<f64>::zeros((dim, dim));
    let q = f.iter().map(|value| -*value).collect::<Vec<_>>();
    conic::solve(
        "HonestDiD dual max LP",
        &quadratic,
        &q,
        &constraint_matrix,
        &rhs,
        &cones,
        counter,
    )?
    .map(|solution| dot(&solution, f))
    .ok_or(EngineError::Solver {
        program: "dual of the conditional test",
        status: crate::SolverStatus::Infeasible,
    })
}
