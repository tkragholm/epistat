use crate::sensitivity::EngineError;
use clarabel::algebra::CscMatrix;
use clarabel::solver::SupportedConeT;

use super::super::linear_algebra::{build_clarabel_matrix, invert_square_matrix};
use super::RelativeMagnitudeFamily;

pub(in crate::sensitivity) struct RelativeMagnitudePreparedBranch {
    pub(in crate::sensitivity) rows_for_arp: Vec<usize>,
    pub(in crate::sensitivity) constraint_rows: Vec<Vec<f64>>,
    pub(in crate::sensitivity) solver_matrix: CscMatrix<f64>,
    pub(in crate::sensitivity) cones: Vec<SupportedConeT<f64>>,
    /// Index of the branch's moments among the distinct ones. At $\bar M = 0$ the
    /// rows with post-period coefficients do not depend on the pre-period step
    /// the branch names, so every branch has the same moments.
    pub(in crate::sensitivity) moments: usize,
}

pub(in crate::sensitivity) fn basis_post_weights(
    num_post_periods: usize,
    post_idx: usize,
) -> Vec<f64> {
    let mut post_weights = vec![0.0; num_post_periods];
    post_weights[post_idx] = 1.0;
    post_weights
}

pub(in crate::sensitivity) fn prepare_relative_magnitude_branches(
    family: RelativeMagnitudeFamily,
    num_pre: usize,
    num_post: usize,
    mbar: f64,
) -> Result<Vec<RelativeMagnitudePreparedBranch>, EngineError> {
    let equality_matrix = create_pre_period_equality_matrix(num_pre, num_post);
    let mut branches: Vec<RelativeMagnitudePreparedBranch> = Vec::new();
    for s in family.min_s(num_pre)?..=0 {
        for max_positive in [true, false] {
            let constraint_rows =
                family.build_constraint_matrix(num_pre, num_post, mbar, s, max_positive)?;
            let rows_for_arp = find_post_period_constraint_rows(&constraint_rows, num_pre);
            let same_moments = |branch: &&RelativeMagnitudePreparedBranch| {
                let rows = rows_for_arp.iter().map(|row| &constraint_rows[*row]);
                rows.eq(branch
                    .rows_for_arp
                    .iter()
                    .map(|row| &branch.constraint_rows[*row]))
            };
            let moments = branches.iter().find(same_moments).map_or_else(
                || {
                    branches
                        .iter()
                        .map(|branch| branch.moments + 1)
                        .max()
                        .unwrap_or(0)
                },
                |branch| branch.moments,
            );
            let solver_matrix = build_clarabel_matrix(&constraint_rows, &equality_matrix);
            let cones = vec![
                SupportedConeT::NonnegativeConeT(constraint_rows.len()),
                SupportedConeT::ZeroConeT(num_pre),
            ];
            branches.push(RelativeMagnitudePreparedBranch {
                rows_for_arp,
                constraint_rows,
                solver_matrix,
                cones,
                moments,
            });
        }
    }
    Ok(branches)
}

pub(in crate::sensitivity) fn basis_vector_index(post_weights: &[f64]) -> Option<usize> {
    let mut index = None;
    for (idx, value) in post_weights.iter().copied().enumerate() {
        if !value.is_finite() {
            return None;
        }
        if value.abs() <= 1e-12 {
            continue;
        }
        if (value - 1.0).abs() > 1e-12 || index.is_some() {
            return None;
        }
        index = Some(idx);
    }
    index
}

pub(in crate::sensitivity) fn construct_gamma(
    post_weights: &[f64],
) -> Result<Vec<Vec<f64>>, EngineError> {
    let bar_t = post_weights.len();
    let mut gamma = Vec::with_capacity(bar_t);
    let Some(pivot_idx) = post_weights.iter().position(|weight| weight.abs() > 1e-12) else {
        return Err(EngineError::all_zero("target weights"));
    };
    gamma.push(post_weights.to_vec());
    for basis_idx in 0..bar_t {
        if basis_idx == pivot_idx {
            continue;
        }
        let mut row = vec![0.0; bar_t];
        row[basis_idx] = 1.0;
        gamma.push(row);
    }
    Ok(gamma)
}

pub(in crate::sensitivity) enum RelativeMagnitudePreparedFunctionalTransform {
    Basis { target_idx: usize },
    General { gamma_inverse: Vec<Vec<f64>> },
}

pub(in crate::sensitivity) fn prepare_relative_magnitude_functional_transform(
    post_weights: &[f64],
) -> Result<RelativeMagnitudePreparedFunctionalTransform, EngineError> {
    if let Some(target_idx) = basis_vector_index(post_weights) {
        Ok(RelativeMagnitudePreparedFunctionalTransform::Basis { target_idx })
    } else {
        let gamma = construct_gamma(post_weights)?;
        let gamma_inverse = invert_square_matrix(&gamma)?;
        Ok(RelativeMagnitudePreparedFunctionalTransform::General { gamma_inverse })
    }
}

pub(super) fn find_post_period_constraint_rows(
    a_matrix: &[Vec<f64>],
    num_pre: usize,
) -> Vec<usize> {
    a_matrix
        .iter()
        .enumerate()
        .filter_map(|(row_idx, row)| {
            row[num_pre..]
                .iter()
                .any(|value| value.abs() > 1e-12)
                .then_some(row_idx)
        })
        .collect()
}

pub(super) fn relative_magnitude_objective(
    num_pre: usize,
    num_post: usize,
    post_weights: &[f64],
) -> Vec<f64> {
    let mut objective = vec![0.0; num_pre];
    objective.extend_from_slice(&post_weights[..num_post]);
    objective
}

pub(super) fn create_pre_period_equality_matrix(num_pre: usize, num_post: usize) -> Vec<Vec<f64>> {
    (0..num_pre)
        .map(|row_idx| {
            let mut row = vec![0.0; num_pre + num_post];
            row[row_idx] = 1.0;
            row
        })
        .collect()
}

pub(super) fn build_relative_magnitude_constraint_matrix(
    num_pre: usize,
    num_post: usize,
    mbar: f64,
    s: isize,
    max_positive: bool,
) -> Result<Vec<Vec<f64>>, EngineError> {
    let total_periods = num_pre + num_post;
    let full_cols = total_periods + 1;
    let mut a_tilde = vec![vec![0.0; full_cols]; total_periods];
    for (row_idx, row) in a_tilde.iter_mut().enumerate() {
        row[row_idx] = -1.0;
        row[row_idx + 1] = 1.0;
    }

    let start = isize::try_from(num_pre)
        .map_err(|_| EngineError::Internal("more periods than an isize holds"))?
        + s
        - 1;
    if start < 0
        || start + 1
            >= isize::try_from(full_cols)
                .map_err(|_| EngineError::Internal("more periods than an isize holds"))?
    {
        return Err(EngineError::Internal("a branch index outside the periods"));
    }
    let start = usize::try_from(start)
        .map_err(|_| EngineError::Internal("a branch index outside the periods"))?;
    let mut v_max = vec![0.0; full_cols];
    v_max[start] = -1.0;
    v_max[start + 1] = 1.0;
    if !max_positive {
        for value in &mut v_max {
            *value = -*value;
        }
    }

    let mut a_ub = Vec::with_capacity(total_periods);
    for _ in 0..num_pre {
        a_ub.push(v_max.clone());
    }
    for _ in 0..num_post {
        a_ub.push(v_max.iter().map(|value| mbar * value).collect());
    }

    let mut constraints = Vec::with_capacity(total_periods * 2);
    for (tilde_row, ub_row) in a_tilde.iter().zip(&a_ub) {
        constraints.push(
            tilde_row
                .iter()
                .zip(ub_row)
                .map(|(left, right)| left - right)
                .collect::<Vec<_>>(),
        );
        constraints.push(
            tilde_row
                .iter()
                .zip(ub_row)
                .map(|(left, right)| -left - right)
                .collect::<Vec<_>>(),
        );
    }

    let zero_col = num_pre;
    let mut dropped = Vec::new();
    for row in constraints {
        let mut compact = Vec::with_capacity(total_periods);
        for (col_idx, value) in row.into_iter().enumerate() {
            if col_idx != zero_col {
                compact.push(value);
            }
        }
        if compact.iter().any(|value| value.abs() > 1e-10) {
            dropped.push(compact);
        }
    }
    Ok(dropped)
}

pub(in crate::sensitivity) fn build_target_and_design_from_transform(
    a_post: &[Vec<f64>],
    transform: &RelativeMagnitudePreparedFunctionalTransform,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    match transform {
        RelativeMagnitudePreparedFunctionalTransform::Basis { target_idx } => {
            let mut x_matrix = Vec::with_capacity(a_post.len());
            let mut a_target = Vec::with_capacity(a_post.len());
            for row in a_post {
                a_target.push(row[*target_idx]);
                let mut reduced = Vec::with_capacity(a_post[0].len().saturating_sub(1));
                reduced.extend_from_slice(&row[..*target_idx]);
                reduced.extend_from_slice(&row[*target_idx + 1..]);
                x_matrix.push(reduced);
            }
            (a_target, x_matrix)
        }
        RelativeMagnitudePreparedFunctionalTransform::General { gamma_inverse } => {
            let projected = multiply_rows_by_square_matrix(a_post, gamma_inverse);
            let a_target: Vec<f64> = projected.iter().map(|row| row[0]).collect();
            let x_matrix: Vec<Vec<f64>> = projected.iter().map(|row| row[1..].to_vec()).collect();
            (a_target, x_matrix)
        }
    }
}

fn multiply_rows_by_square_matrix(
    left_rows: &[Vec<f64>],
    right_square: &[Vec<f64>],
) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; right_square[0].len()]; left_rows.len()];
    for (row_idx, left_row) in left_rows.iter().enumerate() {
        for (shared_idx, left_value) in left_row.iter().copied().enumerate() {
            if left_value.abs() <= 1e-12 {
                continue;
            }
            for (col_idx, right_value) in right_square[shared_idx].iter().copied().enumerate() {
                out[row_idx][col_idx] = left_value.mul_add(right_value, out[row_idx][col_idx]);
            }
        }
    }
    out
}
