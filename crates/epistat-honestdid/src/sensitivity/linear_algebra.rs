use crate::sensitivity::EngineError;
use clarabel::algebra::CscMatrix;
use epistat_linalg::{
    Accum, Mat, MatMut, MatRef, Par, Regularisation, cholesky_factor, matmul, solve,
};
use epistat_stats::dist::normal;
use epistat_stats::sum::{compensated, lanes};

use crate::util::usize_to_f64;

pub(super) fn linear_grid(lb: f64, ub: f64, points: usize) -> Vec<f64> {
    if points <= 1 {
        return vec![lb];
    }
    let denom = usize_to_f64(points.saturating_sub(1));
    (0..points)
        .map(|idx| (ub - lb).mul_add(usize_to_f64(idx) / denom, lb))
        .collect()
}

pub(super) fn select_rows(matrix: &[Vec<f64>], rows: &[usize]) -> Vec<Vec<f64>> {
    rows.iter().map(|idx| matrix[*idx].clone()).collect()
}

pub(super) fn subset_square_matrix(matrix: &[Vec<f64>], rows: &[usize]) -> Vec<Vec<f64>> {
    rows.iter()
        .map(|row_idx| {
            rows.iter()
                .map(|col_idx| matrix[*row_idx][*col_idx])
                .collect()
        })
        .collect()
}

pub(super) fn diag_sqrt(matrix: &[Vec<f64>]) -> Vec<f64> {
    (0..matrix.len())
        .map(|idx| matrix[idx][idx].max(0.0).sqrt())
        .collect()
}

pub(super) fn drop_zero_columns(matrix: &[Vec<f64>], tol: f64) -> Vec<Vec<f64>> {
    if matrix.is_empty() {
        return Vec::new();
    }
    let keep: Vec<bool> = (0..matrix[0].len())
        .map(|col_idx| matrix.iter().any(|row| row[col_idx].abs() > tol))
        .collect();
    matrix
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .filter_map(|(col_idx, value)| keep[col_idx].then_some(*value))
                .collect()
        })
        .collect()
}

pub(super) fn cholesky_lower(matrix: &[Vec<f64>]) -> Result<Mat<f64>, EngineError> {
    if matrix.iter().any(|row| row.len() != matrix.len()) {
        return Err(EngineError::Internal("a covariance that is not square"));
    }
    if matrix.is_empty() {
        return Ok(Mat::zeros(0, 0));
    }
    let sym = Mat::from_fn(matrix.len(), matrix.len(), |row, col| {
        f64::midpoint(matrix[row][col], matrix[col][row])
    });
    if let Some(lower) = cholesky_factor(sym.as_ref(), Regularisation::default()) {
        return Ok(lower);
    }
    let max_diag = (0..sym.nrows())
        .map(|idx| sym[(idx, idx)].abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let jitter = Regularisation {
        delta: max_diag * 1e-12,
        epsilon: 1e-12,
    };
    if let Some(lower) = cholesky_factor(sym.as_ref(), jitter) {
        return Ok(lower);
    }
    cholesky_lower_tolerant(&sym)
}

fn cholesky_lower_tolerant(matrix: &Mat<f64>) -> Result<Mat<f64>, EngineError> {
    let n = matrix.nrows();
    let max_diag = (0..n)
        .map(|idx| matrix[(idx, idx)].abs())
        .fold(0.0_f64, f64::max);
    let neg_diag_tol = 1e-10_f64 * max_diag.max(1.0);
    let mut lower = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[(i, j)];
            for k in 0..j {
                sum = lower[(i, k)].mul_add(-lower[(j, k)], sum);
            }
            if i == j {
                if sum < -neg_diag_tol {
                    return Err(EngineError::NotPositiveDefinite("event study"));
                }
                lower[(i, j)] = sum.max(0.0).sqrt();
            } else if lower[(j, j)].abs() > 1e-12 {
                lower[(i, j)] = sum / lower[(j, j)];
            }
        }
    }
    Ok(lower)
}

/// From this dimension `L z` is faer's product; below it, the fused chain of
/// [`lower_times_each`].
const FAER_PRODUCT_FROM: usize = 16;

/// `out = L z` for the lower-triangular `lower`, as [`lower_times_each`] gives
/// it for one vector.
pub(super) fn lower_mat_vec_mul_into(lower: &Mat<f64>, vec: &[f64], out: &mut [f64]) {
    debug_assert_eq!(lower.nrows(), out.len());
    debug_assert_eq!(lower.ncols(), vec.len());
    out.copy_from_slice(vec);
    lower_times_each(lower, out);
}

/// `L z` in place for each vector of `L.nrows()` values in `vectors`, which
/// holds them one after another. Below dimension 16 entry `r` is the fused
/// chain `fma(L[r][r], z[r], ... fma(L[r][0], z[0], 0))` over the columns in
/// order, eight vectors at a time ([`epistat_simd::triangular`]); from 16 it is
/// faer's product, one vector at a time.
pub(super) fn lower_times_each(lower: &Mat<f64>, vectors: &mut [f64]) {
    let dim = lower.nrows();
    debug_assert_eq!(lower.ncols(), dim);
    if dim < FAER_PRODUCT_FROM {
        let by_row: Vec<f64> = (0..dim * dim)
            .map(|at| lower[(at / dim, at % dim)])
            .collect();
        epistat_simd::triangular::lower_times(&by_row, dim, vectors);
        return;
    }
    let mut out = vec![0.0; dim];
    for vector in vectors.chunks_exact_mut(dim) {
        let input = MatRef::from_column_major_slice(vector, dim, 1);
        let out_view = MatMut::from_column_major_slice_mut(&mut out, dim, 1);
        matmul(
            out_view,
            Accum::Replace,
            lower.as_ref(),
            input,
            1.0,
            Par::Seq,
        );
        vector.copy_from_slice(&out);
    }
}

pub(super) fn pointwise_confidence_level_from_critical(critical: f64) -> f64 {
    (2.0 * normal::cdf(critical) - 1.0).clamp(1e-12, 1.0 - 1e-12)
}

pub(super) fn critical_value_from_pointwise_confidence(pointwise: f64) -> f64 {
    normal::quantile(f64::midpoint(1.0, pointwise))
}

/// The sup-t critical value of the estimator whose covariance is `covariance`,
/// for a joint confidence level of `confidence_level`.
pub(super) fn sup_t_critical_value(
    covariance: &[Vec<f64>],
    confidence_level: f64,
    simulation_draws: usize,
    simulation_seed: u64,
) -> Result<f64, EngineError> {
    let dim = covariance.len();
    if covariance.iter().any(|row| row.len() != dim) {
        return Err(EngineError::Internal("a covariance that is not square"));
    }
    let matrix = Mat::from_fn(dim, dim, |row, col| covariance[row][col]);
    let alpha = 1.0 - confidence_level;
    let level = epistat_core::Level::alpha(alpha)
        .map_err(|_| EngineError::domain("confidence level", confidence_level, "(0, 1)"))?;
    epistat_inference::simultaneous::sup_t_from_covariance(
        matrix.as_ref(),
        level,
        epistat_core::Bootstrap::new(simulation_draws, epistat_core::Seed(simulation_seed)),
    )
    .map_err(EngineError::Inference)
}

/// Covariance of the linear functionals `weights[i]' beta` of an estimator
/// whose covariance is `covariance`. Fails with `message` when a functional
/// has a variance that is not above `1e-14`.
pub(super) fn functional_covariance_matrix(
    covariance: &[Vec<f64>],
    weight_sets: &[Vec<f64>],
    message: &'static str,
) -> Result<Vec<Vec<f64>>, EngineError> {
    let projected = weight_sets
        .iter()
        .map(|weights| {
            covariance
                .iter()
                .map(|row| dot(weights, row))
                .collect::<Vec<f64>>()
        })
        .collect::<Vec<_>>();
    let variances = projected
        .iter()
        .zip(weight_sets.iter())
        .map(|(projection, weights)| dot(weights, projection).max(0.0))
        .collect::<Vec<_>>();
    if variances.iter().any(|variance| *variance <= 1e-14) {
        return Err(EngineError::Degenerate(message));
    }
    let count = weight_sets.len();
    let mut result = vec![vec![0.0; count]; count];
    for i in 0..count {
        result[i][i] = variances[i];
        for j in (i + 1)..count {
            let value = dot(&weight_sets[i], &projected[j]);
            result[i][j] = value;
            result[j][i] = value;
        }
    }
    Ok(result)
}

pub(super) fn post_covariance_block(
    covariance: &[Vec<f64>],
    num_pre_periods: usize,
    num_post_periods: usize,
) -> Vec<Vec<f64>> {
    (0..num_post_periods)
        .map(|row| {
            (0..num_post_periods)
                .map(|col| covariance[num_pre_periods + row][num_pre_periods + col])
                .collect()
        })
        .collect()
}

/// The shape error of a solve whose shapes the caller has checked.
const fn shape_error(_: epistat_linalg::Error) -> EngineError {
    EngineError::Internal("a linear system whose shapes do not match")
}

pub(super) fn solve_square_linear_system(
    matrix: &[Vec<f64>],
    rhs: &[f64],
) -> Result<Vec<f64>, EngineError> {
    let (rows, cols) = matrix_shape(
        matrix,
        "a coefficient matrix with rows of different lengths",
    )?;
    if rows != cols {
        return Err(EngineError::Internal("a linear system that is not square"));
    }
    if rhs.len() != rows {
        return Err(EngineError::Internal(
            "a right-hand side of another length than its system",
        ));
    }
    let dense = Mat::from_fn(rows, cols, |row, col| matrix[row][col]);
    let rhs_mat = Mat::from_fn(rows, 1, |row, _| rhs[row]);
    let solution = match solve::llt(dense.as_ref(), rhs_mat.as_ref()).map_err(shape_error)? {
        Some(solution) => solution,
        None => solve::lu_partial(dense.as_ref(), rhs_mat.as_ref()).map_err(shape_error)?,
    };
    let out: Vec<f64> = (0..rows).map(|row| solution[(row, 0)]).collect();
    let residual = matrix
        .iter()
        .zip(rhs.iter())
        .map(|(row, rhs_value)| lanes::dot(row, &out) - rhs_value)
        .map(f64::abs)
        .fold(0.0, f64::max);
    let scale = rhs
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max)
        .max(1.0);
    if residual > 1e-7 * scale {
        return Err(EngineError::Degenerate(
            "a linear system solved with a residual above 1e-7",
        ));
    }
    Ok(out)
}

pub(super) fn solve_square_linear_system_transposed(
    matrix: &[Vec<f64>],
    rhs: &[f64],
) -> Result<Vec<f64>, EngineError> {
    let (rows, cols) = matrix_shape(
        matrix,
        "a coefficient matrix with rows of different lengths",
    )?;
    if rows != cols {
        return Err(EngineError::Internal("a linear system that is not square"));
    }
    if rhs.len() != rows {
        return Err(EngineError::Internal(
            "a right-hand side of another length than its system",
        ));
    }
    let dense_transposed = Mat::from_fn(rows, cols, |row, col| matrix[col][row]);
    let rhs_mat = Mat::from_fn(rows, 1, |row, _| rhs[row]);
    let solution =
        solve::lu_partial(dense_transposed.as_ref(), rhs_mat.as_ref()).map_err(shape_error)?;
    let out: Vec<f64> = (0..rows).map(|row| solution[(row, 0)]).collect();
    let residual = (0..rows)
        .map(|row| compensated((0..cols).map(|col| matrix[col][row] * out[col])) - rhs[row])
        .map(f64::abs)
        .fold(0.0, f64::max);
    let scale = rhs
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max)
        .max(1.0);
    if residual > 1e-7 * scale {
        return Err(EngineError::Degenerate(
            "a linear system solved with a residual above 1e-7",
        ));
    }
    Ok(out)
}

pub(super) fn invert_square_matrix(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, EngineError> {
    let (rows, cols) = matrix_shape(
        matrix,
        "a coefficient matrix with rows of different lengths",
    )?;
    if rows != cols {
        return Err(EngineError::Internal(
            "an inverse of a matrix that is not square",
        ));
    }
    let dense = Mat::from_fn(rows, cols, |row, col| matrix[row][col]);
    let identity = Mat::from_fn(rows, cols, |row, col| if row == col { 1.0 } else { 0.0 });
    let inverse = solve::lu_partial(dense.as_ref(), identity.as_ref()).map_err(shape_error)?;
    let out: Vec<Vec<f64>> = (0..rows)
        .map(|row| (0..cols).map(|col| inverse[(row, col)]).collect())
        .collect();
    let residual = (0..rows)
        .flat_map(|row| {
            let out_ref = &out;
            (0..cols).map(move |col| {
                let expected = if row == col { 1.0 } else { 0.0 };
                compensated(
                    matrix[row]
                        .iter()
                        .zip(out_ref.iter())
                        .map(|(left, inverse_row)| left * inverse_row[col]),
                ) - expected
            })
        })
        .map(f64::abs)
        .fold(0.0, f64::max);
    if residual > 1e-7 {
        return Err(EngineError::Degenerate(
            "an inverse with a residual above 1e-7",
        ));
    }
    Ok(out)
}

pub(super) fn try_invert_square_matrix_row_major_into(
    matrix: &[f64],
    n: usize,
    out: &mut Vec<f64>,
) -> bool {
    let dense = MatRef::from_row_major_slice(matrix, n, n).to_owned();
    let identity = Mat::from_fn(n, n, |row, col| if row == col { 1.0 } else { 0.0 });
    let Ok(inverse) = solve::lu_partial(dense.as_ref(), identity.as_ref()) else {
        return false;
    };
    out.clear();
    out.resize(n * n, 0.0);
    for row in 0..n {
        for col in 0..n {
            out[row * n + col] = inverse[(row, col)];
        }
    }
    let mut residual = 0.0_f64;
    for row in 0..n {
        for col in 0..n {
            let dot = compensated((0..n).map(|k| matrix[row * n + k] * out[k * n + col]));
            let target = if row == col { 1.0 } else { 0.0 };
            residual = residual.max((dot - target).abs());
        }
    }
    residual <= 1e-7
}

pub(super) fn matrix_rank(matrix: &[Vec<f64>], tol: f64) -> usize {
    if matrix.is_empty() || matrix[0].is_empty() {
        return 0;
    }
    let (rows, cols) = matrix_shape_unchecked(matrix);
    let mut flat = flatten_row_major(matrix, rows * cols);
    let mut rank = 0usize;
    let mut row = 0usize;
    for col in 0..cols {
        let pivot = (row..rows).max_by(|&left, &right| {
            flat[left * cols + col]
                .abs()
                .total_cmp(&flat[right * cols + col].abs())
        });
        let Some(pivot_row) = pivot else { break };
        if flat[pivot_row * cols + col].abs() <= tol {
            continue;
        }
        if pivot_row != row {
            for offset in 0..cols {
                flat.swap(row * cols + offset, pivot_row * cols + offset);
            }
        }
        let row_start = row * cols;
        let pivot_value = flat[row_start + col];
        for value in &mut flat[(row_start + col)..(row_start + cols)] {
            *value /= pivot_value;
        }
        for r in 0..rows {
            if r == row {
                continue;
            }
            let target_start = r * cols;
            let factor = flat[target_start + col];
            if factor.abs() <= tol {
                continue;
            }
            for offset in col..cols {
                let target_idx = target_start + offset;
                flat[target_idx] = factor.mul_add(-flat[row_start + offset], flat[target_idx]);
            }
        }
        rank += 1;
        row += 1;
        if row == rows {
            break;
        }
    }
    rank
}

pub(super) fn mat_vec_mul_into(matrix: &[Vec<f64>], vector: &[f64], out: &mut Vec<f64>) {
    out.clear();
    out.reserve(matrix.len());
    for row in matrix {
        let value = row
            .iter()
            .zip(vector)
            .fold(0.0, |acc, (left, right)| left.mul_add(*right, acc));
        out.push(value);
    }
}

pub(super) fn sandwich_covariance(a: &[Vec<f64>], sigma: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (a_rows, a_cols) = matrix_shape_unchecked(a);
    if a_rows == 0 {
        return Vec::new();
    }
    let (sigma_rows, sigma_cols) = matrix_shape_unchecked(sigma);
    assert_eq!(
        a_cols, sigma_rows,
        "sandwich covariance dimension mismatch: a has {a_cols} columns, sigma has {sigma_rows} rows"
    );
    assert_eq!(
        sigma_rows, sigma_cols,
        "sandwich covariance requires square sigma; got {sigma_rows}x{sigma_cols}"
    );

    let a_flat = flatten_row_major(a, a_rows * a_cols);
    let sigma_flat = flatten_row_major(sigma, sigma_rows * sigma_cols);
    let a_mat = MatRef::from_row_major_slice(&a_flat, a_rows, a_cols).to_owned();
    let sigma_mat = MatRef::from_row_major_slice(&sigma_flat, sigma_rows, sigma_cols).to_owned();

    let mut tmp = Mat::<f64>::zeros(a_rows, sigma_cols);
    matmul(
        tmp.as_mut(),
        Accum::Replace,
        a_mat.as_ref(),
        sigma_mat.as_ref(),
        1.0,
        Par::Seq,
    );

    let mut out = Mat::<f64>::zeros(a_rows, a_rows);
    matmul(
        out.as_mut(),
        Accum::Replace,
        tmp.as_ref(),
        a_mat.as_ref().transpose(),
        1.0,
        Par::Seq,
    );
    mat_to_row_vecs(&out)
}

pub(super) fn dot(left: &[f64], right: &[f64]) -> f64 {
    lanes::dot(left, right)
}

pub(super) fn bilinear_form_into(
    left: &[f64],
    matrix: &[Vec<f64>],
    right: &[f64],
    tmp: &mut Vec<f64>,
) -> f64 {
    let (rows, cols) = matrix_shape_unchecked(matrix);
    assert_eq!(
        left.len(),
        rows,
        "bilinear form dimension mismatch: left len {} != matrix rows {rows}",
        left.len()
    );
    assert_eq!(
        right.len(),
        cols,
        "bilinear form dimension mismatch: right len {} != matrix cols {cols}",
        right.len()
    );
    if rows == 0 || cols == 0 {
        return 0.0;
    }
    tmp.clear();
    tmp.resize(cols, 0.0);
    for col in 0..cols {
        tmp[col] = compensated(left.iter().zip(matrix).map(|(l, row)| l * row[col]));
    }
    dot(tmp, right)
}

fn matrix_shape(matrix: &[Vec<f64>], name: &'static str) -> Result<(usize, usize), EngineError> {
    let rows = matrix.len();
    let cols = matrix.first().map_or(0, Vec::len);
    if matrix.iter().any(|row| row.len() != cols) {
        return Err(EngineError::Internal(name));
    }
    Ok((rows, cols))
}

fn matrix_shape_unchecked(matrix: &[Vec<f64>]) -> (usize, usize) {
    let rows = matrix.len();
    let cols = matrix.first().map_or(0, Vec::len);
    debug_assert!(matrix.iter().all(|row| row.len() == cols));
    (rows, cols)
}

fn flatten_row_major(matrix: &[Vec<f64>], capacity: usize) -> Vec<f64> {
    let mut flat = Vec::with_capacity(capacity);
    for row in matrix {
        flat.extend_from_slice(row);
    }
    flat
}

fn mat_to_row_vecs(matrix: &Mat<f64>) -> Vec<Vec<f64>> {
    let mut out = vec![vec![0.0; matrix.ncols()]; matrix.nrows()];
    for row in 0..matrix.nrows() {
        for col in 0..matrix.ncols() {
            out[row][col] = matrix[(row, col)];
        }
    }
    out
}

pub(super) fn build_clarabel_matrix(
    inequalities: &[Vec<f64>],
    equalities: &[Vec<f64>],
) -> CscMatrix<f64> {
    let total_rows = inequalities.len() + equalities.len();
    let total_cols = inequalities
        .first()
        .map_or_else(|| equalities.first().map_or(0, Vec::len), Vec::len);
    let cap = total_rows * total_cols;
    let mut row_idx = Vec::with_capacity(cap);
    let mut col_idx = Vec::with_capacity(cap);
    let mut values = Vec::with_capacity(cap);
    for (r, row) in inequalities.iter().chain(equalities.iter()).enumerate() {
        for (c, value) in row.iter().enumerate() {
            if *value != 0.0 {
                row_idx.push(r);
                col_idx.push(c);
                values.push(*value);
            }
        }
    }
    CscMatrix::new_from_triplets(total_rows, total_cols, row_idx, col_idx, values)
}

#[cfg(test)]
pub(super) fn dense_rows_to_csc(rows: &[Vec<f64>]) -> CscMatrix<f64> {
    build_clarabel_matrix(rows, &[])
}

/// Quantile of a standard normal truncated to `[l, u]`, as
/// `TruncatedNormal::norminvp` in R. A degenerate interval `l == u` gives that
/// point. An interval so far in a tail that its probability underflows, which
/// the conditional tests meet when the truncation region lies dozens of
/// standard deviations from zero, is inverted on the logarithmic scale by
/// [`normal::truncated_quantile`]. An interval with `l > u`, a `NaN` bound or a
/// probability outside `[0, 1]` is an error.
#[expect(
    clippy::float_cmp,
    reason = "an interval of one point has that point as every quantile"
)]
pub(super) fn truncated_normal_quantile(p: f64, l: f64, u: f64) -> Result<f64, EngineError> {
    let undefined = || EngineError::CriticalValue("truncated normal quantile");
    if p.is_nan() || l.is_nan() || u.is_nan() || !(0.0..=1.0).contains(&p) {
        return Err(undefined());
    }
    if l == u {
        return Ok(l);
    }
    Some(normal::truncated_quantile(p, l, u))
        .filter(|q| !q.is_nan())
        .ok_or_else(undefined)
}

#[cfg(test)]
mod tests {
    use super::truncated_normal_quantile;

    #[test]
    fn truncated_quantile_follows_norminvp_on_degenerate_and_empty_intervals() {
        assert!((truncated_normal_quantile(0.5, -1.0, 1.0).expect("interval")).abs() < 1e-12);
        assert_eq!(truncated_normal_quantile(0.9, 0.3, 0.3), Ok(0.3));
        assert!(truncated_normal_quantile(0.9, 1.0, 0.0).is_err());
        assert!(truncated_normal_quantile(0.9, f64::NAN, 1.0).is_err());
        assert!(truncated_normal_quantile(1.5, 0.0, 1.0).is_err());
    }

    #[derive(serde::Deserialize)]
    struct NorminvpCase {
        p: f64,
        l: f64,
        u: f64,
        quantile: f64,
    }

    /// Against `TruncatedNormal::norminvp`, on intervals where the normal
    /// distribution function underflows and on moderate tails where it does
    /// not. Beyond 35 standard deviations R inverts by Newton's method and
    /// stops once a step falls below `1e-10`, so its quantile is within that
    /// of the root; the quantiles here are between 20 and 80 in size, so
    /// `1e-10` relative is at least that bound.
    #[test]
    fn truncated_quantile_matches_norminvp_in_the_tails() {
        let cases: Vec<NorminvpCase> =
            epistat_testkit::load_json("tests/data/truncated_normal_quantile_ref.json");
        assert!(!cases.is_empty());
        let mut worst = 0.0_f64;
        for case in &cases {
            let ours = truncated_normal_quantile(case.p, case.l, case.u).expect("defined");
            let relative = ((ours - case.quantile) / case.quantile).abs();
            worst = worst.max(relative);
            assert!(
                relative < 1e-10,
                "p = {}, [{}, {}]: {ours} against R's {}",
                case.p,
                case.l,
                case.u,
                case.quantile
            );
        }
        println!("worst relative deviation from norminvp: {worst:e}");
    }
}
