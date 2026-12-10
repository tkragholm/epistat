//! Small symmetric positive definite systems on row-major slices, in a fixed
//! order of operations with no fused multiply-add, so that the bits of a
//! result are defined by the code below and not by a library's kernels.
//!
//! A matrix of side $k$ is a slice of `k * k` values, row $i$ at
//! `i * k..(i + 1) * k`. The factor is the lower $L$ of $A = L L^\top$ from
//! [`cholesky_lower`](crate::cholesky::cholesky_lower), with zeros above the
//! diagonal; the functions read only its lower triangle.
//!
//! # Algorithm
//!
//! [`forward_solve`] overwrites `b` with $L^{-1} b$ and [`backward_solve`] with
//! $(L^\top)^{-1} b$, by substitution. Forward, for $i = 0, \dots, k - 1$, and
//! backward, for $i = k - 1, \dots, 0$:
//!
//! $$
//! y_i = \frac{1}{l_{ii}} \Bigl( b_i - \sum_{j=0}^{i-1} l_{ij} y_j \Bigr),
//! \qquad
//! x_i = \frac{1}{l_{ii}} \Bigl( y_i - \sum_{j=i+1}^{k-1} l_{ji} x_j \Bigr),
//! $$
//!
//! each sum taken in increasing $j$ as a running subtraction. Then
//!
//! - [`cholesky_solve`] is the two in turn, $A^{-1} b$;
//! - [`cholesky_inverse`] solves against each column of the identity and
//!   copies the lower triangle to the upper, so $A^{-1}$ is exactly symmetric;
//! - [`log_det_from_cholesky`] is $\log \det A = 2 \sum_i \log l_{ii}$, summed in
//!   order;
//! - [`quadratic_form_inverse`] is $x^\top A^{-1} x = \lVert L^{-1} x \rVert^2$, the squares
//!   added in order as the forward substitution produces them;
//! - [`solve_dropping_aliased`] solves the normal equations of a design whose
//!   columns may be collinear, leaving out each column whose Cholesky pivot,
//!   given the columns kept before it, is negligible against the column.
//!
//! The arithmetic is that of epistat-mixed's helpers and of the pre-trend
//! power code of epistat-did, so either can call these without a change in
//! bits.
//!
//! # Edge cases
//!
//! A slice of the wrong length is an error. The functions do not check the
//! diagonal of the factor: a zero gives infinities or NaN, as the division
//! does, and a factor from `cholesky_lower` with `Pivot::Strict` has a
//! positive diagonal.
//!
//! # References
//!
//! 1. Golub GH, Van Loan CF. Matrix Computations. 4th ed. Baltimore: Johns
//!    Hopkins University Press; 2013. Sections 3.1 and 4.2.

use epistat_kernels::math;

use crate::Error;
use crate::error::check_length;

fn check(l: &[f64], k: usize, b: usize) -> Result<(), Error> {
    check_length("l", l.len(), k.saturating_mul(k))?;
    check_length("b", b, k)
}

/// $L^{-1} b$ in place, for the row-major lower factor `l` of side $k$.
///
/// # Errors
///
/// [`Error::Input`] when `l` does not have `k * k` entries or `b` has not `k`.
pub fn forward_solve(l: &[f64], k: usize, b: &mut [f64]) -> Result<(), Error> {
    check(l, k, b.len())?;
    forward(l, k, b);
    Ok(())
}

/// $(L^\top)^{-1} b$ in place, for the row-major lower factor `l` of side $k$.
///
/// # Errors
///
/// As [`forward_solve`].
pub fn backward_solve(l: &[f64], k: usize, b: &mut [f64]) -> Result<(), Error> {
    check(l, k, b.len())?;
    backward(l, k, b);
    Ok(())
}

/// $A^{-1} b$ in place for $A = L L^\top$.
///
/// # Errors
///
/// As [`forward_solve`].
pub fn cholesky_solve(l: &[f64], k: usize, b: &mut [f64]) -> Result<(), Error> {
    check(l, k, b.len())?;
    forward(l, k, b);
    backward(l, k, b);
    Ok(())
}

/// $A^{-1}$ for $A = L L^\top$, row-major and exactly symmetric.
///
/// # Errors
///
/// [`Error::Input`] when `l` does not have `k * k` entries.
pub fn cholesky_inverse(l: &[f64], k: usize) -> Result<Vec<f64>, Error> {
    check(l, k, k)?;
    let mut inverse = vec![0.0; k * k];
    let mut column = vec![0.0; k];
    for j in 0..k {
        column.fill(0.0);
        column[j] = 1.0;
        forward(l, k, &mut column);
        backward(l, k, &mut column);
        for i in 0..k {
            inverse[i * k + j] = column[i];
        }
    }
    for i in 0..k {
        for j in 0..i {
            let value = inverse[i * k + j];
            inverse[j * k + i] = value;
        }
    }
    Ok(inverse)
}

/// $\log \det A = 2 \sum_i \log l_{ii}$ for $A = L L^\top$.
///
/// # Errors
///
/// [`Error::Input`] when `l` does not have `k * k` entries.
pub fn log_det_from_cholesky(l: &[f64], k: usize) -> Result<f64, Error> {
    check(l, k, k)?;
    let mut sum = 0.0;
    for i in 0..k {
        sum += math::ln(l[i * k + i]);
    }
    Ok(2.0 * sum)
}

/// $x^\top A^{-1} x$ for $A = L L^\top$, as the squared norm of $L^{-1} x$.
///
/// # Errors
///
/// [`Error::Input`] when `l` does not have `k * k` entries or `x` has not
/// `k`.
pub fn quadratic_form_inverse(l: &[f64], k: usize, x: &[f64]) -> Result<f64, Error> {
    check(l, k, x.len())?;
    let mut y = vec![0.0; k];
    let mut q = 0.0;
    for i in 0..k {
        let mut s = x[i];
        for j in 0..i {
            s -= l[i * k + j] * y[j];
        }
        y[i] = s / l[i * k + i];
        q += y[i] * y[i];
    }
    Ok(q)
}

/// The solution of $A x = b$ for the symmetric positive semidefinite $A$ of
/// side $k$, such as the normal equations of a regression, with the columns
/// that are linear combinations of earlier ones left out.
///
/// The columns are taken in order. Column $i$ is kept when its pivot, the
/// diagonal entry of the Cholesky factorisation of the kept columns and $i$
/// before its square root is taken, exceeds $\tau \max(a_{ii}, 1)$ with
/// $\tau$ = `tolerance`: the
/// part of the column not explained by the columns kept before it is not
/// negligible against the column itself. The first `always_keep` columns are
/// kept without the test, and the system has no solution when one of them
/// fails it. The kept system is then solved by [`cholesky_solve`] on the
/// factor built along the way.
///
/// Returns one entry per column, `None` for a column left out; `Ok(None)` when
/// a column of the first `always_keep` fails the test. Only the lower triangle
/// of `matrix` is read.
///
/// # Errors
///
/// [`Error::Input`] when `matrix` does not have `k * k` entries or `b` has not
/// `k`.
pub fn solve_dropping_aliased(
    matrix: &[f64],
    k: usize,
    b: &[f64],
    tolerance: f64,
    always_keep: usize,
) -> Result<Option<Vec<Option<f64>>>, Error> {
    check(matrix, k, b.len())?;
    let mut kept: Vec<usize> = Vec::with_capacity(k);
    // The rows of the factor of the kept columns, each as long as its
    // position in `kept` plus one.
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(k);
    for i in 0..k {
        let mut row = Vec::with_capacity(kept.len() + 1);
        for (m, &j) in kept.iter().enumerate() {
            let mut s = matrix[i * k + j];
            for (n, value) in row.iter().enumerate() {
                s -= value * rows[m][n];
            }
            row.push(s / rows[m][m]);
        }
        let mut pivot = matrix[i * k + i];
        for value in &row {
            pivot -= value * value;
        }
        let diagonal = matrix[i * k + i];
        if pivot > tolerance * diagonal.max(1.0) {
            row.push(pivot.sqrt());
            rows.push(row);
            kept.push(i);
        } else if i < always_keep {
            return Ok(None);
        }
    }
    let n = kept.len();
    let mut factor = vec![0.0; n * n];
    for (m, row) in rows.iter().enumerate() {
        factor[m * n..m * n + row.len()].copy_from_slice(row);
    }
    let mut solution: Vec<f64> = kept.iter().map(|&i| b[i]).collect();
    cholesky_solve(&factor, n, &mut solution)?;
    let mut out = vec![None; k];
    for (&i, value) in kept.iter().zip(solution) {
        out[i] = Some(value);
    }
    Ok(Some(out))
}

fn forward(l: &[f64], k: usize, b: &mut [f64]) {
    for i in 0..k {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * k + j] * b[j];
        }
        b[i] = s / l[i * k + i];
    }
}

fn backward(l: &[f64], k: usize, b: &mut [f64]) {
    for i in (0..k).rev() {
        let mut s = b[i];
        for j in i + 1..k {
            s -= l[j * k + i] * b[j];
        }
        b[i] = s / l[i * k + i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cholesky::{Pivot, cholesky_lower};

    const A: [f64; 9] = [4.0, 2.0, 0.4, 2.0, 3.0, 0.5, 0.4, 0.5, 2.0];

    /// The cross products $X^\top X$ and $X^\top y$ of the columns of a design.
    fn normal_equations(columns: &[&[f64]], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let k = columns.len();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, z)| x * z).sum::<f64>();
        let mut matrix = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                matrix[i * k + j] = dot(columns[i], columns[j]);
            }
        }
        (matrix, columns.iter().map(|c| dot(c, y)).collect())
    }

    #[test]
    fn a_full_rank_system_is_the_cholesky_solve() {
        let b = [1.0, -2.0, 0.5];
        let got = solve_dropping_aliased(&A, 3, &b, 1e-9, 1).unwrap().unwrap();
        let l = cholesky_lower(&A, 3, Pivot::Strict).unwrap();
        let mut expected = b;
        cholesky_solve(&l, 3, &mut expected).unwrap();
        let got: Vec<f64> = got.into_iter().map(Option::unwrap).collect();
        assert_eq!(got, expected);
    }

    /// A column that is the sum of two earlier ones is left out, and the
    /// others are the fit without it.
    #[test]
    fn a_collinear_column_is_left_out() {
        let x0 = [1.0, 0.0, 1.0, 0.0, 1.0];
        let x1 = [0.0, 1.0, 2.0, 1.0, 0.0];
        let sum: Vec<f64> = x0.iter().zip(&x1).map(|(a, b)| a + b).collect();
        let y = [1.0, 2.0, 4.0, 2.5, 1.5];
        let (matrix, rhs) = normal_equations(&[&x0, &x1, &sum], &y);
        let got = solve_dropping_aliased(&matrix, 3, &rhs, 1e-9, 1)
            .unwrap()
            .unwrap();
        assert!(got[2].is_none());
        let (reduced, reduced_rhs) = normal_equations(&[&x0, &x1], &y);
        let expected = solve_dropping_aliased(&reduced, 2, &reduced_rhs, 1e-9, 1)
            .unwrap()
            .unwrap();
        assert_eq!(got[..2], expected[..]);
    }

    #[test]
    fn a_required_column_without_variation_has_no_solution() {
        let zero = [0.0; 4];
        let x1 = [1.0, 2.0, 3.0, 4.0];
        let (matrix, rhs) = normal_equations(&[&zero, &x1], &[1.0; 4]);
        assert_eq!(
            solve_dropping_aliased(&matrix, 2, &rhs, 1e-9, 1).unwrap(),
            None
        );
        // Not required, it is left out and the other column is solved.
        let got = solve_dropping_aliased(&matrix, 2, &rhs, 1e-9, 0)
            .unwrap()
            .unwrap();
        assert_eq!(got[0], None);
        assert!((got[1].unwrap() - 10.0 / 30.0).abs() < 1e-15);
        assert!(solve_dropping_aliased(&matrix, 3, &rhs, 1e-9, 0).is_err());
    }

    /// epistat-mixed `small.rs`, `forward` and `backward`, as written there.
    fn mixed_solve(r: &[f64], p: usize, b: &mut [f64]) {
        for i in 0..p {
            let mut s = b[i];
            for k in 0..i {
                s -= r[i * p + k] * b[k];
            }
            b[i] = s / r[i * p + i];
        }
        for i in (0..p).rev() {
            let mut s = b[i];
            for k in i + 1..p {
                s -= r[k * p + i] * b[k];
            }
            b[i] = s / r[i * p + i];
        }
    }

    /// epistat-did `pretrends.rs`, `quad_form`, as written there.
    fn did_quad_form(l: &[Vec<f64>], r: &[f64]) -> f64 {
        let n = l.len();
        let mut y = vec![0.0; n];
        let mut q = 0.0;
        for i in 0..n {
            let mut s = r[i];
            for m in 0..i {
                s -= l[i][m] * y[m];
            }
            y[i] = s / l[i][i];
            q += y[i] * y[i];
        }
        q
    }

    #[test]
    fn the_solves_are_the_consumers_solves_to_the_bit() {
        let l = cholesky_lower(&A, 3, Pivot::Strict).unwrap();
        let b = [1.0, -2.0, 0.3];
        let mut ours = b;
        cholesky_solve(&l, 3, &mut ours).unwrap();
        let mut theirs = b;
        mixed_solve(&l, 3, &mut theirs);
        assert_eq!(ours.map(f64::to_bits), theirs.map(f64::to_bits));
        let rows: Vec<Vec<f64>> = l.chunks(3).map(<[f64]>::to_vec).collect();
        assert_eq!(
            quadratic_form_inverse(&l, 3, &b).unwrap().to_bits(),
            did_quad_form(&rows, &b).to_bits()
        );
        let mut split = b;
        forward_solve(&l, 3, &mut split).unwrap();
        backward_solve(&l, 3, &mut split).unwrap();
        assert_eq!(split.map(f64::to_bits), ours.map(f64::to_bits));
    }

    #[test]
    fn inverse_and_determinant() {
        let l = cholesky_lower(&A, 3, Pivot::Strict).unwrap();
        let inverse = cholesky_inverse(&l, 3).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(inverse[i * 3 + j].to_bits(), inverse[j * 3 + i].to_bits());
                let v: f64 = (0..3).map(|m| A[i * 3 + m] * inverse[m * 3 + j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                // Entries of A and A^-1 are below 5 and the condition number
                // is below 10, so each of the three products and the solve
                // err by a few units of 2^-52 times 10: below 1e-14.
                assert!((v - want).abs() < 1e-14);
            }
        }
        let det = 4.0 * (3.0 * 2.0 - 0.25) - 2.0 * (2.0 * 2.0 - 0.2) + 0.4 * (1.0 - 1.2);
        // Three logarithms of values near 2, each within an ulp, and their sum:
        // a few units of 2^-52 on a value near 3.
        assert!((log_det_from_cholesky(&l, 3).unwrap() - math::ln(det)).abs() < 1e-14);
    }

    #[test]
    fn lengths_are_checked() {
        let l = cholesky_lower(&A, 3, Pivot::Strict).unwrap();
        assert!(forward_solve(&l, 3, &mut [1.0; 2]).is_err());
        assert!(cholesky_inverse(&l[..8], 3).is_err());
        assert!(quadratic_form_inverse(&l, 2, &[1.0; 2]).is_err());
    }
}
