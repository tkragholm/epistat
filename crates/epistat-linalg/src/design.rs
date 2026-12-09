//! The model matrix of a list of terms, and helpers for design matrices:
//! the columns that are linearly independent within every group of rows,
//! and selections of columns and rows.
//!
//! # Terms and the design
//!
//! A model's covariates are a typed list of [`Terms`] over the columns of a
//! [`Table`](epistat_core::Table): numeric columns, factors with a reference
//! level, natural and restricted cubic splines, and interactions.
//! [`Design::build`] writes the matrix once, column-major, and keeps a
//! [`Coding`]: the coefficient names, the term of each column with a
//! factor's reference level, the factor levels, and the spline knots and
//! boundary. [`Coding::apply`] writes the same columns for new rows with
//! the same levels and knots, refuses a level it did not see, and never
//! places knots again, the mistake R's `makepredictcall` exists to prevent.
//!
//! ```
//! use epistat_core::Table;
//! use epistat_linalg::design::{Design, Factor, Intercept, Terms};
//!
//! let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0];
//! let sex = ["F", "M", "M", "F", "F", "M"];
//! let parity = [1_i32, 2, 1, 3, 2, 1];
//! let data = Table::builder()
//!     .col("age", &age)
//!     .col("sex", &sex)
//!     .col("parity", &parity)
//!     .build()?;
//! let terms = Terms::new()
//!     .numeric("age")
//!     .factor("sex")
//!     .factor(Factor::new("parity").reference("1"));
//! let design = Design::build(&terms, &data, Intercept::Included)?;
//! assert_eq!(
//!     design.names(),
//!     ["(Intercept)", "age", "sex[M]", "parity[2]", "parity[3]"]
//! );
//! assert_eq!(design.x()[(1, 2)], 1.0);
//! # Ok::<(), epistat_linalg::Error>(())
//! ```
//!
//! # Coding
//!
//! A numeric column enters as it is; integers are converted exactly and a
//! bool column reads as 0 and 1. A factor with levels $l_1, \dots, l_K$ in
//! their natural order (numbers by value, text by its bytes, a factor
//! column's levels in their own order, `false` before `true`) is coded by
//! indicator columns, as R's treatment contrasts:
//!
//! $$
//! x_{ik} = \begin{cases} 1 & \text{if row } i \text{ has level } l_k, \cr 0 & \text{otherwise,} \end{cases}
//! $$
//!
//! for every level but the reference level, the first unless named. A
//! spline's columns are its basis at the column's values; see
//! [`basis`](crate::basis).
//!
//! An interaction has the products of its variables' columns, the first
//! variable's varying fastest. Terms are ordered by their number of
//! variables, main effects first, as R orders a formula's terms. A factor in
//! a term is coded against its reference level when the rest of the term is
//! the intercept or is contained in an earlier term, and with every level
//! otherwise. This is R's rule \[1\]: `sex + exposed:sex` has
//! `exposed:sex[M]` beside `sex[M]` when `exposed` is in the terms, and an
//! exposure slope for each sex, `exposed:sex[F]` and `exposed:sex[M]`, when
//! it is not.
//!
//! # The intercept
//!
//! The intercept belongs to the model, which passes an [`Intercept`]: a
//! column of ones for a GLM ([`Intercept::Included`]), none for a Cox model
//! whose baseline hazard holds it ([`Intercept::Absorbed`], which refuses a
//! constant column), and none at all for R's `~ 0 + ...`
//! ([`Intercept::Excluded`], where the first factor has a column for every
//! level).
//!
//! # Names
//!
//! Coefficients are named `age`, `sex[M]`, `ns(bmi)[2]`, `rcs(age)[1]` and
//! `exposed:sex[M]`. R's `sexM` is not used: a column `a1` with level `0`
//! and a column `a10` would give one name. Two columns of one name are an
//! error.
//!
//! # An integer column
//!
//! An integer column can be a number or a code, so a term must say which:
//! [`Terms::numeric`] or [`Terms::factor`]. [`Terms::add`] infers the kind
//! only where it is unambiguous: an `f64` column is numeric, and text,
//! factor and bool columns are factors.
//!
//! # Independent columns
//!
//! [`independent_columns`] grows a Cholesky factorisation \[2\] one column
//! at a time. Let $G = X_g^\top W_g X_g$ be the weighted Gram matrix of the
//! rows in group $g$, with the rows added in order. For a candidate column $c$
//! and the kept columns $k_1, \dots, k_m$, each group has a lower triangular
//! factor $L$ of the Gram matrix of the kept columns. The projection $q$ of
//! the candidate on them solves
//!
//! $$
//! L q = (G_{c k_1}, \dots, G_{c k_m})^\top
//! $$
//!
//! by forward substitution, and the residual
//!
//! $$
//! \rho = G_{cc} - q^\top q
//! $$
//!
//! is the squared weighted norm of the part of the column that is not in the
//! span of the kept columns. The column is dropped when, in any group,
//!
//! $$
//! \rho \le \tau \thinspace G_{cc},
//! $$
//!
//! with $\tau$ = `tolerance`. Otherwise $\sqrt{\max(\rho, 0)}$ is appended to
//! $q$ as the new row of $L$ in every group where $G_{cc} \gt 0$, and the
//! column is kept. Column 0 is always kept. A $\tau$ of $10^{-8}$ on the Gram
//! matrix drops a column whose relative norm after projection is at most
//! $10^{-4}$.
//!
//! ## Groups
//!
//! With `groups` set to `None` all rows are one group. Otherwise `groups[i]`
//! numbers the group of row `i` from 0, and a column must be independent in
//! every group to be kept. A column whose diagonal entry $G_{cc}$ is not
//! positive in a group is dropped when that group has rows, meaning that its
//! first diagonal entry is positive. In a group without rows the column says
//! nothing and is not tested. Of a dependent set the first column is kept,
//! since columns are tested in order. With one column or no rows every column
//! is kept.
//!
//! # References
//!
//! 1. Chambers JM, Hastie TJ, editors. Statistical Models in S. Pacific
//!    Grove: Wadsworth and Brooks/Cole; 1992. Chapter 2, the coding of
//!    factors in a model formula.
//! 2. Golub GH, Van Loan CF. Matrix Computations. 4th ed. Baltimore: Johns
//!    Hopkins University Press; 2013.

mod coding;
mod terms;

pub use coding::{
    Coding, Design, FactorCoding, Intercept, Levels, Part, PartCoding, SplineCoding, TermCoding,
    VariableCoding,
};
pub use terms::{Factor, Knots, Spline, SplineKind, Terms, Variable};

use faer::{Mat, MatRef};

use epistat_core::InputError;

use crate::error::{Error, check_length, check_weights};

/// The columns of a design that are linearly independent of the first
/// column and of the columns kept before them, in the weighted Gram matrix
/// $X^\top W X$ of each group of rows.
///
/// Column 0, normally the intercept, is always kept. Each later column is
/// tested in order: it is dropped when its own diagonal entry is not positive
/// in a group that has rows of positive weight, or when the share of it left
/// after projecting out the kept columns is at most `tolerance` in any group.
/// A kept column that is zero within a group, column 0 included, takes
/// nothing out of the later columns there. Of a dependent
/// set, the first column is therefore kept. With `groups` `None` all rows form
/// one group; otherwise `groups[i]` numbers the group of row `i` from 0.
///
/// The test is a Cholesky factorisation grown one column at a time. A
/// `tolerance` of $10^{-8}$ on the Gram matrix drops columns whose relative norm
/// left after projection is at most $10^{-4}$.
///
/// Returns one flag per column, true where the column is kept.
///
/// # Errors
///
/// [`Error::Input`] when `weights` or `groups` does not have one entry per
/// row of `x`, for a weight that is negative or not finite, as in
/// [`weighted_gram`](crate::weighted_gram), and for a tolerance that is
/// negative or not finite.
pub fn independent_columns(
    x: MatRef<'_, f64>,
    weights: &[f64],
    groups: Option<&[usize]>,
    tolerance: f64,
) -> Result<Vec<bool>, Error> {
    let (rows, p) = (x.nrows(), x.ncols());
    check_weights(weights, rows)?;
    if !(tolerance.is_finite() && tolerance >= 0.0) {
        return Err(Error::Input(InputError::Domain {
            what: "tolerance",
            value: tolerance,
            domain: "[0, inf)",
            row: None,
        }));
    }
    if let Some(groups) = groups {
        check_length("groups", groups.len(), rows)?;
    }
    if p <= 1 || rows == 0 {
        return Ok(vec![true; p]);
    }
    let group_of = |row: usize| groups.map_or(0, |g| g[row]);
    let group_count = (0..rows).map(group_of).max().map_or(0, |g| g + 1);

    // One weighted Gram matrix per group, upper triangle, rows added in order.
    let size = p * p;
    let mut grams = vec![0.0; group_count * size];
    let mut nonzero = Vec::with_capacity(p);
    for row in 0..rows {
        let group = group_of(row);
        let gram = &mut grams[group * size..(group + 1) * size];
        let w = weights[row];
        nonzero.clear();
        nonzero.extend((0..p).filter(|&c| x[(row, c)] != 0.0));
        for (a, &i) in nonzero.iter().enumerate() {
            let wi = w * x[(row, i)];
            for &j in &nonzero[a..] {
                gram[i * p + j] += wi * x[(row, j)];
            }
        }
    }
    let entry = |gram: &[f64], i: usize, j: usize| {
        let (a, b) = if i <= j { (i, j) } else { (j, i) };
        gram[a * p + b]
    };

    // A group has rows when its weights do not sum to zero.
    let mut group_weight = vec![0.0; group_count];
    for row in 0..rows {
        group_weight[group_of(row)] += weights[row];
    }

    // Each group's factor has one row per kept column. A kept column that is
    // zero in a group has a row of zeros there, its pivot included, and
    // projects nothing out of the later columns.
    let mut kept: Vec<usize> = Vec::with_capacity(p);
    let mut factors: Vec<Vec<Vec<f64>>> = vec![Vec::new(); group_count];
    for candidate in 0..p {
        let mut projections = Vec::with_capacity(group_count);
        let mut independent = true;
        for (group, factor) in factors.iter().enumerate() {
            let gram = &grams[group * size..(group + 1) * size];
            let own = entry(gram, candidate, candidate);
            if own <= 0.0 {
                // A group without rows says nothing about the column.
                if candidate > 0 && group_weight[group] > 0.0 {
                    independent = false;
                }
                projections.push(vec![0.0; kept.len() + 1]);
                continue;
            }
            let mut projection = vec![0.0; kept.len()];
            for (r, &k) in kept.iter().enumerate() {
                let pivot = factor[r][r];
                if pivot > 0.0 {
                    let mut total = entry(gram, candidate, k);
                    for c in 0..r {
                        total -= factor[r][c] * projection[c];
                    }
                    projection[r] = total / pivot;
                }
            }
            let residual = own - projection.iter().map(|v| v * v).sum::<f64>();
            if candidate > 0 && residual <= tolerance * own {
                independent = false;
            }
            projection.push(residual.max(0.0).sqrt());
            projections.push(projection);
        }
        if independent {
            for (factor, projection) in factors.iter_mut().zip(projections) {
                factor.push(projection);
            }
            kept.push(candidate);
        }
    }
    let mut flags = vec![false; p];
    for k in kept {
        flags[k] = true;
    }
    Ok(flags)
}

/// The columns of `x` whose flag is true, in order.
///
/// # Panics
///
/// If `keep` does not have one flag per column.
#[must_use]
pub fn select_columns(x: MatRef<'_, f64>, keep: &[bool]) -> Mat<f64> {
    assert_eq!(keep.len(), x.ncols(), "one flag per column");
    let columns: Vec<usize> = (0..x.ncols()).filter(|&j| keep[j]).collect();
    Mat::from_fn(x.nrows(), columns.len(), |i, k| x[(i, columns[k])])
}

/// The rows of `x` at `rows`, in that order and with repeats, as a bootstrap
/// resample needs.
#[must_use]
pub fn select_rows(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    Mat::from_fn(rows.len(), x.ncols(), |k, j| x[(rows[k], j)])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn design(rows: &[&[f64]]) -> Mat<f64> {
        Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
    }

    #[test]
    fn full_rank_designs_keep_every_column() {
        let x = design(&[
            &[1.0, 0.0, 2.0],
            &[1.0, 1.0, 3.0],
            &[1.0, 0.0, 5.0],
            &[1.0, 1.0, 1.0],
        ]);
        assert_eq!(
            independent_columns(x.as_ref(), &[1.0; 4], None, 1e-8).unwrap(),
            [true; 3]
        );
    }

    #[test]
    fn dummies_that_sum_to_the_intercept_lose_the_last() {
        let x = design(&[
            &[1.0, 1.0, 0.0],
            &[1.0, 0.0, 1.0],
            &[1.0, 1.0, 0.0],
            &[1.0, 0.0, 1.0],
        ]);
        assert_eq!(
            independent_columns(x.as_ref(), &[1.0; 4], None, 1e-8).unwrap(),
            [true, true, false]
        );
    }

    #[test]
    fn a_column_constant_in_one_group_is_dropped() {
        // Column 1 varies overall but is zero throughout group 1.
        let x = design(&[&[1.0, 1.0], &[1.0, 0.0], &[1.0, 0.0], &[1.0, 0.0]]);
        let pooled = independent_columns(x.as_ref(), &[1.0; 4], None, 1e-8).unwrap();
        let grouped =
            independent_columns(x.as_ref(), &[1.0; 4], Some(&[0, 0, 1, 1]), 1e-8).unwrap();
        assert_eq!(pooled, [true, true]);
        assert_eq!(grouped, [true, false]);
    }

    #[test]
    fn a_first_column_that_is_zero_in_a_group_projects_nothing_there() {
        // Column 0 is an indicator, zero in group 1, where column 2 is twice
        // column 1. Column 2 is dependent in group 1 and is dropped; with a
        // different last value it is kept. Neither panics.
        let groups = [0, 0, 0, 1, 1, 1];
        let rows = |last: f64| {
            design(&[
                &[1.0, 1.0, 1.0],
                &[1.0, 2.0, 0.0],
                &[1.0, 3.0, 2.0],
                &[0.0, 1.0, 2.0],
                &[0.0, 2.0, 4.0],
                &[0.0, 3.0, last],
            ])
        };
        let flags = |x: &Mat<f64>| independent_columns(x.as_ref(), &[1.0; 6], Some(&groups), 1e-8);
        assert_eq!(flags(&rows(6.0)).unwrap(), [true, true, false]);
        assert_eq!(flags(&rows(7.0)).unwrap(), [true, true, true]);
    }

    #[test]
    fn a_design_from_columns_has_the_intercept_first() {
        let age = [30.0, 41.0, 52.0];
        let treated = [0.0, 1.0, 1.0];
        let x = from_columns(&[&age, &treated], true).unwrap();
        assert_eq!((x.nrows(), x.ncols()), (3, 3));
        assert_eq!([x[(1, 0)], x[(1, 1)], x[(1, 2)]], [1.0, 41.0, 1.0]);
        let without = from_columns(&[&age], false).unwrap();
        assert_eq!((without.ncols(), without[(2, 0)]), (1, 52.0));
        assert!(matches!(
            from_columns(&[], true),
            Err(Error::Input(InputError::Empty { .. }))
        ));
        assert!(matches!(
            from_columns(&[&age, &treated[..2]], true),
            Err(Error::Input(InputError::Length { .. }))
        ));
        assert!(matches!(
            from_columns(&[&[1.0, f64::NAN]], false),
            Err(Error::Input(InputError::NotFinite { row: 1, .. }))
        ));
    }

    #[test]
    fn invalid_input_is_an_error() {
        let x = design(&[&[1.0, 1.0], &[1.0, 0.0], &[1.0, 2.0]]);
        let check = |w: &[f64], groups: Option<&[usize]>, tol: f64| {
            independent_columns(x.as_ref(), w, groups, tol).unwrap_err()
        };
        assert_eq!(
            check(&[1.0, -1.0, 1.0], None, 1e-8),
            Error::Input(InputError::Domain {
                what: "weights",
                value: -1.0,
                domain: "[0, inf)",
                row: None
            })
        );
        assert_eq!(
            check(&[1.0, 1.0, f64::NAN], None, 1e-8),
            Error::Input(InputError::NotFinite {
                what: "weights",
                row: 2,
                column: None
            })
        );
        assert!(matches!(
            check(&[1.0; 3], Some(&[0, 1]), 1e-8),
            Error::Input(InputError::Length { .. })
        ));
        assert!(matches!(
            check(&[1.0; 3], None, -1.0),
            Error::Input(InputError::Domain {
                what: "tolerance",
                ..
            })
        ));
    }

    #[test]
    fn selections() {
        let x = Mat::from_fn(3, 3, |i, j| (i * 3 + j) as f64);
        let kept = select_columns(x.as_ref(), &[true, false, true]);
        assert_eq!((kept.ncols(), kept[(2, 1)]), (2, 8.0));
        let rows = select_rows(x.as_ref(), &[2, 2, 0]);
        assert_eq!((rows.nrows(), rows[(1, 0)], rows[(2, 2)]), (3, 6.0, 2.0));
    }
}
