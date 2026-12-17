//! Dense linear algebra on [faer] whose results do not depend on the number
//! of threads: solves that fall back through a chosen sequence of
//! factorisations, and products over the rows of a design matrix computed in
//! fixed blocks, and the polynomial, B-spline and spline bases of series and regression estimators.
//!
//! A solve that tries Cholesky first and falls back to Bunch-Kaufman and LU
//! when the matrix is not positive definite:
//!
//! ```
//! use epistat_linalg::prelude::*;
//!
//! let a = mat![[4.0, 1.0], [1.0, 3.0]];
//! let b = mat![[1.0], [2.0]];
//! let solution = solve(a.as_ref(), b.as_ref(), &Attempt::SYMMETRIC)?;
//! assert_eq!(solution.method, Method::Cholesky);
//! assert!((solution.x[(0, 0)] - 1.0 / 11.0).abs() < 1e-15);
//! # Ok::<(), epistat_linalg::Error>(())
//! ```
//!
//! The [`prelude`] holds the names a first program uses.
//!
//! ## From R
//!
//! | R | epistat |
//! |---|---|
//! | `solve(a, b)` | `solve(a.as_ref(), b.as_ref(), &Attempt::SYMMETRIC)?.x` |
//! | `solve(a)` | `inverse(a.as_ref(), &Attempt::SYMMETRIC)?.x` |
//! | `qr.solve(a, b)` | `solve::least_squares(a.as_ref(), b.as_ref())?` |
//! | `crossprod(x)` | `gram(x.as_ref())` |
//! | `crossprod(x, y)` | `xtv(x.as_ref(), &y)` |
//! | `MASS::ginv(m)` | `eigen::pinv(&m, k, tolerance)`, for a symmetric $k \times k$ matrix |
//! | `Hmisc::rcspline.eval(x, knots)` | `basis::RestrictedCubic::new(&knots, true)?` |
//! | `splines::ns(x, knots = k, Boundary.knots = b)` | `basis::NaturalSpline::new(&k, b, false)?` |
//! | `model.matrix(~ age + sex, data)` | `design::Design::build(&Terms::new().numeric("age").factor("sex"), &data, Intercept::Included)?` |
//! | `relevel(sex, ref = "M")` in a formula | `Terms::new().factor(Factor::new("sex").reference("M"))` |
//! | `ns(bmi, df = 3)`, `rms::rcs(age, 4)` in a formula | `.spline(Spline::natural("bmi", Knots::df(3)))`, `.spline(Spline::restricted_cubic("age", Knots::harrell(4)))` |
//! | `predict(fit, newdata)`'s model matrix | `coding.apply(&new)?`, with the fit's levels and knots |
//!
//! R's `solve` refuses a matrix whose reciprocal condition number is below
//! machine epsilon. [`solve_with`] does the same with
//! `SolveOptions::new().tolerance(f64::EPSILON)`.
//!
//! [`Mat`] and [`MatRef`] are faer's matrix types,
//! re-exported so that a crate that takes or returns them need not depend on
//! faer itself. [`Side`] is faer's triangle selector for symmetric routines,
//! re-exported for the same reason. [`matmul`], [`Accum`], [`MatMut`], [`Par`]
//! and [`get_global_parallelism`] are faer's general matrix product and the
//! types it takes, for callers that need the product of faer's kernel into
//! their own buffers. faer's factorisation traits are not re-exported: a
//! caller solves through [`solve`](crate::solve()), [`Factor`] or the
//! wrappers of [`solve`](mod@solve), each of which runs on one thread.
//!
//! The modules, each with its own method notes:
//!
//! - [`solve`](crate::solve()) solves with a fallback sequence of
//!   factorisations, each on one thread.
//!   [`cholesky_factor`] is its Cholesky step alone, with faer's dynamic
//!   regularisation as an option, and [`CholeskySolver`] repeats it for many
//!   systems of one size without allocating.
//! - `blocks` holds the products over the rows of a design matrix, computed
//!   in blocks of [`ROW_BLOCK`] rows and added in block order.
//! - [`cholesky`] holds the lower Cholesky factor with a caller-chosen pivot
//!   rule, entry by entry or in place by tiles, with the same bits.
//! - [`design`] builds the model matrix of a list of [`Terms`](design::Terms)
//!   on a table, with coefficient names, factor coding and spline knots kept
//!   for new data, finds linearly independent columns and selects rows and
//!   columns.
//! - [`small`] holds the triangular solves, inverse, log determinant and
//!   quadratic form of a small positive definite matrix on a row-major slice,
//!   in a fixed order of operations.
//! - [`solve`](mod@solve) holds faer's LU, Cholesky and column-pivoted QR
//!   solves, each one faer call on one thread, for code that applies its own
//!   rule to the solution.
//! - [`basis`] holds the polynomial, B-spline, restricted cubic spline and
//!   natural cubic spline bases, Harrell's knot rules and design matrices.
//! - [`convert`] copies between faer's matrices and epistat-core's
//!   [`Matrix`](epistat_core::Matrix) and [`Covariance`](epistat_core::Covariance),
//!   the types results hold.
//! - [`eigen`] holds a Jacobi eigendecomposition of a small symmetric matrix and
//!   the generalised inverse and its quadratic form.
//! - [`serial`] runs the loops over rows on the calling thread, for a caller
//!   that is itself one task of a parallel loop, with the same bits.
//!
//! # Which solve to use
//!
//! | the system | use | why |
//! |---|---|---|
//! | symmetric positive definite, one or a few right-hand sides | [`solve`](crate::solve())`(a, b, &[Attempt::plain(Method::Cholesky)])` | the one route: refuses a matrix that is not positive definite with [`Error::Singular`] |
//! | the same, falling back when it is not positive definite | [`solve`](crate::solve())`(a, b, &Attempt::SYMMETRIC)` | Cholesky, then Bunch-Kaufman, then LU |
//! | the same, near singular and to be ridged | an [`Attempt::ridged`] sequence | records the ridge used in the [`Solution`] |
//! | its inverse | [`inverse`] with the same attempts | `solve` against the identity |
//! | many right-hand sides that arrive one by one | [`Factor::new`], then [`Factor::solve`] | factorises once |
//! | many systems of one size in a hot loop | [`CholeskySolver::solve_into`] | the arithmetic of the Cholesky route without allocating |
//! | a factor that must exist, with pivots regularised | [`cholesky_factor`] with a [`Regularisation`] | faer's dynamic regularisation |
//! | a small matrix whose bits must not depend on faer's kernels | [`cholesky::cholesky_lower`] and [`small`] | fixed loops on row-major slices |
//! | the same for a large matrix | [`cholesky::cholesky_lower_in_place`] | the same bits, by tiles in place and on the rayon pool |
//! | a square system that needs faer's LU or Cholesky itself | [`solve::lu_partial`], [`solve::llt`] | the faer call, on one thread |
//! | the same, refusing an ill-conditioned matrix | [`solve_with`] with a [`SolveOptions`] `tolerance` | [`Error::IllConditioned`] below the reciprocal condition asked for |
//! | least squares | [`solve::least_squares`], or [`solve::least_squares_rank`] for the rank too | column-pivoted QR |
//!
//! # Threads
//!
//! Every factorisation through faer runs on one thread, so no result depends
//! on the number of threads of the calling program.
//! [`cholesky::cholesky_lower_in_place`] runs on the calling program's rayon
//! pool, with each entry of the factor computed by one thread in a fixed
//! order, so its bits do not depend on the number of threads either. faer's routines without a
//! parallelism argument run inside a rayon pool of one thread that the crate
//! builds on first use; a binding sees it as an extra thread named
//! `epistat-linalg`. The products over the rows of a design run in parallel in
//! fixed blocks, added in block order, and on the calling thread inside
//! [`serial::run`], with the same bits.
//!
//! The pool is built once, by the first solve that needs it, and kept for the
//! life of the program. If the operating system refuses to start its thread,
//! that solve panics with the message "a one-thread pool", and so does every
//! later one, since the pool is built again on each try. The crate does not
//! fall back to the caller's rayon pool: there faer would split its work by
//! that pool's thread count, and results would depend on it.
//!
//! The default `parallel` feature turns on faer's rayon support, the pool of
//! one thread and the parallel loops over blocks. Without it the crate is
//! serial, results are the same bit for bit, and it builds for WebAssembly.
//!
//! # Errors
//!
//! Every fallible function returns [`Error`], whose `Input` variant carries
//! epistat-core's `InputError`. Its [`Classify::code`] is one of core's
//! [`Concept`]s, and its origin is `"epistat-linalg"`.
#![warn(missing_docs)]

pub mod basis;
mod blocks;
pub mod cholesky;
pub mod convert;
pub mod design;
pub mod eigen;
mod error;
mod factor;
pub mod serial;
pub mod small;
pub mod solve;

pub use blocks::{
    BlockSum, ROW_BLOCK, block_scaled_gram, block_xtv, congruence, gram, matvec_into,
    row_scaled_gram, weighted_gram, weighted_xtz, xtv,
};
pub use error::{Error, weight_error};
pub use factor::{
    Attempt, CholeskySolver, Factor, Method, Regularisation, Ridge, Solution, SolveOptions,
    cholesky_factor, inverse, solve, solve_with,
};
pub use faer::linalg::matmul::matmul;
pub use faer::{Accum, Mat, MatMut, MatRef, Par, Side, get_global_parallelism, mat};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::spec::Setter;
pub use epistat_core::{Classify, Concept, ErrorKind, InputError, TermGroup};

/// Whether every entry of `matrix` is finite.
#[must_use]
pub fn is_finite(matrix: faer::MatRef<'_, f64>) -> bool {
    (0..matrix.ncols()).all(|j| (0..matrix.nrows()).all(|i| matrix[(i, j)].is_finite()))
}

/// The names a first program uses, for `use epistat_linalg::prelude::*;`.
///
/// It holds core's prelude and the terms of a design, which every model's
/// specification takes. The factorised matrix [`Factor`] is left out, since
/// `Factor` in a prelude names the factor of a design, [`design::Factor`].
///
/// ```
/// use epistat_linalg::prelude::*;
///
/// let x = mat![[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]];
/// let xtx = gram(x.as_ref());
/// let xty = xtv(x.as_ref(), &[2.0, 4.0, 5.0]);
/// let beta = solve(xtx.as_ref(), xty.as_ref(), &Attempt::SYMMETRIC)?;
/// assert!((beta.x[(1, 0)] - 1.5).abs() < 1e-12);
/// # Ok::<(), epistat_linalg::Error>(())
/// ```
pub mod prelude {
    pub use crate::design::{Design, Factor, Intercept, Knots, Spline, Terms};
    pub use crate::{
        Attempt, CholeskySolver, Mat, MatRef, Method, Ridge, Side, Solution, SolveOptions, basis,
        cholesky, cholesky_factor, convert, design, eigen, gram, inverse, mat, small, solve,
        solve_with, weighted_gram, weighted_xtz, xtv,
    };
    pub use epistat_core::prelude::*;
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
