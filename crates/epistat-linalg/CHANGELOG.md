# Changelog

## [0.5.0] - unreleased

Designs and the solves under every model.

- `Terms`, `Factor`, `Spline` and `Knots` build model matrices from typed terms; a column name, a list of names, a factor or a spline converts into `Terms`.
- `Terms::with_contrasts` leaves out the factors that have one level on a table, for terms declared once and fitted to several subsets.
- `serial::run` keeps the row loops of the products and of the Cholesky factor to the calling thread, with the same bits, for a caller that is one task of a parallel loop.
- `SolveOptions` names its limit `tolerance`, R's `tol`. Failures carry core's `Concept` codes.
- The prelude holds core's prelude and the design terms. faer's `Col` is no longer re-exported, so `Col` is core's.

## [0.4.0] - unreleased

The crate has one error type with stable codes, adds restricted and natural cubic splines and a set of small-matrix routines, and no longer offers a `nightly` feature. Results are unchanged from 0.3.1.

### Breaking changes

- `DesignError`, `SolveError` and `basis::KnotError` are replaced by `epistat_linalg::Error`, a non-exhaustive enum with the variants `Input` (wrapping `epistat_core::InputError`), `Singular`, `Boundary`, `OutsideBoundary`, `TooFewKnots`, `TooFewObservations` and `TooFewDistinct`. The old `Length`, `Weight`, `Tolerance`, `Shape`, `NotFinite` and `Unsorted` variants are now `Error::Input`. It is not `Copy` or `Eq`. Match on `Error` or read `code()` through `epistat_core::Classify`, which gives one of core's concepts, such as `input.domain` or `fit.singular`, the same in every epistat crate, and `origin()`, which gives `epistat-linalg`. The aliases `DesignError`, `SolveError` and `basis::KnotError` are removed.
- `Solution` is `#[non_exhaustive]`. Read its fields and do not build it with a struct literal.
- `solve`, `inverse`, `Factor::new` and `Factor::solve` refuse a matrix or right-hand side with NaN or an infinity before they factorise, with `Error::Input` and `InputError::NotFinite` naming the first such entry, and an empty list of attempts with `Error::NoAttempts`. Both were reported as `Error::Singular`, which now means only that no factorisation gave a finite solution.
- The `nightly` feature is removed. It enabled faer's AVX-512 kernels. A program that wants them can turn on faer's `nightly` feature in its own manifest, and results then differ in the last bits on a machine with AVX-512. On x86, last bits also depend on which vector instructions the processor offers.
- The crate depends on `epistat-core` and `epistat-stats`, and its minimum supported Rust version is 1.100, up from 1.85.
- `SolveOptions` has private fields and is written `SolveOptions::new().max_condition(limit)`, so a new option is not a breaking change.
- `basis::Basis` is sealed: the bases of this crate and of the epistat crates built on it implement it, and a type of another crate cannot. Sealing it later would break such an impl.
- `blocks::weighted_xtz` refuses a NaN or infinite `z` with `Error::Input` holding `InputError::NotFinite` at its row, as it refuses such a weight. A finite `z` gives the same bits.

### Added

- The feature `parallel`, on by default. It turns on faer's rayon support, the pool of one thread and the parallel loops over row blocks. Without it the crate is serial, gives the same bits and builds for WebAssembly.
- `convert`, copies between faer's matrices and epistat-core's `Matrix` and `Covariance`: `to_matrix`, `to_mat`, `covariance_from_mat` and `covariance_to_mat`. Results hold the core types so that they do not depend on faer's version.
- `basis::RestrictedCubic`, a restricted cubic spline in Harrell's form, with `RcsScale` for the scaling, as `Hmisc::rcspline.eval`.
- `basis::NaturalSpline`, a natural cubic spline, as `splines::ns`, with prediction at new values and `count_outside` for values beyond the boundary.
- `basis::harrell_knots` and `basis::natural_spline_knots`, the knot rules of those splines.
- `basis::basis_matrix`, the basis evaluated at a vector of values, and `BSpline::nonzero_values_into`, the nonzero basis functions at one value.
- `solve::lu_partial`, `solve::llt` and `solve::least_squares`, dense solves with one factorisation, and `solve::least_squares_rank`, which also returns the numerical rank in a `LeastSquares`.
- `Solution::rcond` and `Factor::rcond`, the estimated reciprocal condition number of the matrix factorised, by Hager's method as LAPACK estimates it. `solve_with` and `SolveOptions` refuse a solution whose condition number is above `max_condition` with the new `Error::IllConditioned`; `Some(1.0 / f64::EPSILON)` is the rule of R's `solve`. `solve` has no limit, as before.
- `small`, solves with a small Cholesky factor: `forward_solve`, `backward_solve`, `cholesky_solve`, `cholesky_inverse`, `log_det_from_cholesky`, `quadratic_form_inverse`, and `solve_dropping_aliased`, which solves normal equations whose columns may be collinear by leaving out each column whose Cholesky pivot, given the columns kept before it, is negligible.
- `cholesky::cholesky_lower_in_place`, the factor of `cholesky_lower` with the same bits, computed in place by tiles and with the `parallel` feature on the rayon pool, several times faster for a matrix of a few thousand rows.
- `cholesky::cholesky_lower` with `Pivot`, and `cholesky_factor` with `Regularisation`, `CholeskySolver` for repeated solves of one dimension, and `eigen::pinv`, the generalised inverse of a symmetric matrix.
- `gram`, `congruence`, `block_scaled_gram`, `block_xtv` and `BlockSum`, products over fixed blocks of rows.
- `design::Terms`, the covariates of a model as a typed list: numeric columns, factors with a reference level, natural and restricted cubic splines with knots by degrees of freedom, Harrell's rule or given, and interactions. An integer column must be declared numeric or a factor.
- `design::Design::build`, the model matrix of terms on an `epistat_core::Table`, written once, column-major, with an `Intercept` the model chooses. Factors are coded by R's rule, and coefficients are named `age`, `sex[M]`, `ns(bmi)[2]` and `exposed:sex[M]`. Its `Coding` keeps the names, the terms with their reference levels, the factor levels and the spline knots, and `Coding::apply` writes the same columns for new rows, refusing a level it did not see.
- A `serde` feature, which serialises terms and codings and deserialises terms.
- `weight_error`, which says what is wrong with a weight vector.
- Re-exports of faer's `Col` and `Par`.
- A `prelude` module, an example and a table of R calls at the crate root, and the README example compiled as a doctest.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, so a caller needs no second dependency to use them.
- Each error variant's documentation starts with its code, and a test checks that every code is named.
- The error of a singular system names the usual fixes: drop a collinear column, add a ridge, or try a pivoting method.

### Changed

- `cholesky_lower_in_place` solves its panels four rows at a time and updates the trailing matrix in register blocks of 4 by 8 entries where the CPU has AVX2, through `epistat-kernels`, on which the crate now depends. The factor keeps its bits.
- `basis::basis_matrix` writes each block of rows into the matrix's columns as it is computed, rather than filling a row-major copy and copying it over on one thread, which halves its peak memory. Results are unchanged.

### Results

No released result changes. Solutions are the same bits as before; `rcond` is computed after the solve from the same factor.

## [0.3.1] - 2026-11-22

- Added a Jacobi eigendecomposition of a small symmetric matrix.
- Re-exported faer's `Mat`, `MatRef` and `Side`, so that dependants reach faer only through this crate.

## [0.3.0] - 2026-11-19

- Undefined results are returned as `None`, and invalid weights are refused.

## [0.2.0] - 2026-11-19

- A factorisation can refuse pivots below a threshold. `Method` and `Attempt` are non-exhaustive.

## [0.1.0] - 2026-11-19

- First release: solves with a sequence of fallback factorisations, row-blocked regression products, B-spline and polynomial bases, design-column pruning, selections and an inverse.
