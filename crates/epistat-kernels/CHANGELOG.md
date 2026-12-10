# Changelog

## [0.5.0] - unreleased

The first release, with the other crates at 0.5.0: numerical kernels with the same bits on every CPU, instruction set and thread count, vectorised where that pays. A kernel over many values is compiled for each instruction set and chosen for the CPU at run time. The functions of `math` are written in plain IEEE operations, so they give the same bits on every platform, which the platform's maths library does not.

### Added

- `lanes`: `sum`, `dot`, `sum_map`, `sum_map2`, `sum_map3` and `sum_indexed` over eight fixed lanes, in the order of `epistat_stats::sum::lanes`.
- `finite`: `first_non_finite` and `first_failing`, the first position that fails a test, sixteen values at a time.
- `signs`: `lane_sums`, signed sums of several replicates side by side, and `signed_dot`, a dot product with signs read from random bits.
- `tiles`: `solve_panel` and `update_trailing`, the inner steps of a tiled Cholesky factorisation.
- `rank_one`: `add_rows` and `add_listed_rows`, `sum c_i x_i` and the lower triangle of `sum c_i x_i x_i'` over a run of rows.
- `math`: `exp`, `exp_m1`, `ln`, `ln_1p`, `log1p_exp` and `expit`, each as a scalar function and over a slice (`exp_into`, `exp_in_place` and so on), with the same bits at every level and within 1 ulp (2.3 for `expit`) of the exact result.
- `math::pow` and `pow_into`: `x^y` from a double-double logarithm and the exponential of `exp`, with the same bits at every level and within 1 ulp of the exact result for any `y`, over two slices eight values at a time or one value at a time.
- `math`: `sin`, `cos`, `tan`, `atan`, `atan2`, `asin`, `acos`, `hypot`, `log2`, `log10`, `sinh`, `cosh`, `tanh` and `atanh`, one value at a time, from the `libm` crate pinned at 0.2.16, whose bits are the same on every CPU; and `powi`, repeated squaring in the order that `f64::powi` uses for an exponent known only at run time.
- `math::sin_cos_turns` and `sin_cos_turns_into`: the sine and cosine of `2π t`, within 1 ulp and with the same bits at every level, for the Box-Muller normal draws.
- `level`, the CPU's level, and `run`, a closure compiled for a level.
- With the `test-levels` feature, `levels` and `same_at_every_level`, for tests that run a kernel at every level the CPU has.
- The workspace routes every maths call that is not exact in IEEE arithmetic through `math`, and clippy bans the std functions it replaces.
