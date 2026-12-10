# Changelog

## [0.5.0] - unreleased

Seeds and folds.

- Every signature takes `Seed`; `Folds::new(count, seed).strata(..).cluster(..).assign(n)` deals folds.
- Errors carry core's `Concept` codes, and a serde feature serialises the shared types.

## [0.2.0] - unreleased

The draws that take parameters now return one error type that carries a stable code, and the crate gains seed derivation and a binomial draw. The streams, the uniforms, the integer draws, the shuffles and the signs return the same numbers as 0.1.3. The draws that take a logarithm, a sine or a cosine move in their last bits and are now the same on every platform (see Changed).

### Breaking changes

- `DrawError` is replaced by `epistat_rng::Error`, a non-exhaustive enum with one variant, `Input`, that wraps `epistat_core::InputError`. It is no longer `Copy` or `Eq`. Code that names the type writes `epistat_rng::Error`, and code that matched on the message text reads `error.code()` through `epistat_core::Classify` instead.
- `Stream::wishart` and `Stream::inverse_wishart` refuse a non-finite entry below the diagonal of `scale_cholesky`. Before, only the diagonal was checked.
- The crate depends on `epistat-core`.

### Added

- `Stream::fill_exp1`, a slice of `Exp(1)` variates with the values of successive `exp1` calls.
- `Error`, which implements `Classify` and converts from `InputError`.
- `derive(base, path)`, the seed at the end of a path of indices, equal to `replicate_seed` folded over the path.
- `replicate_seeds(bootstrap)`, the seed of every replicate of a `Bootstrap`.
- `Stream::binomial(n, p)`, a binomial draw that stays fast for large `n`.
- `mix64`, the SplitMix64 output function without the increment. `splitmix64(x)` is `mix64(x + GAMMA)`.
- `Stream::wishart_from_scale` and `Stream::inverse_wishart_from_scale`, which take the scale matrix itself as an `epistat_core::Covariance` (re-exported here), refuse one with an undefined entry or one that is not symmetric or not positive definite, and factorise it, so the draws are those of `wishart` and `inverse_wishart` with its Cholesky factor. The factor forms stay; a scale passed to them where the factor belongs drew from another distribution without an error.
- `Stream::for_replicate(seed, replicate)`, the stream of a bootstrap replicate: `Stream::seeded(replicate_seed(seed.value(), replicate))` with the root seed as an `epistat_core::Seed`, re-exported here.
- `rademacher_sums`, which draws `rademacher_sum` for several streams at once and returns, per stream, the same value and final state as the single-stream call.
- A `prelude` module, an example at the crate root, and the README example compiled as a doctest.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, so a caller needs no second dependency to use them.

### Changed

- Every `Exp(1)`, Dirichlet, normal, gamma, chi-square, Beta, binomial, Wishart and inverse Wishart draw moves in its last bits. The logarithms are `epistat_kernels::math::ln` and the Box-Muller cosine and sine are `epistat_kernels::math::sin_cos_turns(u2)`, the angle in turns, in place of the platform's `ln` and of `cos` and `sin` of the rounded `2 pi u2`. The draws are the same on every platform and instruction set, except the gamma draws of a shape below 1, which still call the platform's `powf`. `Stream::fill_normals`, `dirichlet_weights` and `dirichlet_scale` form the logarithms, sines and cosines eight at a time.
- `rademacher_sum` and `rademacher_sums` apply each sign by flipping the value's sign bit, without a branch, and run with AVX2 where the CPU has it, through `epistat-kernels`, on which the crate now depends. The sums and the streams are unchanged.

### Deprecated

- `DrawError`, use `Error`. Deprecated items are removed in 0.3.0.
- Deprecated items are hidden from the documentation, and each deprecation note names the release that removes the item, 0.3.0.

### Results

Every draw that takes a logarithm, a sine or a cosine, and every bootstrap that uses one, such as the Bayesian bootstrap's Dirichlet weights and the multiplier bootstraps' normals, moves in its last bits from 0.1.3. See Changed.

## [0.1.3] - 2026-11-19

- Added the distribution draws on `Stream`: normal, gamma, chi-square, beta, Wishart and inverse Wishart.

## [0.1.2] - 2026-11-19

- Published the Python reference of the stream with the crate tests. No change to the public items.

## [0.1.1] - 2026-11-19

- `Stream` can drive `rand` and `rand_distr` distributions.

## [0.1.0] - 2026-11-19

- First release: `Stream`, `splitmix64`, `replicate_seed`, `seeded_id_hash`, bootstrap resampling counts, Dirichlet weights and `rademacher_sum`.
