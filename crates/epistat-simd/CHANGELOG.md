# Changelog

## [0.1.0] - unreleased

The first release: vector kernels compiled for each instruction set and chosen at run time, with the same bits at every one.

### Added

- `lanes`: `sum`, `dot`, `sum_map`, `sum_map2`, `sum_map3` and `sum_indexed` over eight fixed lanes, in the order of `epistat_stats::sum::lanes`.
- `level`, the CPU's level, and `run`, a closure compiled for a level.
- With the `test-levels` feature, `levels` and `same_at_every_level`, for tests that run a kernel at every level the CPU has.
