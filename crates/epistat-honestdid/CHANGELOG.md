# Changelog

## [0.5.0] - unreleased

Every specification reads a `Table` through named roles, `fit(&data)`, and keeps its slice and bound-data forms under `engine`. Setters take the names of the workspace's one vocabulary. A fit that did not converge is refused with the fit inside, `FitError::Refused`, unless its `policy` accepts it. Errors carry core's `Concept` codes, results keep their fields private behind accessors, and the prelude holds core's prelude and the crate's own types.

To upgrade, put the data in a `Table` (`Table::builder().col("name", values)`), set the columns and options with the specification's setters, and call `fit(&data)`; code that passes slices calls the same names under `engine`. Where a fit came back with a convergence flag, match `FitError::Refused` to read it, or accept it ahead with `policy(FitPolicy::strict().accept_non_convergence())`. Compare error codes with `Concept` values rather than strings, and read results through their accessors.

- `Sensitivity`, `JointPath` and `Pretrends` are specifications with a status per row.
- `Sensitivity` and `JointPath` solve their programs in unit scale: the coefficients divided by the largest standard error, with the values of `M`. An outcome in large units, such as an income, solves as the same outcome in small units does. Results move in their last digits.
- `JointPath` takes the linear-trend bound, for the periods or given weights.
- `SensitivitySummary::original` is the estimate of the target under exact parallel trends, and `to_table` has it as `estimate` and `se`.
- `Calibration` is `JointCalibration`, so it does not share a name with survival's calibration.
- The least-favourable critical value is exact without a `Shape`, under the relative-magnitude restriction and under the smoothness restriction with more than one post-treatment period. It was simulated, as in `HonestDiD`, so `C-LF` intervals move by the simulation error, do not depend on the draws or the seed, and are faster to compute. With a `Shape` it is still simulated.
- Results move in the last bits, because the crate's maths goes through epistat-kernels, which gives the same bits on every platform.

## [0.1.0] - unreleased

First release of `epistat-honestdid`. It holds the HonestDiD sensitivity analysis that `did_methods` (last release 0.2.0 on crates.io) kept in its `honest` module, which `epistat-did` continues without. Take an `epistat_core::EventStudy` from `epistat-did` or any other estimator.

### Added

- The feature `parallel`, on by default, which passes `parallel` on to the epistat crates this one builds on. Without it faer runs on one thread.
- `honest::original`, `honest::summarize` and `honest::joint_path`: the sensitivity analysis of Rambachan and Roth, with smoothness and relative-magnitude restrictions and their sign and monotonicity variants, the identified set, fixed-length and conditional confidence sets and their hybrids for any linear combination of the post-treatment coefficients, the breakdown value, and joint confidence regions for the post-treatment path.
- `honest::smoothness_bound_from_pretrends`.
- `pretrends::power`: the power of the pre-trends test and the bias after passing it (Roth, 2022), with the probability that no pre-period coefficient is significant, the conditional means, the Bayes factor, the likelihood ratio and the slope of a linear violation detected with a given power. Every probability comes with the standard error of its evaluation.
- `Error` with `Classify` and stable codes. A failed solver is `Error::Solver { program, status }` with a `SolverStatus` of `Setup`, `Infeasible`, `Unbounded` or `NotConverged`.
- Simulations take a `Bootstrap` or simulation setting from the caller, and there is no default seed. Only the methods that draw need one: `HonestOptions::least_favorable` and `JointPathOptions::least_favorable` are `Option<Bootstrap>`, read by the `C-LF` hybrid alone, and both options have a `Default`. Pointwise levels are `epistat_core::Level`. Results do not depend on the number of threads.
- `Restriction` takes its values as a `Grid`, `Grid::Default` for `HonestDiD`'s default grid or `Grid::Values`, which must not decrease. `SensitivitySummary::breakdown` returns a `Breakdown { value, exact }`, where `exact` is false when every row excludes zero.
- An event study whose relative periods, with the reference among them, are not consecutive is refused, since the restrictions compare neighbouring periods.
- Rows of the identified set have no confidence interval: `SensitivityRow::interval` is `None` for them and the set is in `identified`.
- `smoothness_bound_from_pretrends` takes its level as a `OneSided` level, and `PretrendOptions::critical` is a `Critical::Level` or `Critical::Value` in place of a level and a threshold that overrode it. `Surface::new` takes a `Seed`.
- Each error variant's documentation starts with its code, such as `honestdid.solver`, and a test checks that every code is named.
- `epistat_honestdid::prelude`, a "From R" table in the crate documentation, and a README example, from `att_gt` to the sensitivity analysis, that is compiled as a doctest.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, wrapped errors under a crate-named alias such as `InferenceError`, so a caller needs no second dependency to use them.
- `honest::summarize_many`: one summary per target for several targets of one event study. Under the relative-magnitude restriction the targets share the least-favourable draws and the constraint systems; each summary has the bits of `summarize` for its target alone.
- `JointPathRegion::critical_value` is an `f64` under every calibration: the simulated max-`|t|` value under `Calibration::Gaussian` and the normal quantile of the pointwise level under `Calibration::Bonferroni`. A caller that read `critical_value.unwrap_or_else(..)` reads the field.
- Every entry point refuses a covariance that is not positive semi-definite with `Error::NotPositiveDefinite`, where the smoothness intervals factored it with a ridge.
- The smoothness FLCI takes the weights of smallest variance in closed form, so that its centre moves by rounding when its input does; at `M = 0` a cone program had resolved them only to the square root of its tolerance, and a change of `1e-14` in the covariance moved the centre by up to `3e-2` of the half-length. The conditional sets under the smoothness restriction report the outermost accepted grid points, as `HonestDiD` does, also where the accepted points form several runs.

### Results

No released result changes in the epistat crates. Compared with `did_methods` 0.2.0, the smoothness rows move: the FLCI, because it takes its weights in closed form at the smallest standard deviation (at `M = 0` by about `2.5e-5` absolute in the test case, elsewhere by about `1e-12` relative), and the conditional sets with several runs of accepted points, which now reach their outer ends. The other rows move in the last bits, because no computation uses fused multiply-add and the sums run over fixed lanes.
