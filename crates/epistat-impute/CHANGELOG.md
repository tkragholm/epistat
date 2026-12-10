# Changelog

## [0.5.0] - unreleased

Every specification reads a `Table` through named roles, `fit(&data)`, and keeps its slice and bound-data forms under `engine`. Setters take the names of the workspace's one vocabulary. A fit that did not converge is refused with the fit inside, `FitError::Refused`, unless its `policy` accepts it. Errors carry core's `Concept` codes, results keep their fields private behind accessors, and the prelude holds core's prelude and the crate's own types.

To upgrade, put the data in a `Table` (`Table::builder().col("name", values)`), set the columns and options with the specification's setters, and call `fit(&data)`; code that passes slices calls the same names under `engine`. Where a fit came back with a convergence flag, match `FitError::Refused` to read it, or accept it ahead with `policy(FitPolicy::strict().accept_non_convergence())`. Compare error codes with `Concept` values rather than strings, and read results through their accessors.

- `Impute` is a specification on a table; imputed bool columns come back as bool columns.
- An imputation regression's refusal is carried in impute's error.
- `Imputed::shifted` moves the imputed values of a continuous column by a delta, for a sensitivity analysis to data missing not at random.
- Results move in the last bits, because the crate's maths goes through epistat-kernels, which gives the same bits on every platform.

## [0.1.0] - unreleased

First release of `epistat-impute`: multiple imputation by chained equations as R's `mice` does it, for continuous, binary and nominal variables.

### Added

- The feature `parallel`, on by default, which passes `parallel` on to the epistat crates this one builds on. Without it faer runs on one thread.
- `epistat_impute::prelude`, a compiled example and a "From R" table in the crate documentation, and a README example that is compiled as a doctest.
- `ImputeOptions` and `ImputeSpec` have a hidden field, so an options literal ends in `..ImputeOptions::default()` and a spec comes from `ImputeSpec::default_for`; a new option is then not a breaking change.
- `impute` with `ImputeSpec`, `ImputeOptions` (with `mice`'s defaults of 5 data sets and 5 iterations) and a seed, an `epistat_core::Seed` (re-exported), which is an argument and has no default. The methods are `norm` (linear regression with a parameter draw), `pmm` (predictive mean matching with a sorted donor search), `logreg` (logistic regression with `mice`'s augmentation rows), `polyreg` (multinomial regression with coefficients drawn from their sampling distribution, where `mice` ignores that uncertainty), `sample` (random draws of observed values) and passive columns computed from the others.
- `ImputeSpec::default_for` gives `mice`'s default methods and returns `Result`: an incomplete ordered column, for which `mice` would use ordered logistic regression, is `Error::NoMethod` naming the column where the spec is made.
- Column names: `Incomplete::with_names`, `names`, `name` and `column` (by name, `Error::UnknownColumn`, `impute.unknown_column`; a repeated name is `Error::DuplicateName`, `impute.duplicate_name`), `ImputeSpec::set_method` and `set_predictors` by name, and `Error::column` for the column an error names, which `Incomplete::name` turns into its name.
- A predictor list per column, a visit order, and counts of the repairs made: predictors dropped for collinearity and fits that needed augmentation.
- `nelson_aalen` with `Ties`: the Nelson-Aalen cumulative hazard at each person's own time, with `mice`'s tie rule or the textbook one, for use with the event indicator as predictors of an incomplete covariate (White and Royston).
- A trace of the mean and variance of the imputed cells by iteration.
- A linear regression whose coefficient covariance or dispersion is undefined is `Error::Covariance`, as a logistic one is, rather than drawn with that entry as 0. With fewer observed values than `donors`, predictive mean matching takes every observed value as a donor, as `mice` does.
- `Imputed` keeps the data it was imputed from, shared and not copied (`Imputed::data`), so `Imputed::completed(set)` and the pooling take no data argument and cannot be handed another data set of the same shape.
- `Imputed::pool` and `pool_vector`: the completed data sets are analysed by a closure and pooled by Rubin's rules through `epistat-inference::pooling`, for a scalar or a vector. The closure returns an `Analysis`, built by `Analysis::with_se` or `Analysis::with_variance` so that a standard error cannot be passed as a variance, or a `VectorAnalysis` of estimates and an `epistat_core::Covariance`. The complete-data degrees of freedom are a `Dfcom` (`Infinite`, `Finite`, with the `residual` and `events` rules of `mice`); `Dfcom::Infinite` differs from `mice`, which takes the residual degrees of freedom of the analysis model. A covariance with an undefined entry is `Error::UndefinedCovariance` (`impute.undefined_covariance`).
- Every draw comes from an `epistat-rng` stream seeded by chain, iteration, column and row, so the imputed values are the same on any number of threads.
- `Error`, the one error of the crate, with the shared `InputError` for invalid input and a stable code for every variant through `Classify`.
- Not included: ordered logistic imputation, post-processing, multivariate blocks and substantive-model-compatible imputation.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, wrapped errors under a crate-named alias such as `LinalgError`, so a caller needs no second dependency to use them.
- Each error variant's documentation starts with its code, and a test checks that every code is named.

### Results

No released result changes.
