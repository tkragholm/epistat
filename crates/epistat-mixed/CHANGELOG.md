# Changelog

## [0.5.0] - unreleased

Every specification reads a `Table` through named roles, `fit(&data)`, and keeps its slice and bound-data forms under `engine`. Setters take the names of the workspace's one vocabulary. A fit that did not converge is refused with the fit inside, `FitError::Refused`, unless its `policy` accepts it. Errors carry core's `Concept` codes, results keep their fields private behind accessors, and the prelude holds core's prelude and the crate's own types.

To upgrade, put the data in a `Table` (`Table::builder().col("name", values)`), set the columns and options with the specification's setters, and call `fit(&data)`; code that passes slices calls the same names under `engine`. Where a fit came back with a convergence flag, match `FitError::Refused` to read it, or accept it ahead with `policy(FitPolicy::strict().accept_non_convergence())`. Compare error codes with `Concept` values rather than strings, and read results through their accessors.

- `Lmm` and `Glmm` are specifications fitted from a table under a fit policy; Glmm's `nAGQ` is `quadrature`.
- Results move in the last bits, because the crate's maths goes through epistat-kernels, which gives the same bits on every platform.

## [0.1.0] - unreleased

First release of `epistat-mixed`: linear and generalised linear mixed models with one grouping factor, fitted as `lme4` fits them, in time linear in rows and groups.

### Added

- The feature `parallel`, on by default, which passes `parallel` on to the epistat crates this one builds on. Without it faer runs on one thread.
- `epistat_mixed::prelude`, a compiled example and a "From R" table in the crate documentation, and a README example that is compiled as a doctest.
- `Lmm`: linear mixed models with a random intercept and optionally one random slope with an unstructured covariance, by REML or ML, as `lme4::lmer`. After one pass over the rows each evaluation of the profiled criterion costs `O(G q p^2)` for `G` groups, and its gradient is in closed form.
- `Glmm`: binomial (logit) and Poisson (log) models with a random intercept by the Laplace approximation or adaptive Gauss-Hermite quadrature, as `lme4::glmer` with `nAGQ` of 1 or more, with a closed-form gradient of the approximated likelihood.
- Fixed effects with their covariance, variance components, the log likelihood with the family's constants, conditional modes with their conditional variances, and the intraclass correlation where it is defined. Singular fits are reported with the variance at exactly 0.
- `MixedData`: the data of both models as one checked view of the design, the response, the group of each row, and optionally a random-slope variable, prior weights and an offset.
- `Lmm` and `Glmm` have a hidden field, so a literal ends in `..Lmm::default()` or `..Glmm::binomial()` and the like; a new option is then a minor change.
- `evaluate` on both models, for evaluation at given variance parameters.
- `Error`, the one error of the crate, with the shared `InputError` for invalid input and a stable code for every variant through `Classify`.
- Fits name their fixed effects `coefficients` and their covariance `covariance`, a `Covariance` in both models; a generalised fit whose Hessian is not positive definite has every entry `None`.
- `Tidy` on `LmmFit` and `GlmmFit`: the fixed effects with Wald intervals on the normal reference, named by `MixedData`'s `.names(&[..])`, log odds or log rate ratios for the generalised model, and `glance` with the log likelihood, AIC and BIC counting the variance parameters, as `lme4`'s.
- `require_converged` on both fits, which are `#[must_use]` with a message naming `convergence`, and `Error::NotConverged` (`mixed.not_converged`).
- `LmmFit::mode(label)` and `GlmmFit::mode(label)`, the conditional modes of a group by its label.
- `Nodes::{Laplace, Adaptive(k)}` in place of a bare number of quadrature nodes, and `Glmm::binomial()` and `Glmm::poisson()`, the two family and link pairs the model fits.
- `MixedData` refuses a weight that is not positive when it is built, where `Lmm` refused it at the fit and `Glmm` took it.
- `quadrature`: Gauss-Hermite rules for the standard normal density, as `lme4::GHrule`.
- Results do not depend on the number of threads.
- Not included: several grouping factors, nested or crossed random effects, random slopes in generalised models, other families and links, and standard errors of the variance components of linear models.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, wrapped errors under a crate-named alias such as `LinalgError`, so a caller needs no second dependency to use them.
- Each error variant's documentation starts with its code, and a test checks that every code is named.

### Results

No released result changes.
