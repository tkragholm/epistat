# epistat

Rust crates for statistics in epidemiology and register research: survival
analysis, regression, epidemiological measures, matching, causal estimators,
difference-in-differences and the tools of register data. They are written
for analyses of large population registers, where a study runs on millions
of people and its numbers must come out the same on every run. Most methods
follow an R package and are tested against reference values computed with
it, and each crate's documentation has a table from the R call to the
epistat call, so an R user can find the function they know.

## Getting started

The `epistat` crate gathers the others behind one feature each. Its default
features are `survival`, `glm` and `epi`; name the others you need, or `all`:

```toml
[dependencies]
epistat = { version = "0.5", features = ["matching", "did"] }
```

```rust
use epistat::prelude::*;

fn main() -> Result<(), epistat::Error> {
    let data = Table::builder()
        .col("time", [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0])
        .col("status", [1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0])
        .col("arm", ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "b", "a"])
        .build()?;

    // coxph(Surv(time, status) ~ arm)
    let cox = Cox::new(Surv::right("time", "status"))
        .terms(Terms::new().factor("arm"))
        .fit(&data)?;
    println!("{cox}");
    println!("hazard ratio {}", cox.ratio("arm[b]")?);
    Ok(())
}
```

Each crate can also be used on its own, as `epistat-survival` and so on.

## Crates

| Crate | Feature | Contents | R counterparts |
|---|---|---|---|
| [`epistat`](crates/epistat) | | The crates below behind one feature each, and a common prelude | |
| [`epistat-arrow`](crates/epistat-arrow) | `arrow` | Arrow record batches as tables without copying, and result tables as batches | |
| [`epistat-causal`](crates/epistat-causal) | `causal` | AIPW, TMLE, entropy balancing, CBPS and the parametric g-formula | `riskRegression::ate`, `tmle`, `WeightIt`, `CBPS`, `gfoRmula` |
| [`epistat-core`](crates/epistat-core) | always on | The shared types: confidence levels, intervals, estimates, covariances, coefficient tables, codes for labels, the person-period key, civil dates, input checks and error kinds | `broom::tidy` and `glance` for the coefficient tables |
| [`epistat-did`](crates/epistat-did) | `did` | Staggered ATT(g,t) and its aggregations, doubly robust two-period estimators, fixed-effects, imputation, switching and synthetic estimators | `did`, `DRDID`, `fixest::sunab`, `did2s`, `didimputation`, `DIDmultiplegtDYN`, `synthdid`, `etwfe` |
| [`epistat-epi`](crates/epistat-epi) | `epi` | Rates, Mantel-Haenszel and standardised estimates, SIRs, E-values, bias analysis, Rosenbaum bounds, partial identification bounds and balance statistics | `epitools`, `epiR`, `popEpi`, `EValue`, `episensr`, `rbounds`, `bpbounds` |
| [`epistat-frame`](crates/epistat-frame) | `frame` | Joins, groups, sorts and expressions on tables, and Parquet and CSV files, on Arrow's kernels | `dplyr`, `arrow` |
| [`epistat-glm`](crates/epistat-glm) | `glm` | Generalised linear models by IRLS, negative binomial, GEE, ordinal and multinomial models, elastic net and fixed-effects least squares | `glm`, `MASS::glm.nb`, `geepack`, `MASS::polr`, `nnet::multinom`, `glmnet`, `fixest::feols` |
| [`epistat-honestdid`](crates/epistat-honestdid) | `honestdid` | HonestDiD sensitivity analysis of event studies and the power of the pre-trends test | `HonestDiD`, `pretrends` |
| [`epistat-impute`](crates/epistat-impute) | `impute` | Multiple imputation by chained equations | `mice` |
| [`epistat-inference`](crates/epistat-inference) | `inference` | Influence-function and sandwich variances, cluster-robust and bootstrap intervals, pooling and p-value adjustment | `sandwich`, `boot`, `mice::pool`, `p.adjust` |
| [`epistat-kernels`](crates/epistat-kernels) | | Numerical kernels with the same bits on every CPU, instruction set and thread count, vectorised where that pays, for the other crates | |
| [`epistat-linalg`](crates/epistat-linalg) | `linalg` | Dense solves with fallbacks, row-blocked regression products and spline bases on faer | `solve`, `crossprod`, `splines::ns`, `Hmisc::rcspline.eval` |
| [`epistat-matching`](crates/epistat-matching) | `matching` | Treatment-group and risk-set matching under calipers and register constraints, balance and effects after matching | `MatchIt`, `Epi::ccwc`, `optmatch`, `Matching` |
| [`epistat-mixed`](crates/epistat-mixed) | `mixed` | Linear and generalised linear mixed models with one grouping factor | `lme4::lmer`, `lme4::glmer` |
| [`epistat-optim`](crates/epistat-optim) | `optim` | BFGS, Nelder-Mead, Brent, root finding, simplex methods and minimum-cost flow | `optim`, `optimize`, `uniroot` |
| [`epistat-register`](crates/epistat-register) | `register` | Person-time, Lexis splits, ages, code sets, comorbidity indices, drug exposure periods and constant-price deflation | `Epi::splitLexis`, `heaven`, `comorbidity`, `AdhereR`, `kinship2` |
| [`epistat-rng`](crates/epistat-rng) | `rng` | `SplitMix64` streams and bootstrap draws that reproduce across threads, platforms and languages | none: R's `set.seed` streams are not reproduced |
| [`epistat-semicontinuous`](crates/epistat-semicontinuous) | `semicontinuous` | Two-part, Tweedie, log-normal and marginalised two-part models for outcomes such as costs | `glm` two-part fits, `statmod::tweedie` |
| [`epistat-sequences`](crates/epistat-sequences) | `sequences` | Optimal-matching and Hamming distances, k-medoids, silhouettes and typology validation for state sequences | `TraMineR::seqdist`, `WeightedCluster` |
| [`epistat-stats`](crates/epistat-stats) | `stats` | Distribution functions, sample quantiles, sums, weighted moments and k-means | `stats` (`pnorm`, `qt`, `quantile`, `kmeans`) |
| [`epistat-survival`](crates/epistat-survival) | `survival` | Cox, Fine-Gray and multi-state regression, Kaplan-Meier, Aalen-Johansen, pseudo-observations and prediction metrics | `survival`, `cmprsk`, `mstate`, `riskRegression`, `flexsurv` |
| [`epistat-testkit`](crates/epistat-testkit) | | Tolerances, bit fingerprints, thread-count checks and R reference files, for tests | |

## Determinism

Every estimator gives the same bits on the same input whatever the number of
threads, and bootstrap replicate `r` depends on the seed and `r` only. Between
platforms the last bits can differ, because the system's mathematical library
(libm) and the vector instructions that faer selects at run time differ.

## Minimum Rust version and licence

The minimum supported Rust version is 1.100. Licensed under either of MIT or
Apache-2.0, at your option.

## Reference implementations

The tests compare results with the R and Python packages below, through
reference values that scripts in each crate's `tests/data` (`tests/r` in
`epistat-semicontinuous`) write with them. Nothing in epistat is copied from
these packages. The reference data and the scripts that write them are left
out of the published packages.

- `AdhereR` (register): treatment episodes of drug supply, `compute.treatment.episodes`.
- `AF` (glm, survival): attributable fractions, `AFglm` and `AFcoxph`, run from the archived package's source.
- `bacondecomp` (did): the Goodman-Bacon decomposition of two-way fixed effects, `bacon`.
- `boot` (matching): bootstrap intervals, `boot.ci`.
- `brant` (glm): the Brant test of proportional odds.
- `CBPS` (causal, matching): covariate balancing propensity score weights and coefficients.
- `cmprsk` (survival): Fine-Gray regression and cumulative incidence, `crr` and `cuminc`.
- `comorbidity` (register): Charlson and Elixhauser flags and scores.
- `contdid` (did): the average causal response to a continuous dose, `cont_did`.
- `DasGuptR` (epi): Das Gupta's rate decomposition.
- `designmatch` (matching): pair matching with fine balance, `bmatch`.
- `did` (did): group-time ATTs, their aggregations and the multiplier bootstrap, `att_gt`, `aggte` and `mboot`.
- `did2s` (did): two-stage difference-in-differences.
- `didimputation` (did): the imputation estimator of Borusyak, Jaravel and Spiess.
- `DIDmultiplegtDYN` (did): dynamic effects of de Chaisemartin and D'Haultfoeuille, `did_multiplegt_dyn`.
- `DRDID` (did): doubly robust, outcome regression and IPW difference-in-differences for panels and repeated cross-sections.
- `ebal` (causal): entropy balancing weights for the ATT.
- `Epi` (inference, matching, register, survival): risk-set sampling, Lexis splitting and linear contrasts, `ccwc`, `splitLexis`, `timeBand` and `ci.lin`.
- `episensr` (epi): bias analysis for misclassification, selection and confounding, simple and probabilistic.
- `etm` (survival): Aalen-Johansen transition probabilities.
- `etwfe` (did): extended two-way fixed effects, linear and GLM, with `emfx`.
- `EValue` (epi, matching): E-values for ratios, differences and hazards.
- `eventglm` (survival): regression on pseudo-observations, `cumincglm` and `rmeanglm`.
- `fixest` (did, glm): fixed-effects OLS, `sunab` and event-study regressions, `feols` and `fixef`.
- `flexsurv` (survival): Royston-Parmar spline models, `flexsurvspline`.
- `gee` (glm): generalised estimating equations.
- `geepack` (glm, survival): GEE fits and regression on pseudo-values, `geeglm` and `geese.fit`.
- `gfoRmula` (causal): the parametric g-formula, with censoring.
- `glmnet` (glm, matching, semicontinuous): elastic-net paths and cross-validation.
- `heaven` (matching, register): exposure density sampling, drug exposure periods and the Danish Charlson index.
- `HonestDiD` (did, honestdid): the sensitivity analysis of Rambachan and Roth, its confidence sets and FLCI.
- `Hmisc` (linalg): restricted cubic spline bases and knots, `rcspline.eval`.
- `ipw` (survival): point and time-varying treatment and censoring weights, `ipwpoint` and `ipwtm`.
- `kinship2` (register): kinship coefficients of pedigrees.
- `lme4` (mixed): linear and generalised linear mixed models, `lmer` and `glmer`, and Gauss-Hermite rules.
- `marginaleffects` (matching): average effects after matching, `avg_comparisons`.
- `MASS` (glm): negative binomial and proportional odds models, `glm.nb` and `polr`.
- `Matching` (matching): Abadie-Imbens matching and genetic matching, `Match` and `GenMatch`.
- `MatchIt` (epi, matching): matching methods, matching weights and balance summaries.
- `MatchThem` (matching): matching within multiply imputed data.
- `metafor` (epi): Mantel-Haenszel pooled measures with the Breslow-Day and Tarone tests, `rma.mh`, and Cochran's test of heterogeneity, `rma`.
- `mice` (impute, inference, matching): the imputation steps and Rubin's rules, `mice`, `pool`, `pool.scalar` and `D3`.
- `MissingDiD` (did, Python): the authors' replication code of Testa, Kennedy and Reimherr for a missing pre-treatment outcome, run with numpy, pandas and statsmodels.
- `mitml` (inference): the D1 and D2 pooled tests, `testModels`.
- `mpmath` (stats, Python): regularised incomplete beta and gamma functions at high precision.
- `mstate` (survival): multi-state regression, transition probabilities and the Markov test, `msfit`, `probtrans` and `MarkovTest`.
- `multipleNCC` (survival): inclusion probabilities and weighted Cox fits for nested case-control data.
- `mvtnorm` (honestdid): multivariate normal probabilities for the power of pre-trend tests.
- `nnet` (causal, glm, impute, matching): multinomial logit fits, `multinom`.
- `optmatch` (matching): optimal full and pair matching.
- `ordinal` (glm): cumulative link models, `clm`.
- `popEpi` (epi, register, survival): rates, SIRs, Lexis splitting and Poisson excess hazard models.
- `pretrends` (honestdid): the power of pre-trend tests of Roth.
- `prodlim` (survival): Kaplan-Meier and cumulative incidence curves and jackknife pseudo-values.
- `pseudo` (survival): pseudo-observations for survival, restricted means and cumulative incidence.
- `PSweight` (survival): overlap and matching weights, `SumStat`.
- `quickmatch` (matching): generalised full matching.
- `R` (epi, glm, inference, linalg, optim, stats, survival): `glm`, `lm`, `optimize`, the `p`, `q` and special functions of `stats`, `kmeans`, `p.adjust`, `poisson.test`, `mantelhaen.test` and `splines::ns`.
- `rbounds` (matching): Rosenbaum bounds for the Wilcoxon and Hodges-Lehmann statistics.
- `rcbalance` (matching): refined covariate balance matching.
- `relsurv` (survival): net survival by Pohar Perme, Ederer and Hakulinen, its tests and crude probabilities.
- `riskRegression` (causal, survival): AIPW and g-formula risks, absolute risks, Brier scores, AUC and calibration, `ate`, `CSC` and `Score`.
- `rms` (glm, inference, survival): ordinal regression, spline contrasts and `cph`, `orm` and `Predict`.
- `rSPARCS` (survival): case-crossover referent days.
- `rstpm2` (survival): flexible parametric and excess hazard models with predictions, `stpm2`.
- `sandwich` (glm, matching, survival): robust and cluster-robust covariances, `vcovHC`, `vcovCL` and `estfun`.
- `SCCS` (survival): self-controlled case series, `standardsccs`, `semisccs`, `eventdepenexp` and `samplesize`.
- `season` (survival): the time-stratified case-crossover design, `casecross`.
- `sensitivity2x2xk` (matching): Rosenbaum sensitivity analysis for binary outcomes.
- `sensitivitymv` and `sensitivitymw` (matching): Rosenbaum sensitivity analysis and intervals for matched sets.
- `statmod` (glm, semicontinuous): the Tweedie family of `glm`.
- `stdReg` (survival): standardised survival from Cox models, `stdCoxph`.
- `survival` (stats, survival): `coxph`, `survfit`, `survreg`, `cox.zph`, `clogit`, `cch`, `finegray`, `pyears`, `survdiff`, `concordance`, `royston`, `yates`, `brier`, `survexp`, `pseudo`, `tmerge`, `survSplit` and `cipoisson`.
- `survRM2` (survival): restricted mean survival times, with covariates, `rmst2`.
- `synthdid` (did): synthetic difference-in-differences, its standard errors and effect curves.
- `timeROC` (survival): the time-dependent AUC.
- `tmle` (causal): targeted maximum likelihood with `glm` learners.
- `TrialEmulation` (matching, survival): the sequential trial expansion, its weights and the per-protocol marginal structural model.
- `triplediff` (did): triple differences, `ddd`.
- `TruncatedNormal` (honestdid): truncated normal quantiles.
- `VGAM` (glm): partial proportional odds models, `vglm`.
- `WeightIt` (causal, survival): entropy balancing, overlap and matching weights, and the M-estimation variance of weighted Cox fits.

## Contributing

A crate's integration tests are the modules of one test binary,
`tests/it/main.rs`, so the crate is compiled and linked once for all of them.
epistat-matching and epistat-survival, whose tests are many, have a few such
targets by topic, `tests/<topic>/main.rs`, so that no single test binary
takes too much memory to compile. A new test file goes in the folder of its
target with a `mod` line in that `main.rs`. A test
that needs a process to itself, such as a trybuild suite or one that sets
environment variables for a child process, is a file of its own directly
under `tests/`.

The golden, fingerprint and study-path tests assert their recorded hashes only
on x86_64, where they were recorded on a CPU with AVX2 and FMA. The maths is
the same on every target, as it goes through `epistat-kernels`, but on aarch64
a result that passes through faer's matrix kernels may differ in the last
bits, so there the tests compute the hashes and assert nothing.
`golden_balance_scale` in epistat-matching, whose code calls no faer kernel,
asserts its hashes on every platform.
To check that a change keeps every hash on any target, run
`scripts/hashes.sh before.txt` on the base commit and `scripts/hashes.sh
after.txt` on the head, then `diff before.txt after.txt`. Each line is
`<crate>/<test-file>/<case> <hash>`, and a line that differs is a hash that moved.
The script builds only the test targets that write hashes, and runs only
the test files among them that do. Naming packages after the
output file limits it to those packages, which is enough for a branch that
can only affect them and the packages that depend on them.

Licensed under either of MIT or Apache-2.0, at your option.
