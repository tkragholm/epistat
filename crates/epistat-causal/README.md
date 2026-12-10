# epistat-causal

```rust
use epistat_causal::Family;
use epistat_causal::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n = 200;
    let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64 / 10.0).collect();
    let statin: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 4).collect();
    let mace: Vec<bool> = (0..n)
        .map(|i| (i * 13) % 10 < 4 + usize::from(statin[i]) * 2)
        .collect();
    let clinic: Vec<i64> = (0..n).map(|i| (i % 20) as i64).collect();
    let cohort = Table::builder()
        .col("age", &age)
        .col("statin", &statin)
        .col("mace", &mace)
        .col("clinic", &clinic)
        .build()?;

    // AIPW with logistic outcome and propensity models of age.
    let aipw = Aipw::new(Estimand::Ate, Family::Binomial)
        .outcome("mace")
        .treatment("statin")
        .terms(["age"])
        .fit(&cohort)?;
    println!("{aipw}");
    let contrast = aipw.contrast();
    assert!(contrast.difference.se.is_some());

    // Inverse probability weighting, standard errors clustered by clinic.
    let ipw = Ipw::new(Estimand::Ate)
        .outcome("mace")
        .treatment("statin")
        .terms(["age"])
        .cluster("clinic")
        .fit(&cohort)?;
    println!("{ipw}");
    Ok(())
}
```

Causal effect estimators for cohort data.

- Augmented inverse probability weighting (AIPW) for binary and continuous
  outcomes: the average effect in the population, on the treated or on the
  controls, as a difference and a ratio of treatment-specific means. The core
  takes the predictions of the outcome and propensity models, and its variance
  is the one of the efficient influence function, which suits predictions from
  cross-fitting. A wrapper fits logistic or generalised linear models and
  gives the variance that accounts for their estimation, valid when only one of
  the two models is right. Persons with extreme propensities can be removed
  before estimation, as `PSweight` trims, with the estimate then referring to
  the persons kept; checked against `PSweight::PStrim` and
  `riskRegression::ate` on the persons kept.

- G-computation for a treatment given once: an outcome model, Gaussian,
  logistic or Poisson, fitted on the observed designs, and its predictions
  under each treatment averaged over everyone, the treated or the controls,
  from the designs with the treatment set to 1 and to 0, so that products of
  the treatment and covariates are allowed. The two means, their difference
  and ratio have the variance of the stacked estimating equations, which
  includes the outcome model, with case weights and clusters. Checked against
  `stdReg::stdGlm` and `riskRegression::ate(estimator = "GFORMULA")`. The
  two regression forms of the doubly robust estimator add a logistic
  propensity model: the outcome model fitted with the inverse probability
  weights of the estimand, or with the inverse propensities as clever
  covariates, then standardised, with the variance of the stacked estimating
  equations of both models. Checked against the infinitesimal jackknife of
  refits written out in R.

- Inverse probability of treatment weighting from a logistic propensity
  model, for the effect in the population, on the treated, on the controls
  and in the overlap population: the Hájek mean of each arm, their difference
  and ratio, and weighted linear or generalised linear outcome models, with
  the M-estimation variance that includes the propensity model or the one
  that takes the weights as known, with case weights and clusters. Checked
  against `WeightIt` (`vcov = "asympt"` and `"HC0"`), which `PSweight`
  agrees with.

- Marginal structural models for a treatment over periods: inverse
  probability of treatment weights from a person-period table, plain and
  stabilised, from one pooled logistic model as `ipw::ipwtm` or a model per
  period as `WeightIt::weightitMSM`, for a treatment that switches freely or
  stays on once started, with their summaries by period and truncation at
  quantiles. The outcome model, linear or generalised linear, over the
  person-period rows or at the end of follow-up, has the variance of the
  stacked estimating equations of every treatment model and the outcome
  model, the truncation limits included, or the one that takes the weights
  as known, with sample weights and clusters. The balance of the covariates
  in each period is given before and after weighting, as `cobalt::bal.tab`.
  Checked against `ipwtm`, `weightitMSM` with `glm_weightit`, `cobalt` and
  the stacked estimating equations written out in R. Censoring weights over
  periods are in `epistat-survival::weighting::pooled`.

- Positivity diagnostics: the propensities of each arm with their quantiles,
  the persons beyond given bounds and outside the common support, and the
  covariate cells with no one in an arm. Checked against `quantile`,
  `MatchIt::matchit(discard = "both")` and `table`.

- Entropy balancing and the covariate balancing propensity score (CBPS) for a
  binary treatment, for the effect in the population, on the treated or on the
  controls. Entropy balancing matches the means, and with `balance_columns` the
  higher moments and products, of the target group exactly, from base weights
  and sample weights, and refuses a target that the group cannot reach. CBPS is
  just or over identified, with a fixed or continuously updated weighting
  matrix. Both give an outcome mean in each group, their difference, or a
  weighted regression, with the variance of the stacked estimating equations of
  the weights and the outcome model, valid with clusters. Non-parametric CBPS
  is not implemented.

- Weights from the generalised propensity score, as `WeightIt` with `method =
  "glm"`: for a treatment with several levels from a multinomial logistic
  model, for the ATE or the ATT of a focal level, stabilised or not; for a
  continuous treatment from a normal linear model, stabilised by the marginal
  normal density. Outcome models, linear or generalised linear, have the
  variance of the stacked estimating equations of the weights and the outcome,
  valid with clusters, and the balance of each covariate is given before and
  after weighting. Checked against `WeightIt`'s weights and its M-estimation
  covariance. Other densities for a continuous treatment and truncation of
  the weights are not implemented.

- The parametric g-formula for time-varying treatments and confounders on
  person-period data, as `gfoRmula::gformula`: logistic and linear models for
  binary and normal covariates with lags, cumulative averages, lagged
  cumulative averages, interactions and restrictions (absorbing covariates
  among them), a survival outcome with a competing event or a binary or
  continuous outcome at the end of follow-up, and the natural course with
  static, scheduled, threshold and dynamic strategies at all or some periods.
  It gives the risks or means, their ratios and differences, the Monte Carlo
  standard error of each, and a nonparametric bootstrap over persons with
  percentile or normal limits. Every strategy is simulated from the same
  draws, seeded per person, so the results do not depend on the number of
  threads. The simulated courses can be returned, and the observed risk is
  weighted by the inverse probability of remaining uncensored when censoring
  and its model are given, with the weights cut at a quantile or a value as
  gfoRmula's `ipw_cutoff_quantile` and `ipw_cutoff_value`. Natural direct
  and indirect effects come from simulating the mediator under one strategy
  and the outcome under another, as CMAverse's `gformula` model, with Monte
  Carlo errors and the same bootstrap; with a confounder of the mediator
  that the exposure affects they are the interventional effects. Checked
  against the exact g-formula written out in R. Categorical and truncated
  covariates, restrictions on the outcome model and hazard ratios are not
  implemented.
- Targeted maximum likelihood estimation (TMLE) for a binary or bounded
  continuous outcome, as the R package `tmle` does it: the effect in the
  population by logistic fluctuation, on the treated and on the controls by the
  one-step estimator with `tmle`'s support rule, with the outcome mapped to
  `[0, 1]` and the propensity bounded as `tmle` does. It takes the predictions of
  the two models, or fits a main-terms or per-arm generalised linear model of the
  outcome and a logistic model of the treatment, and gives the variance of the
  efficient influence function. The estimates stay inside the range of the
  outcome. Each arm's fluctuation is checked to solve its score equation after
  the logistic fit, and where the fit does not converge or leaves the score
  away from 0, as under poor overlap, the coefficient is the bracketed root of
  the equation. The weighted fluctuation of `ltmle`, an intercept in each arm
  fitted with the clever covariate as a case weight, is an option. With the
  fitted models the effect in the population also has a stacked variance,
  with the models' score equations under those of the fluctuation and the
  means, which stays valid when one of the two models is wrong. The risk by a time with right censoring is estimated in discrete
  time, on given predictions of the event and censoring hazards, with iterated
  logistic fluctuation of the hazards of each arm, from given predictions of the
  hazards and the propensity or with the logistic models fitted to the data.

- The super learner, as `SuperLearner` fits it: a library of learners behind
  one trait (the mean, generalised linear models with main terms, pairwise
  products or natural splines, the elastic net, or a learner of the
  caller's), cross-validated on folds drawn from a seed, stratified by a
  binary outcome and by cluster, and combined by non-negative least squares
  or the non-negative log-likelihood (`method.NNLS`, `method.NNloglik`).
  Cross-fitted predictions of the outcome and propensity models from any
  learner, for AIPW and TMLE, and cross-validated TMLE on them, the
  fluctuation fitted to the pooled out-of-fold predictions and the variance
  of the fold-centred influence function. Checked against
  `SuperLearner::SuperLearner` on the same folds and against CV-TMLE written
  out in R.

- Instrumental variables: the Wald estimator for a binary instrument with its
  delta-method variance; two-stage least squares with several endogenous
  regressors and instruments, case weights, the model-based covariance and the
  sandwich, robust or clustered, with the small-sample factors of `sandwich`
  and Stata, and the diagnostics of `AER`: the first-stage F and partial R^2
  of each endogenous regressor, Wu-Hausman and Sargan; and two-stage residual
  inclusion with a logistic, Poisson or Gaussian second stage, whose
  covariance is that of the stacked estimating equations of both stages. A
  weak instrument is reported, not refused. Checked against `AER::ivreg` with
  `sandwich`, and the residual inclusion against the stacked sandwich written
  out in R and a bootstrap.

- Inference that holds with weak instruments, for one endogenous regressor
  with one or more instruments, covariates and case weights: the
  Anderson-Rubin test of a null value and its set, homoskedastic or with the
  robust or clustered sandwich (the set with one instrument), and the
  conditional likelihood ratio test of Moreira and its set, homoskedastic.
  The Wald estimator also gives its Fieller set. A set is an interval, a ray,
  the union of two rays, the whole line or empty, and says which. Checked
  against `ivmodel`'s `AR.test` and `CLR`, the Wald test with `sandwich`, and
  the Fieller set written out in R.

- Inverse probability weighting for missing covariates: a logistic model of
  being complete on variables observed on everyone, the outcome among them
  included, and the complete cases weighted by the inverse of the fitted
  probability, stabilised or not, in a linear or generalised linear outcome
  model whose variance stacks the estimating equations of both models, valid
  with clusters. Checked against the analysis and its stacked sandwich
  written out in R. The response model is `epistat-glm`'s, which
  `epistat-survival` also uses for a Cox outcome model with these weights. The
  augmented estimator is not implemented.

- Mediation by regression, as `regmedint`: the controlled direct effect and
  the pure and total natural direct and indirect effects, the total effect and
  the proportion mediated, for a linear or logistic mediator and outcome with
  or without the exposure-mediator interaction, a binary or continuous
  exposure and covariates at given values or their means. The variance is the
  delta method with exact gradients and either each model's covariance or the
  sandwich of both fits, clustered when asked, or a bootstrap of persons or
  clusters. Checked against `regmedint`, its effect functions with the
  sandwich written out in R, and its bootstrap. These are causal effects under
  assumptions of no unmeasured confounding that the data cannot check; a
  Kitagawa decomposition, which assumes nothing causal, is in
  `epistat-stats::decomposition`.

- Marginal natural effects of a binary exposure by weighting, with the ratio
  of mediator probabilities (Hong) or with models of the exposure given the
  mediator (Huber), and interventional effects by g-computation when the
  exposure affects a confounder of the mediator and the outcome, with
  linear or logistic models and Gauss-Hermite quadrature where a normal
  variable enters a nonlinear model. Both give the four nested means, the
  direct and indirect effects and the proportion mediated with the variance
  of the stacked estimating equations, clustered when asked. Checked against
  the estimators and their sandwich written out in R.

- Efficient one-step and targeted estimators of the interventional direct and
  indirect effects with a binary confounder of the mediators and the outcome
  that the exposure affects, or of the natural effects without one (Díaz,
  Hejazi, Rudolph and van der Laan), with one or more mediators. The seven
  nuisance models are fitted by any learner of the super learner's, and
  cross-fitted on given or drawn folds; the variance is that of the efficient
  influence function, clustered when asked. Checked against `medoutcon` at a
  pinned commit on the same folds with glm learners.

- Structural nested mean models by g-estimation: the effect of a binary
  treatment at one or more stages, modified by the history before it, with
  logistic treatment models and linear treatment-free models, solved stage by
  stage from the last. The estimates are those of `DTRreg` with `method =
  "gest"` and `dtr = FALSE`. The variance stacks the estimating equations of
  every stage and treatment model, or takes them as given as `DTRreg` does,
  with sample weights and clusters. Checked against `DTRreg` and the stacked
  sandwich written out in R. The blip can also be on the log scale, for an
  outcome that is 0 or more (doubly robust, the estimates of
  `gesttools::gestSingle` for a binary outcome), or on the logit scale for a
  binary outcome at one stage, with an association model as Vansteelandt and
  Goetghebeur (2003) have it (consistent when the association model and
  either the treatment or the treatment-free model are right); both are
  checked against `gesttools` or the equations solved in R and the stacked
  sandwich. The logit blip is refused at more than one stage: odds ratios do
  not collapse, and the literature has no standard g-estimator for it
  (Vansteelandt and Joffe 2014); the log blip, the g-formula or a marginal
  structural model serve instead. Optimal regimes (`dtr = TRUE`), continuous
  treatments, censoring and structural nested failure time models are not
  implemented.

The risk by a time with right censoring is in `epistat-survival::aipw`, since it
needs the Cox and censoring machinery of that crate.

Case weights and clusters are supported. The estimators of a contrast return
the two means with their difference and ratio, and the influence functions of
both means on the per-unit scale; the standard errors are those of
`epistat_inference::Influence::variance` under the cluster rule of each
estimator's R reference, every person its own cluster without clusters. AIPW,
the balancing weights and the survival TMLE have the `n` divisor without
clusters and the factor `G / (G - 1)` for `G` clusters; TMLE has `tmle`'s
`n - 1` divisor and the factor `G / (G - 1)`. Results do not
depend on the number of threads, and are checked against `riskRegression::ate` and against
estimators written out by hand in R. TMLE is checked against `tmle` with its
learners replaced by `glm`, its weighted fluctuation against `ltmle`, its
stacked variance against the estimating equations stacked in R, and its
survival form against the estimator written out in R. Entropy balancing is also checked against `WeightIt` and `ebal`, and
CBPS against `CBPS`, with the variance checked against the infinitesimal
jackknife of the whole procedure and a bootstrap. The g-formula is checked
against `gfoRmula`: exactly where every simulated variable is set by the
strategy, within the Monte Carlo error elsewhere, and against the exact sum over
two periods and the truth of a simulated data-generating process.
