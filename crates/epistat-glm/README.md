# epistat-glm

```rust
use epistat_glm::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0, 49.0, 36.0, 55.0, 42.0];
    let sex = ["F", "M", "F", "M", "M", "F", "F", "M", "F", "M", "F", "M"];
    let admitted = [false, true, true, false, true, false, false, true, false, true, true, false];
    let data = Table::builder()
        .col("age", &age)
        .col("sex", &sex)
        .col("admitted", &admitted)
        .build()?;
    let fit = Glm::binomial(Link::Logit)
        .outcome("admitted")
        .terms(Terms::new().numeric("age").factor("sex"))
        .fit(&data)?;
    println!("{fit}");
    println!("odds ratio, men {}", fit.ratio("sex[M]")?);
    Ok(())
}
```

Generalised linear models (Gaussian, binomial, Poisson, gamma, Tweedie, negative
binomial with a given shape, and quasi-Poisson and quasi-binomial,
with identity, log, logit, probit and complementary log-log links) fitted by IRLS as
R's `glm.fit` does: the same starting values, step halving and convergence rule, with prior
weights, offsets or exposures, starting coefficients and an optional ridge.
Each model is a specification that reads a table's columns by name and
builds its design from typed terms, every covariance knows its dimension,
and every error is one `Error` with a stable code. `Fit::full_rank` gives the coefficients of a fit
that converged with no aliased column and refuses any other, and
`Glm::predict` gives the means of a fit on new rows. Coefficients,
deviances, iteration counts and standard errors agree with R's `glm()` on
the test fits, and results do not depend on the number of threads.

The `multinom` module fits the multinomial logit, the model of the generalised
propensity score, as `nnet::multinom()` does. The `elastic_net` module fits Gaussian and binomial elastic nets by coordinate
descent as glmnet does, with weights, penalty factors and warm starts, and the
`park` module has the modified Park test of Manning and Mullahy and the classic
Park test. Both are checked against R.

The `negbin` module fits the negative binomial model with its shape estimated by
maximum likelihood, either by the loops of `MASS::glm.nb` or to the maximum, and
reports a Poisson limit where the data are not overdispersed, with a log or an
identity link. The `robust` module
gives sandwich covariances of a fit (HC0, HC1, HC3, clustered) as
`sandwich::vcovHC` and `vcovCL`, the score contributions, the bread and the
influence functions of a fit as `sandwich::estfun`, `sandwich::bread` and their
product, the same influence as an `epistat_inference::Influence` on the per-unit
scale, whose variance is the clustered sandwich, and risk ratios and risk differences of a binary outcome by modified
Poisson and binomial identity regression. Each is checked against R. The
`response` module fits a logistic model of being complete and gives the inverse
probability of response weights for missing data, with what a stacked variance
of a weighted outcome model needs; `epistat-causal` and `epistat-survival` fit
their outcome models on it.

The `absorb` module removes any number of fixed-effect factors (unit, time,
firm and more) from columns, with prior weights, the repeated removal of
singletons and a stopping rule on the weighted level means of the residual
that bounds the distance to the exact projection. It solves by
preconditioned conjugate gradients on the equations left after the largest
factor is eliminated, as fast as alternating projections on well connected
panels and far faster on poorly connected designs, such as workers who
seldom move between firms, where the projections can fail to converge. It
returns the fixed effects with one reference per connected component (two
factors) or `fixest`'s count of references (three or more), and predicts their
sums for new rows, so that a model can be fitted on a subset of the rows (0/1
weights) and the fixed effects carried to the others. The `feols` module fits
linear models on top of it with the iid, HC1 and one-way and multi-way
clustered covariances of `fixest::feols`, including its small-sample
corrections and its counting of nested fixed effects, and the influence of
each row. Both are checked against `fixest` 0.14.2 and against the exact
projections on the dummies, and they scale linearly in the rows without a
dummy design. The within-family (sibling) estimator is `Feols` with the family
as its one factor, and `between_within` splits columns into family means and
deviations.

The `gee` module fits generalised estimating equations with independence,
exchangeable, AR(1) and unstructured working correlations, with the robust,
Mancl and DeRouen and naive covariances. The association parameters are
estimated either by the equations of `geepack::geeglm` or by the moment
estimators of the `gee` package, and both are checked against those packages.
The `ordinal` module fits cumulative link models (logit, probit, complementary
log-log and log-log) as `MASS::polr` and `ordinal::clm` do, with case weights,
an offset, cluster-robust covariances and category-specific coefficients for the
partial proportional odds model, and has the Brant test of proportional odds.

The `attributable` module gives the attributable fraction of an
exposure from a logistic model, cross-sectional or case-control, with a sandwich
standard error, weights and clusters, as `AFglm` of the R package AF. It is checked against R.

The `diagnostics` module gives the residuals of a fit (response, working,
Pearson, deviance and Anscombe), its leverages, standardised and studentised
residuals and Cook's distances, and the deviance and Pearson goodness-of-fit
tests, as R's `residuals.glm`, `hatvalues`, `rstandard`, `rstudent` and
`cooks.distance`. The `prediction` module gives predictions on new rows with
the standard error of the linear predictor and an interval carried through
the inverse link, as `predict.glm(se.fit = TRUE)`. The `nested` module tests
two nested fits, after checking that they share their rows and that one
design lies in the span of the other, and drops each term of a fit in turn,
with the columns of a factor or spline labelled as one term, as `anova` and
`drop1`. The `overdispersion` module has Cameron and Trivedi's test of a
Poisson fit, as `AER::dispersiontest`, and the `hypotheses` module joint
Wald tests of named coefficients and linear combinations of coefficients by
name against the model-based or a sandwich covariance, as
`car::linearHypothesis`, `lmtest::waldtest` and `multcomp::glht`. Each is
checked against R.

The `separation` module finds complete and quasi-complete separation of a
binomial outcome from the data, before any fit, by Konis's linear programme on
the crate's own simplex method, and names the coefficients whose estimates go
to plus or minus infinity, as `detectseparation` does; `Glm` with
`separation: OnSeparation::Refuse` returns that as an error instead of
fitting. It is checked against `detectseparation` 0.4.0.

`Fit::profile_interval` and `Fit::profile_intervals` give profile likelihood
intervals for the coefficients of a fit, as `confint()` on a `glm`: each limit
is the root of the signed square root of the deviance difference, found by
ITP from warm-started constrained fits rather than by R's spline through a
grid. Where separation, or a group of zero counts under the log link, lets a
coefficient move without bound, that limit is infinite. They are checked
against `confint()` and against the same roots found precisely in R.

The `firth` module fits Firth's penalised logistic regression, whose estimates
stay finite under separation, with prior or frequency weights and an offset, as
`logistf` does: the penalised estimates and their covariance, Wald and profile
penalised likelihood intervals, penalised likelihood ratio tests of a set of
coefficients, and the FLIC and FLAC estimates with the intercept corrected. It
is checked against `logistf` 1.26.1. Where `logistf` refits the FLIC intercept
without the weights, this module refits it with them.

The `calibration` module gives the Hosmer-Lemeshow test of predicted risks of
a binary outcome with its table of observed and expected events by group of
risk, as `ResourceSelection::hoslem.test`, and the calibration intercept and
slope of `rms::val.prob`. The `stepwise` module adds each term of a larger
design in turn, as `add1`, selects terms by AIC or BIC backward, forward or
both ways with terms forced in and interactions kept with their main
effects, as `step`, and eliminates terms backward by p-value; the
`selection_bootstrap` module reruns any selection procedure on bootstrap
resamples and reports how often each term is selected and the draws of a
named coefficient. Selection is meant for prediction and description, not
for choosing confounders. The `design` module builds a design from numeric
columns, factors or set ids coded by indicators with a reference level, and
interactions, with the column names and term labels of `model.matrix`, so
that `drop1`, `add1` and `step` treat a factor as one term. Each is checked
against R.

The `zeroinfl` module fits hurdle and zero-inflated count models with Poisson
or negative binomial counts and a logit zero part, as `pscl::hurdle` and
`pscl::zeroinfl`, by Newton's method with the analytic Hessian, and predicts
the mean, the count mean, the zero part's probability and `P(Y = 0)` on new
rows. Its summary carries the log likelihood with AIC and BIC counting `θ`, so
Poisson, negative binomial, hurdle and zero-inflated fits of the same counts
compare on one scale. It is checked against pscl.

The `logbinomial` module fits the log-binomial model of risk ratios. A log
barrier finds the maximum inside or on the boundary of the parameter space,
where fitted risks reach 1 and R's `glm` fails; an interior maximum is then
polished by `glm`'s Fisher scoring and has its covariance, and a maximum on
the boundary reports its active constraints and no covariance. It is checked
against `glm(family = binomial(link = "log"))` and `logbin::logbin`.

The `quantreg` module fits linear quantile regression by the Frisch-Newton
interior point method of Portnoy and Koenker, `O(n p^2)` per iteration, and
moves the solution to the optimal vertex that `rq(method = "br")` returns,
with a flag where the solution is not unique. Several quantiles fit in one
call, and the `iid`, `nid` and `ker` standard errors are those of
`summary.rq`. It is checked against `quantreg::rq`.

The `conditional_poisson` module fits the Poisson model with one intercept
per group conditioned out, the within-family model of counts, by Newton's
method on the conditional likelihood, without a dummy per group. It leaves
out groups with no events or one row, reports how many groups inform the
estimate, gives columns constant within groups no coefficient, and has the
model-based covariance and the covariance clustered by group with `fixest`'s
nested correction. It is checked against `gnm(eliminate = )` and
`fixest::fepois`.
