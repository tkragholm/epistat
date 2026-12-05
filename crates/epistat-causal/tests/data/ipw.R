# Inverse probability of treatment weighting, checked against WeightIt: the
# Hájek mean of each arm from lm_weightit(y ~ 0 + factor(a)) with the
# weights of weightit(a ~ x1 + x2, method = "glm"), for the estimands ATE, ATT,
# ATC and ATO, with the M-estimation covariance that includes the propensity
# model (vcov = "asympt") and the one that takes the weights as known
# (vcov = "HC0"), with case weights (s.weights) and clusters.
#
# The data are those of aipw.R, read from aipw.json. The propensity model is
# fitted to glm.control(epsilon = 1e-14), at the root of its score equations,
# as the crate fits it. The script stops unless PSweight::PSweight, whose
# propensity fit has glm's default rule, gives WeightIt's numbers at that rule
# for the ATE, ATT and ATO weights, the covariance to 1e-8 relative.
#
# It records the means, their difference and ratio with standard errors by
# the delta method on the covariance, the condition number of the scaled
# information of the propensity model, the Lipschitz constants of the means
# in its coefficients (numDeriv), and the largest relative difference between
# the propensity model's working weights of the last iteration and those at
# the estimate. The versions are in the file. Numbers are written with 17
# digits.
# Run: Rscript ipw.R > ipw.json
suppressMessages({
  library(jsonlite)
  library(WeightIt)
  library(PSweight)
  library(numDeriv)
})
ref <- fromJSON("aipw.json")
X <- ref$x
a <- ref$treatment
n <- length(a)
sc <- ref$scenarios
outcomes <- list(binary = sc$y[[which(sc$outcome == "binary")[1]]],
                 gaussian = sc$y[[which(sc$outcome == "gaussian")[1]]])
w_user <- sc$weights[[which(sc$weighted)[1]]]
cl <- sc$cluster[[which(!sapply(sc$cluster, is.null))[1]]]
dat <- data.frame(a = a, x1 = X[, 2], x2 = X[, 3], cl = cl, w = w_user)
tight <- list(epsilon = 1e-14, maxit = 100)

delta <- function(th, V) {
  gr <- c(1 / th[2], -th[1] / th[2]^2)
  list(mean1 = th[1], mean0 = th[2], diff = th[1] - th[2], ratio = th[1] / th[2],
       se_mean1 = sqrt(V[1, 1]), se_mean0 = sqrt(V[2, 2]),
       se_diff = sqrt(V[1, 1] + V[2, 2] - 2 * V[1, 2]),
       se_ratio = sqrt(drop(t(gr) %*% V %*% gr)))
}
weight_of <- function(e, target) {
  switch(target,
    ATE = a / e + (1 - a) / (1 - e),
    ATT = a + (1 - a) * e / (1 - e),
    ATC = a * (1 - e) / e + (1 - a),
    ATO = a * (1 - e) + (1 - a) * e)
}

scenario <- function(name, outcome, target, weighted, clustered) {
  dd <- dat
  dd$y <- outcomes[[outcome]]
  s <- if (weighted) w_user else rep(1, n)
  args <- list(a ~ x1 + x2, data = dd, method = "glm", estimand = target,
               control = tight)
  if (weighted) args$s.weights <- "w"
  W <- do.call(weightit, args)
  fit <- function(vcov) {
    a2 <- list(y ~ 0 + factor(a), data = dd, weightit = W, vcov = vcov)
    if (clustered) a2$cluster <- ~cl
    f <- do.call(lm_weightit, a2)
    # factor(a)0, factor(a)1 -> (mean1, mean0)
    list(th = unname(coef(f))[2:1], V = unname(vcov(f))[2:1, 2:1])
  }
  est <- fit("asympt")
  fixed <- fit("HC0")
  # The tolerances.
  pfit <- glm(a ~ x1 + x2, data = dd, family = quasibinomial, weights = s,
              control = glm.control(epsilon = 1e-14, maxit = 100))
  g <- unname(coef(pfit))
  means_of <- function(gamma) {
    e <- plogis(drop(X %*% gamma))
    w <- s * weight_of(e, target)
    c(sum(w * a * dd$y) / sum(w * a), sum(w * (1 - a) * dd$y) / sum(w * (1 - a)))
  }
  jac <- jacobian(means_of, g)
  lip <- apply(abs(jac) %*% diag(pmax(abs(g), 1)), 1, sum)
  e <- fitted(pfit)
  gm <- crossprod(X * sqrt(pfit$weights)); sd <- sqrt(diag(gm))
  kap <- kappa(diag(1 / sd) %*% gm %*% diag(1 / sd), exact = TRUE)
  at_estimate <- s * e * (1 - e)
  shift <- max(abs(pfit$weights - at_estimate) / at_estimate)
  list(name = name, outcome = outcome, target = target, weighted = weighted,
       clustered = clustered, coefficients = g,
       estimated = delta(est$th, est$V), fixed = delta(fixed$th, fixed$V),
       lipschitz = lip, kappa = kap, weight_shift = shift)
}

scenarios <- list(
  scenario("gaussian_ate", "gaussian", "ATE", FALSE, FALSE),
  scenario("gaussian_att_weighted", "gaussian", "ATT", TRUE, FALSE),
  scenario("binary_atc_clustered", "binary", "ATC", FALSE, TRUE),
  scenario("binary_ato_weighted_clustered", "binary", "ATO", TRUE, TRUE),
  scenario("gaussian_ato", "gaussian", "ATO", FALSE, FALSE)
)

# PSweight against WeightIt at glm's default rule.
dd <- dat
dd$y <- outcomes$gaussian
for (pair in list(c("IPW", "ATE"), c("treated", "ATT"), c("overlap", "ATO"))) {
  p <- PSweight(ps.formula = a ~ x1 + x2, yname = "y", data = dd, weight = pair[1])
  W <- weightit(a ~ x1 + x2, data = dd, method = "glm", estimand = pair[2])
  f <- lm_weightit(y ~ 0 + factor(a), data = dd, weightit = W)
  stopifnot(isTRUE(all.equal(unname(p$muhat), unname(coef(f)), tolerance = 1e-12)),
            isTRUE(all.equal(unname(p$covmu), unname(vcov(f)), tolerance = 1e-8)))
}

out <- list(
  versions = list(r = R.version.string, WeightIt = as.character(packageVersion("WeightIt")),
                  PSweight = as.character(packageVersion("PSweight")),
                  numDeriv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  scenarios = scenarios)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
