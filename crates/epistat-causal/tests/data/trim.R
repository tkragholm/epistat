# Trimming by the propensity in the augmented estimator, checked against
# PSweight and riskRegression.
#
# The data are those of aipw.R, read from aipw.json, with the binary outcome,
# the only one ate takes from a glm. PSweight::PStrim with delta keeps the persons whose
# propensity, from glm(a ~ x1 + x2, binomial) fitted to everyone, is strictly
# inside (delta, 1 - delta), and refits the propensity model to them. On the
# persons kept, riskRegression::ate(estimator = "AIPTW") with the outcome model
# glm(y ~ a * (x1 + x2)), one model per arm, and the refitted propensity model
# gives the means of the ATE with known.nuisance = FALSE (the variance of the
# stacked equations) and TRUE (the predictions taken as known). The script
# checks that the persons PStrim keeps are those with the propensity in
# [delta, 1 - delta], and records them with the predictions of the models,
# the Lipschitz constants of the means in the coefficients of the three models
# (numDeriv), the largest condition number of their information matrices on
# scaled columns, and the largest relative difference between the working
# weights of the last iteration and those at the estimate, for the
# tolerances.
# The glm fits use R's default rule. The versions are in the file. Numbers are
# written with 17 digits.
# Run: Rscript trim.R > trim.json
suppressMessages({
  library(jsonlite)
  library(PSweight)
  library(riskRegression)
  library(numDeriv)
})
ref <- fromJSON("aipw.json")
X <- ref$x
a <- ref$treatment
n <- length(a)
sc <- ref$scenarios
y <- sc$y[[which(sc$outcome == "binary")[1]]]

scenario <- function(delta) {
  d <- data.frame(y = y, a = a, x1 = X[, 2], x2 = X[, 3])
  e_all <- fitted(glm(a ~ x1 + x2, family = binomial, data = d))
  tr <- PStrim(data = d, ps.formula = a ~ x1 + x2, delta = delta)
  kept <- as.integer(rownames(tr$data))
  stopifnot(identical(kept, unname(which(e_all >= delta & e_all <= 1 - delta))))
  dd <- tr$data
  dd$a <- factor(dd$a, levels = c(0, 1))
  fo <- glm(y ~ a * (x1 + x2), family = binomial, data = dd)
  fp <- glm(a ~ x1 + x2, family = binomial, data = dd)
  rr <- function(known) {
    r <- ate(fo, treatment = fp, data = dd, estimator = "AIPTW", se = TRUE, verbose = FALSE,
             times = NA, known.nuisance = known)
    list(mean0 = r$meanRisk$estimate[1], mean1 = r$meanRisk$estimate[2],
         se_mean0 = r$meanRisk$se[1], se_mean1 = r$meanRisk$se[2],
         diff = r$diffRisk$estimate, se_diff = r$diffRisk$se,
         ratio = r$ratioRisk$estimate, se_ratio = r$ratioRisk$se)
  }
  # The same models as coefficients per arm, for the tolerances.
  Xk <- cbind(1, dd$x1, dd$x2)
  ak <- as.integer(as.character(dd$a))
  f1 <- glm.fit(Xk[ak == 1, ], dd$y[ak == 1], family = binomial())
  f0 <- glm.fit(Xk[ak == 0, ], dd$y[ak == 0], family = binomial())
  means_of <- function(p) {
    m1 <- plogis(drop(Xk %*% p[1:3])); m0 <- plogis(drop(Xk %*% p[4:6]))
    e <- plogis(drop(Xk %*% p[7:9]))
    c(mean(m1 + ak * (dd$y - m1) / e), mean(m0 + (1 - ak) * (dd$y - m0) / (1 - e)))
  }
  p0 <- c(f1$coefficients, f0$coefficients, coef(fp))
  lip <- apply(abs(jacobian(means_of, p0)) %*% diag(pmax(abs(p0), 1)), 1, sum)
  info_kappa <- function(Xm, wt) {
    g <- crossprod(Xm * sqrt(wt)); s <- sqrt(diag(g))
    kappa(diag(1 / s) %*% g %*% diag(1 / s), exact = TRUE)
  }
  kap <- max(info_kappa(Xk[ak == 1, ], f1$weights), info_kappa(Xk[ak == 0, ], f0$weights),
             info_kappa(Xk, fp$weights))
  shift_of <- function(f) {
    mu <- fitted(f)
    at_estimate <- f$prior.weights * f$family$mu.eta(f$family$linkfun(mu))^2 /
      f$family$variance(mu)
    max(abs(f$weights - at_estimate) / at_estimate)
  }
  shift <- max(shift_of(fo), shift_of(fp))
  d1 <- dd; d1$a <- factor(1, levels = c(0, 1))
  d0 <- dd; d0$a <- factor(0, levels = c(0, 1))
  list(delta = delta, kept = kept - 1, n_removed = n - length(kept),
       trim_sum = unname(as.vector(tr$trim_sum["trimmed", ])),
       mu1 = unname(predict(fo, newdata = d1, type = "response")),
       mu0 = unname(predict(fo, newdata = d0, type = "response")),
       propensity = unname(fitted(fp)),
       lipschitz = unname(lip), kappa = kap, weight_shift = shift,
       stacked = rr(FALSE), known = rr(TRUE))
}

out <- list(
  versions = list(r = R.version.string, PSweight = as.character(packageVersion("PSweight")),
                  riskRegression = as.character(packageVersion("riskRegression")),
                  numDeriv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  scenarios = list(scenario(0.2), scenario(0.35)))
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
