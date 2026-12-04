# Firth's penalised logistic regression, against logistf: the penalised
# estimates, their standard errors, the penalised log-likelihood, the profile
# penalised likelihood and Wald intervals, the penalised likelihood ratio
# test of each coefficient and of a set, and the FLIC and FLAC estimates.
# Every iteration runs to 1e-12 on the coefficients, the score and the
# log-likelihood, so the reference is precise rather than logistf's default
# 1e-5.
# Run: Rscript firth.R > firth.json
suppressMessages({library(jsonlite); library(logistf)})
set.seed(20261206)
ctl <- logistf.control(maxit = 1000, maxstep = 5, xconv = 1e-12, gconv = 1e-12, lconv = 1e-12)
plc <- logistpl.control(maxit = 1000, xconv = 1e-12, lconv = 1e-12)
num <- function(v) lapply(unname(v), function(u) if (is.na(u)) NA else if (is.infinite(u)) (if (u > 0) "inf" else "-inf") else u)

# The penalised likelihood ratio test of each coefficient found precisely:
# the penalised log-likelihood maximised by BFGS to a relative 1e-16 with
# the coefficient held at 0, from logistf's estimates.
penalised <- function(b, x, y, w) {
  e <- drop(x %*% b); q <- plogis(e)
  sum(w * (y * plogis(e, log.p = TRUE) + (1 - y) * plogis(-e, log.p = TRUE))) +
    0.5 * determinant(crossprod(x, w * q * (1 - q) * x))$modulus[1]
}
precise_p <- function(fit, x, y, w) {
  b <- coef(fit)
  sapply(seq_along(b), function(j) {
    held <- optim(b[-j], function(c) { bb <- b; bb[j] <- 0; bb[-j] <- c; -penalised(bb, x, y, w) },
                  method = "BFGS", control = list(reltol = 1e-16, maxit = 10000))
    stat <- 2 * (fit$loglik[["full"]] + held$value)
    pchisq(stat, 1, lower.tail = FALSE)
  })
}

one <- function(name, formula, data, weights = NULL, test = NULL, level = 0.95) {
  data$w <- if (is.null(weights)) rep(1, nrow(data)) else weights
  fit <- logistf(formula, data = data, weights = w, control = ctl, plcontrol = plc,
                 alpha = 1 - level)
  wald <- logistf(formula, data = data, weights = w, control = ctl, pl = FALSE,
                  alpha = 1 - level)
  flic <- logistf(formula, data = data, weights = w, control = ctl, plcontrol = plc,
                  flic = TRUE, alpha = 1 - level)
  flac <- tryCatch(flac(fit, data = data), error = function(e) { message(name, ": ", conditionMessage(e)); NULL })
  x <- model.matrix(formula, data)
  out <- list(name = name, x = unname(x), names = colnames(x),
              y = as.numeric(fit$y), weights = data$w, level = level,
              coefficients = unname(coef(fit)), se = unname(sqrt(diag(fit$var))),
              loglik = fit$loglik[["full"]], null_loglik = fit$loglik[["null"]], iterations = fit$iter,
              hat = unname(fit$hat.diag),
              profile_lower = num(fit$ci.lower), profile_upper = num(fit$ci.upper),
              profile_p = unname(fit$prob),
              profile_p_precise = unname(precise_p(fit, x, as.numeric(fit$y), data$w)),
              wald_lower = num(wald$ci.lower), wald_upper = num(wald$ci.upper),
              wald_p = unname(wald$prob),
              flic = unname(coef(flic)),
              # logistf refits the FLIC intercept without the weights; this
              # is the refit with them.
              flic_weighted = unname(c(coef(glm(as.numeric(fit$y) ~ 1, family = binomial(),
                                               weights = data$w,
                                               offset = drop(x[, -1, drop = FALSE] %*% coef(fit)[-1]),
                                               control = glm.control(epsilon = 1e-14, maxit = 100))),
                                       coef(fit)[-1])), flac = if (is.null(flac)) NULL else unname(coef(flac)),
              pl_converged = all(fit$pl.conv[, ] < 1e-6))
  if (!is.null(test)) {
    t <- logistftest(fit, test = test, control = ctl)
    out$test_columns <- match(attr(terms(test), "term.labels"), colnames(x)) - 1
    out$test_statistic <- unname(t$loglik["full"] - t$loglik["null"]) * 2
    out$test_df <- t$df
    out$test_p <- t$prob
  }
  out
}

cases <- list()
data(sex2)
cases[[1]] <- one("sex2", case ~ age + oc + vic + vicl + vis + dia, sex2,
                  test = ~ vic + vicl - 1)
# No event among 44 unexposed and 7 among 36 exposed.
sep <- data.frame(y = c(rep(0, 44), rep(1, 7), rep(0, 29)), e = c(rep(0, 44), rep(1, 36)))
cases[[2]] <- one("separated", y ~ e, sep)
# Weights, a continuous covariate and no separation.
n <- 70
d <- data.frame(z = rnorm(n), g = rbinom(n, 1, 0.3))
d$y <- rbinom(n, 1, plogis(-1 + 0.7 * d$z + 0.9 * d$g))
cases[[3]] <- one("weighted", y ~ z + g, d, weights = sample(1:3, n, replace = TRUE),
                  test = ~ z - 1, level = 0.9)

cat(toJSON(list(versions = list(R = R.version.string,
                                logistf = as.character(packageVersion("logistf")),
                                jsonlite = as.character(packageVersion("jsonlite"))),
                cases = cases),
           digits = I(17), auto_unbox = TRUE, na = "null"))
