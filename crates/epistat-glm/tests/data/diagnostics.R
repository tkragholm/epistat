# Reference values for epistat_glm::diagnostics, epistat_glm::prediction and
# the scores and bread of epistat_glm::robust: residuals of every type, hat values, rstandard, rstudent, cooks.distance,
# the Pearson statistic and the goodness-of-fit p-values, and
# predict(type = "link" and "response", se.fit = TRUE) on new rows, and
# sandwich::estfun and sandwich::bread, for each family and link with prior
# weights (some 0) and offsets.
# Run: Rscript diagnostics.R > diagnostics.json
suppressMessages({
  library(MASS)
  library(statmod)
  library(sandwich)
  library(jsonlite)
})
set.seed(20261204)
n <- 160
x1 <- rnorm(n)
x2 <- rbinom(n, 1, 0.4)
f <- sample(0:2, n, replace = TRUE)
x <- cbind(1, x1, x2, f == 1, f == 2) * 1
expo <- runif(n, 0.5, 3)
off <- log(expo)
w <- sample(c(0, 1, 1, 1, 2, 3), n, replace = TRUE)
eta <- 0.3 + 0.4 * x1 - 0.5 * x2 + 0.3 * (f == 1) - 0.2 * (f == 2)
m <- sample(1:5, n, replace = TRUE)

xnew <- cbind(1, c(-1, 0, 0.5, 1.5, 2), c(0, 1, 0, 1, 1), c(0, 0, 1, 0, 1), c(1, 0, 0, 0, 0))
offnew <- log(c(1, 2, 0.5, 1.5, 3))

A_binomial <- function(t) beta(2 / 3, 2 / 3) * pbeta(t, 2 / 3, 2 / 3)
anscombe <- function(name, y, mu, wt) {
  switch(name,
    gaussian = sqrt(wt) * (y - mu),
    poisson = , quasipoisson = sqrt(wt) * 1.5 * (y^(2 / 3) - mu^(2 / 3)) / mu^(1 / 6),
    Gamma = sqrt(wt) * 3 * (y^(1 / 3) - mu^(1 / 3)) / mu^(1 / 3),
    binomial = , quasibinomial = sqrt(wt) * (A_binomial(y) - A_binomial(mu)) / (mu * (1 - mu))^(1 / 6),
    tweedie = { p <- 1.5; e <- 1 - p / 3; sqrt(wt) * (y^e - mu^e) / e / mu^(p / 6) },
    NULL)
}

# A value per row, NA for the rows R leaves out (prior weight 0).
full <- function(v, keep) {
  out <- rep(NA_real_, length(keep))
  out[keep] <- unname(v)
  out
}

one <- function(name, family, X, y, weights = NULL, offset = NULL, kind, fixed = FALSE,
                Xnew = xnew, offset_new = NULL) {
  fit <- glm(y ~ X - 1, family = family, weights = weights, offset = offset,
             control = glm.control(epsilon = 1e-12, maxit = 100))
  wt <- if (is.null(weights)) rep(1, length(y)) else weights
  keep <- wt > 0
  mu <- fitted(fit)
  infl <- influence(fit, do.coef = FALSE)
  h <- infl$hat
  disp <- if (fixed) 1 else summary(fit)$dispersion
  pr <- residuals(fit, "pearson")
  dr <- residuals(fit, "deviance")
  # rstandard and cooks.distance with the fit's dispersion; for the negative
  # binomial at a fixed theta the dispersion is 1 as in epistat, where R's
  # summary.glm would estimate it.
  rs_p <- infl$pear.res / sqrt(disp * (1 - h))
  rs_d <- infl$dev.res / sqrt(disp * (1 - h))
  stopifnot(fixed || isTRUE(all.equal(unname(rs_p), unname(rstandard(fit, type = "pearson")))))
  stopifnot(fixed || isTRUE(all.equal(unname(rs_d), unname(rstandard(fit, type = "deviance")))))
  rt <- if (fixed) infl$pear.res / sqrt(1 - h) else rstudent(fit)
  ck <- cooks.distance(fit, dispersion = disp)
  df <- fit$df.residual
  X2 <- sum(pr[keep]^2)
  # predict.glm with a matrix term cannot take new rows, so the linear
  # predictor and its standard error on them are formed by hand, as
  # predict.lm forms them on newdata.
  b <- coef(fit)
  ok <- !is.na(b)
  V <- vcov(fit, complete = FALSE)
  V_fit <- summary(fit, dispersion = disp)$cov.scaled
  on <- if (is.null(offset_new)) rep(0, nrow(Xnew)) else offset_new
  link <- drop(Xnew[, ok, drop = FALSE] %*% b[ok]) + on
  se_link <- sqrt(rowSums((Xnew[, ok, drop = FALSE] %*% V_fit) * Xnew[, ok, drop = FALSE]))
  # The same on the rows of the fit through predict(se.fit = TRUE), which
  # checks the hand computation against R's own.
  own <- predict(fit, type = "link", se.fit = TRUE)
  Xok <- X[, ok, drop = FALSE]
  own_se <- sqrt(rowSums((Xok %*% V) * Xok))
  stopifnot(isTRUE(all.equal(unname(own$se.fit), unname(own_se))))
  q <- if (fixed || family$family %in% c("binomial", "poisson")) qnorm(0.975) else qt(0.975, df)
  linv <- family$linkinv
  list(name = name, kind = kind, x = unname(X), y = y, weights = weights, offset = offset,
       coef = unname(b), dispersion = disp, deviance = fit$deviance, df_residual = df,
       response = unname(residuals(fit, "response")),
       working = unname(residuals(fit, "working")),
       pearson = unname(pr), deviance_residuals = unname(dr),
       anscombe = unname(anscombe(kind, y, mu, wt)),
       hat = full(h, keep), rstandard_pearson = full(rs_p, keep),
       rstandard_deviance = full(rs_d, keep), rstudent = full(rt, keep),
       cooks = full(ck, keep), pearson_chi_square = X2,
       gof_deviance = if (fixed || family$family %in% c("binomial", "poisson"))
         pchisq(fit$deviance, df, lower.tail = FALSE) else NA,
       gof_pearson = if (fixed || family$family %in% c("binomial", "poisson"))
         pchisq(X2, df, lower.tail = FALSE) else NA,
       xnew = unname(Xnew), offset_new = offset_new,
       link = unname(link), se_link = unname(se_link),
       mean = unname(linv(link)), se_mean = unname(family$mu.eta(link) * se_link),
       lower = unname(linv(link - q * se_link)), upper = unname(linv(link + q * se_link)),
       own_se_link = unname(own$se.fit),
       estfun = unname(estfun(fit)), bread = unname(bread(fit)))
}

y_pois <- rpois(n, expo * exp(eta))
y_bin <- rbinom(n, m, plogis(eta)) / m
y_bin01 <- rbinom(n, 1, pnorm(eta - 0.3))
y_gauss <- 2 + 1.1 * x1 - 0.7 * x2 + 0.4 * (f == 1) + rnorm(n, 0, 0.8)
y_gamma <- rgamma(n, shape = 2.5, rate = 2.5 / (expo * exp(eta)))
y_nb <- rnbinom(n, mu = expo * exp(eta), size = 1.5)
# Compound Poisson-gamma draws with power 1.5 and dispersion 1.2.
tw_mu <- exp(eta)
tw_count <- rpois(n, tw_mu^0.5 / (1.2 * 0.5))
y_tw <- sapply(seq_len(n), function(i) sum(rgamma(tw_count[i], shape = 1, scale = 1.2 * 0.5 * tw_mu[i]^0.5)))

cases <- list(
  one("poisson_log", poisson(), x, y_pois, weights = w, offset = off, kind = "poisson",
      offset_new = offnew),
  one("binomial_logit_trials", binomial(), x, y_bin, weights = m, kind = "binomial"),
  one("binomial_probit", binomial(link = "probit"), x, y_bin01, kind = "binomial"),
  one("binomial_cloglog", binomial(link = "cloglog"), x, y_bin01, weights = w, kind = "binomial"),
  one("gaussian_identity", gaussian(), x, y_gauss, weights = w, kind = "gaussian"),
  one("gamma_log", Gamma(link = "log"), x, y_gamma, weights = w, offset = off, kind = "Gamma",
      offset_new = offnew),
  one("quasipoisson_log", quasipoisson(), x, y_pois, offset = off, kind = "quasipoisson",
      offset_new = offnew),
  one("quasibinomial_logit", quasibinomial(), x, y_bin, weights = m, kind = "quasibinomial"),
  one("negbin_log", negative.binomial(1.5), x, y_nb, offset = off, kind = "negbin",
      fixed = TRUE, offset_new = offnew),
  one("tweedie_log", tweedie(var.power = 1.5, link.power = 0), x, y_tw, weights = w,
      kind = "tweedie"),
  one("poisson_aliased", poisson(), cbind(x, x[, 2] + x[, 3]), y_pois, offset = off,
      kind = "poisson", Xnew = cbind(xnew, xnew[, 2] + xnew[, 3]), offset_new = offnew)
)

# lm agrees with the Gaussian glm on every influence measure.
l <- lm(y_gauss ~ x - 1, weights = w)
g <- glm(y_gauss ~ x - 1, weights = w)
stopifnot(isTRUE(all.equal(unname(rstudent(l)), unname(rstudent(g)))))
stopifnot(isTRUE(all.equal(unname(rstandard(l)), unname(rstandard(g, type = "deviance")))))
stopifnot(isTRUE(all.equal(unname(cooks.distance(l)), unname(cooks.distance(g)))))

cat(toJSON(list(r = R.version.string, mass = as.character(packageVersion("MASS")),
                statmod = as.character(packageVersion("statmod")),
                sandwich = as.character(packageVersion("sandwich")), cases = cases),
           digits = NA, auto_unbox = TRUE, null = "null", na = "null"))
