# Instrumental variable estimators, checked against AER::ivreg and sandwich.
#
# Two-stage least squares scenarios (just and over identified, with case
# weights and clusters, and a weak instrument) give the coefficients,
# vcov(fit), sandwich::vcovHC (HC0, HC1) or sandwich::vcovCL (HC0 and HC1, with
# cadjust = TRUE), and summary(fit, diagnostics = TRUE). The 2-norm condition
# numbers of X_hat' W X_hat and of the instruments' Gram matrix are written for
# the tolerances, and the Sargan statistic with the uncentered R^2, which
# equals AER's when the instruments include an intercept.
#
# The Wald estimator is ivreg(y ~ a | z) with a binary instrument, with
# vcovHC(type = "HC0") and vcovCL(type = "HC0", cadjust = TRUE).
#
# Two-stage residual inclusion is written out by hand: lm of the endogenous
# regressor on the instruments, glm(binomial) of the outcome on the regressors
# and the first-stage residual. Its covariance is the sandwich of the stacked
# estimating equations of both stages, with the Jacobian from
# numDeriv::jacobian (Richardson) and no formula shared with the Rust code;
# the Jacobian is found with two step sizes and the difference of the two
# variances is written for the tolerance. A nonparametric bootstrap with
# B = 2000 gives standard errors of its own.
# The versions are in the file. Numbers are written with 17 digits.
# Run: Rscript iv.R > iv.json
suppressMessages({
  library(jsonlite)
  library(AER)
  library(sandwich)
  library(numDeriv)
})
set.seed(20261204)

kappa2 <- function(m) kappa(m, exact = TRUE)

diag_rows <- function(s) {
  d <- s$diagnostics
  lapply(seq_len(nrow(d)), function(i) list(
    name = rownames(d)[i], df1 = d[i, 1], df2 = d[i, 2],
    statistic = d[i, 3], p = d[i, 4]))
}

# One 2SLS scenario: y, endogenous X1, exogenous X0 (with intercept),
# instruments Z1, optional weights and clusters.
tsls <- function(name, y, x1, x0, z1, w = NULL, cl = NULL) {
  n <- length(y)
  X1 <- as.matrix(x1); Z1 <- as.matrix(z1)
  X0 <- if (is.null(x0)) matrix(0, n, 0) else as.matrix(x0)
  colnames(X1) <- paste0("e", seq_len(ncol(X1)))
  if (ncol(X0) > 0) colnames(X0) <- paste0("x", seq_len(ncol(X0)))
  colnames(Z1) <- paste0("z", seq_len(ncol(Z1)))
  f <- if (ncol(X0) > 0) y ~ X1 + X0 - 1 | Z1 + X0 - 1 else y ~ X1 - 1 | Z1 - 1
  fit <- if (is.null(w)) ivreg(f) else ivreg(f, weights = w)
  s <- summary(fit, diagnostics = TRUE)
  ww <- if (is.null(w)) rep(1, n) else w
  W <- cbind(X0, Z1)
  xhat <- model.matrix(fit, component = "projected")
  out <- list(
    name = name, y = y, endogenous = unname(X1), exogenous = unname(X0),
    instruments = unname(Z1), weights = w, cluster = cl,
    coefficients = I(unname(coef(fit))),
    vcov = unname(vcov(fit)),
    sigma = fit$sigma, df_residual = fit$df.residual,
    kappa_a = kappa2(crossprod(xhat * sqrt(ww))),
    kappa_g = kappa2(crossprod(W * sqrt(ww))),
    kappa_h = kappa2(crossprod(cbind(model.matrix(fit, component = "regressors"),
                                     X1 - xhat[, seq_len(ncol(X1)), drop = FALSE]) * sqrt(ww))),
    diagnostics = diag_rows(s),
    sargan_uncentered = local({
      r <- residuals(fit)
      a <- lm.wfit(W, r, ww)
      n * (1 - sum(ww * a$residuals^2) / sum(ww * r^2))
    }))
  if (is.null(cl)) {
    out$hc0 <- unname(vcovHC(fit, type = "HC0"))
    out$hc1 <- unname(vcovHC(fit, type = "HC1"))
  } else {
    out$hc0 <- unname(vcovCL(fit, cluster = cl, type = "HC0", cadjust = TRUE))
    out$hc1 <- unname(vcovCL(fit, cluster = cl, type = "HC1", cadjust = TRUE))
  }
  out
}

n <- 400
x <- round(rnorm(n), 3)
g <- rbinom(n, 1, 0.5)
u <- rnorm(n)
z1 <- round(rnorm(n), 3)
z2 <- round(rnorm(n), 3)
z3 <- rbinom(n, 1, 0.4)
a1 <- round(0.8 * z1 + 0.4 * z3 + 0.3 * x + u + rnorm(n), 4)
a2 <- round(0.6 * z2 - 0.5 * z1 + 0.2 * g + 0.5 * u + rnorm(n), 4)
y <- round(1 + 0.7 * a1 - 0.4 * a2 + 0.5 * x - 0.3 * g + 1.5 * u + rnorm(n), 4)
w <- round(runif(n, 0.5, 2), 3)
cl <- (seq_len(n) - 1) %% 50
aweak <- round(0.05 * z1 + 0.3 * x + u + rnorm(n), 4)
yweak <- round(1 + 0.7 * aweak + 0.5 * x + 1.5 * u + rnorm(n), 4)
X0 <- cbind(1, x, g)

scenarios <- list(
  tsls("just", y, a1, X0, z1),
  tsls("over weighted", y, cbind(a1, a2), X0, cbind(z1, z2, z3), w = w),
  tsls("over clustered", y, cbind(a1, a2), X0, cbind(z1, z2, z3), cl = cl),
  tsls("over weighted clustered", y, a1, X0, cbind(z1, z3), w = w, cl = cl),
  tsls("weak", yweak, aweak, X0, z1),
  tsls("no intercept", y, a1, NULL, cbind(z1, z3)))

# The Wald estimator with a binary instrument and exposure.
zb <- rbinom(n, 1, 0.5)
ab <- rbinom(n, 1, plogis(-1 + 1.6 * zb + 0.8 * u))
yb <- round(0.5 + 1.2 * ab + u + rnorm(n), 4)
wald <- function(w = NULL, cl = NULL) {
  fit <- if (is.null(w)) ivreg(yb ~ ab | zb) else ivreg(yb ~ ab | zb, weights = w)
  v <- if (is.null(cl)) vcovHC(fit, type = "HC0")
       else vcovCL(fit, cluster = cl, type = "HC0", cadjust = TRUE)
  ww <- if (is.null(w)) rep(1, n) else w
  m <- function(v, z) sum(ww[zb == z] * v[zb == z]) / sum(ww[zb == z])
  list(weights = w, cluster = cl, effect = unname(coef(fit)[2]), se = sqrt(v[2, 2]),
       dy = m(yb, 1) - m(yb, 0), da = m(ab, 1) - m(ab, 0))
}
wald_out <- list(y = yb, a = ab, z = zb,
                 cases = list(wald(), wald(w = w), wald(cl = cl), wald(w = w, cl = cl)))

# Two-stage residual inclusion, binary outcome, one endogenous regressor and
# two instruments, n = 1000.
m <- 1000
tx <- round(rnorm(m), 3)
tu <- rnorm(m)
tz1 <- round(rnorm(m), 3)
tz2 <- rbinom(m, 1, 0.5)
ta <- round(0.7 * tz1 + 0.5 * tz2 + 0.3 * tx + tu + rnorm(m), 4)
ty <- rbinom(m, 1, plogis(-0.5 + 0.6 * ta + 0.4 * tx + 0.8 * tu))
tw <- round(runif(m, 0.5, 2), 3)
tcl <- (seq_len(m) - 1) %% 100
TW <- cbind(1, tx, tz1, tz2)
tsri_fit <- function(ww) {
  s1 <- lm.wfit(TW, ta, ww)
  v <- ta - drop(TW %*% s1$coefficients)
  D <- cbind(ta, 1, tx, v)
  s2 <- suppressWarnings(glm.fit(D, ty, weights = ww, family = binomial()))
  list(pi = s1$coefficients, theta = s2$coefficients, fit = s2, D = D)
}
# glm.fit runs IRLS from R's start with R's stopping rule, as epistat-glm does.
# The stacked estimating functions, one row per person.
psi <- function(par, ww) {
  pi <- par[1:4]; theta <- par[5:8]
  v <- ta - drop(TW %*% pi)
  D <- cbind(ta, 1, tx, v)
  mu <- plogis(drop(D %*% theta))
  cbind(ww * TW * v, ww * D * (ty - mu))
}
stacked <- function(ww, cl, d) {
  f <- tsri_fit(ww)
  par <- c(f$pi, f$theta)
  J <- jacobian(function(p) colSums(psi(p, ww)), par,
                method.args = list(d = d, r = 6))
  inf <- -t(solve(J, t(psi(par, ww))))[, 5:8]
  if (is.null(cl)) crossprod(inf) else {
    s <- rowsum(inf, cl)
    G <- nrow(s)
    G / (G - 1) * crossprod(s)
  }
}
tsri_case <- function(w = NULL, cl = NULL, boot = FALSE) {
  ww <- if (is.null(w)) rep(1, m) else w
  f <- tsri_fit(ww)
  v1 <- stacked(ww, cl, 1e-4)
  v2 <- stacked(ww, cl, 1e-3)
  out <- list(weights = w, cluster = cl, coefficients = unname(f$theta),
              kappa_i = kappa2(crossprod(f$D * sqrt(ww * f$fit$fitted.values *
                                                   (1 - f$fit$fitted.values)))),
              kappa_g = kappa2(crossprod(TW * sqrt(ww))),
              covariance = unname(v1), covariance_alt = unname(v2),
              naive = unname(summary.glm(f$fit)$cov.unscaled))
  if (boot) {
    B <- 2000
    draws <- t(replicate(B, {
      i <- sample.int(m, m, replace = TRUE)
      ww2 <- tabulate(i, m) * ww
      tsri_fit(ww2)$theta
    }))
    out$boot_b <- B
    out$boot_se <- unname(apply(draws, 2, sd))
  }
  out
}
tsri_out <- list(y = ty, a = ta, x = tx, z1 = tz1, z2 = tz2,
                 cases = list(tsri_case(boot = TRUE), tsri_case(w = tw, cl = tcl)))

out <- list(
  versions = list(r = R.version.string, AER = as.character(packageVersion("AER")),
                  sandwich = as.character(packageVersion("sandwich")),
                  numDeriv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  tsls = scenarios, wald = wald_out, tsri = tsri_out)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null",
           matrix = "rowmajor"))
