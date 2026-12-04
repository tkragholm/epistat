# Profile likelihood intervals of GLM coefficients: R's confint() on a glm,
# which interpolates a spline through a grid of constrained fits, and the
# same limits found precisely, as the roots of the signed square root of the
# deviance difference over the dispersion against the normal quantile,
# each constrained fit to a deviance tolerance of 1e-14 and each root by
# uniroot to 1e-12.
# Run: Rscript profile.R > profile.json
suppressMessages({library(jsonlite); library(MASS)})
set.seed(20261205)

precise <- function(fit, x, y, weights, offset, level, disp = summary(fit)$dispersion) {
  fam <- family(fit)
  b0 <- coef(fit)
  se <- sqrt(diag(vcov(fit))) * sqrt(disp / summary(fit)$dispersion)
  d0 <- deviance(fit)
  zc <- qnorm(1 - (1 - level) / 2)
  ctl <- glm.control(epsilon = 1e-14, maxit = 500)
  out <- matrix(NA_real_, length(b0), 2)
  for (j in seq_along(b0)) {
    xj <- x[, -j, drop = FALSE]
    z <- function(b) {
      o <- offset + x[, j] * b
      f <- if (ncol(xj) > 0) glm.fit(xj, y, weights = weights, offset = o, family = fam,
                                     control = ctl, start = b0[-j])
           else glm.fit(matrix(0, length(y), 0), y, weights = weights, offset = o,
                        family = fam, control = ctl)
      sign(b - b0[j]) * sqrt(max(f$deviance - d0, 0) / disp)
    }
    for (s in c(-1, 1)) {
      k <- 1
      while (abs(z(b0[j] + s * k * se[j])) < zc && k < 2^20) k <- 2 * k
      if (k >= 2^20) { out[j, (s + 3) / 2] <- s * Inf; next }
      lohi <- sort(b0[j] + s * c(k / 2, k) * se[j])
      if (k == 1) lohi <- sort(c(b0[j], b0[j] + s * se[j]))
      out[j, (s + 3) / 2] <- uniroot(function(b) z(b) - s * zc, lohi, tol = 1e-12,
                                     maxiter = 1000)$root
    }
  }
  out
}

num <- function(v) lapply(v, function(u) if (is.na(u)) NA else if (is.infinite(u)) (if (u > 0) "inf" else "-inf") else u)

# A negative binomial family of known theta has dispersion 1, as glm.nb
# takes it; confint() on a glm of that family estimates one, so its limits
# are not comparable and are left NA.
one <- function(name, fit, x, y, weights, offset, level = 0.95, fixed = FALSE) {
  r <- suppressMessages(suppressWarnings(confint(fit, level = level)))
  r <- matrix(r, ncol = 2)
  if (fixed) r[] <- NA
  p <- if (fixed) precise(fit, x, y, weights, offset, level, disp = 1)
       else precise(fit, x, y, weights, offset, level)
  list(name = name, family = family(fit)$family, link = family(fit)$link,
       x = unname(x), y = y, weights = weights, offset = offset, level = level,
       coefficients = unname(coef(fit)), deviance = deviance(fit),
       r_lower = num(unname(r[, 1])), r_upper = num(unname(r[, 2])),
       lower = num(p[, 1]), upper = num(p[, 2]))
}

cases <- list()
n <- 60
x <- cbind(1, rnorm(n), rbinom(n, 1, 0.4), runif(n))
trials <- sample(1:6, n, replace = TRUE)
eta <- -0.4 + 0.6 * x[, 2] - 0.8 * x[, 3] + 0.5 * x[, 4]
yb <- rbinom(n, trials, plogis(eta)) / trials
off <- rnorm(n, 0, 0.3)
f <- glm(yb ~ x - 1, family = binomial(), weights = trials)
cases[[1]] <- one("binomial_logit", f, x, yb, as.numeric(trials), rep(0, n))
f <- glm(yb ~ x - 1, family = binomial(), weights = trials, offset = off)
cases[[2]] <- one("binomial_logit_offset", f, x, yb, as.numeric(trials), off, level = 0.9)
y01 <- rbinom(n, 1, plogis(eta))
f <- glm(y01 ~ x - 1, family = binomial(link = "probit"))
cases[[3]] <- one("binomial_probit", f, x, y01, rep(1, n), rep(0, n))
time <- runif(n, 0.5, 3)
yp <- rpois(n, time * exp(-0.2 + 0.4 * x[, 2] + 0.3 * x[, 3]))
f <- glm(yp ~ x - 1, family = poisson(), offset = log(time))
cases[[4]] <- one("poisson_log", f, x, yp, rep(1, n), log(time))
ynb <- rnbinom(n, size = 2.5, mu = exp(0.5 + 0.4 * x[, 2]))
f <- glm(ynb ~ x - 1, family = negative.binomial(theta = 2.5))
cases[[5]] <- one("negbin_log", f, x, ynb, rep(1, n), rep(0, n), fixed = TRUE)
yg <- rgamma(n, shape = 3, rate = 3 / exp(1 + 0.3 * x[, 2]))
f <- glm(yg ~ x - 1, family = Gamma(link = "log"))
cases[[6]] <- one("gamma_log", f, x, yg, rep(1, n), rep(0, n))
yn <- 1 + 0.5 * x[, 2] + rnorm(n)
f <- glm(yn ~ x - 1, family = gaussian())
cases[[7]] <- one("gaussian_identity", f, x, yn, rep(1, n), rep(0, n))
f <- glm(yp ~ x - 1, family = quasipoisson(), offset = log(time))
cases[[8]] <- one("quasipoisson_log", f, x, yp, rep(1, n), log(time))

# No event among 44 unexposed and 7 among 36 exposed: the intercept goes to
# -Inf and the exposure to +Inf, so each has one infinite limit. confint()
# reports NA there.
e <- c(rep(0, 44), rep(1, 36))
ys <- c(rep(0, 44), rep(1, 7), rep(0, 29))
xs <- cbind(1, e)
f <- suppressWarnings(glm(ys ~ xs - 1, family = binomial()))
# The supremum of the likelihood is the exposed group's saturated fit, with
# deviance d_sup. The intercept's upper limit is where the unexposed rows
# alone add the cutoff, -88 log(1 - expit(a)) = chi2, in closed form; the
# exposure's lower limit is the root of the profile deviance, each point an
# intercept-only fit with the exposure in the offset.
p1 <- 7 / 36
d_sup <- -2 * (7 * log(p1) + 29 * log(1 - p1))
chi2 <- qchisq(0.95, 1)
upper_intercept <- qlogis(1 - exp(-chi2 / 88))
prof <- function(b) glm.fit(matrix(1, 80, 1), ys, offset = b * e, family = binomial(),
                            control = glm.control(epsilon = 1e-14, maxit = 500))$deviance
lower_exposure <- uniroot(function(b) prof(b) - d_sup - chi2, c(-5, 5), tol = 1e-13)$root
r <- suppressMessages(suppressWarnings(confint(f)))
cases[[9]] <- list(name = "separated", family = "binomial", link = "logit",
                   x = unname(xs), y = ys, weights = rep(1, 80), offset = rep(0, 80),
                   level = 0.95, coefficients = unname(coef(f)), deviance = deviance(f),
                   r_lower = num(unname(r[, 1])), r_upper = num(unname(r[, 2])),
                   lower = num(c(-Inf, lower_exposure)), upper = num(c(upper_intercept, Inf)),
                   supremum_deviance = d_sup)

cat(toJSON(list(versions = list(R = R.version.string, MASS = as.character(packageVersion("MASS")),
                                jsonlite = as.character(packageVersion("jsonlite"))),
                cases = cases),
           digits = I(17), auto_unbox = TRUE, na = "null"))
