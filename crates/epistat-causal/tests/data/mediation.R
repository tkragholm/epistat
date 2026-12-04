# Regression-based mediation, checked against regmedint.
#
# Each scenario runs regmedint with the mediator and outcome models given, the
# covariates evaluated at their (weighted) means, and writes the seven estimates (cde,
# pnde, tnie, tnde, pnie, te, pm) on the scale of the outcome model with their
# delta-method standard errors, which use each model's vcov.
#
# The robust variance is written out by hand: the influence functions of the
# two fits from sandwich::estfun and sandwich::bread, w (r^2 - mean_w(r^2)) /
# sum(w) for the residual variance of a linear mediator, clustered sums times
# G / (G - 1) with clusters, and the gradient of regmedint's own effect
# functions by numDeriv::jacobian. The difference of the variances found with
# Jacobian steps 1e-4 and 1e-3 is written for the tolerance, with the largest
# condition number of the two information matrices and the sum over the
# parameters of |d effect / d phi_j| max(|phi_j|, 1) of each effect.
#
# One scenario is bootstrapped, B = 2000 refits of regmedint on persons drawn
# with replacement, for standard errors of its own.
# The versions are in the file. Numbers are written with 17 digits.
# Run: Rscript mediation.R > mediation.json
suppressMessages({
  library(jsonlite)
  library(regmedint)
  library(sandwich)
  library(numDeriv)
})
set.seed(20261205)
n <- 500
x <- round(rnorm(n), 3)
g <- rbinom(n, 1, 0.4)
a <- rbinom(n, 1, plogis(0.3 * x - 0.2 * g))
ac <- round(0.5 * x + rnorm(n), 3)
ml <- round(0.6 * a + 0.4 * x - 0.3 * g + rnorm(n), 4)
mb <- rbinom(n, 1, plogis(-0.4 + 0.9 * a + 0.4 * x - 0.3 * g))
yl <- function(m, a) round(0.5 + 0.4 * a + 0.7 * m + 0.3 * a * m + 0.5 * x - 0.2 * g + rnorm(n), 4)
yb <- function(m, a) rbinom(n, 1, plogis(-1 + 0.4 * a + 0.5 * m + 0.3 * a * m + 0.4 * x - 0.2 * g))
w <- round(runif(n, 0.5, 2), 3)
cl <- (seq_len(n) - 1) %% 50
names7 <- c("cde", "pnde", "tnie", "tnde", "pnie", "te", "pm")

est_fun <- function(mreg, yreg) {
  get(sprintf("calc_myreg_mreg_%s_yreg_%s_est", mreg, yreg), asNamespace("regmedint"))
}

# The effects as a function of phi = (beta, theta, sigma^2), by regmedint's
# own formulas.
effects_of <- function(phi, mreg, yreg, interaction, a0, a1, m_cde, cc) {
  b <- phi[1:4]; t <- phi[5:(length(phi) - 1)]; s2 <- phi[length(phi)]
  t3 <- if (interaction) t[4] else 0
  t4 <- if (interaction) t[5:6] else t[4:5]
  args <- list(beta0 = b[1], beta1 = b[2], beta2 = b[3:4], beta3 = NULL,
               theta0 = t[1], theta1 = t[2], theta2 = t[3], theta3 = t3,
               theta4 = t4, theta5 = NULL, theta6 = NULL)
  if (mreg == "linear" && yreg == "logistic") args$sigma_sq <- s2
  do.call(est_fun(mreg, yreg), args)(a0, a1, m_cde, cc)
}

scenario <- function(name, y, m, mreg, yreg, interaction = TRUE, avar = a,
                     a0 = 0, a1 = 1, m_cde = 1, weights = NULL, cluster = NULL,
                     boot = FALSE) {
  d <- data.frame(y = y, a = avar, m = m, x = x, g = g)
  ww <- if (is.null(weights)) rep(1, n) else weights
  cc <- c(weighted.mean(x, ww), weighted.mean(g, ww))
  out <- list(name = name, y = y, a = avar, m = m, mreg = mreg, yreg = yreg,
              interaction = interaction, a0 = a0, a1 = a1, m_cde = m_cde,
              weights = weights, cluster = cluster)
  if (is.null(weights)) {
    f <- regmedint(data = d, yvar = "y", avar = "a", mvar = "m", cvar = c("x", "g"),
                   a0 = a0, a1 = a1, m_cde = m_cde, c_cond = cc, mreg = mreg,
                   yreg = yreg, interaction = interaction)
    s <- summary(f)$summary_myreg
    out$est <- unname(s[names7, "est"])
    out$se <- unname(s[names7, "se"])
    out$mreg_coef <- unname(coef(f$mreg_fit))
    yn <- c("(Intercept)", "a", "m", if (interaction) "a:m", "x", "g")
    out$yreg_coef <- unname(coef(f$yreg_fit)[yn])
  }
  # The robust variance by hand.
  fam <- function(r) if (r == "linear") gaussian() else binomial()
  inter <- if (interaction) y ~ a * m + x + g else y ~ a + m + x + g
  mfit <- glm(m ~ a + x + g, family = fam(mreg), data = d, weights = ww)
  yfit <- glm(inter, family = fam(yreg), data = d, weights = ww)
  # The interaction column is last in R's formula; put it after m, as the
  # crate and regmedint order the coefficients.
  yorder <- if (interaction) c(1, 2, 3, 6, 4, 5) else 1:5
  infl <- function(fit) (estfun(fit) %*% bread(fit) / nrow(estfun(fit)))
  im <- infl(mfit)
  iy <- infl(yfit)[, yorder]
  s2 <- if (mreg == "linear") sum(ww * residuals(mfit, "response")^2) / mfit$df.residual else 0
  is2 <- if (mreg == "linear") {
    r2 <- residuals(mfit, "response")^2
    ww * (r2 - sum(ww * r2) / sum(ww)) / sum(ww)
  } else rep(0, n)
  inf <- cbind(im, iy, is2)
  sigma <- if (is.null(cluster)) crossprod(inf) else {
    sums <- rowsum(inf, cluster)
    G <- nrow(sums)
    G / (G - 1) * crossprod(sums)
  }
  phi <- c(coef(mfit), coef(yfit)[yorder], s2)
  f6 <- function(p) {
    e <- effects_of(p, mreg, yreg, interaction, a0, a1, m_cde, cc)
    e[c(names7[1:6], "pm")]
  }
  robust <- function(step) {
    J <- jacobian(f6, phi, method.args = list(d = step, r = 6))
    J %*% sigma %*% t(J)
  }
  v1 <- robust(1e-4)
  v2 <- robust(1e-3)
  info <- function(fit) {
    X <- model.matrix(fit)
    v <- if (fit$family$family == "binomial") fitted(fit) * (1 - fitted(fit)) else 1
    kappa(crossprod(X * sqrt(ww * v)), exact = TRUE)
  }
  out$kappa <- max(info(mfit), info(yfit))
  J <- jacobian(f6, phi, method.args = list(d = 1e-4, r = 6))
  out$lipschitz <- unname(rowSums(abs(J) * matrix(pmax(abs(phi), 1), nrow(J), length(phi),
                                                   byrow = TRUE)))
  out$robust_est <- unname(f6(phi))
  out$robust_vcov <- unname(v1)
  out$robust_vcov_alt <- unname(v2)
  if (boot) {
    B <- 2000
    draws <- t(replicate(B, {
      i <- sample.int(n, n, replace = TRUE)
      f <- regmedint(data = d[i, ], yvar = "y", avar = "a", mvar = "m", cvar = c("x", "g"),
                     a0 = a0, a1 = a1, m_cde = m_cde, c_cond = cc, mreg = mreg,
                     yreg = yreg, interaction = interaction)
      coef(f)[names7[1:6]]
    }))
    out$boot_b <- B
    out$boot_se <- unname(apply(draws, 2, sd))
  }
  out
}

scenarios <- list(
  scenario("linear linear", yl(ml, a), ml, "linear", "linear"),
  scenario("linear logistic", yb(ml, a), ml, "linear", "logistic", boot = TRUE),
  scenario("logistic linear", yl(mb, a), mb, "logistic", "linear", m_cde = 0),
  scenario("logistic logistic", yb(mb, a), mb, "logistic", "logistic", m_cde = 0),
  scenario("no interaction", yb(mb, a), mb, "logistic", "logistic", interaction = FALSE),
  scenario("continuous exposure", yb(ml, ac), round(0.6 * ac + 0.4 * x + rnorm(n), 4),
           "linear", "logistic", avar = ac, a0 = -0.5, a1 = 1),
  scenario("weighted clustered", yl(ml, a), ml, "linear", "linear", weights = w,
           cluster = cl),
  scenario("logistic weighted clustered", yb(mb, a), mb, "logistic", "logistic",
           m_cde = 0, weights = w, cluster = cl))

out <- list(
  versions = list(r = R.version.string, regmedint = as.character(packageVersion("regmedint")),
                  sandwich = as.character(packageVersion("sandwich")),
                  numDeriv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  x = x, g = g, scenarios = scenarios)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null",
           matrix = "rowmajor"))
