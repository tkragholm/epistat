# Weights from the generalised propensity score, checked against WeightIt.
#
# A treatment with three levels: weightit(method = "glm") for the ATE, the ATT
# with a focal level (with sample weights and clusters) and the stabilised
# ATE, with the outcome on the levels, linear or logistic. A continuous
# treatment: WeightIt 2 takes the numerator density as the average of the
# conditional densities read from a spline, so its weightit object is given
# the weights with the marginal normal density in the numerator and the
# matching M-estimation parts (the estimating equations of the treatment
# model, s^2, the mean and the variance of the treatment, and the weight
# function).
#
# From each object's M-estimation parts the script takes the treatment model
# to the root of its estimating equations (WeightIt's own fit stops about
# 1e-7 short of it; the script checks that it moves less than 1e-5), then the
# weights by WeightIt's weight function, the outcome model by glm.fit to a
# relative change of the deviance of 1e-14, and the
# covariance of the stacked estimating equations of both, the M-estimation
# covariance of glm_weightit(vcov = "asympt") with an exact root, its
# Jacobian by numDeriv at steps 1e-4 and 1e-3 for the tolerance; the script
# checks that glm_weightit's own covariance is within 1e-4 of it. Clustered
# sums carry G / (G - 1). WeightIt keeps no parts for stabilised weights of a
# treatment with levels; those of the unstabilised weights are used, times
# the proportion of each level. The balance statistics are written out from
# their formulas. The versions are in the file. Numbers are written with 17
# digits.
# Run: Rscript gps.R > gps.json
suppressMessages({
  library(jsonlite)
  library(WeightIt)
  library(numDeriv)
})
set.seed(20261206)
n <- 600
x1 <- round(rnorm(n), 3)
x2 <- rbinom(n, 1, 0.4)
eta <- cbind(0, 0.5 * x1 - 0.3 * x2, -0.4 + 0.3 * x1 + 0.6 * x2)
pr <- exp(eta) / rowSums(exp(eta))
a <- apply(pr, 1, function(q) sample(0:2, 1, prob = q))
af <- factor(a)
ac <- round(0.5 * x1 - 0.4 * x2 + rnorm(n), 3)
y <- round(1 + 0.5 * (a == 1) - 0.3 * (a == 2) + 0.4 * ac + x1 - 0.5 * x2 + rnorm(n), 4)
yb <- rbinom(n, 1, plogis(-0.5 + 0.4 * (a == 1) + 0.3 * ac + 0.5 * x1))
sw <- round(runif(n, 0.5, 2), 3)
cl <- (seq_len(n) - 1) %% 60
d <- data.frame(af, ac, x1, x2, y, yb, sw, cl)
X <- cbind(1, x1, x2)

# The treatment-model parameters of a weightit object brought to the root of
# its estimating equations by Newton steps with the Jacobian of numDeriv, since
# WeightIt's own fit stops at a relative change of the log-likelihood of
# 1e-12, which leaves the coefficients about 1e-7 from the maximum.
polish <- function(mp, sweights) {
  b <- mp$btreat
  for (it in 1:6) {
    g <- function(t) colSums(mp$psi_treat(t, mp$Xtreat, mp$A, sweights))
    b <- b - solve(jacobian(g, b), g(b))
  }
  stopifnot(max(abs(b - mp$btreat)) < 1e-5)
  b
}

# The covariance of the outcome coefficients from the stacked estimating
# equations at the treatment parameters bt, with the Jacobian by numDeriv at
# step d.
stacked <- function(mp, bt, Z, yy, w0, family, sweights, cluster, scale, d) {
  k <- length(bt)
  psi <- function(theta) {
    b <- theta[seq_len(k)]
    g <- theta[-seq_len(k)]
    w <- mp$wfun(b, mp$Xtreat, mp$A) * scale
    mu <- family$linkinv(drop(Z %*% g))
    cbind(mp$psi_treat(b, mp$Xtreat, mp$A, sweights), Z * (sweights * w * (yy - mu)))
  }
  fit <- suppressWarnings(glm.fit(Z, yy, weights = sweights * w0, family = family,
                                  control = glm.control(epsilon = 1e-14, maxit = 100)))
  theta <- c(bt, fit$coefficients)
  P <- psi(theta)
  A <- jacobian(function(t) colSums(psi(t)), theta, method.args = list(d = d, r = 6))
  B <- if (is.null(cluster)) crossprod(P) else {
    s <- rowsum(P, cluster)
    G <- nrow(s)
    G / (G - 1) * crossprod(s)
  }
  Ai <- solve(A)
  j <- k + seq_along(fit$coefficients)
  list(coefficients = unname(fit$coefficients), vcov = unname((Ai %*% B %*% t(Ai))[j, j]))
}

balance_levels <- function(w, s) {
  sapply(list(x1, x2), function(x) {
    v <- sapply(0:2, function(k) {
      i <- a == k
      m <- sum(s[i] * x[i]) / sum(s[i])
      sum(s[i] * (x[i] - m)^2) / sum(s[i])
    })
    sdp <- sqrt(mean(v))
    m <- sapply(0:2, function(k) sum((s * w * x)[a == k]) / sum((s * w)[a == k]))
    (max(m) - min(m)) / sdp
  })
}

balance_continuous <- function(w) {
  sapply(list(x1, x2), function(x) {
    ma <- sum(w * ac) / sum(w)
    mx <- sum(w * x) / sum(w)
    sum(w * (ac - ma) * (x - mx)) / sqrt(sum(w * (ac - ma)^2) * sum(w * (x - mx)^2))
  })
}

scenario <- function(name, W, formula, family = gaussian(), sweights = NULL,
                     cluster = NULL, estimand = "ATE", focal = NULL, stabilize = FALSE,
                     continuous = FALSE, parts = W) {
  s <- if (is.null(sweights)) rep(1, n) else sweights
  mp <- attr(parts, "Mparts")
  bt <- polish(mp, s)
  scale <- if (stabilize) as.numeric(table(a)[as.character(a)]) / n else rep(1, n)
  w <- mp$wfun(bt, mp$Xtreat, mp$A) * scale
  stopifnot(max(abs(w / W$weights - 1)) < 1e-5)
  mf <- model.frame(formula, d)
  Z <- model.matrix(formula, mf)
  yy <- model.response(mf)
  st <- stacked(mp, bt, Z, yy, w, family, s, cluster, scale, 1e-4)
  alt <- stacked(mp, bt, Z, yy, w, family, s, cluster, scale, 1e-3)
  gw <- if (is.null(cluster)) {
    glm_weightit(formula, data = d, weightit = W, family = family)
  } else {
    glm_weightit(formula, data = d, weightit = W, family = family, cluster = ~cl)
  }
  stopifnot(max(abs(vcov(gw) - st$vcov)) < 1e-4 * max(abs(st$vcov)))
  list(name = name, estimand = estimand, focal = focal, stabilize = stabilize,
       continuous = continuous, logistic = family$family == "binomial",
       weighted = !is.null(sweights), clustered = !is.null(cluster),
       weights = unname(w), coefficients = st$coefficients, vcov = st$vcov,
       vcov_alt = alt$vcov,
       balance_before = if (continuous) balance_continuous(s) else balance_levels(rep(1, n), s),
       balance_after = if (continuous) balance_continuous(s * w) else balance_levels(w, s))
}

w_ate <- weightit(af ~ x1 + x2, data = d, method = "glm", estimand = "ATE")
w_att <- weightit(af ~ x1 + x2, data = d, method = "glm", estimand = "ATT", focal = "1",
                  s.weights = "sw")
w_st <- weightit(af ~ x1 + x2, data = d, method = "glm", estimand = "ATE", stabilize = TRUE)

# The continuous treatment with the marginal normal numerator.
continuous_weights <- function(sweights) {
  wfun <- function(B, Xt, A) {
    p <- ncol(Xt)
    mu <- drop(Xt %*% B[1:p])
    dnorm(A, B[p + 2], sqrt(exp(B[p + 3]))) / dnorm(A, mu, sqrt(exp(B[p + 1])))
  }
  psi <- function(B, Xt, A, SW) {
    p <- ncol(Xt)
    mu <- drop(Xt %*% B[1:p])
    cbind(Xt * (SW * (A - mu)), SW * ((A - mu)^2 - exp(B[p + 1])),
          SW * (A - B[p + 2]), SW * ((A - B[p + 2])^2 - exp(B[p + 3])))
  }
  f <- lm(ac ~ x1 + x2, weights = sweights)
  m <- sum(sweights * ac) / sum(sweights)
  B <- c(coef(f), log(sum(sweights * residuals(f)^2) / sum(sweights)), m,
         log(sum(sweights * (ac - m)^2) / sum(sweights)))
  W <- weightit(ac ~ x1 + x2, data = d, method = "glm", s.weights = sweights)
  W$weights <- wfun(B, X, ac)
  attr(W, "Mparts") <- list(psi_treat = psi, wfun = wfun, Xtreat = X, A = ac, btreat = B)
  W
}
w_c <- continuous_weights(rep(1, n))
w_cw <- continuous_weights(sw)

out <- list(
  versions = list(r = R.version.string, weightit = as.character(packageVersion("WeightIt")),
                  numderiv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  a = a, ac = ac, x1 = x1, x2 = x2, y = y, yb = yb, sw = sw, cl = cl,
  scenarios = list(
    scenario("ate", w_ate, y ~ af),
    scenario("ate logistic", w_ate, yb ~ af, family = binomial()),
    scenario("att weighted clustered", w_att, y ~ af, sweights = sw, cluster = cl,
             estimand = "ATT", focal = 1),
    scenario("ate stabilised", w_st, y ~ af, stabilize = TRUE, parts = w_ate),
    scenario("continuous", w_c, y ~ ac, continuous = TRUE),
    scenario("continuous weighted clustered", w_cw, y ~ ac, sweights = sw, cluster = cl,
             continuous = TRUE)))
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", matrix = "rowmajor"))
