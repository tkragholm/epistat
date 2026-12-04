# Inverse probability weighting for a missing covariate, written out in R.
#
# No R function is the reference for this: the analysis is glm(R ~ z,
# binomial) for the probability of being complete, then the outcome model on
# the complete persons with weights 1 / p (or pi / p, stabilised) and the
# sample weights, and the covariance of the stacked estimating equations of
# both models, with the Jacobian by numDeriv at steps 1e-4 and 1e-3 (the
# difference is written for the tolerance) and clustered sums times
# G / (G - 1). The fits stop at a relative change of the deviance of 1e-14,
# at the root of their estimating equations.
# The larger 2-norm condition number of the two information matrices is
# written for the tolerance.
#
# A covariate x is missing at random given z1, z2 and the outcome. Scenarios: a
# logistic outcome, a linear outcome with stabilised weights, sample weights
# and clusters, and a Poisson outcome with 30 per cent complete. The covariate
# of an incomplete person is written as 0. The versions are in the file.
# Numbers are written with 17 digits.
# Run: Rscript ipw_missing.R > ipw_missing.json
suppressMessages({
  library(jsonlite)
  library(numDeriv)
})
set.seed(20261207)
n <- 1000
z1 <- round(rnorm(n), 3)
z2 <- rbinom(n, 1, 0.4)
x <- round(0.5 * z1 + rnorm(n), 3)
yb <- rbinom(n, 1, plogis(-0.5 + 0.8 * x + 0.4 * z1))
yl <- round(1 + 0.6 * x - 0.3 * z1 + rnorm(n), 4)
yc <- rpois(n, exp(0.2 + 0.4 * x + 0.2 * z1))
sw <- round(runif(n, 0.5, 2), 3)
cl <- (seq_len(n) - 1) %% 50
tight <- glm.control(epsilon = 1e-14, maxit = 100)

scenario <- function(name, y, family, r_eta, stabilize = FALSE, sweights = NULL,
                     cluster = NULL) {
  s <- if (is.null(sweights)) rep(1, n) else sweights
  r <- rbinom(n, 1, plogis(r_eta(y)))
  Z <- cbind(1, z1, z2, y)
  X <- cbind(1, ifelse(r == 1, x, 0), z1)
  rfit <- suppressWarnings(glm.fit(Z, r, weights = s, family = binomial(), control = tight))
  pi <- sum(s * r) / sum(s)
  scale <- if (stabilize) pi else 1
  p <- rfit$fitted.values
  w <- r * scale / p
  ofit <- suppressWarnings(glm.fit(X, y, weights = s * w, family = family, control = tight))
  q <- ncol(Z)
  psi <- function(theta) {
    a <- theta[1:q]
    k <- q
    pr <- plogis(drop(Z %*% a))
    out <- Z * (s * (r - pr))
    sc <- 1
    if (stabilize) {
      k <- k + 1
      out <- cbind(out, s * (r - theta[k]))
      sc <- theta[k]
    }
    b <- theta[-seq_len(k)]
    ww <- r * sc / pr
    mu <- family$linkinv(drop(X %*% b))
    cbind(out, X * (s * ww * (y - mu)))
  }
  theta <- c(rfit$coefficients, if (stabilize) pi, ofit$coefficients)
  P <- psi(theta)
  B <- if (is.null(cluster)) crossprod(P) else {
    g <- rowsum(P, cluster)
    G <- nrow(g)
    G / (G - 1) * crossprod(g)
  }
  j <- length(theta) - ncol(X) + seq_len(ncol(X))
  v <- function(d) {
    A <- jacobian(function(t) colSums(psi(t)), theta, method.args = list(d = d, r = 6))
    Ai <- solve(A)
    unname((Ai %*% B %*% t(Ai))[j, j])
  }
  info <- function(M, v) kappa(crossprod(M * sqrt(v)), exact = TRUE)
  kappa_x <- max(info(Z, s * p * (1 - p)), info(X, s * w * family$variance(ofit$fitted.values)))
  list(name = name, family = family$family, stabilize = stabilize,
       weighted = !is.null(sweights), clustered = !is.null(cluster),
       complete = r == 1, y = y, x = ifelse(r == 1, x, 0),
       probability = unname(p), alpha = unname(rfit$coefficients),
       coefficients = unname(ofit$coefficients), vcov = v(1e-4), vcov_alt = v(1e-3),
       kappa = kappa_x)
}

out <- list(
  versions = list(r = R.version.string, numderiv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  z1 = z1, z2 = z2, sw = sw, cl = cl,
  scenarios = list(
    scenario("logistic", yb, binomial(), function(y) 0.8 + 0.6 * z1 - 0.5 * z2 + 0.8 * y),
    scenario("linear stabilised weighted clustered", yl, gaussian(),
             function(y) 0.5 + 0.6 * z1 - 0.5 * z2 + 0.3 * y, stabilize = TRUE,
             sweights = sw, cluster = cl),
    scenario("poisson low response", yc, poisson(),
             function(y) -1.2 + 0.6 * z1 - 0.5 * z2 + 0.2 * y)))
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", matrix = "rowmajor"))
