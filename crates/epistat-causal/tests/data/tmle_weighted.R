# The weighted fluctuation of targeted maximum likelihood estimation, checked
# against ltmle and against the estimator written out by hand.
#
# The weighted fluctuation moves the outcome predictions of arm a by an
# intercept, logit Q*_a = logit Q_a + e_a, with e_a the root of
#   sum_{A = a} w H_a (Y* - expit(logit Q_a + e_a)) = 0,   H_1 = 1 / g, H_0 = 1 / (1 - g),
# the fit of ltmle's targeting step for a point treatment. The estimate of
# each mean is the weighted mean of Q*_a, with the efficient influence function
# w [1(A = a) H_a (Y - Q*_a) + Q*_a - mean_a] / sum w on the outcome's scale
# and tmle's variance rule: the influences of a cluster summed and centred,
# G / (G - 1) for G clusters, every person a cluster without them.
#
# Data: two covariates, a binary treatment with moderate confounding, a binary
# and a continuous outcome, case weights and clusters of unequal size, n = 400.
#
# Scenarios. "binary_pooled": the binary outcome with one logistic model of the
# outcome on the covariates and the treatment, a logistic propensity model, no
# weights, clusters or propensity bound; checked by hand and against ltmle.
# "gaussian_byarm_weighted": the continuous outcome mapped to [0, 1] by its
# observed range, a linear model of it in each arm, case weights rescaled to
# mean 1 and clusters; checked by hand.
#
# The hand-written estimator solves each arm's equation with uniroot to the
# rounding of the score. ltmle fits it with glm at R's default tolerance, which
# stops when the deviance changes by less than 1e-8 (D + 0.1); a Newton step
# lowers the deviance by about U^2 / I, so ltmle's coefficient is within
# sqrt(2e-8 (D + 0.1) / I) of the root, with D and I the deviance and the
# information of the arm's fit. The file records that bound on each
# coefficient, the derivatives of the reported numbers with respect to the two
# coefficients (numDeriv), and the condition numbers of the information
# matrices of the outcome and propensity models.
# Numbers are written with 17 digits; the versions are in the file.
# Run: Rscript tmle_weighted.R > tmle_weighted.json
suppressMessages({
  library(jsonlite)
  library(ltmle)
  library(numDeriv)
})
set.seed(20261205)
n <- 400
x1 <- round(rnorm(n), 3)
x2 <- rbinom(n, 1, 0.4)
a <- rbinom(n, 1, plogis(1.2 * x1 - 0.5 * x2 - 0.1))
yb <- rbinom(n, 1, plogis(-0.5 + 0.8 * x1 + 0.6 * x2 + 0.7 * a))
yc <- round(1 + 0.5 * x1 - 0.8 * x2 + 1.2 * a + rnorm(n), 4)
w_user <- round(runif(n, 0.5, 2), 3)
cl <- sort(sample(0:59, n, replace = TRUE))
X <- unname(cbind(1, x1, x2))
QB <- 0.0005

clamp <- function(x, lo, hi) pmin(pmax(x, lo), hi)

info_kappa <- function(g) {
  s <- sqrt(diag(g))
  kappa(diag(1 / s) %*% g %*% diag(1 / s), exact = TRUE)
}

# tmle's variance of a column of influences on the dfbeta scale: cluster sums,
# centred, G / (G - 1).
rule_var <- function(d, id) {
  s <- if (is.null(id)) d else tapply(d, id, sum)
  g <- length(s)
  g / (g - 1) * sum((s - mean(s))^2)
}

# The estimator on scaled predictions; `eps` fixes the coefficients.
weighted_tmle <- function(y, ys, aa, q1, q0, g, w, lower, width, id, eps = NULL) {
  total <- sum(w)
  arm <- function(j, e) {
    own <- if (j == 1) aa == 1 else aa == 0
    h <- if (j == 1) 1 / g else 1 / (1 - g)
    l <- qlogis(if (j == 1) q1 else q0)
    score <- function(e) sum((w * h * (ys - plogis(l + e)))[own])
    if (is.null(e)) {
      lo <- -1; hi <- 1
      while (score(lo) < 0) lo <- 2 * lo
      while (score(hi) > 0) hi <- 2 * hi
      e <- uniroot(score, c(lo, hi), tol = 1e-300, maxiter = 2000)$root
    }
    qs <- plogis(l + e)
    s <- qs * width + lower
    m <- sum(w * s) / total
    d <- w * (own * h * (y - s) + s - m) / total
    list(e = e, mean = m, d = d, qs = qs, own = own, h = h, l = l)
  }
  r1 <- arm(1, eps[2]); r0 <- arm(0, eps[1])
  diff <- r1$d - r0$d
  list(eps = c(r0$e, r1$e), means = c(r1$mean, r0$mean),
       numbers = c(r1$mean, r0$mean, r1$mean - r0$mean,
                   sqrt(rule_var(r1$d, id)), sqrt(rule_var(r0$d, id)), sqrt(rule_var(diff, id))),
       arms = list(r0, r1))
}

scenario <- function(name, outcome, weighted, clustered, model) {
  y <- if (outcome == "binary") yb else yc
  wraw <- if (weighted) w_user else rep(1, n)
  w <- wraw / mean(wraw)
  id <- if (clustered) cl else NULL
  lower <- min(y); width <- max(y) - lower
  ys <- (y - lower) / width
  gm <- glm(a ~ x1 + x2, family = quasibinomial, weights = w)
  fam <- if (model == "pooled" || outcome == "binary") quasibinomial() else gaussian()
  if (model == "pooled") {
    qm <- list(glm(ys ~ x1 + x2 + a, family = fam, weights = w))
  } else {
    qm <- lapply(c(1, 0), function(arm) {
      glm(ys ~ x1 + x2, family = fam, weights = w * (a == arm))
    })
  }
  # The predictions from the coefficients of the propensity model and of the
  # outcome models, in that order.
  preds <- function(p) {
    g <- plogis(drop(X %*% p[1:3]))
    if (model == "pooled") {
      b <- p[4:7]
      q1 <- fam$linkinv(drop(X %*% b[1:3]) + b[4])
      q0 <- fam$linkinv(drop(X %*% b[1:3]))
    } else {
      q1 <- fam$linkinv(drop(X %*% p[4:6]))
      q0 <- fam$linkinv(drop(X %*% p[7:9]))
    }
    list(g = g, q1 = clamp(q1, QB, 1 - QB), q0 = clamp(q0, QB, 1 - QB))
  }
  p0 <- c(unname(coef(gm)), unlist(lapply(qm, function(m) unname(coef(m)))))
  pr <- preds(p0)
  g <- pr$g; q1 <- pr$q1; q0 <- pr$q0
  base <- weighted_tmle(y, ys, a, q1, q0, g, w, lower, width, id)
  of_nuis <- function(p) {
    pp <- preds(p)
    weighted_tmle(y, ys, a, pp$q1, pp$q0, pp$g, w, lower, width, id)$numbers
  }
  lip_nuis <- drop(abs(jacobian(of_nuis, p0)) %*% pmax(abs(p0), 1))
  of_eps <- function(e) weighted_tmle(y, ys, a, q1, q0, g, w, lower, width, id, eps = e)$numbers
  d_eps <- unname(jacobian(of_eps, base$eps))
  kap <- max(info_kappa(crossprod(X * sqrt(w * g * (1 - g)))),
             sapply(qm, function(m) {
               keep <- m$prior.weights > 0
               info_kappa(crossprod(model.matrix(m)[keep, , drop = FALSE] * sqrt(m$weights[keep])))
             }))
  # The distance of glm's coefficient from the root, per arm (controls, treated).
  glm_bound <- sapply(base$arms, function(r) {
    wt <- (w * r$h)[r$own]
    qs <- r$qs[r$own]
    yy <- ys[r$own]
    dev <- 2 * sum(wt * (ifelse(yy > 0, yy * log(yy / qs), 0) +
                         ifelse(yy < 1, (1 - yy) * log((1 - yy) / (1 - qs)), 0)))
    info <- sum(wt * qs * (1 - qs))
    sqrt(2e-8 * (dev + 0.1) / info)
  })
  res <- list(name = name, outcome = outcome, model = model, y = y, weights = wraw,
              cluster = id, mu1 = q1 * width + lower, mu0 = q0 * width + lower,
              propensity = g, eps = base$eps, numbers = base$numbers,
              d_eps = d_eps, glm_bound = glm_bound, lip_nuis = lip_nuis, kappa = kap)
  if (name == "binary_pooled") {
    d <- data.frame(x1, x2, A = a, Y = y)
    r <- ltmle(d, Anodes = "A", Ynodes = "Y", abar = list(1, 0),
               Qform = c(Y = "Q.kplus1 ~ x1 + x2 + A"), gform = "A ~ x1 + x2",
               gbounds = c(1e-8, 1), variance.method = "ic", estimate.time = FALSE)
    s <- summary(r)$effect.measures
    res$ltmle <- c(s$treatment$estimate, s$control$estimate, s$ATE$estimate,
                   s$treatment$std.dev, s$control$std.dev, s$ATE$std.dev)
  }
  res
}

scenarios <- list(
  scenario("binary_pooled", "binary", FALSE, FALSE, "pooled"),
  scenario("gaussian_byarm_weighted", "gaussian", TRUE, TRUE, "byarm")
)

out <- list(
  versions = list(r = R.version.string, ltmle = as.character(packageVersion("ltmle")),
                  numDeriv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  x = X, treatment = a, scenarios = scenarios)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
