# The stacked variance of targeted maximum likelihood estimation with fitted
# generalised linear models, written out in R.
#
# The parameters are the coefficients of the propensity model (alpha) and of
# the outcome models (beta), the fluctuation coefficients (e0, e1) and the
# means of the scaled outcome (m1, m0). Their estimating equations are the
# score equations of the models, the fluctuation's
#   F_a = sum 1(A = a) c x_a (Y* - expit(logit Q_a + e_a x_a)) = 0
# (x_a = H_a and c = w for the covariate form, x_a = 1 and c = w H_a for the
# weighted form) and the means' sum w (Q*_a - m_a) = 0. The covariate form is
# fitted by glm with both clever covariates, as tmle fits it, and the weighted
# form is solved by uniroot. The influence of a
# person on the means is that of M-estimation, -(dPsi / dtheta)^-1 psi_i. The
# models' part is taken as sandwich takes it, the scores and the inverse of
# X' W X with the working weights of glm's last iteration; the derivatives of
# the fluctuation's and the means' summed equations with respect to every
# parameter are taken by numDeriv at the estimate. The variance is that of
# the influences with the estimator's rule, below.
#
# Data: those of tmle_weighted.R, n = 400.
#
# Scenarios. "binary_pooled": the binary outcome, one logistic model of it on
# the covariates and the treatment, the covariate form. "binary_misspecified":
# the same with the outcome model leaving out x1, where the stacked variance
# differs from that of the efficient influence function. "gaussian_byarm":
# the continuous outcome mapped to [0, 1], a linear model in each arm, case
# weights, clusters and the weighted form. "gaussian_byarm_covariate": the same
# with the covariate form.
#
# Tolerance of the derivatives: numDeriv's Richardson extrapolation from the
# default step d = 1e-4 and from d = 1e-3; the file records the largest
# relative difference of the standard errors between the two (jacobian_error),
# and the largest condition number of the models' information matrices on
# scaled columns (kappa).
# Numbers are written with 17 digits; the versions are in the file.
# Run: Rscript tmle_stacked.R > tmle_stacked.json
suppressMessages({
  library(jsonlite)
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

# The estimator's variance rule: each column of influences centred at its
# mean, summed within clusters, G / (G - 1). The stacked influences sum to the
# models' scores, which IRLS leaves near 0 but not at it, so centring before
# the cluster sums and after them differ in the eighth digit here.
rule_var <- function(d, id) {
  d <- sweep(as.matrix(d), 2, colMeans(as.matrix(d)))
  s <- if (is.null(id)) d else rowsum(d, id)
  g <- nrow(s)
  g / (g - 1) * crossprod(s)
}

# The influences of a glm's coefficients, H^-1 U_i with glm's last working
# weights, one row per person.
glm_influence <- function(m, design) {
  bread <- solve(crossprod(design * sqrt(m$weights)))
  scores <- design * (m$weights * residuals(m, type = "working"))
  scores %*% bread
}

scenario <- function(name, outcome, weighted_cases, clustered, model, form, design) {
  y <- if (outcome == "binary") yb else yc
  wraw <- if (weighted_cases) w_user else rep(1, n)
  w <- wraw / mean(wraw)
  id <- if (clustered) cl else NULL
  lower <- min(y); width <- max(y) - lower
  ys <- (y - lower) / width
  Xq <- X[, design, drop = FALSE]
  gm <- glm(a ~ X - 1, family = quasibinomial, weights = w)
  fam <- if (outcome == "binary") quasibinomial() else gaussian()
  if (model == "pooled") {
    Dq <- cbind(Xq, a)
    qm <- list(glm(ys ~ Dq - 1, family = fam, weights = w))
    designs <- list(Dq)
  } else {
    qm <- lapply(c(1, 0), function(arm) glm(ys ~ Xq - 1, family = fam, weights = w * (a == arm)))
    designs <- list(Xq, Xq)
  }
  alpha <- unname(coef(gm)); beta <- unlist(lapply(qm, function(m) unname(coef(m))))
  ka <- length(alpha); kb <- length(beta)
  # The predictions from (alpha, beta), bounded as the estimator bounds them.
  preds <- function(alpha, beta) {
    g <- plogis(drop(X %*% alpha))
    if (model == "pooled") {
      k <- ncol(Xq)
      q1 <- fam$linkinv(drop(Xq %*% beta[1:k]) + beta[k + 1])
      q0 <- fam$linkinv(drop(Xq %*% beta[1:k]))
    } else {
      k <- ncol(Xq)
      q1 <- fam$linkinv(drop(Xq %*% beta[1:k]))
      q0 <- fam$linkinv(drop(Xq %*% beta[k + 1:k]))
    }
    list(g = g, q = list(clamp(q0, QB, 1 - QB), clamp(q1, QB, 1 - QB)))
  }
  # The fluctuation's and the means' equations, summed, at theta = (alpha,
  # beta, e0, e1, m1, m0); `persons` gives them per person.
  equations <- function(theta, persons = FALSE) {
    al <- theta[1:ka]; be <- theta[ka + 1:kb]; e <- theta[ka + kb + 1:2]
    m <- theta[ka + kb + 3:4]
    pr <- preds(al, be)
    out <- matrix(0, n, 4)
    for (j in 1:2) {
      h <- if (j == 2) 1 / pr$g else 1 / (1 - pr$g)
      own <- if (j == 2) a == 1 else a == 0
      xx <- if (form == "weighted") rep(1, n) else h
      cc <- if (form == "weighted") w * h else w
      qs <- plogis(qlogis(pr$q[[j]]) + e[j] * xx)
      out[, j] <- own * cc * xx * (ys - qs)
      out[, 2 + (3 - j)] <- w * (qs - m[3 - j])
    }
    if (persons) out else colSums(out)
  }
  # The fluctuation: the covariate form by glm with both clever covariates,
  # as tmle and the estimator fit it, and the weighted form by uniroot.
  pr <- preds(alpha, beta)
  h1 <- a / pr$g; h0 <- (1 - a) / (1 - pr$g)
  off <- qlogis(ifelse(a == 1, pr$q[[2]], pr$q[[1]]))
  e <- if (form == "covariate") {
    unname(coef(glm(ys ~ h0 + h1 - 1 + offset(off), family = quasibinomial, weights = w)))
  } else sapply(1:2, function(j) {
    score <- function(ej) equations(c(alpha, beta, if (j == 1) c(ej, 0) else c(0, ej), 0, 0))[j]
    lo <- -1; hi <- 1
    while (score(lo) < 0) lo <- 2 * lo
    while (score(hi) > 0) hi <- 2 * hi
    uniroot(score, c(lo, hi), tol = 1e-300, maxiter = 2000)$root
  })
  qstar <- function(j) {
    h <- if (j == 2) 1 / pr$g else 1 / (1 - pr$g)
    xx <- if (form == "weighted") rep(1, n) else h
    plogis(qlogis(pr$q[[j]]) + e[j] * xx)
  }
  m <- c(sum(w * qstar(2)), sum(w * qstar(1))) / sum(w)
  theta <- c(alpha, beta, e, m)
  psi <- equations(theta, persons = TRUE)
  phi_alpha <- glm_influence(gm, X)
  phi_beta <- do.call(cbind, Map(glm_influence, qm, designs))
  stacked_se <- function(d) {
    jac <- jacobian(function(t) equations(t), theta, method.args = list(d = d))
    a_models <- jac[, 1:(ka + kb), drop = FALSE]
    a_own <- jac[, ka + kb + 1:4]
    # IF = -(a_own)^-1 (psi + a_models phi), the models' influences already
    # on the dfbeta scale.
    total <- psi + cbind(phi_alpha, phi_beta) %*% t(a_models)
    inf <- -total %*% t(solve(a_own))
    means <- inf[, 3:4] * width
    v <- rule_var(cbind(means, means[, 1] - means[, 2]), id)
    sqrt(diag(v))
  }
  se <- stacked_se(1e-4)
  se_coarse <- stacked_se(1e-3)
  # The efficient influence function's standard errors, for comparison.
  eif <- sapply(2:1, function(j) {
    h <- if (j == 2) 1 / pr$g else 1 / (1 - pr$g)
    own <- if (j == 2) a == 1 else a == 0
    s <- qstar(j) * width + lower
    mm <- sum(w * s) / sum(w)
    w * (own * h * (y - s) + s - mm) / sum(w)
  })
  se_eif <- sqrt(diag(rule_var(cbind(eif, eif[, 1] - eif[, 2]), id)))
  kap <- max(sapply(c(list(gm), qm), function(m) {
    d <- model.matrix(m)
    keep <- m$prior.weights > 0
    info_kappa(crossprod(d[keep, , drop = FALSE] * sqrt(m$weights[keep])))
  }))
  list(name = name, outcome = outcome, model = model, form = form, kappa = kap,
       design = design - 1, y = y, weights = wraw, cluster = id,
       eps = e, means = m * width + lower, se = se, se_eif = se_eif,
       jacobian_error = max(abs(se - se_coarse) / se))
}

scenarios <- list(
  scenario("binary_pooled", "binary", FALSE, FALSE, "pooled", "covariate", 1:3),
  scenario("binary_misspecified", "binary", FALSE, FALSE, "pooled", "covariate", c(1, 3)),
  scenario("gaussian_byarm", "gaussian", TRUE, TRUE, "byarm", "weighted", 1:3),
  scenario("gaussian_byarm_covariate", "gaussian", TRUE, TRUE, "byarm", "covariate", 1:3)
)

out <- list(
  versions = list(r = R.version.string,
                  numDeriv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  x = X, treatment = a, scenarios = scenarios)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
