# The super learner checked against SuperLearner.
#
# Data: those of tmle.R, the same seed and draws: x1 continuous, x2 binary, a
# binary treatment a, a binary outcome yb, a continuous outcome yc and case
# weights, n = 400. Five folds of 80 from a seeded permutation, given to
# SuperLearner as validRows and to the Rust code as Folds::Given.
#
# Scenarios. SuperLearner::SuperLearner with the library SL.mean, SL.glm,
# SL.glm.interaction, SL.ns3 (a glm with ns(x, df = 3) of every column with
# more than 4 distinct values) and SL.enet (glmnet with alpha = 0.5, lambda =
# 0.01, standardize = TRUE, thresh = 1e-20), on the covariates (x1, x2, a):
# the continuous outcome with method.NNLS, without and with weights; the
# binary outcome with method.NNloglik, without and with weights; and the
# binary outcome with method.NNLS. Each records the cross-validated
# predictions Z, the risks, the weights, the predictions of the learners
# fitted to every row and of the super learner. For method.NNloglik, whose
# L-BFGS-B stops near the minimiser, the minimiser is also found here
# (L-BFGS-B to convergence, then Newton on the positive coefficients) with a
# bound on its distance from the exact one.
#
# Tolerances, see tests/it/r_superlearner.rs: for each learner a bound on
# its predictions' difference from R's (the condition number of each fit's
# information matrix, its coefficients and the design, as in tmle.R), and
# the derivatives of the weights with respect to the cross-validated
# predictions by the implicit function theorem.
# The versions are in the file. Numbers are written with 17 digits.
# Run: Rscript superlearner.R > superlearner.json
suppressMessages({
  library(jsonlite)
  library(SuperLearner)
  library(glmnet)
  library(numDeriv)
})
set.seed(20261125)
n <- 400
x1 <- round(rnorm(n), 3)
x2 <- rbinom(n, 1, 0.4)
a <- rbinom(n, 1, plogis(0.6 * x1 - 0.5 * x2 - 0.1))
yb <- rbinom(n, 1, plogis(-0.5 + 0.8 * x1 + 0.6 * x2 + 0.7 * a))
yc <- round(1 + 0.5 * x1 - 0.8 * x2 + 1.2 * a + rnorm(n), 4)
w_user <- round(runif(n, 0.5, 2), 3)
set.seed(11)
fold <- sample(rep(0:4, length.out = n))
V <- 5L
valid_rows <- lapply(0:4, function(v) which(fold == v))
EPS <- .Machine$double.eps
LAMBDA <- 0.01
ALPHA <- 0.5
THRESH <- 1e-20
TRIM <- 0.001

info_kappa <- function(g) {
  s <- sqrt(diag(g)); s[s == 0] <- 1
  kappa(diag(1 / s, nrow(g)) %*% g %*% diag(1 / s, nrow(g)), exact = TRUE)
}

SL.ns3 <- function(Y, X, newX, family, obsWeights, ...) {
  cont <- vapply(X, function(v) length(unique(v)) > 4, logical(1))
  rhs <- ifelse(cont, sprintf("splines::ns(%s, df = 3)", names(X)), names(X))
  f <- as.formula(paste("Y ~", paste(rhs, collapse = " + ")))
  d <- X; d$Y <- Y
  fit <- suppressWarnings(glm(f, data = d, family = family, weights = obsWeights))
  pred <- suppressWarnings(predict(fit, newdata = newX, type = "response"))
  fit <- list(object = fit); class(fit) <- "SL.glm"
  list(pred = pred, fit = fit)
}
SL.enet <- function(Y, X, newX, family, obsWeights, ...) {
  fit <- glmnet::glmnet(as.matrix(X), Y, family = family$family, weights = obsWeights,
                        alpha = ALPHA, lambda = LAMBDA, standardize = TRUE,
                        thresh = THRESH, maxit = 1e7)
  pred <- as.numeric(predict(fit, newx = as.matrix(newX), type = "response"))
  fit <- list(object = fit); class(fit) <- "SL.enet"
  list(pred = pred, fit = fit)
}
LIBRARY <- c("SL.mean", "SL.glm", "SL.glm.interaction", "SL.ns3", "SL.enet")

# A bound on the difference of a glm's predictions at the rows of `newx` from
# another fit by the same IRLS: its coefficients differ by 8 kappa eps
# max(|beta|, 1), and the design by `basis` relative to the largest entry.
glm_bound <- function(fit, newx, basis = 0) {
  mm <- model.matrix(fit)
  b <- coef(fit); keep <- !is.na(b)
  kap <- info_kappa(crossprod(mm[, keep, drop = FALSE] * sqrt(fit$weights)))
  nm <- model.matrix(delete.response(terms(fit)), newx)[, keep, drop = FALSE]
  bk <- b[keep]
  max(abs(nm) %*% (8 * kap * EPS * pmax(abs(bk), 1)) + basis * sum(abs(bk)))
}
# The same for the elastic net: the rounding term, and the change of a last
# pass, sqrt(thresh / v_j) on the standardised scale, twice for the passes
# still to come when a pass halves the error.
enet_bound <- function(Y, X, newX, family, w) {
  X <- as.matrix(X); newX <- as.matrix(newX)
  fit <- glmnet::glmnet(X, Y, family = family$family, weights = w, alpha = ALPHA,
                        lambda = LAMBDA, standardize = TRUE, thresh = THRESH, maxit = 1e7)
  b <- c(as.numeric(fit$a0), as.numeric(fit$beta))
  wn <- w / sum(w)
  s <- apply(X, 2, function(v) sqrt(sum(wn * (v - sum(wn * v))^2)))
  eta <- drop(cbind(1, X) %*% b)
  vw <- if (family$family == "binomial") { p <- plogis(eta); wn * p * (1 - p) } else wn
  v <- sapply(seq_len(ncol(X)), function(j) { z <- X[, j] / s[j]; sum(vw * (z - sum(vw * z) / sum(vw))^2) })
  delta <- c(0, 2 * sqrt(THRESH / v) / s)
  xx <- cbind(1, X) * 1
  kap <- info_kappa(crossprod(xx * sqrt(vw)))
  max(abs(cbind(1, newX)) %*% (8 * kap * EPS * pmax(abs(b), 1) + delta))
}
# The bound of each learner over the fits to the training rows of each fold
# (at the fold's rows) and to every row (at every row).
pred_bounds <- function(Y, X, family, w) {
  d <- X; d$Y <- Y
  fits <- c(lapply(0:4, function(v) list(train = fold != v, at = fold == v)),
            list(list(train = rep(TRUE, n), at = rep(TRUE, n))))
  per <- sapply(fits, function(f) {
    tr <- f$train; at <- f$at
    dt <- d[tr, ]; wt <- w[tr]
    mean_b <- 16 * sum(tr) * EPS * max(abs(Y))
    glm1 <- suppressWarnings(glm(Y ~ ., data = dt, family = family, weights = wt))
    glm2 <- suppressWarnings(glm(Y ~ .^2, data = dt, family = family, weights = wt))
    cont <- vapply(X, function(v) length(unique(v[tr])) > 4, logical(1))
    rhs <- ifelse(cont, sprintf("splines::ns(%s, df = 3)", names(X)), names(X))
    glm3 <- suppressWarnings(glm(as.formula(paste("Y ~", paste(rhs, collapse = " + "))),
                                 data = dt, family = family, weights = wt))
    c(mean_b, glm_bound(glm1, X[at, ]), glm_bound(glm2, X[at, ]),
      glm_bound(glm3, X[at, ], basis = 1e-13),
      enet_bound(Y[tr], X[tr, ], X[at, ], family, wt))
  })
  apply(per, 1, max)
}

# The derivatives of the weights alpha = b / sum(b) with respect to every
# entry of Z, by the implicit function theorem on the equations of the
# positive coefficients, summed against the bounds of the learners:
# lip_k = sum_{i, m} |d alpha_k / d Z_im| bound_m.
weight_lipschitz <- function(Z, Y, w, b, method, bound) {
  P <- which(b > 0); K <- ncol(Z); s <- sum(b); alpha <- b / s
  if (method == "NNLS") {
    G <- Z; chain <- matrix(1, n, K)
    mu <- drop(G[, P, drop = FALSE] %*% b[P]); resid <- Y - mu; vv <- rep(1, n)
  } else {
    G <- trimLogit(Z, TRIM)
    chain <- ifelse(Z > TRIM & Z < 1 - TRIM, 1 / (Z * (1 - Z)), 0)
    mu <- plogis(drop(G[, P, drop = FALSE] %*% b[P])); resid <- Y - mu; vv <- mu * (1 - mu)
  }
  GP <- G[, P, drop = FALSE]
  H <- crossprod(GP * sqrt(w * vv))
  Hi <- solve(H)
  lip <- rep(0, K)
  for (m in seq_along(P)) {
    D <- -(w * vv * b[P[m]]) * GP
    D[, m] <- D[, m] + w * resid
    U <- D %*% Hi
    dalpha <- matrix(0, n, K)
    dalpha[, P] <- U
    dalpha <- (dalpha - outer(rowSums(U), alpha)) / s
    lip <- lip + colSums(abs(dalpha) * chain[, P[m]]) * bound[P[m]]
  }
  lip
}

# The minimiser of the non-negative log-likelihood: L-BFGS-B run to its end,
# then Newton on the positive coefficients; with the bound |g_P| / lambda_min
# of its distance from the exact minimiser.
nnloglik_min <- function(Z, Y, w, start) {
  G <- trimLogit(Z, TRIM)
  f <- function(b) { p <- plogis(drop(G %*% b)); -sum(w * ifelse(Y == 1, log(p), log(1 - p))) }
  gr <- function(b) { p <- plogis(drop(G %*% b)); -drop(crossprod(G, w * (Y - p))) }
  o <- optim(start, f, gr, method = "L-BFGS-B", lower = 0,
             control = list(factr = 0, pgtol = 0, maxit = 1e5))
  b <- o$par; b[b < 1e-10] <- 0
  P <- which(b > 0)
  for (it in 1:50) {
    p <- plogis(drop(G %*% b))
    g <- -drop(crossprod(G[, P, drop = FALSE], w * (Y - p)))
    H <- crossprod(G[, P, drop = FALSE] * sqrt(w * p * (1 - p)))
    step <- solve(H, g)
    b[P] <- b[P] - step
    if (max(abs(step)) < 1e-15 * max(1, abs(b))) break
  }
  stopifnot(all(b[P] > 0))
  p <- plogis(drop(G %*% b))
  g <- -drop(crossprod(G, w * (Y - p)))
  H <- crossprod(G[, P, drop = FALSE] * sqrt(w * p * (1 - p)))
  stopifnot(all(g[-P] >= -1e-9))
  list(b = b, distance = sqrt(sum(g[P]^2)) / min(eigen(H, only.values = TRUE)$values),
       kappa = info_kappa(H))
}

sl_scenario <- function(name, Y, family, w, method) {
  X <- data.frame(x1 = x1, x2 = x2, a = a)
  fit <- suppressWarnings(SuperLearner(Y = Y, X = X, newX = X, family = family,
    obsWeights = w, SL.library = LIBRARY, method = method,
    cvControl = list(V = V, validRows = valid_rows)))
  Z <- unname(fit$Z)
  risk <- unname(fit$cvRisk) * n / sum(w)
  bound <- pred_bounds(Y, X, family, w)
  out <- list(name = name, outcome = if (family$family == "binomial") "binary" else "continuous",
              method = method, y = Y, weights = w, z = lapply(seq_len(ncol(Z)), function(k) Z[, k]),
              risk = risk, coef = unname(fit$coef), sl_predict = as.numeric(fit$SL.predict),
              library_predict = lapply(seq_len(ncol(Z)), function(k) unname(fit$library.predict[, k])),
              bound = bound)
  if (method == "method.NNLS") {
    A <- sqrt(w) * Z
    nn <- nnls::nnls(A, sqrt(w) * Y)
    b <- nn$x
    P <- which(b > 0)
    r <- sqrt(w) * Y - A %*% b
    out$exact <- b / sum(b)
    out$beta <- b
    out$kappa <- kappa(A[, P, drop = FALSE], exact = TRUE)
    out$tan_theta <- sqrt(sum(r^2)) / sqrt(sum((A %*% b)^2))
    out$distance <- 0
    out$lip <- weight_lipschitz(Z, Y, w, b, "NNLS", bound)
  } else {
    m <- nnloglik_min(Z, Y, w, unname(fit$coef))
    out$exact <- m$b / sum(m$b)
    out$beta <- m$b
    out$kappa <- m$kappa
    out$tan_theta <- 0
    out$distance <- m$distance
    out$lip <- weight_lipschitz(Z, Y, w, m$b, "NNloglik", bound)
  }
  out
}

out <- list(
  versions = list(r = R.version.string,
                  SuperLearner = as.character(packageVersion("SuperLearner")),
                  glmnet = as.character(packageVersion("glmnet")),
                  nnls = as.character(packageVersion("nnls"))),
  x1 = x1, x2 = x2, treatment = a, fold = fold,
  superlearner = list(
    sl_scenario("continuous", yc, gaussian(), rep(1, n), "method.NNLS"),
    sl_scenario("continuous weighted", yc, gaussian(), w_user, "method.NNLS"),
    sl_scenario("binary", yb, binomial(), rep(1, n), "method.NNloglik"),
    sl_scenario("binary weighted", yb, binomial(), w_user, "method.NNloglik"),
    sl_scenario("binary least squares", yb, binomial(), rep(1, n), "method.NNLS")
  )
)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
