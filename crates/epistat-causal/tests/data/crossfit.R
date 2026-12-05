# Cross-fitted predictions and cross-validated TMLE checked against the
# estimator written out in R.
#
# Data: those of tmle.R, the same seed and draws: x1 continuous, x2 binary, a
# binary treatment a, a binary outcome yb, a continuous outcome yc, case
# weights and clusters of equal size, n = 400. Five folds of 80 from a
# seeded permutation, the folds of superlearner.R, given to the Rust code as
# Folds::Given.
#
# Scenarios. A logistic propensity model of a on (x1, x2) and an outcome glm
# on (x1, x2, a) (pooled) or on (x1, x2) in each arm, fitted outside each
# fold and predicting it; then CV-TMLE as Zheng and van der Laan (2010)
# write it, the fluctuation fitted to the pooled out-of-fold predictions,
# the fold plug-ins averaged, the influence centred within each fold and
# divided by V times the fold's weight: a binary outcome with the pooled
# model; a continuous outcome with a model in each arm, weights and
# clusters; a binary outcome with a model in each arm and the weighted
# fluctuation. tmle3, which has CV-TMLE, is not on CRAN.
#
# Tolerances, see tests/it/r_crossfit.rs: a bound on each prediction's
# difference from a fit by the same IRLS (the condition number of each fit's
# information matrix, its coefficients and the design, as in tmle.R), and
# the Lipschitz constants of each number with respect to the coefficients of
# every fold's models and of the fluctuation, by numDeriv.
# The versions are in the file. Numbers are written with 17 digits.
# Run: Rscript crossfit.R > crossfit.json
suppressMessages({
  library(jsonlite)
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
cl_equal <- (seq_len(n) - 1) %% 80
set.seed(11)
fold <- sample(rep(0:4, length.out = n))
V <- 5L
EPS <- .Machine$double.eps

info_kappa <- function(g) {
  s <- sqrt(diag(g)); s[s == 0] <- 1
  kappa(diag(1 / s, nrow(g)) %*% g %*% diag(1 / s, nrow(g)), exact = TRUE)
}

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

# CV-TMLE written out. Q1, Q0, g: out-of-fold predictions; the options of
# the Rust call: the observed range, outcome bound 0.0005, no propensity
# bound, the covariate or the weighted fluctuation.
cv_tmle_r <- function(y, a, Q1, Q0, g, w, cluster, weighted, ctl = glm.control(), eps = NULL) {
  lower <- min(y); width <- max(y) - lower
  ys <- (y - lower) / width
  w <- w / sum(w) * n
  q1 <- pmin(pmax((Q1 - lower) / width, 0.0005), 0.9995)
  q0 <- pmin(pmax((Q0 - lower) / width, 0.0005), 0.9995)
  l1 <- qlogis(q1); l0 <- qlogis(q0)
  H0 <- (1 - a) / (1 - g); H1 <- a / g
  info <- NULL; iter <- NA
  if (is.null(eps)) {
    if (weighted) {
      e <- sapply(c(0, 1), function(t) {
        rows <- a == t
        h <- if (t == 1) H1 else H0
        l <- if (t == 1) l1 else l0
        f <- suppressWarnings(glm(ys[rows] ~ 1 + offset(l[rows]), family = binomial,
                                  weights = (w * h)[rows], control = glm.control(epsilon = 1e-14, maxit = 100)))
        unname(coef(f))
      })
      s1 <- plogis(l1 + e[2]); s0 <- plogis(l0 + e[1])
      info <- diag(c(sum((w * H0 * s0 * (1 - s0))[a == 0]), sum((w * H1 * s1 * (1 - s1))[a == 1])))
    } else {
      lA <- ifelse(a == 1, l1, l0)
      f <- suppressWarnings(glm(ys ~ -1 + offset(lA) + H0 + H1, family = binomial, weights = w,
                                control = ctl))
      e <- unname(coef(f)); iter <- f$iter
      info <- crossprod(cbind(H0, H1) * sqrt(w * fitted(f) * (1 - fitted(f))))
    }
  } else e <- eps
  s1 <- if (weighted) plogis(l1 + e[2]) else plogis(l1 + e[2] / g)
  s0 <- if (weighted) plogis(l0 + e[1]) else plogis(l0 + e[1] / (1 - g))
  s1 <- s1 * width + lower; s0 <- s0 * width + lower
  Wv <- tapply(w, fold, sum)
  p1 <- tapply(w * s1, fold, sum) / Wv; p0 <- tapply(w * s0, fold, sum) / Wv
  m1 <- mean(p1); m0 <- mean(p0)
  fv <- fold + 1
  if1 <- w * (a / g * (y - s1) + s1 - p1[fv]) / (V * Wv[fv])
  if0 <- w * ((1 - a) / (1 - g) * (y - s0) + s0 - p0[fv]) / (V * Wv[fv])
  var_of <- function(d) {
    mean_d <- mean(d)
    if (is.null(cluster)) return(sum((d - mean_d)^2))
    s <- rowsum(d, cluster); size <- rowsum(rep(1, n), cluster); G <- nrow(s)
    sum((s - size * mean_d)^2) * G / (G - 1)
  }
  init1 <- mean(tapply(w * (q1 * width + lower), fold, sum) / Wv)
  init0 <- mean(tapply(w * (q0 * width + lower), fold, sum) / Wv)
  list(numbers = c(mean1 = m1, mean0 = m0, diff = m1 - m0,
                   se1 = sqrt(var_of(if1)), se0 = sqrt(var_of(if0)), se_diff = sqrt(var_of(if1 - if0)),
                   init1 = init1, init0 = init0),
       eps = e, info = info, iter = iter, score = sum(if1 - if0))
}

cf_scenario <- function(name, y, by_arm, w, cluster, weighted) {
  binary <- all(y %in% c(0, 1))
  fam <- if (binary) binomial() else gaussian()
  d <- data.frame(y = y, x1 = x1, x2 = x2, a = a)
  # The coefficients of every fold's models, in one vector, and the predictions
  # they give.
  fits <- lapply(0:4, function(v) {
    tr <- fold != v
    t1 <- tr & a == 1; t0 <- tr & a == 0
    wt <- w[tr]; wt1 <- w[t1]; wt0 <- w[t0]
    pr <- suppressWarnings(glm(a ~ x1 + x2, family = binomial, data = d[tr, ], weights = wt))
    out <- if (by_arm) {
      list(suppressWarnings(glm(y ~ x1 + x2, family = fam, data = d[t1, ], weights = wt1)),
           suppressWarnings(glm(y ~ x1 + x2, family = fam, data = d[t0, ], weights = wt0)))
    } else list(suppressWarnings(glm(y ~ x1 + x2 + a, family = fam, data = d[tr, ], weights = wt)))
    list(pr = pr, out = out)
  })
  theta0 <- unlist(lapply(fits, function(f) c(coef(f$pr), unlist(lapply(f$out, coef)))))
  inv <- fam$linkinv
  predictions <- function(theta) {
    Q1 <- Q0 <- g <- rep(NA, n); at <- 0
    for (v in 0:4) {
      rows <- fold == v
      X <- cbind(1, x1[rows], x2[rows])
      bp <- theta[at + 1:3]; at <- at + 3
      g[rows] <- plogis(drop(X %*% bp))
      if (by_arm) {
        b1 <- theta[at + 1:3]; b0 <- theta[at + 4:6]; at <- at + 6
        Q1[rows] <- inv(drop(X %*% b1)); Q0[rows] <- inv(drop(X %*% b0))
      } else {
        b <- theta[at + 1:4]; at <- at + 4
        Q1[rows] <- inv(drop(cbind(X, 1) %*% b)); Q0[rows] <- inv(drop(cbind(X, 0) %*% b))
      }
    }
    list(Q1 = Q1, Q0 = Q0, g = g)
  }
  pr0 <- predictions(theta0)
  base <- cv_tmle_r(y, a, pr0$Q1, pr0$Q0, pr0$g, w, cluster, weighted)
  tight <- glm.control(epsilon = 1e-14, maxit = 100)
  of_nuis <- function(theta) {
    p <- predictions(theta)
    cv_tmle_r(y, a, p$Q1, p$Q0, p$g, w, cluster, weighted, ctl = tight)$numbers
  }
  jn <- jacobian(of_nuis, theta0)
  lip_nuis <- drop(abs(jn) %*% pmax(abs(theta0), 1))
  of_eps <- function(e) cv_tmle_r(y, a, pr0$Q1, pr0$Q0, pr0$g, w, cluster, weighted, eps = e)$numbers
  je <- jacobian(of_eps, base$eps)
  lip_eps <- drop(abs(je) %*% pmax(abs(base$eps), 1))
  kap <- max(sapply(fits, function(f) {
    all_fits <- c(list(f$pr), f$out)
    max(sapply(all_fits, function(m) info_kappa(crossprod(model.matrix(m) * sqrt(m$weights)))))
  }), info_kappa(base$info))
  # The bound on each prediction's difference from a fit by the same IRLS.
  pred_bound <- max(sapply(0:4, function(v) {
    f <- fits[[v + 1]]
    nd <- d[fold == v, ]
    max(c(glm_bound(f$pr, nd),
          if (by_arm) c(glm_bound(f$out[[1]], nd), glm_bound(f$out[[2]], nd))
          else c(glm_bound(f$out[[1]], transform(nd, a = 1)), glm_bound(f$out[[1]], transform(nd, a = 0)))))
  }))
  list(name = name, outcome = if (binary) "binary" else "continuous", by_arm = by_arm,
       weighted = weighted, y = y, weights = w, cluster = cluster,
       mu1 = pr0$Q1, mu0 = pr0$Q0, propensity = pr0$g, eps = base$eps,
       numbers = unname(base$numbers), lip_nuis = unname(lip_nuis), lip_eps = unname(lip_eps),
       kappa = kap, pred_bound = pred_bound)
}

ones <- rep(1, n)
out <- list(
  versions = list(r = R.version.string),
  x1 = x1, x2 = x2, treatment = a, fold = fold,
  crossfit = list(
    cf_scenario("binary pooled", yb, FALSE, ones, NULL, FALSE),
    cf_scenario("continuous by arm, weights, clusters", yc, TRUE, w_user, cl_equal, FALSE),
    cf_scenario("binary by arm, weighted fluctuation", yb, TRUE, ones, NULL, TRUE)
  )
)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
