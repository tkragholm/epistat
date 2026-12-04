# Inverse probability of response weights for a covariate missing at random,
# with a weighted Cox model of the complete cases.
#
# A covariate x1 of a Cox model is missing at random given an observed
# variable v and the event indicator. Each scenario fits the logistic model of
# being complete on (1, v, status, x2) to everyone with glm, forms the weights
# R / p (or R pi / p, stabilised), multiplies them by the sample weights, and
# fits coxph to the complete cases with those weights. The variance that
# accounts for the estimated weights is the stacked sandwich written out
# below: no R function gives it. With `r_k` the weighted score residuals of
# the Cox fit, `V` its inverse information, `IF(theta)` the influence of the
# parameters of the weights (dfbeta scale) and `d log w / d theta` the
# derivative of the log weight of a complete person,
#
#   IF_u(beta) = V' (sum of r_k over the rows of unit u
#                    + K' sum of IF_i(theta) over the persons of unit u)
#   K = sum over complete rows k of (d log w_k / d theta) r_k'
#
# and the covariance is the sum of the outer products over units (clusters,
# or persons). The first scenario adds a bootstrap of both steps, persons
# resampled, as an independent check of the sandwich.
# Run: Rscript weighting_response.R > weighting_response.json
suppressMessages({
  library(survival)
  library(jsonlite)
})

expit <- function(x) 1 / (1 + exp(-x))

simulate <- function(n, a0, delayed, seed) {
  set.seed(seed)
  v <- rnorm(n)
  x1 <- 0.7 * v + sqrt(1 - 0.49) * rnorm(n)
  x2 <- rbinom(n, 1, 0.4)
  t <- rexp(n, 0.2 * exp(0.5 * x1 + 0.4 * x2))
  cens <- rexp(n, 0.1)
  stop <- round(pmin(t, cens, 6), 1) + 0.1
  status <- as.numeric(t <= pmin(cens, 6))
  start <- if (delayed) round(runif(n, 0, 0.5) * (stop - 0.1), 1) else rep(0, n)
  r <- rbinom(n, 1, expit(a0 + 0.8 * v + 0.6 * status - 0.3 * x2))
  data.frame(v, x1, x2, start, stop, status, r)
}

# The stacked sandwich of the module documentation; returns the coefficients,
# both covariances and the condition numbers that set the tolerances.
analyse <- function(d, s, stabilise, ties, cluster) {
  n <- nrow(d)
  z <- cbind(1, d$v, d$status, d$x2)
  rm <- suppressWarnings(glm(d$r ~ z - 1, family = binomial, weights = s,
                             control = glm.control(epsilon = 1e-15, maxit = 100)))
  p <- unname(fitted(rm))
  pi <- sum(s * d$r) / sum(s)
  w <- ifelse(d$r == 1, (if (stabilise) pi else 1) / p, 0)
  ow <- s * w
  keep <- d$r == 1
  dc <- d[keep, ]
  fit <- coxph(Surv(start, stop, status) ~ x1 + x2, data = dc, weights = ow[keep],
               ties = ties, robust = FALSE,
               control = coxph.control(eps = 1e-14, iter.max = 100, toler.chol = 1e-15))
  vm <- unname(fit$var)
  rk <- unname(residuals(fit, type = "score")) * ow[keep]
  # The influence of the parameters of the weights.
  ww <- s * p * (1 - p)
  ia <- solve(crossprod(z * sqrt(ww)))
  ifa <- (z * (s * (d$r - p))) %*% ia
  dl <- -(1 - p) * z
  if (stabilise) {
    ifa <- cbind(ifa, s * (d$r - pi) / sum(s))
    dl <- cbind(dl, 1 / pi)
  }
  kk <- crossprod(dl[keep, , drop = FALSE], rk)
  unit <- if (is.null(cluster)) seq_len(n) else cluster
  su <- rowsum(rbind(rk, matrix(0, n - sum(keep), 2)),
               c(unit[keep], unit[!keep]), reorder = TRUE)
  tu <- rowsum(ifa %*% kk, unit, reorder = TRUE)
  g <- (su + tu) %*% vm
  k0 <- su %*% vm
  x <- as.matrix(dc[, c("x1", "x2")])
  sc <- colSums(ow[keep] * abs(sweep(x, 2, colSums(ow[keep] * x) / sum(ow[keep])))) / sum(ow[keep])
  gz <- crossprod(z * sqrt(ww))
  sz <- sqrt(diag(gz))
  list(coefficients = I(unname(coef(fit))), alpha = I(unname(coef(rm))),
       weights = w, covariance = unname(crossprod(g)),
       known_covariance = unname(crossprod(k0)),
       kappa = max(kappa(diag(1 / sc) %*% solve(vm) %*% diag(1 / sc), exact = TRUE),
                   kappa(diag(1 / sz) %*% gz %*% diag(1 / sz), exact = TRUE)))
}

bootstrap <- function(d, s, stabilise, ties, b, seed) {
  set.seed(seed)
  n <- nrow(d)
  t(replicate(b, {
    i <- sample.int(n, n, replace = TRUE)
    db <- d[i, ]
    sb <- s[i]
    z <- cbind(1, db$v, db$status, db$x2)
    rm <- suppressWarnings(glm(db$r ~ z - 1, family = binomial, weights = sb))
    p <- fitted(rm)
    pi <- sum(sb * db$r) / sum(sb)
    w <- ifelse(db$r == 1, (if (stabilise) pi else 1) / p, 0) * sb
    keep <- db$r == 1
    coef(coxph(Surv(start, stop, status) ~ x1 + x2, data = db[keep, ],
               weights = w[keep], ties = ties))
  }))
}

scenario <- function(name, n, a0, delayed, stabilise, ties, weighted, clustered, seed,
                     boot = 0) {
  d <- simulate(n, a0, delayed, seed)
  s <- if (weighted) round(runif(n, 0.5, 2), 2) else rep(1, n)
  cluster <- if (clustered) (seq_len(n) - 1) %/% 2 else NULL
  a <- analyse(d, s, stabilise, ties, cluster)
  out <- c(list(name = name, stabilise = stabilise, ties = ties,
                v = d$v, x1 = ifelse(d$r == 1, d$x1, NA), x2 = d$x2,
                start = if (delayed) d$start else NULL, stop = d$stop,
                status = d$status, complete = d$r == 1,
                sample_weight = if (weighted) s else NULL,
                cluster = cluster, complete_share = mean(d$r)), a)
  if (boot > 0) {
    bt <- bootstrap(d, s, stabilise, ties, boot, seed + 1)
    out$bootstrap <- list(replicates = boot, se = I(unname(apply(bt, 2, sd))))
  }
  out
}

scenarios <- list(
  scenario("efron", 800, 1.0, FALSE, FALSE, "efron", FALSE, FALSE, 20261204, boot = 1000),
  scenario("breslow_stabilised_low_response", 800, -1.3, FALSE, TRUE, "breslow",
           FALSE, FALSE, 20261205),
  scenario("delayed_entry_clustered_weighted", 800, 0.8, TRUE, TRUE, "efron",
           TRUE, TRUE, 20261206)
)
out <- list(
  versions = list(r = R.version.string,
                  survival = as.character(packageVersion("survival")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  scenarios = scenarios
)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
