# Treatment weights over periods, marginal structural models and balance by
# period, against WeightIt, cobalt and ipw, and written out in R.
#
# A cohort of n persons over three periods: baseline x (continuous) and b
# (binary), a time-varying confounder L affected by earlier treatment, and a
# binary treatment A in each period that may switch ("all") or, in a second
# draw, stays on once started ("first"). The outcome Y is binary, observed at
# the end, and Yt is a binary outcome of each period.
#
# per_period: weightitMSM(method = "glm") with a treatment model per period,
#   A1 ~ x + b + L1, A2 ~ x + b + L2 + A1, A3 ~ x + b + L3 + A2, stabilised
#   by its default numerator (the earlier treatments and their
#   interactions), unweighted and with sample weights. The cumulative
#   weights through each period are those of weightitMSM on the first t
#   formulas, summarised by summary(). glm_weightit(Y ~ I(A1 + A2 + A3), binomial) gives the MSM with
#   vcov = "asympt" (estimated weights) and "HC0" (fixed), with clusters for
#   the weighted draw. cobalt::bal.tab gives balance by period with the
#   final weights, and bal.tab of each period's formula with the weights
#   through the period.
# pooled: ipw::ipwtm(type = "all") with one pooled model, period terms in
#   both models, with and without trunc = 0.05. The MSM of Yt on the
#   cumulative treatment and the period over the person-period rows is
#   written out: fixed weights by sandwich::vcovCL(type = "HC0", cadjust =
#   FALSE) clustered by person, estimated weights by the stacked estimating
#   equations of both treatment models and the MSM with the Jacobian by
#   numDeriv at steps 1e-4 and 1e-3, the difference written for the
#   tolerance.
# first: an absorbing treatment, ipwtm(type = "first") with the pooled
#   model, and models per period on the rows still untreated, written out.
#
# The versions are in the file. Numbers are written with 17 digits.
# Run: Rscript msm.R > msm.json
suppressMessages({
  library(jsonlite)
  library(numDeriv)
  library(sandwich)
  library(WeightIt)
  library(cobalt)
  library(ipw)
})
set.seed(20261205)
n <- 400
K <- 3
x <- round(rnorm(n), 3)
b <- rbinom(n, 1, 0.4)
sw <- round(runif(n, 0.5, 2), 3)
cl <- (seq_len(n) - 1) %% 40

draw <- function(absorbing) {
  L <- A <- Yt <- matrix(0, n, K)
  prev <- rep(0, n)
  prevL <- rep(0, n)
  cum <- rep(0, n)
  for (t in 1:K) {
    L[, t] <- round(0.5 * x + 0.4 * prevL - 0.5 * prev + rnorm(n), 3)
    p <- plogis(-0.6 + 0.6 * L[, t] + 0.4 * x + 0.3 * b + 0.8 * prev)
    a <- rbinom(n, 1, p)
    if (absorbing) a <- pmax(a, prev)
    A[, t] <- a
    cum <- cum + a
    Yt[, t] <- rbinom(n, 1, plogis(-1.5 + 0.3 * x + 0.4 * L[, t] - 0.3 * cum))
    prev <- a
    prevL <- L[, t]
  }
  y <- rbinom(n, 1, plogis(-1 + 0.3 * x + 0.4 * L[, K] - 0.3 * cum))
  list(L = L, A = A, Yt = Yt, y = y)
}
d_all <- draw(FALSE)
d_first <- draw(TRUE)

wide <- function(d) {
  data.frame(x, b, sw, cl, L1 = d$L[, 1], L2 = d$L[, 2], L3 = d$L[, 3],
             A1 = d$A[, 1], A2 = d$A[, 2], A3 = d$A[, 3], y = d$y)
}
long <- function(d) {
  id <- rep(seq_len(n) - 1, each = K)
  period <- rep(1:K, n)
  A <- as.vector(t(d$A))
  lag1 <- as.vector(t(cbind(0, d$A[, 1:(K - 1)])))
  lag2 <- as.vector(t(cbind(0, 0, d$A[, 1:(K - 2)])))
  cum <- as.vector(t(t(apply(d$A, 1, cumsum))))
  data.frame(id, period, x = rep(x, each = K), b = rep(b, each = K),
             L = as.vector(t(d$L)), A, lag1, lag2, cum, yt = as.vector(t(d$Yt)))
}
W <- wide(d_all)
D <- long(d_all)
forms <- list(A1 ~ x + b + L1, A2 ~ x + b + L2 + A1, A3 ~ x + b + L3 + A2)

per_period <- function(weighted) {
  s <- if (weighted) "sw" else NULL
  through <- lapply(1:K, function(t) {
    list(plain = weightitMSM(forms[1:t], data = W, method = "glm", s.weights = s, control = tight)$weights,
         stabilised = weightitMSM(forms[1:t], data = W, method = "glm", s.weights = s,
                                  stabilize = TRUE, control = tight)$weights)
  })
  fit <- weightitMSM(forms, data = W, method = "glm", s.weights = s, stabilize = TRUE,
                     control = tight, include.obj = TRUE)
  cluster <- if (weighted) ~cl else NULL
  est <- glm_weightit(y ~ I(A1 + A2 + A3), data = W, weightit = fit, family = binomial,
                      cluster = cluster, vcov = "asympt", control = tight)
  fix <- glm_weightit(y ~ I(A1 + A2 + A3), data = W, weightit = fit, family = binomial,
                      cluster = cluster, vcov = "HC0", control = tight)
  # Balance with the final weights, and with the weights through each period.
  bt <- bal.tab(fit, un = TRUE, binary = "std", continuous = "std", s.d.denom = "pooled")
  final <- lapply(1:K, function(t) {
    tb <- bt$Time.Balance[[t]]$Balance
    list(names = rownames(tb), before = tb$Diff.Un, after = tb$Diff.Adj)
  })
  covs <- list(c("x", "b", "L1"), c("x", "b", "L2", "A1"), c("x", "b", "L3", "A2"))
  periodwise <- lapply(1:K, function(t) {
    f <- reformulate(covs[[t]], paste0("A", t))
    tb <- bal.tab(f, data = W, weights = through[[t]]$stabilised, s.weights = s,
                  un = TRUE, binary = "std", continuous = "std",
                  s.d.denom = "pooled", estimand = "ATE")$Balance
    list(names = rownames(tb), before = tb$Diff.Un, after = tb$Diff.Adj)
  })
  kap <- max(vapply(c(fit$obj, list(est)), function(f) {
    if (inherits(f, "glm")) info_kappa(f) else 0
  }, 0))
  list(weighted = weighted, kappa = kap,
       plain = lapply(through, `[[`, "plain"),
       stabilised = lapply(through, `[[`, "stabilised"),
       summary = lapply(through, function(w) unname(c(summary(w$stabilised)))),
       coefficients = unname(coef(est)),
       estimated = unname(vcov(est)), fixed = unname(vcov(fix)),
       balance_final = final, balance_through = periodwise)
}

# The pooled models of ipwtm, whose weights the script checks against its
# own from fits to a relative change of the deviance of 1e-14.
den_f <- ~ factor(period) + x + b + L + lag1
num_f <- ~ factor(period) + lag1
tight <- glm.control(epsilon = 1e-14, maxit = 100)
pooled_weights <- function(data, type, den, num, trunc = NULL) {
  suppressWarnings(ipwtm(exposure = A, family = "binomial", link = "logit",
                         numerator = num, denominator = den, id = id,
                         timevar = period, type = type, data = data, trunc = trunc))
}
# The 2-norm condition number of the information of a logistic fit, for the
# tolerances.
info_kappa <- function(fit) {
  X <- model.matrix(fit)
  kappa(crossprod(X * sqrt(fit$prior.weights * fit$fitted.values * (1 - fit$fitted.values))),
        exact = TRUE)
}
# Two weights that agree to the convergence of glm's default rule.
agree <- function(a, b) stopifnot(max(abs(a / b - 1)) < 1e-6)

# The stacked estimating functions of the pooled models and the MSM of yt on
# the cumulative treatment and the period, summed by person. theta holds the
# denominator, the numerator and the MSM coefficients. With trunc, the
# weights are truncated at the type 7 quantiles over every row.
Zd <- model.matrix(den_f, D)
Zn <- model.matrix(num_f, D)
X <- model.matrix(~ cum + factor(period), D)
qd <- ncol(Zd); qn <- ncol(Zn); k <- ncol(X)
weights_of <- function(gd, gn, trunc) {
  pd <- plogis(drop(Zd %*% gd)); pn <- plogis(drop(Zn %*% gn))
  f <- ifelse(D$A == 1, pn / pd, (1 - pn) / (1 - pd))
  w <- ave(f, D$id, FUN = cumprod)
  if (!is.null(trunc)) {
    q <- quantile(w, c(trunc, 1 - trunc), type = 7, names = FALSE)
    w <- pmin(pmax(w, q[1]), q[2])
  }
  w
}
estfun_all <- function(theta, trunc) {
  gd <- theta[1:qd]; gn <- theta[qd + 1:qn]; beta <- theta[qd + qn + 1:k]
  pd <- plogis(drop(Zd %*% gd)); pn <- plogis(drop(Zn %*% gn))
  w <- weights_of(gd, gn, trunc)
  mu <- plogis(drop(X %*% beta))
  cbind(Zd * (D$A - pd), Zn * (D$A - pn), X * (w * (D$yt - mu)))
}
by_person <- function(m) rowsum(m, D$id, reorder = FALSE)
pooled_msm <- function(trunc) {
  pw <- pooled_weights(D, "all", den_f, num_f, trunc)
  gd <- coef(glm(A ~ factor(period) + x + b + L + lag1, binomial, D, control = tight))
  gn <- coef(glm(A ~ factor(period) + lag1, binomial, D, control = tight))
  w <- weights_of(gd, gn, trunc)
  untruncated <- weights_of(gd, gn, NULL)
  agree(w, if (is.null(trunc)) pw$ipw.weights else pw$weights.trunc)
  agree(untruncated, pw$ipw.weights)
  m <- suppressWarnings(glm(yt ~ cum + factor(period), family = binomial, data = D,
                            weights = w, control = tight))
  fixed <- vcovCL(m, cluster = D$id, type = "HC0", cadjust = FALSE)
  theta <- c(gd, gn, coef(m))
  kap <- max(info_kappa(m),
             info_kappa(glm(A ~ factor(period) + x + b + L + lag1, binomial, D, control = tight)),
             info_kappa(glm(A ~ factor(period) + lag1, binomial, D, control = tight)))
  U <- by_person(estfun_all(theta, trunc))
  meat <- crossprod(U)
  jac <- function(h) jacobian(function(th) colSums(estfun_all(th, trunc)), theta,
                              method = "Richardson", method.args = list(eps = h, d = h))
  V <- function(J) { Ji <- solve(J); (Ji %*% meat %*% t(Ji))[qd + qn + 1:k, qd + qn + 1:k] }
  est <- V(jac(1e-4)); alt <- V(jac(1e-3))
  list(truncated = !is.null(trunc), kappa = kap,
       weights = unname(w),
       untruncated = unname(untruncated),
       coefficients = unname(coef(m)),
       fixed = unname(fixed), estimated = unname(est),
       estimated_difference = max(abs(est - alt)) / max(abs(est)))
}

# The absorbing treatment: ipwtm(type = "first") with the pooled models, and
# models per period on the rows still untreated, by hand.
F <- long(d_first)
at_risk <- F$lag1 == 0
first_pooled <- local({
  r <- at_risk
  fd <- glm(A ~ factor(period) + x + b + L, binomial, F[r, ], control = tight)
  fn <- glm(A ~ factor(period), binomial, F[r, ], control = tight)
  pd <- plogis(drop(model.matrix(~ factor(period) + x + b + L, F) %*% coef(fd)))
  pn <- plogis(drop(model.matrix(~ factor(period), F) %*% coef(fn)))
  f <- ifelse(!r, 1, ifelse(F$A == 1, pn / pd, (1 - pn) / (1 - pd)))
  w <- ave(f, F$id, FUN = cumprod)
  agree(w, pooled_weights(F, "first", ~ factor(period) + x + b + L, ~ factor(period))$ipw.weights)
  list(stabilised = unname(w), kappa = max(info_kappa(fd), info_kappa(fn)))
})
first_per_period <- local({
  f <- rep(1, nrow(F)); fs <- rep(1, nrow(F))
  kap <- 0
  for (t in 1:K) {
    r <- at_risk & F$period == t
    fd <- glm(A ~ x + b + L, binomial, F[r, ], control = tight)
    kap <- max(kap, info_kappa(fd))
    pd <- fitted(fd)
    pn <- fitted(glm(A ~ 1, binomial, F[r, ], control = tight))
    a <- F$A[r]
    f[r] <- ifelse(a == 1, 1 / pd, 1 / (1 - pd))
    fs[r] <- ifelse(a == 1, pn / pd, (1 - pn) / (1 - pd))
  }
  list(plain = unname(ave(f, F$id, FUN = cumprod)),
       stabilised = unname(ave(fs, F$id, FUN = cumprod)), kappa = kap)
})

out <- list(
  versions = list(r = R.version.string,
                  weightit = as.character(packageVersion("WeightIt")),
                  cobalt = as.character(packageVersion("cobalt")),
                  ipw = as.character(packageVersion("ipw")),
                  sandwich = as.character(packageVersion("sandwich")),
                  numderiv = as.character(packageVersion("numDeriv"))),
  n = n, periods = K, x = x, b = b, sw = sw, cl = cl,
  all = list(L = as.vector(t(d_all$L)), A = as.vector(t(d_all$A)),
             yt = as.vector(t(d_all$Yt)), y = d_all$y),
  first = list(L = as.vector(t(d_first$L)), A = as.vector(t(d_first$A))),
  per_period = list(per_period(FALSE), per_period(TRUE)),
  pooled = list(pooled_msm(NULL), pooled_msm(0.05)),
  first_pooled = first_pooled,
  first_per_period = first_per_period
)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", matrix = "rowmajor"))
