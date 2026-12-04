# G-estimation of structural nested mean models, against DTRreg and written
# out in R.
#
# DTRreg (method = "gest", weight = "none", dtr = FALSE, var.estim =
# "sandwich") gives the blip parameters and, per stage, a sandwich that takes
# the treatment models and the later stages as given, with the factor
# n / (n - 1). The script solves the same estimating equations with the
# treatment models fitted to a relative change of the deviance of 1e-14,
# checks them against DTRreg to 1e-6 (DTRreg's treatment models stop at
# glm's default rule), and writes the sandwich of each stage alone with the
# n divisor ("fixed") and the sandwich of the stacked estimating equations of
# every stage and treatment model ("estimated"), with the Jacobian by numDeriv
# at steps 1e-4 and 1e-3 (the difference is written for the tolerance). The
# clustered sums are times G / (G - 1). The largest 2-norm condition number of
# the treatment models' information and of the stages' systems is written for
# the tolerance.
#
# Scenarios: a point treatment, two stages, and two stages with sample weights
# and clusters (by hand only, as DTRreg has no sample weights). The versions
# are in the file. Numbers are written with 17 digits.
# Run: Rscript snm.R > snm.json
suppressMessages({
  library(jsonlite)
  library(numDeriv)
  library(DTRreg)
})
set.seed(20261208)
n <- 500
x1 <- round(rnorm(n), 3)
a1 <- rbinom(n, 1, plogis(0.3 * x1))
x2 <- round(0.5 * x1 + 0.3 * a1 + rnorm(n), 3)
a2 <- rbinom(n, 1, plogis(-0.2 + 0.5 * x2))
y <- round(1 + x1 + 0.5 * x2 + a1 * (0.8 - 0.4 * x1) + a2 * (0.5 + 0.6 * x2) + rnorm(n), 4)
yp <- round(1 + x1 + a1 * (0.8 - 0.4 * x1) + rnorm(n), 4)
sw <- round(runif(n, 0.5, 2), 3)
cl <- (seq_len(n) - 1) %% 40
tight <- glm.control(epsilon = 1e-14, maxit = 100)
one <- rep(1, n)

# Stages in time order: treatment, propensity design, blip design,
# treatment-free design.
stage1 <- list(a = a1, z = cbind(one, x1), h = cbind(one, x1), x = cbind(one, x1))
stage2 <- list(a = a2, z = cbind(one, x2), h = cbind(one, x2), x = cbind(one, x1, x2))

gest <- function(outcome, stages, s) {
  K <- length(stages)
  fits <- vector("list", K)
  psi <- vector("list", K)
  kap <- 0
  for (k in K:1) {
    st <- stages[[k]]
    yk <- outcome
    for (j in seq_len(K)[seq_len(K) > k]) {
      yk <- yk - stages[[j]]$a * drop(stages[[j]]$h %*% psi[[j]])
    }
    pf <- suppressWarnings(glm.fit(st$z, st$a, weights = s, family = binomial(), control = tight))
    ah <- pf$fitted.values
    D <- cbind(st$x, st$a * st$h)
    W <- cbind(st$x, (st$a - ah) * st$h)
    M <- crossprod(W * s, D)
    th <- drop(solve(M, crossprod(W * s, yk)))
    psi[[k]] <- th[ncol(st$x) + seq_len(ncol(st$h))]
    kap <- max(kap, kappa(M, exact = TRUE),
               kappa(crossprod(st$z * sqrt(s * ah * (1 - ah))), exact = TRUE))
    fits[[k]] <- list(alpha = unname(pf$coefficients), theta = unname(th), W = W, D = D,
                      M = M, r = drop(yk - D %*% th))
  }
  list(fits = fits, kappa = kap)
}

# The stacked estimating functions, one row per person: for each stage the
# treatment model then the stage's parameters.
stacked <- function(theta, outcome, stages, s) {
  K <- length(stages)
  pos <- 0
  take <- function(m) {
    v <- theta[pos + seq_len(m)]
    pos <<- pos + m
    v
  }
  pars <- lapply(stages, function(st) list(alpha = take(ncol(st$z)),
                                           theta = take(ncol(st$x) + ncol(st$h))))
  out <- NULL
  for (k in seq_len(K)) {
    st <- stages[[k]]
    al <- pars[[k]]$alpha
    th <- pars[[k]]$theta
    yk <- outcome
    for (j in seq_len(K)[seq_len(K) > k]) {
      pj <- pars[[j]]$theta[ncol(stages[[j]]$x) + seq_len(ncol(stages[[j]]$h))]
      yk <- yk - stages[[j]]$a * drop(stages[[j]]$h %*% pj)
    }
    ah <- plogis(drop(st$z %*% al))
    D <- cbind(st$x, st$a * st$h)
    W <- cbind(st$x, (st$a - ah) * st$h)
    out <- cbind(out, st$z * (s * (st$a - ah)), W * (s * drop(yk - D %*% th)))
  }
  out
}

meat <- function(P, cluster) {
  if (is.null(cluster)) return(crossprod(P))
  g <- rowsum(P, cluster)
  G <- nrow(g)
  G / (G - 1) * crossprod(g)
}

scenario <- function(name, outcome, stages, sweights = NULL, cluster = NULL, dtr = NULL) {
  s <- if (is.null(sweights)) rep(1, n) else sweights
  g <- gest(outcome, stages, s)
  K <- length(stages)
  # The blip positions within the stacked parameters and within each stage.
  theta <- unlist(lapply(g$fits, function(f) c(f$alpha, f$theta)))
  blip <- NULL
  pos <- 0
  for (k in seq_len(K)) {
    st <- stages[[k]]
    pos <- pos + ncol(st$z) + ncol(st$x)
    blip <- c(blip, pos + seq_len(ncol(st$h)))
    pos <- pos + ncol(st$h)
  }
  # Each stage alone.
  IF <- do.call(cbind, lapply(seq_len(K), function(k) {
    f <- g$fits[[k]]
    st <- stages[[k]]
    U <- f$W * (s * f$r)
    (U %*% t(solve(f$M)))[, ncol(st$x) + seq_len(ncol(st$h)), drop = FALSE]
  }))
  fixed <- unname(meat(IF, cluster))
  P <- stacked(theta, outcome, stages, s)
  stopifnot(max(abs(colSums(P))) < 1e-8)
  B <- meat(P, cluster)
  v <- function(d) {
    A <- jacobian(function(t) colSums(stacked(t, outcome, stages, s)), theta,
                  method.args = list(d = d, r = 6))
    Ai <- solve(A)
    unname((Ai %*% B %*% t(Ai))[blip, blip])
  }
  if (!is.null(dtr)) {
    stopifnot(max(abs(unlist(dtr$psi) - theta[blip])) < 1e-6)
    for (k in seq_len(K)) {
      ck <- dtr$covmat[[k]]
      j <- nrow(ck) - ncol(stages[[k]]$h) + seq_len(ncol(stages[[k]]$h))
      own <- sum(vapply(stages[seq_len(k - 1)], function(st) ncol(st$h), 0L)) + seq_along(j)
      stopifnot(max(abs(ck[j, j] - fixed[own, own] * n / (n - 1))) < 1e-6 * max(abs(ck)))
    }
  }
  list(name = name, weighted = !is.null(sweights), clustered = !is.null(cluster),
       stages = K, outcome = outcome,
       blip = lapply(seq_len(K), function(k) {
         f <- g$fits[[k]]
         f$theta[ncol(stages[[k]]$x) + seq_len(ncol(stages[[k]]$h))]
       }),
       treatment_free = lapply(seq_len(K), function(k) g$fits[[k]]$theta[seq_len(ncol(stages[[k]]$x))]),
       propensity = lapply(g$fits, function(f) f$alpha),
       fixed = fixed, estimated = v(1e-4), estimated_alt = v(1e-3), kappa = g$kappa)
}

d <- data.frame(x1, a1, x2, a2, y, yp)
quiet <- function(e) suppressMessages(suppressWarnings(e))
dtr_point <- quiet(DTRreg(yp, blip.mod = list(~x1), treat.mod = list(a1 ~ x1),
                          tf.mod = list(~x1), data = d, method = "gest", weight = "none",
                          var.estim = "sandwich", dtr = FALSE, full.cov = TRUE))
dtr_two <- quiet(DTRreg(y, blip.mod = list(~x1, ~x2), treat.mod = list(a1 ~ x1, a2 ~ x2),
                        tf.mod = list(~x1, ~x1 + x2), data = d, method = "gest",
                        weight = "none", var.estim = "sandwich", dtr = FALSE,
                        full.cov = TRUE))

out <- list(
  versions = list(r = R.version.string, dtrreg = as.character(packageVersion("DTRreg")),
                  numderiv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  x1 = x1, a1 = a1, x2 = x2, a2 = a2, sw = sw, cl = cl,
  scenarios = list(
    scenario("point", yp, list(stage1), dtr = dtr_point),
    scenario("two stages", y, list(stage1, stage2), dtr = dtr_two),
    scenario("two stages weighted clustered", y, list(stage1, stage2), sweights = sw,
             cluster = cl)))
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", matrix = "rowmajor"))
