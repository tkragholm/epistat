# Reference values for epistat_glm::wild: the wild cluster bootstrap by
# refitting every pattern of cluster weights, with fixed effects as one dummy
# per level, and the interval by the module's search over the refitted
# p-values. Patterns are numbered as the module numbers them: clusters in
# order of first appearance, Rademacher weight +1 where bit g of the pattern
# is set, Webb weight WEBB[digit g + 1] in base 6.
# Run: Rscript wild.R > wild.json
suppressMessages(library(jsonlite))
set.seed(20261206)

WEBB <- c(-sqrt(1.5), -1, -sqrt(0.5), sqrt(0.5), 1, sqrt(1.5))
TIE <- 1e-9

patterns <- function(G, weights) {
  base <- if (weights == "webb") 6 else 2
  B <- base^G
  V <- matrix(0, G, B)
  for (b in 0:(B - 1)) {
    rest <- b
    for (g in 1:G) {
      digit <- rest %% base
      rest <- rest %/% base
      V[g, b + 1] <- if (weights == "webb") WEBB[digit + 1] else if (digit == 1) 1 else -1
    }
  }
  V
}

# The bootstrap statistics of a'beta = centre from the data fitted + u * v_g,
# each pattern refitted by weighted least squares on Z = [X, dummies].
statistics <- function(Z, w, cl, a_full, fitted, u, V, centre, cfac) {
  Ystar <- fitted + u * V[cl, , drop = FALSE]
  ZtW <- t(Z * w)
  inv <- solve(ZtW %*% Z)
  beta <- inv %*% (ZtW %*% Ystar)
  U <- Ystar - Z %*% beta
  q <- inv %*% a_full
  m <- as.vector(w * (Z %*% q))
  S <- rowsum(m * U, cl)
  (as.vector(crossprod(a_full, beta)) - centre) / sqrt(cfac * colSums(S^2))
}

p_value <- function(tb, t, tails) {
  tol <- TIE * abs(t)
  if (tails == "symmetric") mean(abs(tb) >= abs(t) - tol)
  else min(1, 2 * min(mean(tb <= t + tol), mean(tb >= t - tol)))
}

limit <- function(start, step, inside) {
  good <- start
  m <- 1
  repeat {
    r <- start + m * step
    if (!inside(r)) { bad <- r; break }
    good <- r
    m <- 2 * m
    if (m > 2^40) return(NA_real_)
  }
  repeat {
    mid <- (good + bad) / 2
    if (mid == good || mid == bad) return(good)
    if (inside(mid)) good <- mid else bad <- mid
  }
}

run <- function(X, y, w, cluster, firm, a, value, weights, tails, impose_null) {
  n <- nrow(X); k <- ncol(X)
  D <- if (is.null(firm)) NULL else model.matrix(~ factor(firm) - 1)
  Z <- cbind(X, D)
  a_full <- c(a, rep(0, ncol(Z) - k))
  cl <- match(cluster, unique(cluster))
  G <- max(cl)
  cfac <- G / (G - 1) * (n - 1) / (n - k)
  ZtW <- t(Z * w)
  inv <- solve(ZtW %*% Z)
  beta <- as.vector(inv %*% (ZtW %*% y))
  e <- as.vector(y - Z %*% beta)
  q <- inv %*% a_full
  m <- as.vector(w * (Z %*% q))
  se <- sqrt(cfac * sum(rowsum(m * e, cl)^2))
  estimate <- sum(a_full * beta)
  V <- patterns(G, weights)
  # The fit under a'beta = r: the restricted least squares of the normal
  # equations.
  restricted <- function(r) {
    tilde <- beta - as.vector(q) * (estimate - r) / sum(a_full * q)
    fitted <- as.vector(Z %*% tilde)
    list(fitted = fitted, u = y - fitted)
  }
  unrestricted_tb <- statistics(Z, w, cl, a_full, y - e, e, V, estimate, cfac)
  tb_at <- function(r) {
    if (!impose_null) return(unrestricted_tb)
    f <- restricted(r)
    statistics(Z, w, cl, a_full, f$fitted, f$u, V, r, cfac)
  }
  p_at <- function(r) p_value(tb_at(r), (estimate - r) / se, tails)
  inside <- function(r) p_at(r) > 0.05
  lims <- if (inside(estimate)) c(limit(estimate, -se, inside), limit(estimate, se, inside))
          else c(NA_real_, NA_real_)
  list(weights = weights, tails = tails, impose_null = impose_null, a = a, value = value,
       estimate = estimate, std_error = se, statistic = (estimate - value) / se,
       p_value = p_at(value), lower = lims[1], upper = lims[2],
       statistics = tb_at(value))
}

make <- function(name, sizes, firm_size = NULL, nested = TRUE, weighted = FALSE,
                 intercept = TRUE, variants) {
  G <- length(sizes)
  cluster <- rep(sample(100:999, G), sizes)
  n <- length(cluster)
  firm <- if (is.null(firm_size)) NULL else {
    if (nested) {
      f <- integer(n); next_id <- 1
      for (g in unique(cluster)) {
        idx <- which(cluster == g)
        f[idx] <- next_id + (seq_along(idx) - 1) %/% firm_size
        next_id <- max(f[idx]) + 1
      }
      f
    } else {
      sample(rep(seq_len(ceiling(n / firm_size)), length.out = n))
    }
  }
  shock <- rnorm(G)[match(cluster, unique(cluster))]
  fe <- if (is.null(firm)) 0 else rnorm(max(firm))[firm]
  x1 <- 0.6 * shock + rnorm(n)
  x2 <- rnorm(n)
  y <- 0.4 + 0.25 * x1 - 0.3 * x2 + fe + shock * (1 + abs(x1)) + rnorm(n)
  w <- if (weighted) runif(n, 0.5, 2) else rep(1, n)
  X <- if (intercept) cbind(1, x1, x2) else cbind(x1, x2)
  results <- lapply(variants, function(v)
    run(X, y, w, cluster, firm, v$a, v$value, v$weights, v$tails, v$impose_null))
  list(name = name, x = unname(X), y = y, weights = if (weighted) w else NULL,
       cluster = cluster, firm = firm, variants = results)
}

variant <- function(a, value, weights = "rademacher", tails = "symmetric", impose_null = TRUE)
  list(a = a, value = value, weights = weights, tails = tails, impose_null = impose_null)

cases <- list(
  make("least_squares", sample(6:20, 8, TRUE), variants = list(
    variant(c(0, 1, 0), 0),
    variant(c(0, 1, 0), 0, tails = "equal"),
    variant(c(0, 1, 0), 0, impose_null = FALSE))),
  make("nested_weighted", sample(10:24, 7, TRUE), firm_size = 3, weighted = TRUE,
       intercept = FALSE, variants = list(
    variant(c(1, 0), 0.3),
    variant(c(0, 1), 0, tails = "equal"))),
  make("crossed", sample(10:20, 9, TRUE), firm_size = 4, nested = FALSE,
       intercept = FALSE, variants = list(
    variant(c(1, 0), 0),
    variant(c(1, 0), 0, impose_null = FALSE))),
  make("webb", sample(15:25, 4, TRUE), variants = list(
    variant(c(0, 1, 1), 0.5, weights = "webb")))
)
cat(toJSON(list(r = R.version.string, cases = cases),
           digits = NA, auto_unbox = TRUE, null = "null", na = "null"))
