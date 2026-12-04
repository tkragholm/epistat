# Exact conditional logistic regression by brute-force enumeration.
#
# For each data set every response vector is enumerated within each stratum
# (y_i from 0 to n_i, weighted by choose(n_i, y_i)), the vectors are kept
# whose stratum events equal the observed ones, and their sufficient
# statistics (t, s) are tabulated; the strata are then combined by adding
# the statistics of every pair of tables, and the result is conditioned on
# the nuisance statistics s. From the joint table of t, each term's
# distribution is the slice through the other terms' observed values, and
# the estimates, limits and tests follow from the definitions in
# exact_logistic.rs, with roots found by uniroot to 1e-14.
#
# Also: fisher.test for the one binary term, survival::clogit(method =
# "exact") for the conditional estimate of a single term, and the printed
# values of Stata's exlogistic manual are in the Rust test.
# Run: Rscript exact_logistic.R > exact_logistic.json
suppressMessages(library(jsonlite))
suppressMessages(library(survival))
set.seed(20261204)

LEVEL <- 0.95
TIE <- 1e-7

# The table of (t, s) over the response vectors of one stratum with the
# observed events, as a matrix of statistics and a vector of log counts.
stratum_table <- function(y, n, X) {
  grid <- as.matrix(expand.grid(lapply(n, function(k) 0:k)))
  m <- sum(y)
  keep <- rowSums(grid) == m
  grid <- grid[keep, , drop = FALSE]
  lw <- numeric(nrow(grid))
  for (i in seq_along(n)) lw <- lw + lchoose(n[i], grid[, i])
  stats <- grid %*% X
  key <- apply(stats, 1, paste, collapse = ",")
  w <- tapply(exp(lw), key, sum)
  first <- !duplicated(key)
  st <- stats[first, , drop = FALSE]
  list(stats = st, w = as.vector(w[key[first]]))
}

# Two tables combined: every pair of points added.
combine <- function(a, b) {
  ia <- rep(seq_len(nrow(a$stats)), each = nrow(b$stats))
  ib <- rep(seq_len(nrow(b$stats)), times = nrow(a$stats))
  stats <- a$stats[ia, , drop = FALSE] + b$stats[ib, , drop = FALSE]
  w <- a$w[ia] * b$w[ib]
  key <- apply(stats, 1, paste, collapse = ",")
  ws <- tapply(w, key, sum)
  first <- !duplicated(key)
  list(stats = stats[first, , drop = FALSE], w = as.vector(ws[key[first]]))
}

solve_root <- function(g) {
  a <- -1; b <- 1
  while (g(a) > 0) a <- 2 * a
  while (g(b) < 0) b <- 2 * b
  uniroot(g, c(a, b), tol = 1e-14, maxiter = 10000)$root
}

num <- function(v) if (is.infinite(v)) (if (v > 0) "inf" else "-inf") else v

# The inference on one term from its slice: values u with counts w.
one_term <- function(u, w, t) {
  o <- order(u); u <- u[o]; w <- w[o]
  f0 <- w / sum(w)
  lo <- min(u); hi <- max(u)
  if (lo == hi) return(list(degenerate = TRUE, t = t))
  dens <- function(beta) {
    l <- log(w) + beta * u
    e <- exp(l - max(l)); e / sum(e)
  }
  mean_at <- function(beta) sum(u * dens(beta))
  ge <- function(beta) sum(dens(beta)[u >= t])
  le <- function(beta) sum(dens(beta)[u <= t])
  alpha <- (1 - LEVEL) / 2
  cmle <- if (t == lo || t == hi) NA else solve_root(function(b) mean_at(b) - t)
  lower <- if (t == lo) -Inf else solve_root(function(b) ge(b) - alpha)
  upper <- if (t == hi) Inf else solve_root(function(b) alpha - le(b))
  b_minus <- if (t == lo) NA else solve_root(function(b) ge(b) - 0.5)
  b_plus <- if (t == hi) NA else solve_root(function(b) 0.5 - le(b))
  mue <- if (t == lo) b_plus else if (t == hi) b_minus else (b_minus + b_plus) / 2
  p_less <- sum(f0[u <= t]); p_greater <- sum(f0[u >= t])
  ft <- f0[u == t]
  mu <- sum(u * f0); v <- sum((u - mu)^2 * f0)
  q <- (u - mu)^2 / v; qt <- (t - mu)^2 / v
  list(degenerate = FALSE, t = t, lo = lo, hi = hi, cmle = cmle, mue = mue,
       lower = num(lower), upper = num(upper), p_less = p_less, p_greater = p_greater,
       p_sufficient = min(1, 2 * min(p_less, p_greater)),
       probability = ft, p_probability = min(1, sum(f0[f0 <= ft * (1 + TIE)])),
       score = qt, p_score = min(1, sum(f0[q >= qt * (1 - TIE)])),
       values = u, null = f0)
}

# The generalised inverse dropping eigenvalues below 1e-10 of the largest.
ginv <- function(V) {
  e <- eigen(V, symmetric = TRUE)
  keep <- e$values > 1e-10 * max(e$values)
  e$vectors[, keep, drop = FALSE] %*% diag(1 / e$values[keep], sum(keep)) %*%
    t(e$vectors[, keep, drop = FALSE])
}

joint_tests <- function(Tm, w, t) {
  f0 <- w / sum(w)
  obs <- which(apply(Tm, 1, function(r) all(r == t)))
  mu <- colSums(Tm * f0)
  D <- sweep(Tm, 2, mu)
  V <- crossprod(D * sqrt(f0))
  if (max(abs(V)) == 0) return(NULL)
  G <- ginv(V)
  q <- rowSums((D %*% G) * D)
  list(score = q[obs], p_score = min(1, sum(f0[q >= q[obs] * (1 - TIE)])),
       probability = f0[obs], p_probability = min(1, sum(f0[f0 <= f0[obs] * (1 + TIE)])))
}

# d: list(events, trials, terms (named list), nuisance (named list), strata).
reference <- function(name, d) {
  rows <- length(d$events)
  if (is.null(d$trials)) d$trials <- rep(1, rows)
  if (is.null(d$strata)) d$strata <- rep(0L, rows)
  Z <- do.call(cbind, d$terms)
  W <- if (length(d$nuisance)) do.call(cbind, d$nuisance) else matrix(0, rows, 0)
  X <- cbind(Z, W)
  p <- ncol(Z)
  table <- NULL
  for (s in sort(unique(d$strata))) {
    r <- d$strata == s & d$trials > 0
    st <- stratum_table(d$events[r], d$trials[r], X[r, , drop = FALSE])
    table <- if (is.null(table)) st else combine(table, st)
  }
  observed <- as.vector(colSums(X * d$events))
  if (ncol(W)) {
    keep <- apply(table$stats[, (p + 1):ncol(X), drop = FALSE], 1,
                  function(r) all(r == observed[(p + 1):ncol(X)]))
    table <- list(stats = table$stats[keep, 1:p, drop = FALSE], w = table$w[keep])
  } else {
    table$stats <- table$stats[, 1:p, drop = FALSE]
  }
  t <- observed[1:p]
  terms <- lapply(seq_len(p), function(k) {
    slice <- apply(table$stats[, -k, drop = FALSE], 1, function(r) all(r == t[-k]))
    one_term(table$stats[slice, k], table$w[slice], t[k])
  })
  names(terms) <- names(d$terms)
  data <- list(events = d$events, trials = d$trials, terms = unname(d$terms),
               term_names = names(d$terms), nuisance = unname(d$nuisance),
               strata = d$strata)
  list(name = name, data = data, terms = unname(terms), term_names = names(d$terms),
       joint = (function(j) if (is.null(j)) NA else j)(joint_tests(table$stats, table$w, t)),
       support_points = nrow(table$stats))
}

cases <- list()

# One binary term: Fisher's exact test.
x <- rep(c(1, 0), each = 8)
y <- c(1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0)
cases$fisher <- list(events = y, terms = list(exposed = x), nuisance = list())

# An ordinal term with a binary nuisance covariate.
dose <- rep(0:3, 4)
sex <- rep(c(0, 1), each = 8)
y <- c(0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1)
cases$dose_sex <- list(events = y, terms = list(dose = dose), nuisance = list(sex = sex))

# Two terms, with joint tests.
a <- rep(c(0, 1), 9)
b <- rep(0:2, each = 6)
y <- c(0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1)
cases$two_terms <- list(events = y, terms = list(a = a, b = b), nuisance = list())

# Three terms and a nuisance covariate.
z1 <- rep(c(0, 1), 8)
z2 <- rep(c(0, 0, 1, 1), 4)
z3 <- c(0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0)
w1 <- rep(c(0, 1), each = 8)
y <- c(0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1)
cases$three_terms <- list(events = y, terms = list(z1 = z1, z2 = z2, z3 = z3),
                          nuisance = list(w1 = w1))

# Matched sets with a binary term and an integer nuisance covariate.
set <- rep(1:6, each = 4)
e <- c(1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1)
age <- c(3, 1, 2, 2, 0, 1, 3, 2, 1, 1, 0, 2, 2, 3, 1, 0, 0, 2, 1, 1, 3, 0, 2, 1)
y <- c(1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1)
cases$strata <- list(events = y, terms = list(exposed = e), nuisance = list(age = age),
                     strata = set)

# A separated term: every exposed row has the event.
x <- c(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1)
z <- c(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1)
y <- c(0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1)
cases$separated <- list(events = y, terms = list(x = x, z = z), nuisance = list())

# Negative values with gaps: the lattice step is 2.
x <- rep(c(-2, 0, 2, 4), 4)
y <- c(1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1)
cases$lattice <- list(events = y, terms = list(x = x), nuisance = list())

# Rows of several trials.
cases$grouped <- list(events = c(1, 2, 0, 3, 2, 4), trials = c(3, 4, 2, 5, 3, 6),
                      terms = list(x = c(0, 1, 2, 0, 1, 2)),
                      nuisance = list(g = c(0, 0, 0, 1, 1, 1)))

# A term constant within every stratum: no information.
cases$degenerate <- list(events = c(1, 0, 0, 1, 1, 0), terms = list(x = c(1, 1, 1, 0, 0, 0)),
                         nuisance = list(), strata = c(1, 1, 1, 2, 2, 2))

# Stata's exlogistic manual, example 1 and 2: Mehta and Patel's HIV data.
hiv <- data.frame(cd4 = c(0, 1, 0, 1, 2, 1, 2, 2), cd8 = c(2, 2, 0, 1, 2, 0, 0, 1),
                  hiv = c(1, 2, 4, 4, 1, 2, 0, 0), n = c(1, 2, 7, 12, 3, 7, 2, 13))
cases$hiv <- list(events = hiv$hiv, trials = hiv$n,
                  terms = list(cd4 = hiv$cd4, cd8 = hiv$cd8), nuisance = list())
cases$hiv_factors <- list(events = hiv$hiv, trials = hiv$n,
                          terms = list(cd4_0 = as.numeric(hiv$cd4 == 0),
                                       cd4_1 = as.numeric(hiv$cd4 == 1),
                                       cd8_0 = as.numeric(hiv$cd8 == 0),
                                       cd8_1 = as.numeric(hiv$cd8 == 1)),
                          nuisance = list())

# Stata's example 4: Garsd's schizophrenia data, families as strata.
schizo <- data.frame(
  family = c(1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7),
  bc = c(6, 7, 3, 2, 5, 0, 15, 2, 0, 2, 9, 1, 2, 0, 3, 6, 0, 3, 0, 0, 2, 6),
  y = c(0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1),
  f = c(1, 1, 2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 1, 1, 1, 1, 1, 2, 1, 1))
cases$schizophrenia <- list(events = schizo$y * schizo$f, trials = schizo$f,
                            terms = list(bc = schizo$bc), nuisance = list(),
                            strata = schizo$family)

results <- lapply(names(cases), function(n) reference(n, cases[[n]]))

# Fisher's exact test of the first case.
ft <- fisher.test(table(factor(cases$fisher$terms$exposed, 1:0),
                        factor(cases$fisher$events, 1:0)))
fisher <- list(p_value = ft$p.value, estimate = unname(ft$estimate),
               lower = ft$conf.int[1], upper = ft$conf.int[2])

# clogit's exact conditional estimate of a single term.
expand <- function(d) {
  rows <- rep(seq_along(d$events), d$trials)
  y <- unlist(lapply(seq_along(d$events), function(i)
    c(rep(1, d$events[i]), rep(0, d$trials[i] - d$events[i]))))
  data.frame(y = y, x = d$terms[[1]][rows], s = d$strata[rows])
}
long <- expand(cases$schizophrenia)
fit <- clogit(y ~ x + strata(s), data = long, method = "exact",
              control = coxph.control(eps = 1e-14, iter.max = 100))
clogit_schizophrenia <- unname(coef(fit))

# A larger stratified data set: 150 matched sets of 1 case and 4 controls,
# a binary exposure, for clogit's estimate.
sets <- 150
s <- rep(seq_len(sets), each = 5)
xb <- rbinom(5 * sets, 1, 0.3)
y <- unlist(lapply(seq_len(sets), function(k) {
  xs <- xb[s == k]; p <- exp(0.8 * xs) / sum(exp(0.8 * xs))
  as.numeric(seq_len(5) == sample(5, 1, prob = p))
}))
large <- list(events = y, x = xb, strata = s)
fit <- clogit(y ~ xb + strata(s), method = "exact",
              control = coxph.control(eps = 1e-14, iter.max = 100))
large$clogit <- unname(coef(fit))

cat(toJSON(list(versions = list(R = R.version.string,
                                survival = as.character(packageVersion("survival")),
                                jsonlite = as.character(packageVersion("jsonlite"))),
                cases = results, fisher = fisher,
                clogit_schizophrenia = clogit_schizophrenia, large = large),
           digits = I(17), auto_unbox = TRUE, na = "null"))
