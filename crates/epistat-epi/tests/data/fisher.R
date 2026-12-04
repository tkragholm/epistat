# Fisher's exact test of 2 x 2 tables.
#
# For each table: fisher.test's p-values under the three alternatives, its
# conditional maximum likelihood estimate of the odds ratio and its central
# interval. fisher.test finds the estimate and the limits by uniroot at its
# default tolerance, .Machine$double.eps^0.25 on the scale it searches, so the
# same equations are also solved here to 1e-15 on the log odds ratio, as the
# precise reference.
# Run: Rscript fisher.R > fisher.json
suppressMessages(library(jsonlite))
set.seed(20261204)

# The table as fisher.test reads it: rows exposed and unexposed, columns
# cases and non-cases, so x = exposed cases, m = cases, n = non-cases,
# k = exposed.
precise <- function(a, b, c, d, level) {
  m <- a + c; n <- b + d; k <- a + b; x <- a
  lo <- max(0, k - n); hi <- min(k, m)
  support <- lo:hi
  logdc <- dhyper(support, m, n, k, log = TRUE)
  dn <- function(theta) {
    l <- logdc + theta * support
    e <- exp(l - max(l)); e / sum(e)
  }
  mean_at <- function(theta) sum(support * dn(theta))
  lower_tail <- function(theta) sum(dn(theta)[support <= x])
  upper_tail <- function(theta) sum(dn(theta)[support >= x])
  solve <- function(f, target) {
    # f is increasing or decreasing in theta; bracket on the log scale.
    g <- function(t) f(t) - target
    a1 <- -1; b1 <- 1
    while (sign(g(a1)) == sign(g(b1))) { a1 <- 2 * a1; b1 <- 2 * b1 }
    uniroot(g, c(a1, b1), tol = 1e-15, maxiter = 10000)$root
  }
  alpha <- (1 - level) / 2
  est <- if (x == lo || x == hi) NA else exp(solve(mean_at, x))
  lower <- if (x == lo) 0 else exp(solve(upper_tail, alpha))
  upper <- if (x == hi) Inf else exp(solve(lower_tail, alpha))
  list(estimate = est, lower = lower, upper = upper)
}

num <- function(v) if (is.infinite(v)) (if (v > 0) "inf" else "-inf") else v
num_vec <- function(v) lapply(v, num)

one <- function(a, b, c, d, level = 0.95, or = 1) {
  t <- matrix(c(a, c, b, d), 2)
  two <- fisher.test(t, conf.level = level, or = or)
  less <- fisher.test(t, alternative = "less", conf.level = level, or = or)
  greater <- fisher.test(t, alternative = "greater", conf.level = level, or = or)
  p <- precise(a, b, c, d, level)
  list(cells = c(a, b, c, d), level = level, or = or,
       p_two_sided = two$p.value, p_less = less$p.value, p_greater = greater$p.value,
       r_estimate = num(unname(two$estimate)),
       r_lower = num(two$conf.int[1]), r_upper = num(two$conf.int[2]),
       r_less_upper = num(less$conf.int[2]), r_greater_lower = num(greater$conf.int[1]),
       estimate = p$estimate,
       lower = num(p$lower), upper = num(p$upper))
}

tables <- list()
# Every table with at most 9 in all.
for (a in 0:9) for (b in 0:(9 - a)) for (c in 0:(9 - a - b)) for (d in 0:(9 - a - b - c))
  tables[[length(tables) + 1]] <- c(a, b, c, d)
# A sample of tables with at most 40 in all.
for (i in 1:250) {
  n <- sample(10:40, 1)
  cuts <- sort(sample(0:n, 3, replace = TRUE))
  tables[[length(tables) + 1]] <- diff(c(0, cuts, n))
}
# Zero cells, zero margins and the exact note's tables.
extra <- list(c(0, 44, 7, 29), c(7, 29, 0, 44), c(3, 41, 9, 27), c(0, 0, 5, 7),
              c(5, 0, 7, 0), c(0, 10, 0, 12), c(20, 0, 0, 20), c(250, 750, 180, 820),
              c(1, 999, 12, 988))
tables <- c(tables, extra)
results <- lapply(tables, function(v) one(v[1], v[2], v[3], v[4]))
# Other levels and null odds ratios on some tables.
for (v in list(c(3, 41, 9, 27), c(12, 5, 7, 14), c(0, 10, 4, 6))) {
  results[[length(results) + 1]] <- one(v[1], v[2], v[3], v[4], level = 0.9)
  results[[length(results) + 1]] <- one(v[1], v[2], v[3], v[4], level = 0.99, or = 2.5)
  results[[length(results) + 1]] <- one(v[1], v[2], v[3], v[4], or = 0.4)
}


cat(toJSON(list(versions = list(R = R.version.string,
                                jsonlite = as.character(packageVersion("jsonlite"))),
                tables = results),
           digits = I(17), auto_unbox = TRUE, na = "null"))
