# Reference values for epistat_epi::bounds::interval::imbens_manski: the
# confidence interval of Imbens and Manski (2004) for a parameter between two
# estimated ends, written out from the paper with uniroot, as no CRAN
# package exports it. The critical value c solves
#   pnorm(c + (upper - lower) / max(se_lower, se_upper)) - pnorm(-c) = level
# between the one-sided and the two-sided normal quantile.
#
# Run from the crate directory:
#   Rscript tests/data/imbens_manski.R
suppressMessages(library(jsonlite))

one <- function(lower, upper, se_lower, se_upper, level) {
  scale <- max(se_lower, se_upper)
  c <- if (scale == 0) 0 else {
    f <- function(c) pnorm(c + (upper - lower) / scale) - pnorm(-c) - level
    lo <- qnorm(level); hi <- qnorm(1 - (1 - level) / 2)
    if (f(lo) >= 0) lo else if (f(hi) <= 0) hi else
      uniroot(f, c(lo, hi), tol = 1e-15, maxiter = 1000)$root
  }
  list(lower = lower, upper = upper, se_lower = se_lower, se_upper = se_upper,
       level = level, critical = c,
       interval = c(lower - c * se_lower, upper + c * se_upper))
}

cases <- list(
  one(0.1, 0.1, 0.02, 0.02, 0.95),
  one(0.1, 0.12, 0.02, 0.02, 0.95),
  one(-0.05, 0.03, 0.021, 0.034, 0.95),
  one(-0.05, 0.03, 0.021, 0.034, 0.90),
  one(-0.05, 0.03, 0.021, 0.034, 0.99),
  one(-0.275, 0.725, 0.0223, 0.0223, 0.95),
  one(0, 0.1667, 0, 0.0499, 0.95),
  one(0.2, 0.2, 0, 0, 0.95),
  one(-0.3, 0.4, 0.001, 0.002, 0.95)
)
out <- list(r = R.version.string, cases = cases)
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), null = "null", pretty = FALSE),
           "tests/data/imbens_manski.json")
