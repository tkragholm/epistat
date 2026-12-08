# Reference values for Influence::variance_multiway: sandwich::vcovCL of two
# means, the coefficients of an intercept-only lm with two outcomes, with one,
# two and three crossed clusterings, with and without the factor G / (G - 1) of
# each term.
# Run: Rscript multiway.R > multiway.json
suppressMessages({library(jsonlite); library(sandwich)})
set.seed(20261208)
n <- 400
ways <- data.frame(a = sample(40, n, TRUE), b = sample(25, n, TRUE), c = sample(12, n, TRUE))
shared <- rnorm(40)[ways$a] + rnorm(25)[ways$b] + rnorm(12)[ways$c]
y <- cbind(shared + rnorm(n), exp(0.5 * shared + rnorm(n)))
fit <- lm(y ~ 1)
of <- function(names, adjust) {
  v <- vcovCL(fit, cluster = ways[names], type = "HC0", cadjust = adjust)
  as.vector(unname(v))
}
sets <- list("a", c("a", "b"), c("a", "b", "c"))
cat(toJSON(list(r = R.version.string, sandwich = as.character(packageVersion("sandwich")),
                y1 = I(y[, 1]), y2 = I(y[, 2]),
                a = I(ways$a), b = I(ways$b), c = I(ways$c),
                small_sample = lapply(sets, of, adjust = TRUE),
                no_small_sample = lapply(sets, of, adjust = FALSE)),
           auto_unbox = TRUE, digits = I(17)))
