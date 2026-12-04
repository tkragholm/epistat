# The hypergeometric distribution against dhyper, phyper and qhyper: point
# probabilities, both tails and both quantiles on a grid of urns, from
# degenerate ones to thousands of balls.
# Run: Rscript hypergeometric.R > hypergeometric.json
suppressMessages(library(jsonlite))
num <- function(v) if (is.infinite(v)) (if (v > 0) "inf" else "-inf") else v
num_vec <- function(v) lapply(v, num)

# The hypergeometric distribution: m successes, n failures, k draws.
params <- list(c(5, 7, 4), c(10, 10, 10), c(1, 0, 1), c(0, 3, 2), c(30, 70, 25),
               c(500, 300, 400), c(2000, 8000, 300), c(15, 4, 19), c(9, 41, 0))
probs <- c(0, 1e-12, 0.001, 0.025, 0.3, 0.5, 0.77, 0.975, 0.999, 1)
dist <- lapply(params, function(p) {
  m <- p[1]; n <- p[2]; k <- p[3]
  xs <- seq(max(0, k - n) - 1, min(k, m) + 1)
  list(m = m, n = n, k = k, x = xs,
       pmf = dhyper(xs, m, n, k), ln_pmf = num_vec(dhyper(xs, m, n, k, log = TRUE)),
       cdf = phyper(xs, m, n, k), sf = phyper(xs, m, n, k, lower.tail = FALSE),
       q = probs, quantile = qhyper(probs, m, n, k),
       isf = qhyper(probs, m, n, k, lower.tail = FALSE))
})

cat(toJSON(list(versions = list(R = R.version.string,
                                jsonlite = as.character(packageVersion("jsonlite"))),
                urns = dist),
           digits = I(17), auto_unbox = TRUE, na = "null"))
