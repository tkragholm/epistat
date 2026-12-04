# Reference values for epistat_stats::ttest: t.test() one-sample, paired and
# two-sample, pooled and Welch, under each alternative and two confidence
# levels, on seeded samples of unequal sizes and spreads, including a pooled
# test with a group of one value.
# Run: Rscript ttest.R > ttest.json
suppressMessages(library(jsonlite))
set.seed(20261209)
x <- rnorm(23, 5, 1.3)
y <- rnorm(17, 4.4, 2.1)
px <- rnorm(15, 120, 12)
py <- px - rnorm(15, 3, 4)
one <- c(4.7)
out <- list()
add <- function(kind, x, y, mu, alternative, level, variance) {
  r <- switch(kind,
    one = t.test(x, mu = mu, alternative = alternative, conf.level = level),
    paired = t.test(x, y, paired = TRUE, mu = mu, alternative = alternative, conf.level = level),
    two = t.test(x, y, var.equal = variance == "pooled", mu = mu,
                 alternative = alternative, conf.level = level))
  ci <- as.numeric(r$conf.int)
  out[[length(out) + 1]] <<- list(
    kind = kind, variance = variance, x = I(x), y = if (is.null(y)) NULL else I(y),
    mu = mu, alternative = alternative, level = level,
    statistic = unname(r$statistic), df = unname(r$parameter), p = r$p.value,
    estimate = unname(if (kind == "two") r$estimate[1] - r$estimate[2] else r$estimate),
    means = if (kind == "two") I(unname(r$estimate)) else NULL,
    se = r$stderr,
    lower = if (is.finite(ci[1])) ci[1] else NULL,
    upper = if (is.finite(ci[2])) ci[2] else NULL)
}
for (alternative in c("two.sided", "less", "greater")) {
  for (level in c(0.95, 0.9)) {
    add("one", x, NULL, 5.2, alternative, level, "none")
    add("paired", px, py, 1, alternative, level, "none")
    add("two", x, y, 0, alternative, level, "welch")
    add("two", x, y, 0.3, alternative, level, "pooled")
  }
}
add("two", x, one, 0, "two.sided", 0.95, "pooled")
add("two", one, y, -0.5, "greater", 0.95, "pooled")
cat(toJSON(list(r = R.version.string, cases = out), digits = NA, auto_unbox = TRUE,
           null = "null"))
