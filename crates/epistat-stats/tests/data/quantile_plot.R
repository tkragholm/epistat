# Reference values for epistat_stats::quantile_plot: ppoints with R's default
# rule and with a = 3/8 and 1/2, qqnorm with ties, and qqline.
# Run: Rscript quantile_plot.R > quantile_plot.json
suppressMessages(library(jsonlite))
set.seed(20261208)
sizes <- c(1, 2, 5, 10, 11, 37, 200)
pp <- lapply(sizes, function(n) list(n = n, default = ppoints(n), blom = ppoints(n, a = 3 / 8),
                                    hazen = ppoints(n, a = 1 / 2)))
samples <- list(rnorm(7), rexp(50), c(3, 1, 2, 2, 5, 1, 4, 2, 3, 3, 0, 6), round(rnorm(120, 10, 3)))
qq <- lapply(samples, function(y) {
  q <- qqnorm(y, plot.it = FALSE)
  pr <- quantile(y, c(0.25, 0.75), type = 7, names = FALSE)
  x <- qnorm(c(0.25, 0.75))
  slope <- diff(pr) / diff(x)
  list(y = y, x = q$x, slope = slope, intercept = pr[1] - slope * x[1])
})
cat(toJSON(list(r = R.version.string, ppoints = pp, qq = qq),
           digits = NA, auto_unbox = FALSE, null = "null", na = "null"))
