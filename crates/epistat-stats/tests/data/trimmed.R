# Reference values for epistat_stats::trimmed: mean(x, trim = t), and
# WRS2::trimse and WRS2::winvar, on seeded samples with ties, a long tail
# and an outlier, at shares from 0 to 0.45. The influence values are the
# winsorised values of WRS2::winval centred and divided by 1 - 2t.
# Run: Rscript trimmed.R > trimmed.json
suppressMessages({
  library(jsonlite)
  library(WRS2)
})
set.seed(20261205)
samples <- list(
  normal = rnorm(31, 10, 2),
  ties = round(rnorm(20, 3, 1)),
  skewed = rexp(57, 0.4),
  outlier = c(rnorm(11), 40),
  small = c(2.5, -1, 7)
)
out <- list()
for (name in names(samples)) {
  x <- samples[[name]]
  for (tr in c(0, 0.1, 0.2, 0.25, 0.45)) {
    w <- WRS2:::winval(x, tr)
    out[[length(out) + 1]] <- list(
      name = name, x = I(x), share = tr,
      estimate = mean(x, trim = tr),
      se = trimse(x, tr), winvar = winvar(x, tr),
      influence = I((w - mean(w)) / (1 - 2 * tr)))
  }
}
cat(toJSON(list(r = R.version.string, wrs2 = as.character(packageVersion("WRS2")),
                cases = out), auto_unbox = TRUE, digits = I(17)))
