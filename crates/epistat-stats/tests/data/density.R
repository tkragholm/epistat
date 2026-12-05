# Reference values for epistat_stats::density: bw.nrd0 and bw.SJ, the normal
# kernel density at a few points from its definition, and the standard error
# of a sample quantile from summary(quantreg::rq(x ~ 1, tau = p), se = "ker")
# with the bandwidth that summary uses. bw.SJ is run with tol = 1e-15, so
# that uniroot solves the equation to the rounding of its sums, and with its
# default tolerance for comparison. The samples have 201 values where the
# type 7 quantiles at 0.25, 0.5 and 0.9 are order statistics, as rq's are,
# and one of 700 values, above nb / 2, where bw.SJ bins the values first.
# Run: Rscript density.R > density.json
suppressMessages({
  library(jsonlite)
  library(quantreg)
})
set.seed(20261205)
samples <- list(
  normal = rnorm(201, 10, 2),
  skewed = rexp(201, 0.5),
  ties = round(rnorm(201, 3, 1.5), 1),
  bimodal = c(rnorm(400, -2, 1), rnorm(300, 3, 0.7)),
  small = c(2.1, 3.3, 0.4, 5.6, 2.8, 3.1, 4.4, 1.9, 2.2, 3.9, 6.7, 2.5, 3.0, 2.7, 4.1)
)
exact <- function(x, at, bw) sapply(at, function(g) mean(dnorm((g - x) / bw)) / bw)
out <- list()
for (name in names(samples)) {
  x <- samples[[name]]
  nrd0 <- bw.nrd0(x)
  sj <- bw.SJ(x, tol = 1e-15)
  at <- quantile(x, c(0, 0.1, 0.3, 0.5, 0.7, 0.9, 1), names = FALSE)
  quantiles <- list()
  if (length(x) == 201) {
    for (p in c(0.25, 0.5, 0.9)) {
      fit <- rq(x ~ 1, tau = p)
      u <- resid(fit)
      h <- bandwidth.rq(p, length(x), hs = TRUE)
      hx <- (qnorm(p + h) - qnorm(p - h)) * min(sqrt(var(u)), (quantile(u, 0.75) - quantile(u, 0.25)) / 1.34)
      s <- summary(fit, se = "ker")
      quantiles[[length(quantiles) + 1]] <- list(
        p = p, quantile = unname(coef(fit)), type7 = unname(quantile(x, p)),
        bandwidth = unname(hx), density = mean(dnorm(u / hx) / hx),
        se = unname(s$coefficients[1, 2]))
    }
  }
  out[[length(out) + 1]] <- list(
    name = name, x = I(x), nrd0 = nrd0, sj = sj, sj_default = bw.SJ(x),
    density_sj_bw = density(x, bw = "SJ")$bw,
    at = I(at), density_nrd0 = I(exact(x, at, nrd0)), density_sj = I(exact(x, at, sj)),
    quantiles = quantiles)
}
cat(toJSON(list(r = R.version.string, quantreg = as.character(packageVersion("quantreg")),
                cases = out), auto_unbox = TRUE, digits = I(17)))
