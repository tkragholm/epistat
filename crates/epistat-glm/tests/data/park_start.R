# The modified Park test on squared residuals whose spread makes R's default
# start, the log of the response, diverge, and the same fit from the fit
# without log(mu): intercept log of the weighted mean squared residual, power
# 0. The seed is the first from 1 at which the default start fails for the
# unweighted data.
# Run: Rscript park_start.R > park_start.json
suppressMessages(library(jsonlite))
n <- 60
fails <- function(r2, mu, w) {
  inherits(tryCatch(
    suppressWarnings(glm(r2 ~ log(mu), family = Gamma(link = "log"), weights = w)),
    error = function(e) e), "error")
}
seed <- 0
repeat {
  seed <- seed + 1
  set.seed(seed)
  mu <- exp(rnorm(n, 1, 1))
  y <- mu + rnorm(n, 0, sqrt(mu))
  weights <- runif(n, 0.5, 2)
  if (fails((y - mu)^2, mu, rep(1, n))) break
}
r2 <- (y - mu)^2
cases <- list()
for (weighted in c(FALSE, TRUE)) {
  w <- if (weighted) weights else rep(1, n)
  start <- c(log(sum(w * r2) / sum(w)), 0)
  tight <- glm(r2 ~ log(mu), family = Gamma(link = "log"), weights = w,
               start = start, control = glm.control(epsilon = 1e-14, maxit = 200))
  cases[[length(cases) + 1]] <- list(
    weighted = weighted,
    default_start_fails = fails(r2, mu, w),
    tight_coefficients = unname(coef(tight)),
    tight_se = unname(coef(summary(tight))[, "Std. Error"]))
}
cat(toJSON(list(seed = seed, y = y, fitted = mu, weights = weights, cases = cases),
           digits = NA, auto_unbox = TRUE))
