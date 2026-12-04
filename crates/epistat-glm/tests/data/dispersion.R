# Reference values for epistat_glm::overdispersion: AER::dispersiontest with
# each trafo and each alternative, on overdispersed and equidispersed counts,
# with an offset and with prior weights.
# Run: Rscript dispersion.R > dispersion.json
suppressMessages({
  library(AER)
  library(jsonlite)
})
set.seed(20261206)
n <- 300
x1 <- rnorm(n)
x2 <- rbinom(n, 1, 0.5)
expo <- runif(n, 0.5, 2)
w <- sample(1:3, n, replace = TRUE)
mu <- expo * exp(0.5 + 0.4 * x1 - 0.3 * x2)
y_over <- rnbinom(n, mu = mu, size = 1.5)
y_equi <- rpois(n, mu)

one <- function(name, y, weights = NULL, offset = NULL) {
  fit <- glm(y ~ x1 + x2, family = poisson, weights = weights, offset = offset,
             control = glm.control(epsilon = 1e-12, maxit = 100))
  tests <- list()
  for (trafo in list(NULL, 1, 2)) {
    for (alt in c("greater", "two.sided", "less")) {
      d <- dispersiontest(fit, trafo = trafo, alternative = alt)
      tests[[length(tests) + 1]] <- list(trafo = if (is.null(trafo)) 0 else trafo,
        alternative = alt, statistic = unname(d$statistic), p = d$p.value,
        estimate = unname(d$estimate))
    }
  }
  list(name = name, x = unname(model.matrix(fit)), y = y, weights = weights,
       offset = offset, tests = tests)
}

cases <- list(
  one("over_offset", y_over, offset = log(expo)),
  one("equi_offset", y_equi, offset = log(expo)),
  one("over_weights", y_over, weights = w)
)

cat(toJSON(list(r = R.version.string, aer = as.character(packageVersion("AER")), cases = cases),
           digits = NA, auto_unbox = TRUE, null = "null", na = "null"))
