# Reference values for epistat_glm::logbinomial: the log-binomial model of a
# risk ratio, glm(family = binomial(link = "log")) at an interior maximum and
# logbin::logbin at a maximum on the boundary of the parameter space.
# Run: Rscript logbinomial.R > logbinomial.json
suppressMessages({
  library(logbin)
  library(jsonlite)
})
set.seed(20261204)

loglik <- function(x, y, w, beta) {
  eta <- drop(x %*% beta)
  sum(w * ifelse(y == 1, eta, log(-expm1(eta))))
}

# Interior: risks well below 1, a binary exposure, a continuous covariate, a
# three-level factor and frequency weights.
n <- 600
x1 <- rbinom(n, 1, 0.4)
x2 <- rnorm(n)
f <- sample(0:2, n, replace = TRUE)
x <- cbind(1, x1, x2, f == 1, f == 2) * 1
p <- exp(-1.6 + 0.4 * x1 + 0.2 * x2 + 0.25 * (f == 1) - 0.1 * (f == 2))
y <- rbinom(n, 1, pmin(p, 1))
w <- sample(1:3, n, replace = TRUE)
interior <- function(weights) {
  ww <- if (is.null(weights)) rep(1, n) else weights
  fit <- glm(y ~ x - 1, family = binomial(link = "log"), weights = weights,
             start = c(-1.5, 0, 0, 0, 0), control = glm.control(epsilon = 1e-14, maxit = 200))
  list(x = unname(x), y = y, weights = weights, coef = unname(coef(fit)),
       se = unname(sqrt(diag(vcov(fit)))), loglik = loglik(x, y, ww, coef(fit)),
       max_fitted = max(fitted(fit)), boundary = FALSE)
}

# Boundary: a high baseline risk that rises with age to 1, so that the
# maximum has fitted probabilities equal to 1.
m <- 300
age <- runif(m, 0, 1)
exposed <- rbinom(m, 1, 0.5)
xb <- cbind(1, exposed, age)
pb <- exp(-0.9 + 0.3 * exposed + 1.0 * age)
yb <- rbinom(m, 1, pmin(pb, 1))
yb[age > 0.85] <- 1
db <- data.frame(yb, exposed, age)
# The adaptive barrier ("ab", constrOptim) reaches the boundary maximum; the
# EM-type "cem" stops at a lower likelihood with no risk equal to 1, and is
# recorded to show that.
boundary_fit <- function(method) {
  fit <- logbin(yb ~ exposed + age, data = db, method = method,
                control = logbin.control(epsilon = 1e-14, maxit = 1e6, bound.tol = 1e-8))
  eta <- drop(xb %*% coef(fit))
  list(method = method, coef = unname(coef(fit)),
       loglik = loglik(xb, yb, rep(1, m), coef(fit)), max_eta = max(eta),
       n_active = sum(eta > -1e-6))
}
ab <- boundary_fit("ab")
boundary <- list(x = unname(xb), y = yb, weights = NULL, coef = ab$coef, se = NULL,
                 loglik = ab$loglik, max_fitted = exp(ab$max_eta), boundary = TRUE,
                 n_active = ab$n_active, cem = boundary_fit("cem"))

cat(toJSON(list(r = R.version.string, logbin = as.character(packageVersion("logbin")),
                cases = list(interior(NULL), interior(w), boundary)),
           digits = NA, auto_unbox = TRUE, null = "null"))
