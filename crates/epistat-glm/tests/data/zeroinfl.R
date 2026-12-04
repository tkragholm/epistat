# Reference values for epistat_glm::zeroinfl: pscl::hurdle and pscl::zeroinfl
# with Poisson and negative binomial counts and a logit zero part.
# Run: Rscript zeroinfl.R > zeroinfl.json
suppressMessages({
  library(pscl)
  library(jsonlite)
})
set.seed(20261204)

n <- 500
x1 <- rbinom(n, 1, 0.45)
x2 <- rnorm(n)
z1 <- rnorm(n)
off <- log(runif(n, 0.5, 2))
X <- cbind(1, x1, x2)
Z <- cbind(1, z1, x1)
mu <- exp(drop(X %*% c(0.3, 0.5, -0.4)) + off)
pi0 <- plogis(drop(Z %*% c(-0.8, 0.9, -0.5)))
structural <- runif(n) < pi0
y_pois <- ifelse(structural, 0, rpois(n, mu))
y_nb <- ifelse(structural, 0, rnbinom(n, mu = mu, size = 1.3))
w <- sample(1:3, n, replace = TRUE)

d <- data.frame(x1, x2, z1, off)
# New rows as pscl reads them: the count part from (1, x1, x2) and the zero
# part from (1, z1, x1).
new_off <- c(0, 0.3, -0.2)
nd <- data.frame(x1 = c(0, 1, 0), x2 = c(0, -1, 1.5), z1 = c(0, -1, 2), off = new_off)
new_x <- cbind(1, nd$x1, nd$x2)
new_z <- cbind(1, nd$z1, nd$x1)

run <- function(model, dist, y, weights = NULL) {
  d$y <- y
  ctrl <- if (model == "hurdle") hurdle.control(reltol = 1e-14, maxit = 50000)
          else zeroinfl.control(reltol = 1e-14, maxit = 50000)
  f <- y ~ x1 + x2 + offset(off) | z1 + x1
  fit <- if (model == "hurdle") {
    hurdle(f, data = d, dist = dist, zero.dist = "binomial", weights = weights,
           control = ctrl)
  } else {
    zeroinfl(f, data = d, dist = dist, weights = weights, control = ctrl)
  }
  pr <- list(
    response = unname(predict(fit, newdata = nd, type = "response")),
    count = unname(predict(fit, newdata = nd, type = "count")),
    zero = unname(predict(fit, newdata = nd, type = "zero")),
    prob0 = unname(predict(fit, newdata = nd, type = "prob", at = 0:1)[, 1]))
  list(model = model, dist = dist, y = y, weights = weights,
       count = unname(fit$coefficients$count), zero = unname(fit$coefficients$zero),
       se = unname(sqrt(diag(vcov(fit)))),
       theta = if (dist == "negbin") unname(fit$theta) else NULL,
       se_log_theta = if (dist == "negbin") unname(fit$SE.logtheta) else NULL,
       loglik = as.numeric(logLik(fit)), df = attr(logLik(fit), "df"),
       aic = AIC(fit), bic = BIC(fit),
       fitted = unname(fitted(fit))[1:10],
       predict = pr, converged = fit$converged)
}

cases <- list(
  run("hurdle", "poisson", y_pois),
  run("hurdle", "negbin", y_nb, w),
  run("zeroinfl", "poisson", y_pois, w),
  run("zeroinfl", "negbin", y_nb))

cat(toJSON(list(r = R.version.string, pscl = as.character(packageVersion("pscl")),
                x = unname(X), z = unname(Z), offset = off,
                new_x = unname(new_x), new_z = unname(new_z), new_offset = new_off,
                cases = cases),
           digits = NA, auto_unbox = TRUE, null = "null"))
