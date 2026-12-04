# Reference values for epistat_glm::quantreg: quantreg::rq with the
# Barrodale-Roberts simplex ("br") and the Frisch-Newton interior point
# ("fn"), and the standard errors of summary.rq with se = "iid", "nid" and
# "ker".
# Run: Rscript quantreg.R > quantreg.json
suppressMessages({
  library(quantreg)
  library(jsonlite)
})
set.seed(20261204)

rho <- function(u, tau) u * (tau - (u < 0))

run <- function(name, x, y, taus, weights = NULL) {
  fits <- lapply(taus, function(tau) {
    d <- data.frame(y = y, x)
    br <- if (is.null(weights)) rq.fit(x, y, tau = tau, method = "br")
          else rq(y ~ x - 1, tau = tau, weights = weights, method = "br")
    fn <- if (is.null(weights)) rq.fit(x, y, tau = tau, method = "fn")
          else rq(y ~ x - 1, tau = tau, weights = weights, method = "fn")
    w <- if (is.null(weights)) rep(1, length(y)) else weights
    obj <- function(b) sum(w * rho(y - drop(x %*% b), tau))
    model <- rq(y ~ x - 1, tau = tau, weights = weights, method = "br")
    se <- function(kind) unname(summary(model, se = kind)$coefficients[, 2])
    list(tau = tau, br = unname(coef(br)), fn = unname(coef(fn)),
         objective = obj(coef(br)), objective_fn = obj(coef(fn)),
         se_iid = se("iid"), se_nid = se("nid"), se_ker = se("ker"))
  })
  list(name = name, x = unname(x), y = y, weights = weights, fits = fits)
}

data(engel)
engel_x <- cbind(1, engel$income)

n <- 2000
x1 <- runif(n, 0, 4)
x2 <- rbinom(n, 1, 0.4)
y <- 1 + 0.5 * x1 - 0.3 * x2 + (0.5 + 0.4 * x1) * rnorm(n)
sim_x <- cbind(1, x1, x2)
w <- sample(1:3, n, replace = TRUE)

# Ties: an integer covariate with few values and a rounded outcome.
m <- 400
xt <- sample(0:5, m, replace = TRUE)
yt <- round(2 + 0.7 * xt + rexp(m), 1)
tie_x <- cbind(1, xt)

# Degenerate: the medians of two groups of even size, each a whole interval
# of solutions.
deg_x <- cbind(1, c(0, 0, 0, 0, 1, 1))
deg_y <- c(1, 3, 5, 7, 2, 4)

cases <- list(
  run("engel", engel_x, engel$foodexp, c(0.1, 0.5, 0.9)),
  run("heteroskedastic", sim_x, y, c(0.1, 0.5, 0.9)),
  run("weighted", sim_x, y, c(0.25, 0.75), w),
  run("ties", tie_x, yt, c(0.5, 0.8)))
deg <- lapply(c(0.5), function(tau) {
  br <- rq.fit(deg_x, deg_y, tau = tau, method = "br")
  list(tau = tau, br = unname(coef(br)),
       objective = sum(rho(deg_y - drop(deg_x %*% coef(br)), tau)))
})

cat(toJSON(list(r = R.version.string, quantreg = as.character(packageVersion("quantreg")),
                cases = cases,
                degenerate = list(x = unname(deg_x), y = deg_y, fits = deg)),
           digits = NA, auto_unbox = TRUE, null = "null"))
