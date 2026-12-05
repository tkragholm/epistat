# G-computation for a treatment given once, checked against stdReg::stdGlm and
# riskRegression::ate(estimator = "GFORMULA").
#
# The data are those of aipw.R, read from aipw.json: the design (intercept, x1,
# x2), the treatment, the binary, Gaussian and Poisson outcomes, the case
# weights and the clusters. Every scenario fits glm(y ~ a * x1 + x2) and
# standardises its predictions under a = 1 and a = 0 over everyone, the treated
# (subsetnew = a == 1) or the controls (subsetnew = a == 0). It records:
# - stdGlm's means and covariance, and the difference, the ratio and their
#   standard errors by the delta method on that covariance;
# The fits run on to glm.control(epsilon = 1e-14), at the root of the score
# equations, where the stacked variance holds, as the crate's fits do.
# - the condition number of the scaled information of the fit and the Lipschitz
#   constants L = sum_j |d theta / d beta_j| max(|beta_j|, 1) of the means, from
#   the gradient written out here, for the tolerances;
# - the largest relative difference between the working weights of the last
#   iteration, which the crate's scores and sandwich::estfun take, and those at
#   the estimate, which stdGlm's response residuals take.
# riskRegression::ate(estimator = "GFORMULA") is run for the binary outcome, ATE,
# unweighted. The versions are in the file. Numbers are written with 17 digits.
# Run: Rscript gcomputation.R > gcomputation.json
suppressMessages({
  library(jsonlite)
  library(stdReg)
  library(riskRegression)
})
ref <- fromJSON("aipw.json")
X <- ref$x
a <- ref$treatment
n <- length(a)
sc <- ref$scenarios
outcomes <- list(binary = sc$y[[which(sc$outcome == "binary")[1]]],
                 gaussian = sc$y[[which(sc$outcome == "gaussian")[1]]],
                 poisson = sc$y[[which(sc$outcome == "poisson")[1]]])
w_user <- sc$weights[[which(sc$weighted)[1]]]
cl <- sc$cluster[[which(!sapply(sc$cluster, is.null))[1]]]
tight <- glm.control(epsilon = 1e-14, maxit = 100)
fams <- list(binary = binomial(), gaussian = gaussian(), poisson = poisson())
dat <- data.frame(a = a, x1 = X[, 2], x2 = X[, 3], cl = cl, w = w_user)
form <- ~ a * x1 + x2

delta <- function(th, V) {
  # th = (mean1, mean0), V their covariance
  gr <- c(1 / th[2], -th[1] / th[2]^2)
  list(mean1 = th[1], mean0 = th[2], diff = th[1] - th[2], ratio = th[1] / th[2],
       se_mean1 = sqrt(V[1, 1]), se_mean0 = sqrt(V[2, 2]),
       se_diff = sqrt(V[1, 1] + V[2, 2] - 2 * V[1, 2]),
       se_ratio = sqrt(drop(t(gr) %*% V %*% gr)))
}

scenario <- function(name, outcome, target, weighted, clustered) {
  dd <- dat
  dd$y <- outcomes[[outcome]]
  fam <- fams[[outcome]]
  ww <- if (weighted) w_user else rep(1, n)
  dd$ww <- ww
  fit <- if (weighted) {
    suppressWarnings(glm(update(form, y ~ .), data = dd, family = fam, weights = ww,
                         control = tight))
  } else {
    glm(update(form, y ~ .), data = dd, family = fam, control = tight)
  }
  sub <- switch(target, ATE = rep(TRUE, n), ATT = a == 1, ATC = a == 0)
  args <- list(fit = fit, data = dd, X = "a", x = c(1, 0))
  if (clustered) args$clusterid <- "cl"
  if (target != "ATE") args$subsetnew <- sub
  st <- do.call(stdGlm, args)
  th <- unname(st$est)
  V <- unname(st$vcov)
  # The tolerances: the gradient of each mean in the coefficients, and the
  # condition number of the information on scaled columns.
  b <- unname(coef(fit))
  d1 <- dd; d1$a <- 1; d0 <- dd; d0$a <- 0
  X1 <- model.matrix(form, d1); X0 <- model.matrix(form, d0)
  D <- ww * sub
  grad <- function(Xa) {
    m <- fam$linkinv(drop(Xa %*% b))
    colSums(D * fam$mu.eta(drop(Xa %*% b)) * Xa) / sum(D)
  }
  lip <- sapply(list(X1, X0), function(Xa) sum(abs(grad(Xa)) * pmax(abs(b), 1)))
  Xo <- model.matrix(fit)
  g <- crossprod(Xo * sqrt(fit$weights)); s <- sqrt(diag(g))
  kap <- kappa(diag(1 / s) %*% g %*% diag(1 / s), exact = TRUE)
  mu <- fitted(fit)
  at_estimate <- ww * fam$mu.eta(fam$linkfun(mu))^2 / fam$variance(mu)
  shift <- max(abs(fit$weights - at_estimate) / at_estimate)
  list(name = name, outcome = outcome, target = target, weighted = weighted,
       clustered = clustered, coefficients = b, stdglm = delta(th, V),
       lipschitz = lip, kappa = kap, weight_shift = shift, n_clusters = if (clustered) length(unique(cl)) else n)
}

scenarios <- list(
  scenario("binary_ate", "binary", "ATE", FALSE, FALSE),
  scenario("binary_att", "binary", "ATT", FALSE, FALSE),
  scenario("gaussian_ate_clustered", "gaussian", "ATE", FALSE, TRUE),
  scenario("poisson_atc_weighted", "poisson", "ATC", TRUE, FALSE)
)

# riskRegression::ate with the same outcome model, binary, ATE, unweighted.
dd <- data.frame(y = outcomes$binary, a = factor(a), x1 = X[, 2], x2 = X[, 3])
fo <- glm(y ~ a * x1 + x2, data = dd, family = binomial, control = tight)
r <- ate(fo, treatment = "a", data = dd, estimator = "GFORMULA", se = TRUE,
         verbose = FALSE, times = NA)
rr <- list(mean0 = r$meanRisk$estimate[1], mean1 = r$meanRisk$estimate[2],
           se_mean0 = r$meanRisk$se[1], se_mean1 = r$meanRisk$se[2],
           diff = r$diffRisk$estimate, se_diff = r$diffRisk$se,
           ratio = r$ratioRisk$estimate, se_ratio = r$ratioRisk$se)

out <- list(
  versions = list(r = R.version.string, stdReg = as.character(packageVersion("stdReg")),
                  riskRegression = as.character(packageVersion("riskRegression")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  scenarios = scenarios, riskregression = rr)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
