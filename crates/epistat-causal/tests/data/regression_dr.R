# The regression forms of the doubly robust estimator, and g-computation,
# checked against hand-written R.
#
# The data are those of aipw.R, read from aipw.json. The outcome model is
# glm(y ~ a * x1 + x2), the propensity model glm(a ~ x1 + x2, binomial), both
# with the case weights and fitted to glm.control(epsilon = 1e-14). The forms:
# - weighted: the outcome model with the case weights times the inverse
#   probability weights of the estimand;
# - clever: the outcome model with the clever covariates of the estimand added,
#   A / e and (1 - A) / (1 - e) for the ATE, (1 - A) e / (1 - e) for the ATT
#   and A (1 - e) / e for the ATC, set to their values under each treatment for
#   the predictions;
# - gcomputation: the outcome model alone.
# The means are the predictions under each treatment averaged over the target
# with the case weights. The variance is the infinitesimal jackknife of the
# whole procedure (refit both models with case weights, form the means), found
# by central differences of the case weight of each unit with Richardson
# extrapolation (steps h and h / 2), summed within clusters and times G / (G -
# 1) with them. No formula of the Rust code is shared with it. The script also
# records the Lipschitz constants of the means in the coefficients of both
# models (numDeriv) and the condition numbers of their information matrices,
# for the tolerances. The versions are in the file. Numbers are written with
# 17 digits.
# Run: Rscript regression_dr.R > regression_dr.json
suppressMessages({
  library(jsonlite)
  library(numDeriv)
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
fams <- list(binary = binomial(), gaussian = gaussian(), poisson = poisson())
Z <- X
design <- function(at) cbind(1, at, X[, 2], X[, 3], at * X[, 2])
X1 <- design(rep(1, n)); X0 <- design(rep(0, n)); Xo <- design(a)
gctl <- glm.control(epsilon = 1e-14, maxit = 100)
H <- 1e-4

ipw_weight <- function(e, target) switch(target,
  ATE = a / e + (1 - a) / (1 - e),
  ATT = a + (1 - a) * e / (1 - e),
  ATC = a * (1 - e) / e + (1 - a))
# The clever covariates of the estimand as columns, observed and under each
# treatment.
clever <- function(e, target, at) {
  h1 <- if (target == "ATT") NULL else if (target == "ATC") (1 - e) / e else 1 / e
  h0 <- if (target == "ATC") NULL else if (target == "ATT") e / (1 - e) else 1 / (1 - e)
  cbind(if (!is.null(h1)) at * h1, if (!is.null(h0)) (1 - at) * h0)
}
target_of <- function(target) switch(target, ATE = rep(1, n), ATT = a, ATC = 1 - a)

delta <- function(th, V) {
  gr <- c(1 / th[2], -th[1] / th[2]^2)
  list(mean1 = th[1], mean0 = th[2], diff = th[1] - th[2], ratio = th[1] / th[2],
       se_mean1 = sqrt(V[1, 1]), se_mean0 = sqrt(V[2, 2]),
       se_diff = sqrt(V[1, 1] + V[2, 2] - 2 * V[1, 2]),
       se_ratio = sqrt(drop(t(gr) %*% V %*% gr)))
}

scenario <- function(name, form, outcome, target, weighted, clustered) {
  t0 <- proc.time()[3]
  fam <- fams[[outcome]]
  y <- outcomes[[outcome]]
  w <- if (weighted) w_user else rep(1, n)
  D <- target_of(target)
  # The means from the coefficients of both models.
  means_of <- function(gamma, beta, ww) {
    e <- plogis(drop(Z %*% gamma))
    m <- function(Xa, at) {
      Xf <- if (form == "clever") cbind(Xa, clever(e, target, at)) else Xa
      fam$linkinv(drop(Xf %*% beta))
    }
    c(sum(ww * D * m(X1, rep(1, n))) / sum(ww * D), sum(ww * D * m(X0, rep(0, n))) / sum(ww * D))
  }
  fit_all <- function(om) {
    ww <- w * om
    pf <- suppressWarnings(glm.fit(Z, a, weights = ww, family = binomial(), control = gctl))
    e <- plogis(drop(Z %*% pf$coefficients))
    Xf <- if (form == "clever") cbind(Xo, clever(e, target, a)) else Xo
    ow <- if (form == "weighted") ww * ipw_weight(e, target) else ww
    of <- suppressWarnings(glm.fit(Xf, y, weights = ow, family = fam, control = gctl))
    list(gamma = pf$coefficients, beta = of$coefficients, pf = pf, of = of, Xf = Xf, ww = ww)
  }
  procedure <- function(om) {
    f <- fit_all(om)
    means_of(f$gamma, f$beta, f$ww)
  }
  base <- fit_all(rep(1, n))
  th <- means_of(base$gamma, base$beta, w)
  units <- if (clustered) cl else seq_len(n)
  ids <- sort(unique(units))
  fd <- function(g) {
    d <- function(hh) (g(1 + hh) - g(1 - hh)) / (2 * hh)
    d1 <- d(H); d2 <- d(H / 2)
    list(rich = (4 * d2 - d1) / 3, plain = d1)
  }
  ir <- matrix(0, length(ids), 2); ip <- ir
  for (u in seq_along(ids)) {
    mem <- units == ids[u]
    r <- fd(function(x) { om <- rep(1, n); om[mem] <- x; procedure(om) })
    ir[u, ] <- r$rich; ip[u, ] <- r$plain
  }
  gfac <- if (clustered) length(ids) / (length(ids) - 1) else 1
  Vst <- crossprod(ir) * gfac
  Vplain <- crossprod(ip) * gfac
  # The Lipschitz constants of the means as functions of the coefficients of
  # both models.
  k <- length(base$gamma)
  p0 <- c(base$gamma, base$beta)
  jac <- jacobian(function(p) means_of(p[1:k], p[-(1:k)], w), p0)
  lip <- apply(abs(jac) %*% diag(pmax(abs(p0), 1)), 1, sum)
  info_kappa <- function(Xm, wt) {
    g <- crossprod(Xm * sqrt(wt)); s <- sqrt(diag(g))
    kappa(diag(1 / s) %*% g %*% diag(1 / s), exact = TRUE)
  }
  kap <- max(info_kappa(Z, base$pf$weights), info_kappa(base$Xf, base$of$weights))
  cat(name, "done in", proc.time()[3] - t0, "s\n", file = stderr())
  list(name = name, form = form, outcome = outcome, target = target, weighted = weighted,
       clustered = clustered, coefficients = unname(base$beta),
       propensity_coefficients = unname(base$gamma),
       stacked = delta(th, Vst), stacked_plain = delta(th, Vplain),
       n_units = length(ids), lipschitz = lip, kappa = kap)
}

scenarios <- list(
  scenario("weighted_ate_binary", "weighted", "binary", "ATE", FALSE, FALSE),
  scenario("weighted_att_poisson_weighted", "weighted", "poisson", "ATT", TRUE, FALSE),
  scenario("weighted_atc_gaussian_clustered", "weighted", "gaussian", "ATC", FALSE, TRUE),
  scenario("clever_ate_gaussian_clustered", "clever", "gaussian", "ATE", FALSE, TRUE),
  scenario("clever_att_binary", "clever", "binary", "ATT", FALSE, FALSE),
  scenario("clever_atc_binary_weighted", "clever", "binary", "ATC", TRUE, FALSE),
  scenario("gcomputation_ate_poisson_weighted_clustered", "gcomputation", "poisson", "ATE",
           TRUE, TRUE)
)

out <- list(
  versions = list(r = R.version.string, numDeriv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  scenarios = scenarios)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
