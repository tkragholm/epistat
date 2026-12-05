# Natural effects by weighting, written out in R.
#
# Each scenario fits the propensity model glm(t ~ x + g, binomial), with t
# the indicator of the exposed level, and either the mediator model
# glm(m ~ a + x + g) (the ratio of mediator probabilities, a normal density
# with variance sum w r^2 / sum w for a linear mediator) or the model of the
# exposure given the mediator glm(t ~ m + x + g, binomial). The nested means
# y(e, m) are the Hajek means of the module documentation, and the
# controlled direct effect of a binary mediator the Hajek means among
# M = m_cde.
#
# The variance stacks the score equations of the models, sum w (r^2 - s2)
# = 0 for the residual variance and the estimating equations of the means,
# as functions of all parameters: V = A^-1 B A^-T with A the Jacobian of the
# summed equations by numDeriv and B the sum of the outer products of each
# person's equations, or of each cluster's sums times G / (G - 1). The
# variances found with Jacobian steps 1e-4 and 1e-3 are both written, for
# the tolerance, with the largest condition number of the information
# matrices and, for each estimate, the sum over the model parameters of
# |d estimate / d phi_j| max(|phi_j|, 1), the derivative from the implicit
# function theorem on A.
#
# The fits run on to glm.control(epsilon = 1e-14), at the root of the score
# equations. The versions are in the file. Numbers are written with 17
# digits.
# Run: Rscript mediation_weighting.R > mediation_weighting.json
suppressMessages({
  library(jsonlite)
  library(numDeriv)
})
set.seed(20261206)
n <- 500
x <- round(rnorm(n), 3)
g <- rbinom(n, 1, 0.4)
a <- rbinom(n, 1, plogis(0.3 * x - 0.2 * g))
ml <- round(0.6 * a + 0.4 * x - 0.3 * g + rnorm(n), 4)
mb <- rbinom(n, 1, plogis(-0.4 + 0.9 * a + 0.4 * x - 0.3 * g))
yl <- function(m) round(0.5 + 0.4 * a + 0.7 * m + 0.3 * a * m + 0.5 * x - 0.2 * g + rnorm(n), 4)
yb <- function(m) rbinom(n, 1, plogis(-1 + 0.4 * a + 0.5 * m + 0.3 * a * m + 0.4 * x - 0.2 * g))
w <- round(runif(n, 0.5, 2), 3)
cl <- (seq_len(n) - 1) %% 50
tight <- glm.control(epsilon = 1e-14, maxit = 100)
names_out <- c("y11", "y10", "y01", "y00", "cde", "pnde", "tnie", "tnde", "pnie", "te", "pm")

meat <- function(P, cluster) {
  if (is.null(cluster)) return(crossprod(P))
  s <- rowsum(P, cluster)
  G <- nrow(s)
  G / (G - 1) * crossprod(s)
}

scenario <- function(name, y, m, form, mreg, a1 = 1, a0 = 0, m_cde = 0, weights = NULL,
                     cluster = NULL) {
  ww <- if (is.null(weights)) rep(1, n) else weights
  t <- as.numeric(a == a1)
  Z <- cbind(1, x, g)
  ratio <- form == "ratio"
  binary <- ratio && mreg == "logistic"
  linear <- ratio && mreg == "linear"
  fe <- suppressWarnings(glm(t ~ x + g, family = binomial, weights = ww, control = tight))
  if (ratio) {
    X <- cbind(1, a, x, g)
    fam <- if (linear) gaussian() else binomial()
    f2 <- suppressWarnings(glm(m ~ a + x + g, family = fam, weights = ww, control = tight))
  } else {
    X <- cbind(1, m, x, g)
    f2 <- suppressWarnings(glm(t ~ m + x + g, family = binomial, weights = ww, control = tight))
  }
  pe <- ncol(Z)
  p2 <- ncol(X)
  s2 <- if (linear) sum(ww * residuals(f2, "response")^2) / sum(ww) else NULL
  phi <- c(coef(fe), coef(f2), s2)
  d <- length(phi)
  lvl <- function(l) if (l == 1) a1 else a0
  # The weights of the mean with the exposure at e and the mediator as under
  # mm, from the parameters.
  weight <- function(par, e, mm) {
    ep <- plogis(drop(Z %*% par[1:pe]))
    b <- par[pe + seq_len(p2)]
    pz <- function(l, p) if (l == 1) p else 1 - p
    if (ratio) {
      eta <- function(l) drop(cbind(1, lvl(l), x, g) %*% b)
      dens <- if (linear) {
        s <- par[d]
        function(l) exp(-(m - eta(l))^2 / (2 * s))
      } else function(l) { p <- plogis(eta(l)); ifelse(m == 1, p, 1 - p) }
      (t == e) * dens(mm) / dens(e) / pz(e, ep)
    } else {
      q <- plogis(drop(X %*% b))
      (t == e) * pz(mm, q) / pz(e, q) / pz(mm, ep)
    }
  }
  cde_weight <- function(par, e) {
    ep <- plogis(drop(Z %*% par[1:pe]))
    p <- plogis(drop(cbind(1, lvl(e), x, g) %*% par[pe + seq_len(p2)]))
    pz <- function(l, p) if (l == 1) p else 1 - p
    (t == e) * (m == m_cde) / (pz(e, ep) * pz(m_cde, p))
  }
  cells <- list(c(1, 1), c(1, 0), c(0, 1), c(0, 0))
  # Each person's estimating equations, n x k.
  equations <- function(par) {
    ep <- plogis(drop(Z %*% par[1:pe]))
    b <- par[pe + seq_len(p2)]
    mu2 <- drop(X %*% b)
    if (ratio && !linear) mu2 <- plogis(mu2)
    if (!ratio) mu2 <- plogis(mu2)
    resp2 <- if (ratio) m else t
    U <- cbind(ww * (t - ep) * Z, ww * (resp2 - mu2) * X)
    if (linear) U <- cbind(U, ww * ((m - mu2)^2 - par[d]))
    th <- par[d + seq_along(cells)]
    for (k in seq_along(cells)) {
      W <- weight(par, cells[[k]][1], cells[[k]][2])
      U <- cbind(U, ww * W * (y - th[k]))
    }
    if (binary) {
      for (e in c(1, 0)) {
        W <- cde_weight(par, e)
        U <- cbind(U, ww * W * (y - par[d + 4 + (2 - e)]))
      }
    }
    U
  }
  hajek <- function(W) sum(ww * W * y) / sum(ww * W)
  theta <- sapply(cells, function(cc) hajek(weight(phi, cc[1], cc[2])))
  if (binary) theta <- c(theta, hajek(cde_weight(phi, 1)), hajek(cde_weight(phi, 0)))
  par <- c(phi, theta)
  stopifnot(max(abs(colSums(equations(par)))) < 1e-8)
  B <- meat(equations(par), cluster)
  vcov_at <- function(step) {
    A <- jacobian(function(p) colSums(equations(p)), par, method.args = list(d = step, r = 6))
    Ai <- solve(A)
    list(v = Ai %*% B %*% t(Ai), A = A)
  }
  # The estimates as combinations of the means.
  k <- length(par)
  L <- matrix(0, 10, k)
  at <- function(j) d + j
  L[1, at(1)] <- 1; L[2, at(2)] <- 1; L[3, at(3)] <- 1; L[4, at(4)] <- 1
  if (binary) { L[5, at(5)] <- 1; L[5, at(6)] <- -1 }
  L[6, c(at(2), at(4))] <- c(1, -1)
  L[7, c(at(1), at(2))] <- c(1, -1)
  L[8, c(at(1), at(3))] <- c(1, -1)
  L[9, c(at(3), at(4))] <- c(1, -1)
  L[10, c(at(1), at(4))] <- c(1, -1)
  est <- drop(L %*% par)
  pm <- est[7] / est[10]
  grad_pm <- (L[7, ] - pm * L[10, ]) / est[10]
  ses <- function(v) {
    s <- sqrt(c(diag(L %*% v %*% t(L)), drop(t(grad_pm) %*% v %*% grad_pm)))
    if (!binary) s[5] <- NA
    s
  }
  v1 <- vcov_at(1e-4)
  v2 <- vcov_at(1e-3)
  # d theta / d phi from A: the means' rows of -A_tt^-1 A_tphi.
  A <- v1$A
  tt <- (d + 1):k
  dtheta <- -solve(A[tt, tt], A[tt, 1:d, drop = FALSE])
  lip_theta <- rowSums(abs(dtheta) * matrix(pmax(abs(phi), 1), length(tt), d, byrow = TRUE))
  lip <- abs(L[, tt]) %*% lip_theta
  lip <- c(lip, sum(abs(grad_pm[tt]) * lip_theta))
  info <- function(fit) {
    Xm <- model.matrix(fit)
    v <- if (fit$family$family == "binomial") fitted(fit) * (1 - fitted(fit)) else 1
    kappa(crossprod(Xm * sqrt(ww * v)), exact = TRUE)
  }
  estimates <- c(est, pm)
  if (!binary) estimates[5] <- NA
  list(name = name, y = y, m = m, form = form, mreg = mreg, a1 = a1, a0 = a0,
       m_cde = m_cde, weights = weights, cluster = cluster,
       est = unname(estimates), se = unname(ses(v1$v)), se_alt = unname(ses(v2$v)),
       propensity_coef = unname(coef(fe)), second_coef = unname(coef(f2)),
       residual_variance = s2, kappa = max(info(fe), info(f2)),
       lipschitz = unname(drop(lip)))
}

scenarios <- list(
  scenario("ratio linear mediator", yb(ml), ml, "ratio", "linear"),
  scenario("ratio binary mediator", yl(mb), mb, "ratio", "logistic", m_cde = 1),
  scenario("exposure models", yb(ml), ml, "exposure", "linear"),
  scenario("ratio binary weighted clustered", yb(mb), mb, "ratio", "logistic",
           weights = w, cluster = cl),
  scenario("exposure models weighted clustered", yl(ml), ml, "exposure", "linear",
           weights = w, cluster = cl),
  scenario("levels swapped", yl(ml), ml, "ratio", "linear", a1 = 0, a0 = 1))

out <- list(
  versions = list(r = R.version.string,
                  numDeriv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  x = x, g = g, a = a, scenarios = scenarios)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null",
           matrix = "rowmajor"))
