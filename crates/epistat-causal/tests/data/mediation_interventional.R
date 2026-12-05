# Interventional effects with an exposure-induced confounder, written out
# in R by g-computation.
#
# Each scenario fits the confounder model glm(l ~ a + x + g), the mediator
# model glm(m ~ a + l + x + g) and the outcome model glm(y ~ a + m + a:m + l
# + x + g), each logistic for a variable of 0 and 1 or normal linear with
# variance sum w r^2 / sum w. For each person the mean of y(a, a') =
# E[Y(a, G(a'))] is the sum over the values of every binary variable and
# the product Gauss-Hermite rule of K = 32 nodes (statmod) over every
# normal one: over l' ~ L | a', m ~ M | a', l' and l ~ L | a, with no
# shortcut through a variable's mean; a binary mediator's sum is taken
# outside the integral over l', on which Q does not depend. Where the confounder and the mediator
# are both normal and the outcome logistic, the mediator is integrated over
# its normal distribution marginal over l' instead, and the product rule is
# checked against it here. For a linear outcome the rule has 4 nodes, exact
# for its mean, which is linear in l and m. The controlled direct effect is
# the mean of Q(a, m*) - Q(a*, m*). The rule's error is checked against
# K = 60.
#
# The variance stacks the score equations of the models, sum w (r^2 - s2)
# = 0 for each residual variance and sum w (y_i(phi) - y) = 0 for each mean:
# V = A^-1 B A^-T with A the Jacobian of the summed equations by numDeriv
# and B the sum of the outer products of each person's equations, or of each
# cluster's sums times G / (G - 1). The variances at Jacobian steps 1e-4 and
# 1e-3 are both written, for the tolerance, with the largest condition
# number of the information matrices and, for each estimate, the sum over
# the model parameters of |d estimate / d phi_j| max(|phi_j|, 1).
#
# The fits run on to glm.control(epsilon = 1e-14). The versions are in the
# file. Numbers are written with 17 digits.
# Run: Rscript mediation_interventional.R > mediation_interventional.json
suppressMessages({
  library(jsonlite)
  library(numDeriv)
  library(statmod)
})
set.seed(20261207)
n <- 400
x <- round(rnorm(n), 3)
g <- rbinom(n, 1, 0.4)
a <- rbinom(n, 1, plogis(0.3 * x - 0.2 * g))
ac <- round(0.5 * x + rnorm(n), 3)
make <- function(a) {
  lb <- rbinom(n, 1, plogis(-0.5 + 0.8 * a + 0.3 * x))
  ll <- round(0.2 + 0.7 * a + 0.3 * x + rnorm(n), 4)
  list(lb = lb, ll = ll,
       mb = function(l) rbinom(n, 1, plogis(-0.3 + 0.9 * a + 0.6 * l + 0.4 * x - 0.3 * g)),
       ml = function(l) round(0.6 * a + 0.5 * l + 0.4 * x - 0.3 * g + rnorm(n), 4),
       yb = function(m, l) rbinom(n, 1, plogis(-1 + 0.4 * a + 0.5 * m + 0.3 * a * m + 0.5 * l + 0.4 * x)),
       yl = function(m, l) round(0.5 + 0.4 * a + 0.7 * m + 0.3 * a * m + 0.6 * l + 0.5 * x + rnorm(n), 4))
}
w <- round(runif(n, 0.5, 2), 3)
cl <- (seq_len(n) - 1) %% 40
tight <- glm.control(epsilon = 1e-14, maxit = 100)
names_out <- c("y11", "y10", "y01", "y00", "cde", "pnde", "tnie", "tnde", "pnie", "te", "pm")

meat <- function(P, cluster) {
  if (is.null(cluster)) return(crossprod(P))
  s <- rowsum(P, cluster)
  G <- nrow(s)
  G / (G - 1) * crossprod(s)
}

rules <- list()
rule <- function(K) {
  key <- as.character(K)
  if (is.null(rules[[key]])) rules[[key]] <<- gauss.quad.prob(K, dist = "normal")
  rules[[key]]
}

scenario <- function(name, avar, l, m, y, lreg, mreg, yreg, interaction = TRUE, a1 = 1,
                     a0 = 0, m_cde = 0, weights = NULL, cluster = NULL) {
  ww <- if (is.null(weights)) rep(1, n) else weights
  fam <- function(r) if (r == "linear") gaussian() else binomial()
  fl <- suppressWarnings(glm(l ~ avar + x + g, family = fam(lreg), weights = ww, control = tight))
  fm <- suppressWarnings(glm(m ~ avar + l + x + g, family = fam(mreg), weights = ww, control = tight))
  XY <- if (interaction) cbind(1, avar, m, avar * m, l, x, g) else cbind(1, avar, m, l, x, g)
  fy <- suppressWarnings(glm.fit(XY, y, family = fam(yreg), weights = ww, control = tight))
  s2 <- function(f, v) sum(ww * (v - f$fitted.values)^2) / sum(ww)
  py <- ncol(XY)
  lin <- c(lreg, mreg, yreg) == "linear"
  phi <- c(coef(fl), if (lin[1]) s2(fl, l), coef(fm), if (lin[2]) s2(fm, m), fy$coefficients)
  il <- 1:4; isl <- if (lin[1]) 5 else NULL
  im <- max(il, isl) + 1:5; ism <- if (lin[2]) max(im) + 1 else NULL
  iy <- max(im, ism) + seq_len(py)
  d <- length(phi)
  # The expectation of f over a variable: two values, or the rule around
  # the mean with standard deviation s.
  # With vectorised, f takes a matrix of a column per node at once.
  over <- function(binary, eta, s, f, K, vectorised = FALSE) {
    if (binary) { p <- plogis(eta); return(p * f(1) + (1 - p) * f(0)) }
    r <- rule(K)
    if (vectorised) {
      E <- eta + s * matrix(r$nodes, length(eta), K, byrow = TRUE)
      return(drop(f(E) %*% r$weights))
    }
    total <- 0
    for (k in seq_along(r$nodes)) total <- total + r$weights[k] * f(eta + s * r$nodes[k])
    total
  }
  person <- function(par, K, composed = TRUE) {
    # A rule of 4 nodes is exact for the mean of a linear outcome.
    if (lin[3]) K <- 4
    bl <- par[il]; bm <- par[im]; by <- par[iy]
    sl <- if (lin[1]) sqrt(par[isl]) else NA
    sm <- if (lin[2]) sqrt(par[ism]) else NA
    eta_l <- function(av) bl[1] + bl[2] * av + bl[3] * x + bl[4] * g
    eta_m <- function(av, lv) bm[1] + bm[2] * av + bm[3] * lv + bm[4] * x + bm[5] * g
    mu_y <- function(av, mv, lv) {
      e <- if (interaction) by[1] + by[2] * av + by[3] * mv + by[4] * av * mv + by[5] * lv +
        by[6] * x + by[7] * g else by[1] + by[2] * av + by[3] * mv + by[4] * lv + by[5] * x +
        by[6] * g
      if (lin[3]) e else plogis(e)
    }
    Q <- function(av, mv) over(!lin[1], eta_l(av), sl, function(lv) mu_y(av, mv, lv), K)
    nested <- function(av, a2) {
      if (composed && all(lin[1:2]) && !lin[3]) {
        mean <- eta_m(a2, eta_l(a2))
        s <- sqrt(sm^2 + bm[3]^2 * sl^2)
        return(over(FALSE, mean, s, function(mv) Q(av, mv), K, vectorised = TRUE))
      }
      if (!lin[2]) {
        # Q(av, m) does not depend on l', so the sum over m is taken out.
        p <- over(!lin[1], eta_l(a2), sl, function(lp) plogis(eta_m(a2, lp)), K,
                  vectorised = TRUE)
        return(p * Q(av, 1) + (1 - p) * Q(av, 0))
      }
      over(!lin[1], eta_l(a2), sl, function(lp) {
        over(FALSE, eta_m(a2, lp), sm, function(mv) Q(av, mv), K, vectorised = TRUE)
      }, K)
    }
    cbind(nested(a1, a1), nested(a1, a0), nested(a0, a1), nested(a0, a0),
          Q(a1, m_cde) - Q(a0, m_cde))
  }
  equations <- function(par, K = 32) {
    mu <- function(X, b, binary) { e <- drop(X %*% b); if (binary) plogis(e) else e }
    XL <- cbind(1, avar, x, g); XM <- cbind(1, avar, l, x, g)
    rl <- l - mu(XL, par[il], !lin[1]); rm <- m - mu(XM, par[im], !lin[2])
    ry <- y - mu(XY, par[iy], !lin[3])
    U <- ww * rl * XL
    if (lin[1]) U <- cbind(U, ww * (rl^2 - par[isl]))
    U <- cbind(U, ww * rm * XM)
    if (lin[2]) U <- cbind(U, ww * (rm^2 - par[ism]))
    U <- cbind(U, ww * ry * XY)
    v <- person(par, K)
    th <- par[d + 1:5]
    cbind(U, ww * sweep(v, 2, th))
  }
  v32 <- person(phi, 32)
  theta <- colSums(ww * v32) / sum(ww)
  quadrature <- max(abs(colSums(ww * person(phi, 60)) / sum(ww) - theta))
  if (all(lin[1:2]) && !lin[3]) {
    product <- colSums(ww * person(phi, 32, composed = FALSE)) / sum(ww)
    stopifnot(max(abs(product - theta)) < 1e-9)
  }
  par <- c(phi, theta)
  stopifnot(max(abs(colSums(equations(par)))) < 1e-8)
  B <- meat(equations(par), cluster)
  vcov_at <- function(step) {
    A <- jacobian(function(p) colSums(equations(p)), par, method.args = list(d = step, r = 6))
    list(v = solve(A) %*% B %*% t(solve(A)), A = A)
  }
  k <- length(par)
  L <- matrix(0, 10, k)
  at <- function(j) d + j
  for (j in 1:5) L[j, at(j)] <- 1
  L[6, c(at(2), at(4))] <- c(1, -1)
  L[7, c(at(1), at(2))] <- c(1, -1)
  L[8, c(at(1), at(3))] <- c(1, -1)
  L[9, c(at(3), at(4))] <- c(1, -1)
  L[10, c(at(1), at(4))] <- c(1, -1)
  est <- drop(L %*% par)
  pm <- est[7] / est[10]
  grad_pm <- (L[7, ] - pm * L[10, ]) / est[10]
  ses <- function(v) sqrt(c(diag(L %*% v %*% t(L)), drop(t(grad_pm) %*% v %*% grad_pm)))
  v1 <- vcov_at(1e-4)
  v2 <- vcov_at(1e-3)
  A <- v1$A
  tt <- (d + 1):k
  dtheta <- -solve(A[tt, tt], A[tt, 1:d, drop = FALSE])
  lip_theta <- rowSums(abs(dtheta) * matrix(pmax(abs(phi), 1), length(tt), d, byrow = TRUE))
  lip <- c(abs(L[, tt]) %*% lip_theta, sum(abs(grad_pm[tt]) * lip_theta))
  info <- function(X, f, binary) {
    v <- if (binary) f * (1 - f) else 1
    kappa(crossprod(X * sqrt(ww * v)), exact = TRUE)
  }
  kap <- max(info(cbind(1, avar, x, g), fl$fitted.values, !lin[1]),
             info(cbind(1, avar, l, x, g), fm$fitted.values, !lin[2]),
             info(XY, fy$fitted.values, !lin[3]))
  list(name = name, a = avar, l = l, m = m, y = y, lreg = lreg, mreg = mreg, yreg = yreg,
       interaction = interaction, a1 = a1, a0 = a0, m_cde = m_cde, weights = weights,
       cluster = cluster, est = unname(c(est, pm)), se = unname(ses(v1$v)),
       se_alt = unname(ses(v2$v)), confounder_coef = unname(coef(fl)),
       mediator_coef = unname(coef(fm)), outcome_coef = unname(fy$coefficients),
       kappa = kap, lipschitz = unname(drop(lip)), quadrature = quadrature)
}

s1 <- make(a)
lb <- s1$lb; ll <- s1$ll
mbb <- s1$mb(lb); mlb <- s1$ml(lb); mbl <- s1$mb(ll); mll <- s1$ml(ll)
sc <- make(ac)
scenarios <- list(
  scenario("binary binary binary", a, lb, mbb, s1$yb(mbb, lb), "logistic", "logistic", "logistic",
           m_cde = 1),
  scenario("binary linear linear", a, lb, mlb, s1$yl(mlb, lb), "logistic", "linear", "linear"),
  scenario("binary linear logistic", a, lb, mlb, s1$yb(mlb, lb), "logistic", "linear", "logistic"),
  scenario("linear binary logistic", a, ll, mbl, s1$yb(mbl, ll), "linear", "logistic", "logistic"),
  scenario("linear linear logistic", a, ll, mll, s1$yb(mll, ll), "linear", "linear", "logistic"),
  scenario("linear linear linear", a, ll, mll, s1$yl(mll, ll), "linear", "linear", "linear",
           m_cde = 0.5),
  scenario("weighted clustered no interaction", a, lb, mbb, s1$yl(mbb, lb), "logistic",
           "logistic", "linear", interaction = FALSE, weights = w, cluster = cl),
  scenario("continuous exposure", ac, sc$lb, sc$mb(sc$lb), sc$yb(sc$mb(sc$lb), sc$lb),
           "logistic", "logistic", "logistic", a1 = 1, a0 = -0.5))

out <- list(
  versions = list(r = R.version.string,
                  numDeriv = as.character(packageVersion("numDeriv")),
                  statmod = as.character(packageVersion("statmod")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  x = x, g = g, scenarios = scenarios)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null",
           matrix = "rowmajor"))
