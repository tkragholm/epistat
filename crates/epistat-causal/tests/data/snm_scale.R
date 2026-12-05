# G-estimation of structural nested mean models with a log or logit blip,
# against gesttools and written out in R.
#
# The log blip solves sum_i s_i w_i (Y~_i exp(-x_i' beta - A_i h_i' psi) - 1)
# = 0 with w = (x, (A - A^) h) and Y~ the outcome with the later stages'
# effects divided out; the logit blip, at one stage, solves
# sum_i s_i w_i (H_i - expit(x_i' beta)) = 0 with H = expit(m_i - A_i h_i' psi)
# and m the linear predictor of a logistic association model of the outcome
# (Vansteelandt and Goetghebeur 2003). The script solves them by Newton's
# method to a step below 1e-14 and checks that the scores sum to zero.
#
# gesttools::gestSingle fits the log blip of a binary outcome (type 3 or 4)
# by a Gamma(log) GEE of Y~ on the treatment-free terms, A h and A^ h, which
# solves the same equations when x holds A^ h. Its treatment model is one
# pooled logistic regression, here with every term by time, which is one per
# stage. The scenario "log two stages gesttools" passes R's A^ h in x and
# checks gesttools' blips to 1e-4, the precision of geem's rule (a relative
# change of 1e-5); the same blips from glm with quasi(log, mu^2) at
# epsilon 1e-14 are checked to 1e-9 against the script's own.
#
# The variance is written as in snm.R: each stage alone with the n divisor
# ("fixed") and the sandwich of the stacked estimating equations of every
# stage, treatment model and association model ("estimated"), with the
# Jacobian by numDeriv at steps 1e-4 and 1e-3. Clustered sums are times
# G / (G - 1). The largest 2-norm condition number of the models'
# information and of the stages' Jacobians is written for the tolerance.
# The versions are in the file. Numbers are written with 17 digits.
# Run: Rscript snm_scale.R > snm_scale.json
suppressMessages({
  library(jsonlite)
  library(numDeriv)
  library(gesttools)
})
set.seed(20261205)
n <- 500
l1 <- round(rnorm(n), 3)
a1 <- rbinom(n, 1, plogis(0.3 * l1))
l2 <- round(0.5 * l1 + 0.3 * a1 + rnorm(n), 3)
a2 <- rbinom(n, 1, plogis(-0.2 + 0.5 * l2))
yb <- rbinom(n, 1, plogis(-0.5 + 0.4 * l1 + 0.3 * l2 + a1 * (0.5 - 0.2 * l1) + a2 * (0.4 + 0.2 * l2)))
yp <- round(exp(0.5 + 0.2 * l1 + 0.1 * l2 + a1 * (0.3 - 0.1 * l1) + a2 * (0.2 + 0.1 * l2)) *
              rgamma(n, 2, 2), 4)
sw <- round(runif(n, 0.5, 2), 3)
cl <- (seq_len(n) - 1) %% 40
tight <- glm.control(epsilon = 1e-14, maxit = 100)
one <- rep(1, n)
p1 <- unname(glm(a1 ~ l1, family = binomial(), control = tight)$fitted.values)
p2 <- unname(glm(a2 ~ l2, family = binomial(), control = tight)$fitted.values)
assoc <- cbind(one, l1, l1^2, a1, a1 * l1)

# The residual of each row and minus its gradient.
resid <- function(scale, yk, x, h, a, th) {
  px <- ncol(x)
  xb <- drop(x %*% th[seq_len(px)])
  ah <- a * drop(h %*% th[-seq_len(px)])
  D <- cbind(x, a * h)
  if (scale == "log") {
    e <- yk * exp(-xb - ah)
    list(r = e - 1, G = D * e)
  } else {
    mu <- plogis(xb)
    H <- plogis(yk - ah)
    list(r = H - mu, G = cbind(x * (mu * (1 - mu)), a * h * (H * (1 - H))))
  }
}

newton <- function(scale, yk, x, h, a, ah, s) {
  W <- cbind(x, (a - ah) * h)
  th <- rep(0, ncol(W))
  for (it in 1:200) {
    f <- resid(scale, yk, x, h, a, th)
    M <- crossprod(W * s, f$G)
    step <- solve(M, colSums(W * (s * f$r)))
    # Halve while the sum of squares of the scores grows.
    t <- 1
    repeat {
      g <- resid(scale, yk, x, h, a, th + t * step)
      if (all(is.finite(g$r)) &&
          sum(colSums(W * (s * g$r))^2) <= sum(colSums(W * (s * f$r))^2)) break
      t <- t / 2
    }
    th <- th + t * step
    if (max(abs(t * step)) < 1e-14 * max(1, abs(th))) break
  }
  f <- resid(scale, yk, x, h, a, th)
  stopifnot(max(abs(colSums(W * (s * f$r)))) < 1e-10)
  list(theta = th, W = W, M = crossprod(W * s, f$G), r = f$r)
}

# The stages in time order: treatment, propensity design, blip design,
# treatment-free design.
gest <- function(scale, outcome, stages, s, assoc_x = NULL) {
  K <- length(stages)
  fits <- vector("list", K)
  psi <- vector("list", K)
  kap <- 0
  gamma <- NULL
  if (!is.null(assoc_x)) {
    af <- suppressWarnings(glm.fit(assoc_x, outcome, weights = s, family = binomial(),
                                   control = tight))
    gamma <- unname(af$coefficients)
    m <- drop(assoc_x %*% gamma)
    kap <- kappa(crossprod(assoc_x * sqrt(s * af$fitted.values * (1 - af$fitted.values))),
                 exact = TRUE)
  }
  for (k in K:1) {
    st <- stages[[k]]
    yk <- if (scale == "logit") m else {
      eff <- 0
      for (j in seq_len(K)[seq_len(K) > k]) eff <- eff + stages[[j]]$a * drop(stages[[j]]$h %*% psi[[j]])
      outcome * exp(-eff)
    }
    pf <- suppressWarnings(glm.fit(st$z, st$a, weights = s, family = binomial(), control = tight))
    ah <- pf$fitted.values
    f <- newton(scale, yk, st$x, st$h, st$a, ah, s)
    psi[[k]] <- f$theta[ncol(st$x) + seq_len(ncol(st$h))]
    kap <- max(kap, kappa(f$M, exact = TRUE),
               kappa(crossprod(st$z * sqrt(s * ah * (1 - ah))), exact = TRUE))
    fits[[k]] <- c(f, list(alpha = unname(pf$coefficients)))
  }
  list(fits = fits, kappa = kap, gamma = gamma)
}

# The stacked estimating functions, one row per person: the association
# model, then for each stage the treatment model and the stage's parameters.
stacked <- function(par, scale, outcome, stages, s, assoc_x) {
  K <- length(stages)
  pos <- 0
  take <- function(m) {
    v <- par[pos + seq_len(m)]
    pos <<- pos + m
    v
  }
  out <- NULL
  if (!is.null(assoc_x)) {
    gamma <- take(ncol(assoc_x))
    m <- drop(assoc_x %*% gamma)
    out <- assoc_x * (s * (outcome - plogis(m)))
  }
  pars <- lapply(stages, function(st) list(alpha = take(ncol(st$z)),
                                           theta = take(ncol(st$x) + ncol(st$h))))
  for (k in seq_len(K)) {
    st <- stages[[k]]
    yk <- if (scale == "logit") m else {
      eff <- 0
      for (j in seq_len(K)[seq_len(K) > k]) {
        pj <- pars[[j]]$theta[ncol(stages[[j]]$x) + seq_len(ncol(stages[[j]]$h))]
        eff <- eff + stages[[j]]$a * drop(stages[[j]]$h %*% pj)
      }
      outcome * exp(-eff)
    }
    ah <- plogis(drop(st$z %*% pars[[k]]$alpha))
    W <- cbind(st$x, (st$a - ah) * st$h)
    f <- resid(scale, yk, st$x, st$h, st$a, pars[[k]]$theta)
    out <- cbind(out, st$z * (s * (st$a - ah)), W * (s * f$r))
  }
  out
}

meat <- function(P, cluster) {
  if (is.null(cluster)) return(crossprod(P))
  g <- rowsum(P, cluster)
  G <- nrow(g)
  G / (G - 1) * crossprod(g)
}

scenario <- function(name, scale, outcome, stages, sweights = NULL, cluster = NULL,
                     assoc_x = NULL) {
  s <- if (is.null(sweights)) rep(1, n) else sweights
  g <- gest(scale, outcome, stages, s, assoc_x)
  K <- length(stages)
  par <- c(g$gamma, unlist(lapply(g$fits, function(f) c(f$alpha, f$theta))))
  blip <- NULL
  pos <- length(g$gamma)
  for (k in seq_len(K)) {
    st <- stages[[k]]
    pos <- pos + ncol(st$z) + ncol(st$x)
    blip <- c(blip, pos + seq_len(ncol(st$h)))
    pos <- pos + ncol(st$h)
  }
  IF <- do.call(cbind, lapply(seq_len(K), function(k) {
    f <- g$fits[[k]]
    st <- stages[[k]]
    U <- f$W * (s * f$r)
    (U %*% t(solve(f$M)))[, ncol(st$x) + seq_len(ncol(st$h)), drop = FALSE]
  }))
  fixed <- unname(meat(IF, cluster))
  P <- stacked(par, scale, outcome, stages, s, assoc_x)
  stopifnot(max(abs(colSums(P))) < 1e-8)
  B <- meat(P, cluster)
  v <- function(d) {
    A <- jacobian(function(t) colSums(stacked(t, scale, outcome, stages, s, assoc_x)), par,
                  method.args = list(d = d, r = 6))
    Ai <- solve(A)
    unname((Ai %*% B %*% t(Ai))[blip, blip])
  }
  list(name = name, scale = scale, weighted = !is.null(sweights),
       clustered = !is.null(cluster), stages = K, outcome = outcome,
       blip = lapply(seq_len(K), function(k) {
         f <- g$fits[[k]]
         f$theta[ncol(stages[[k]]$x) + seq_len(ncol(stages[[k]]$h))]
       }),
       treatment_free = lapply(seq_len(K), function(k) g$fits[[k]]$theta[seq_len(ncol(stages[[k]]$x))]),
       propensity = lapply(g$fits, function(f) f$alpha),
       association = if (is.null(g$gamma)) list() else g$gamma,
       fixed = fixed, estimated = v(1e-4), estimated_alt = v(1e-3), kappa = g$kappa)
}

stage1 <- list(a = a1, z = cbind(one, l1), h = cbind(one, l1), x = cbind(one, l1))
stage2 <- list(a = a2, z = cbind(one, l2), h = cbind(one, l2), x = cbind(one, l1, l2))
# gesttools' designs: at each stage the treatment-free terms 1 and L_t with
# A^_t and A^_t L_t, and the blip 1 and L_t.
g1 <- list(a = a1, z = cbind(one, l1), h = cbind(one, l1), x = cbind(one, l1, p1, p1 * l1))
g2 <- list(a = a2, z = cbind(one, l2), h = cbind(one, l2), x = cbind(one, l2, p2, p2 * l2))

scenarios <- list(
  scenario("log point", "log", yb, list(stage1)),
  scenario("log two stages gesttools", "log", yb, list(g1, g2)),
  scenario("log two stages positive weighted clustered", "log", yp, list(stage1, stage2),
           sweights = sw, cluster = cl),
  scenario("logit point", "logit", yb, list(stage1), assoc_x = assoc),
  scenario("logit point weighted clustered", "logit", yb, list(stage1), sweights = sw,
           cluster = cl, assoc_x = assoc))

# gesttools on the long data, and the same blips from glm.
long <- data.frame(id = rep(seq_len(n), each = 2), time = rep(1:2, n),
                   Y = rep(yb, each = 2), A = c(rbind(a1, a2)), L = c(rbind(l1, l2)))
quiet <- function(e) suppressMessages(suppressWarnings(e))
gt <- quiet(gestSingle(long, idvar = "id", timevar = "time", Yn = "Y", An = "A",
                       outcomemodels = list("Y ~ A + L + A:L", "Y ~ A + L + A:L"),
                       propensitymodel = "A ~ L * as.factor(time)", type = 4,
                       EfmVar = "L"))
gt_psi <- unname(gt$psi)
own <- unlist(scenarios[[2]]$blip)
stopifnot(max(abs(gt_psi - own)) < 1e-4 * max(1, abs(own)))
qfit <- function(yk, st) {
  f <- glm(yk ~ 0 + st$x + I(st$a * st$h), family = quasi(link = "log", variance = "mu^2"),
           control = tight)
  unname(tail(coef(f), ncol(st$h)))
}
q2 <- qfit(yb, g2)
q1 <- qfit(yb * exp(-a2 * drop(g2$h %*% q2)), g1)
stopifnot(max(abs(c(q1, q2) - own)) < 1e-9)

out <- list(
  versions = list(r = R.version.string, gesttools = as.character(packageVersion("gesttools")),
                  numderiv = as.character(packageVersion("numDeriv")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  l1 = l1, a1 = a1, l2 = l2, a2 = a2, sw = sw, cl = cl, p1 = p1, p2 = p2,
  gesttools = gt_psi, gesttools_difference = max(abs(gt_psi - own)),
  scenarios = scenarios)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", matrix = "rowmajor"))
