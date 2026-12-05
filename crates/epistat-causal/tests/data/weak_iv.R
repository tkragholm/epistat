# Inference that holds with weak instruments, checked against ivmodel and
# written out in R, on the data of iv.R (read from iv.json).
#
# Anderson-Rubin and the conditional likelihood ratio test of Moreira (2003)
# for one endogenous regressor: ivmodel's AR.test and CLR at a null value,
# with their sets. Each scenario names the scenario of iv.json whose data it
# takes, the first endogenous regressor only. ivmodel has no case weights; a weighted scenario is given
# to it with every row times sqrt(w), the intercept among the covariates and
# intercept = FALSE, which is the same least squares problem.
#
# ivmodel evaluates the conditional p-value with integrate() at its default
# relative tolerance, 1.2e-4, and finds the cut-off of the CLR set with
# uniroot() at its default tolerance, also 1.2e-4. The script repeats both
# with tolerances near the machine epsilon ("tight") and writes the CLR set at
# the cut-off plus and minus uniroot's tolerance, the spread that ivmodel's
# set may have, and the slope of the conditional p-value in the statistic,
# for the tolerances.
#
# The robust and clustered Anderson-Rubin statistic is the Wald test that the
# coefficients of the excluded instruments are 0 in the least squares fit of
# y - beta0 a on the covariates and instruments, with sandwich::vcovHC or
# vcovCL (HC0, HC1; cadjust = TRUE), against the chi-square on as many
# degrees of freedom as instruments. With one instrument its set is found by
# uniroot on that statistic, with no formula shared with the Rust code. The
# reduced form coefficients and the sandwich as a quadratic in beta are
# written for the tolerances.
#
# The Fieller set of the Wald estimator is the set of beta for which
# (dy - beta da)^2 <= z^2 var(dy - beta da), with the covariance of the two
# differences from the per-arm sums written out here, with and without
# weights and clusters, on the data of iv.json's Wald estimator with the
# weights and clusters of its scenario "over weighted clustered"; its ends are
# found by uniroot as well. A weak binary instrument, the sign of the
# continuous one of the weak scenario, gives the two rays at 95% and the whole
# line at 99.9%.
#
# The 2-norm condition numbers of the Gram matrices of the covariates and of
# the covariates with the instruments, and the sums of squares of y and a
# after the covariates, and the cross products Psi and R of the Rust
# documentation, are written for the tolerances. The versions are in
# the file. Numbers are written with 17 digits.
# Run: Rscript weak_iv.R > weak_iv.json
suppressMessages({
  library(jsonlite)
  library(ivmodel)
  library(sandwich)
})
iv <- fromJSON("iv.json", simplifyVector = TRUE)
scen <- function(name) iv$tsls[iv$tsls$name == name, ]
col <- function(m, j) as.matrix(m)[, j]

tight_p <- function(m, qT, k, df2) {
  if (m <= 0) return(1)
  if (k == 1) return(pf(m, 1, df2, lower.tail = FALSE))
  K <- exp(lgamma(k / 2) - lgamma((k - 1) / 2)) / sqrt(pi)
  f <- function(x) pchisq((qT + m) / (1 + qT * sin(x)^2 / m), k,
                          lower.tail = FALSE) * cos(x)^(k - 2)
  2 * K * integrate(f, 0, pi / 2, rel.tol = 1e-13, abs.tol = 0,
                    subdivisions = 1000L)$value
}

# The CLR set by hand: QT(beta) >= C, a quadratic in beta.
clr_set <- function(C, Omega, Psi) {
  Oi <- solve(Omega)
  Q <- Oi %*% Psi %*% Oi - C * Oi
  # a = (beta, 1): Q11 beta^2 + 2 Q12 beta + Q22 >= 0.
  a <- Q[1, 1]; b <- 2 * Q[1, 2]; c <- Q[2, 2]
  d <- b^2 - 4 * a * c
  if (d < 0) return(if (a > 0) list(shape = "whole line") else list(shape = "empty"))
  r <- sort(c((-b - sqrt(d)) / (2 * a), (-b + sqrt(d)) / (2 * a)))
  if (a > 0) list(shape = "two rays", lower = r[1], upper = r[2])
  else list(shape = "interval", lower = r[1], upper = r[2])
}

set_of <- function(ci) {
  ci <- as.matrix(ci)
  if (all(is.na(ci))) return(list(shape = "empty"))
  if (nrow(ci) == 2) return(list(shape = "two rays", lower = ci[1, 2], upper = ci[2, 1]))
  if (is.infinite(ci[1, 1]) && is.infinite(ci[1, 2])) return(list(shape = "whole line"))
  if (is.infinite(ci[1, 1])) return(list(shape = "below", upper = ci[1, 2]))
  if (is.infinite(ci[1, 2])) return(list(shape = "above", lower = ci[1, 1]))
  list(shape = "interval", lower = ci[1, 1], upper = ci[1, 2])
}

# One scenario: y, a, covariates X0 (intercept among them, or none),
# instruments Z1, optional weights and clusters; the null values beta0.
weak <- function(name, source, y, a, X0, Z1, w = NULL, cl = NULL, beta0 = c(0, 0.7)) {
  n <- length(y)
  ww <- if (is.null(w)) rep(1, n) else w
  s <- sqrt(ww)
  X0 <- as.matrix(X0); Z1 <- as.matrix(Z1)
  p <- ncol(X0); l <- ncol(Z1)
  W <- cbind(X0, Z1)
  fit <- if (p > 0) {
    ivmodel(Y = s * y, D = s * a, Z = s * Z1, X = s * X0, intercept = FALSE)
  } else {
    ivmodel(Y = y, D = a, Z = Z1, intercept = FALSE)
  }
  adj <- function(v) if (p > 0) lm.wfit(X0, v, ww)$residuals else v
  ya <- adj(y); aa <- adj(a)
  # Psi = Y~' P Y~ and the residual cross products Y' M_W Y.
  rw <- cbind(lm.wfit(W, y, ww)$residuals, lm.wfit(W, a, ww)$residuals)
  r0 <- cbind(ya, aa)
  pr <- r0 - rw
  Psi <- crossprod(pr * s)
  B <- crossprod(rw * s)
  df2 <- n - p - l
  Omega <- B / df2
  ev <- eigen(solve(Omega) %*% Psi, only.values = TRUE)$values
  lmax <- max(Re(ev))
  f <- function(y) tight_p(lmax - y, y, l, df2) - 0.05
  C <- if (f(0) >= 0) 0 else uniroot(f, c(0, lmax), tol = 1e-15, maxiter = 5000)$root
  tol <- .Machine$double.eps^0.25
  tests <- lapply(beta0, function(b0) {
    ar <- AR.test(fit, beta0 = b0, alpha = 0.05)
    clr <- CLR(fit, beta0 = b0, alpha = 0.05)
    b <- c(1, -b0)
    a0 <- c(b0, 1)
    Oi <- solve(Omega)
    QS <- drop(t(b) %*% Psi %*% b) / drop(t(b) %*% Omega %*% b)
    QT <- drop(t(a0) %*% Oi %*% Psi %*% Oi %*% a0) / drop(t(a0) %*% Oi %*% a0)
    lr <- drop(clr$test.stat)
    list(beta0 = b0, s0 = sum(ww * (ya - b0 * aa)^2), ar_f = ar$Fstat, ar_df = ar$df, ar_p = ar$p.value,
         clr = lr, clr_p = drop(clr$p.value), clr_qt = QT,
         clr_p_tight = tight_p(lr, QT, l, df2),
         clr_p_slope = (tight_p(lr * (1 + 1e-6), QT, l, df2) -
                        tight_p(lr * (1 - 1e-6), QT, l, df2)) / (2e-6 * lr))
  })
  out <- list(
    name = name, source = source, weighted = !is.null(w), clustered = !is.null(cl),
    n = n, l = l, p = p,
    kappa_0 = if (p > 0) kappa(crossprod(X0 * s), exact = TRUE) else 1,
    kappa_w = kappa(crossprod(W * s), exact = TRUE),
    syy = sum(ww * ya^2), saa = sum(ww * aa^2), psi = unname(Psi), resid = unname(B),
    tests = tests,
    ar_set = set_of(AR.test(fit, alpha = 0.05)$ci),
    clr_set = set_of(CLR(fit, alpha = 0.05)$ci),
    clr_cut = C, lambda_max = lmax,
    clr_set_tight = clr_set(C, Omega, Psi),
    clr_set_low = clr_set(max(C - tol, 0), Omega, Psi),
    clr_set_high = clr_set(C + tol, Omega, Psi))
  # The robust statistic at each null value, and its set with one instrument.
  robust <- function(kind) {
    stat <- function(b0) {
      e <- y - b0 * a
      m <- if (is.null(w)) lm(e ~ W - 1) else lm(e ~ W - 1, weights = w)
      v <- if (is.null(cl)) vcovHC(m, type = kind) else
        vcovCL(m, cluster = cl, type = kind, cadjust = TRUE)
      j <- p + seq_len(l)
      g <- coef(m)[j]
      drop(t(g) %*% solve(v[j, j, drop = FALSE], g))
    }
    res <- list(kind = kind, statistic = sapply(beta0, stat))
    # The reduced form coefficients and the sandwich of y - beta a as a
    # quadratic in beta, for the tolerances.
    vc <- function(b0) {
      e <- y - b0 * a
      m <- if (is.null(w)) lm(e ~ W - 1) else lm(e ~ W - 1, weights = w)
      v <- if (is.null(cl)) vcovHC(m, type = kind) else
        vcovCL(m, cluster = cl, type = kind, cadjust = TRUE)
      j <- p + seq_len(l)
      list(g = coef(m)[j], v = v[j, j, drop = FALSE])
    }
    v0 <- vc(0); v1 <- vc(1); vm <- vc(-1)
    vaa <- (v1$v + vm$v) / 2 - v0$v
    vya <- (vm$v - v1$v) / 4
    nrm <- function(m) norm(as.matrix(m), "2")
    res$amplification <- sapply(beta0, function(b0) {
      g <- v0$g - b0 * (v0$g - v1$g)
      V <- v0$v - 2 * b0 * vya + b0^2 * vaa
      (nrm(v0$g) + abs(b0) * nrm(v0$g - v1$g))^2 / sum(g^2) +
        kappa(V, exact = TRUE) * (nrm(v0$v) + 2 * abs(b0) * nrm(vya) + b0^2 * nrm(vaa)) / nrm(V)
    })
    if (l == 1) res$quadratic <- c(pi_y = unname(v0$g), pi_a = unname(v0$g - v1$g),
                                   vyy = v0$v[1, 1], vya = vya[1, 1], vaa = vaa[1, 1])
    if (l == 1) {
      # With one instrument the statistic is 0 at the ratio of the reduced
      # form coefficients, so the set holds it, and the statistic tends to a
      # finite limit as |beta| grows.
      crit <- qchisq(0.95, 1)
      h <- function(b) stat(b) - crit
      j <- p + 1
      centre <- lm.wfit(W, y, ww)$coefficients[j] / lm.wfit(W, a, ww)$coefficients[j]
      big <- 1e8
      res$set <- if (h(-big) > 0 && h(big) > 0) {
        list(shape = "interval", lower = uniroot(h, c(-big, centre), tol = 1e-13)$root,
             upper = uniroot(h, c(centre, big), tol = 1e-13)$root)
      } else {
        stopifnot(h(-big) <= 0, h(big) <= 0)
        top <- optimize(stat, centre + c(-1e4, 1e4), maximum = TRUE, tol = 1e-12)
        if (top$objective <= crit) list(shape = "whole line") else
          list(shape = "two rays",
               lower = uniroot(h, c(-big, top$maximum), tol = 1e-13)$root,
               upper = uniroot(h, c(top$maximum, big), tol = 1e-13)$root)
      }
    }
    res
  }
  out$robust <- list(robust("HC0"), robust("HC1"))
  out
}


just <- scen("just")
weakest <- scen("weak")
over <- scen("over weighted clustered")
three <- scen("over weighted")
noint <- scen("no intercept")
first <- function(s) col(s$endogenous[[1]], 1)

scenarios <- list(
  weak("just", "just", just$y[[1]], first(just), just$exogenous[[1]], just$instruments[[1]]),
  weak("weak", "weak", weakest$y[[1]], first(weakest), weakest$exogenous[[1]],
       weakest$instruments[[1]]),
  weak("two instruments weighted clustered", "over weighted clustered", over$y[[1]], first(over), over$exogenous[[1]],
       over$instruments[[1]], w = over$weights[[1]], cl = over$cluster[[1]]),
  weak("three instruments", "over weighted", three$y[[1]], first(three), three$exogenous[[1]],
       three$instruments[[1]]),
  weak("no covariates", "no intercept", noint$y[[1]], first(noint), matrix(0, length(noint$y[[1]]), 0),
       noint$instruments[[1]]))

# The Fieller set of the Wald estimator.
fieller <- function(y, a, z, w = NULL, cl = NULL, level = 0.95) {
  n <- length(y)
  ww <- if (is.null(w)) rep(1, n) else w
  arm <- function(v, k) sum(ww[z == k] * v[z == k]) / sum(ww[z == k])
  dy <- arm(y, 1) - arm(y, 0)
  da <- arm(a, 1) - arm(a, 0)
  # The influence of each difference, per person.
  infl <- function(v) {
    m1 <- arm(v, 1); m0 <- arm(v, 0)
    s1 <- sum(ww[z == 1]); s0 <- sum(ww[z == 0])
    ifelse(z == 1, ww * (v - m1) / s1, -ww * (v - m0) / s0)
  }
  P <- cbind(infl(y), infl(a))
  V <- if (is.null(cl)) crossprod(P) else {
    g <- rowsum(P, cl)
    nrow(g) / (nrow(g) - 1) * crossprod(g)
  }
  crit <- qnorm(1 - (1 - level) / 2)^2
  h <- function(b) (dy - b * da)^2 - crit * (V[1, 1] - 2 * b * V[1, 2] + b^2 * V[2, 2])
  centre <- dy / da
  big <- 1e8
  lead <- da^2 - crit * V[2, 2]
  set <- if (lead > 0) {
    list(shape = "interval", lower = uniroot(h, c(-big, centre), tol = 1e-13)$root,
         upper = uniroot(h, c(centre, big), tol = 1e-13)$root)
  } else {
    # The set holds every beta far from the ratio; it is two rays when some
    # beta is outside it, which is where h has its largest value.
    b0 <- (dy * da - crit * V[1, 2]) / lead
    if (h(b0) <= 0) list(shape = "whole line") else
      list(shape = "two rays", lower = uniroot(h, c(-big, b0), tol = 1e-13)$root,
           upper = uniroot(h, c(b0, big), tol = 1e-13)$root)
  }
  list(weighted = !is.null(w), clustered = !is.null(cl), level = level, dy = dy, da = da, v = unname(V), set = set)
}
wd <- iv$wald
zw <- as.integer(col(weakest$instruments[[1]], 1) > 0)
fieller_out <- list(
  cases = list(fieller(wd$y, wd$a, wd$z), fieller(wd$y, wd$a, wd$z, w = over$weights[[1]]),
               fieller(wd$y, wd$a, wd$z, cl = over$cluster[[1]]),
               fieller(wd$y, wd$a, wd$z, w = over$weights[[1]], cl = over$cluster[[1]])),
  weak = list(cases = list(fieller(weakest$y[[1]], first(weakest), zw),
                           fieller(weakest$y[[1]], first(weakest), zw, level = 0.999))))

out <- list(
  versions = list(r = R.version.string, ivmodel = as.character(packageVersion("ivmodel")),
                  sandwich = as.character(packageVersion("sandwich")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  scenarios = scenarios, fieller = fieller_out)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null",
           matrix = "rowmajor"))
