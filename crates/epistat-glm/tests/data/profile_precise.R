# The precise profile limits that profile.R and profile_separated.R compare
# with: the roots of the signed square root of the deviance difference over
# the dispersion against the normal quantile, each constrained fit to a
# deviance tolerance of 1e-14 and each root by uniroot to 1e-12. A side whose
# signed root stays below the quantile out to 2^20 standard errors has an
# infinite limit.

precise <- function(fit, x, y, weights, offset, level, disp = summary(fit)$dispersion) {
  fam <- family(fit)
  b0 <- coef(fit)
  se <- sqrt(diag(vcov(fit))) * sqrt(disp / summary(fit)$dispersion)
  d0 <- deviance(fit)
  zc <- qnorm(1 - (1 - level) / 2)
  ctl <- glm.control(epsilon = 1e-14, maxit = 500)
  out <- matrix(NA_real_, length(b0), 2)
  for (j in seq_along(b0)) {
    xj <- x[, -j, drop = FALSE]
    z <- function(b) {
      o <- offset + x[, j] * b
      f <- if (ncol(xj) > 0) glm.fit(xj, y, weights = weights, offset = o, family = fam,
                                     control = ctl, start = b0[-j])
           else glm.fit(matrix(0, length(y), 0), y, weights = weights, offset = o,
                        family = fam, control = ctl)
      sign(b - b0[j]) * sqrt(max(f$deviance - d0, 0) / disp)
    }
    for (s in c(-1, 1)) {
      k <- 1
      while (abs(z(b0[j] + s * k * se[j])) < zc && k < 2^20) k <- 2 * k
      if (k >= 2^20) { out[j, (s + 3) / 2] <- s * Inf; next }
      lohi <- sort(b0[j] + s * c(k / 2, k) * se[j])
      if (k == 1) lohi <- sort(c(b0[j], b0[j] + s * se[j]))
      out[j, (s + 3) / 2] <- uniroot(function(b) z(b) - s * zc, lohi, tol = 1e-12,
                                     maxiter = 1000)$root
    }
  }
  out
}

num <- function(v) lapply(v, function(u) if (is.na(u)) NA else if (is.infinite(u)) (if (u > 0) "inf" else "-inf") else u)

