# The standard error of the weighting estimator of the risk at a time with the
# propensity and censoring models estimated, by the influence function taken
# by reweighting. riskRegression::ate with estimator = "IPTW" and
# known.nuisance = FALSE is recorded in aipw_surv.json for the comparison.
#
# Data: the four scenarios of aipw_surv.R, read from aipw_surv.json, so that
# the data are those of the reference with the models fixed.
#
# The estimator is F_a(t) = sum 1(A = a, T <= t, D = 1) / (pi_a G(T-)) / n,
# with a logistic propensity model on the covariates and a censoring survival
# G = exp(-Lambda): the Nelson-Aalen hazard in each arm for "km", a Cox model
# on the treatment and the covariates with the Breslow baseline for "cox", as
# ate takes them by default. The influence of person u is phi_u - F plus n
# times the derivative of F with respect to the case weight of u in each model,
# the models refitted (the Gateaux derivative), by central differences with
# step h. The standard error is sqrt(sum IF^2) / n, ate's rule without
# clusters.
#
# Tolerance of the derivatives: the error of a central difference is O(h^2),
# so the file records the largest relative change of a standard error between
# h = 1e-4 and h = 1e-3 (step_error), which bounds the error at 1e-4 by a
# hundredth of itself. The models are fitted to a relative change of the
# log-likelihood of 1e-13 so that their own convergence stays below it.
# Numbers are written with 17 digits; the versions are in the file.
# Run: Rscript aipw_surv_nuisance.R > aipw_surv_nuisance.json
suppressMessages({
  library(jsonlite)
  library(survival)
})
ref <- fromJSON("aipw_surv.json", simplifyVector = FALSE)

scenario <- function(s) {
  d <- data.frame(time = unlist(s$time), status = unlist(s$status), a = unlist(s$a),
                  x1 = unlist(s$x1), x2 = unlist(s$x2))
  n <- nrow(d); times <- unlist(s$times)
  X <- as.matrix(d[, c("a", "x1", "x2")])
  ones <- rep(1, n)
  # The censoring hazard just before each person's exit for case weights wc.
  cens_before <- function(wc) {
    if (s$censor == "km") {
      out <- numeric(n)
      for (g in 0:1) {
        rows <- which(d$a == g)
        ct <- sort(unique(d$time[rows][d$status[rows] == 0]))
        dl <- sapply(ct, function(u) sum(wc[rows] * (d$time[rows] == u & d$status[rows] == 0)) /
                                     sum(wc[rows] * (d$time[rows] >= u)))
        out[rows] <- sapply(d$time[rows], function(t) sum(dl[ct < t]))
      }
      out
    } else {
      fc <- coxph(Surv(time, status == 0) ~ a + x1 + x2, data = d, weights = wc,
                  ties = "breslow", control = coxph.control(eps = 1e-13, iter.max = 100))
      score <- exp(drop(X %*% coef(fc)))
      ct <- sort(unique(d$time[d$status == 0]))
      dl <- sapply(ct, function(u) sum(wc * (d$time == u & d$status == 0)) /
                                   sum(wc * score * (d$time >= u)))
      score * sapply(d$time, function(t) sum(dl[ct < t]))
    }
  }
  estimate <- function(wc, wa) {
    fa <- glm(a ~ x1 + x2, data = d, family = quasibinomial, weights = wa,
              control = glm.control(epsilon = 1e-13, maxit = 100))
    p1 <- fitted(fa)
    w <- ifelse(d$a == 1, 1 / p1, 1 / (1 - p1)) * exp(cens_before(wc))
    phi <- sapply(times, function(t) cbind((d$a == 0) * (d$status == 1) * (d$time <= t) * w,
                                           (d$a == 1) * (d$status == 1) * (d$time <= t) * w))
    # Columns: level 0 at each time, then level 1 at each time.
    k <- length(times)
    phi <- cbind(sapply(seq_len(k), function(j) phi[1:n, j]),
                 sapply(seq_len(k), function(j) phi[n + 1:n, j]))
    list(phi = phi, est = colMeans(phi))
  }
  base <- estimate(ones, ones)
  standard_errors <- function(h) {
    deriv <- function(which) {
      t(sapply(seq_len(n), function(u) {
        up <- ones; up[u] <- 1 + h
        down <- ones; down[u] <- 1 - h
        f <- function(w) if (which == "c") estimate(w, ones)$est else estimate(ones, w)$est
        (f(up) - f(down)) / (2 * h)
      }))
    }
    inf <- sweep(base$phi, 2, base$est) + n * (deriv("c") + deriv("a"))
    k <- length(times)
    se <- sqrt(colSums(inf^2)) / n
    diff <- sqrt(colSums((inf[, k + 1:k, drop = FALSE] - inf[, 1:k, drop = FALSE])^2)) / n
    list(se0 = se[1:k], se1 = se[k + 1:k], diff_se = diff)
  }
  fine <- standard_errors(1e-4)
  coarse <- standard_errors(1e-3)
  rel <- function(a, b) max(abs(unlist(a) - unlist(b)) / abs(unlist(b)))
  list(name = s$name, censor = s$censor, risk0 = base$est[seq_along(times)],
       risk1 = base$est[length(times) + seq_along(times)],
       reweighting = fine, step_error = rel(coarse, fine))
}

out <- list(
  versions = list(R = as.character(getRversion()),
                  survival = as.character(packageVersion("survival")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  scenarios = lapply(ref$scenarios, scenario))
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, na = "null"))
