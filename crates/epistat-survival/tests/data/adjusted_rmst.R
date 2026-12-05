# The restricted mean survival time of standardised and doubly robust curves,
# against adjustedCurves::adjusted_rmst with method "direct" and "aiptw".
#
# Data: the "km" and "cox" scenarios of aipw_surv.R, read from aipw_surv.json,
# with the same models: a Cox model of the event with the treatment and the
# covariates (Breslow ties), a logistic model of the treatment, and the
# censoring by Kaplan-Meier in each arm or by a Cox model.
#
# adjusted_rmst gives the areas but no standard error without a bootstrap. The
# areas are therefore also written out here from riskRegression::ate, the
# g-formula at every event time up to tau and the augmented estimator at every
# exit time up to tau (the times at which each curve can change), with their
# influence values (iid = TRUE, known.nuisance = TRUE). The area is
#   tau - sum_s w_s F(t_s),   w_s = t_{s+1} - t_s, the last up to tau,
# its influence -sum_s w_s IF_s, and the standard error sqrt(sum IF^2), ate's
# rule. The difference is treated minus untreated; the ratio's standard error
# is that of its logarithm.
# Numbers are written with 17 digits; the versions are in the file.
# Run: Rscript adjusted_rmst.R > adjusted_rmst.json
suppressMessages({
  library(jsonlite)
  library(survival)
  library(prodlim)
  library(riskRegression)
  library(adjustedCurves)
})
ref <- fromJSON("aipw_surv.json", simplifyVector = FALSE)
tau <- 5

area <- function(r, est, times) {
  m <- as.data.frame(r$meanRisk)
  w <- diff(c(times, tau))
  out <- list()
  inf <- list()
  for (lev in c("0", "1")) {
    f <- m$estimate[m$estimator == est & m$treatment == lev]
    out[[lev]] <- tau - sum(w * f)
    inf[[lev]] <- -drop(r$iid[[est]][[lev]] %*% w)
    # ate's own standard error is sqrt(sum iid^2) at each time; a time
    # before the first event has a standard error of 0.
    se_t <- m$se[m$estimator == est & m$treatment == lev]
    gap <- abs(sqrt(colSums(r$iid[[est]][[lev]]^2)) - se_t) / pmax(se_t, 1e-300)
    stopifnot(max(gap) < 1e-10)
  }
  d <- inf[["1"]] - inf[["0"]]
  l <- inf[["1"]] / out[["1"]] - inf[["0"]] / out[["0"]]
  list(rmst0 = out[["0"]], rmst1 = out[["1"]],
       se0 = sqrt(sum(inf[["0"]]^2)), se1 = sqrt(sum(inf[["1"]]^2)),
       diff = out[["1"]] - out[["0"]], diff_se = sqrt(sum(d^2)),
       ratio = out[["1"]] / out[["0"]], log_ratio_se = sqrt(sum(l^2)))
}

scenario <- function(s) {
  d <- data.frame(time = unlist(s$time), status = unlist(s$status),
                  a = factor(unlist(s$a), levels = c(0, 1)),
                  x1 = unlist(s$x1), x2 = unlist(s$x2))
  fy <- coxph(Surv(time, status) ~ a + x1 + x2, data = d, x = TRUE, y = TRUE, ties = "breslow")
  fa <- glm(a ~ x1 + x2, data = d, family = binomial)
  fc <- if (s$censor == "km") {
    prodlim(Hist(time, status) ~ a, data = transform(d, status = 1L - status))
  } else {
    coxph(Surv(time, status == 0) ~ a + x1 + x2, data = d, x = TRUE, y = TRUE, ties = "breslow")
  }
  # adjustedCurves takes a Cox model of the censoring; the Kaplan-Meier curve
  # in each arm is the Cox model stratified by arm without covariates.
  fc_cox <- if (s$censor == "km") {
    coxph(Surv(time, status == 0) ~ strata(a), data = d, x = TRUE, y = TRUE, ties = "breslow")
  } else fc
  events <- sort(unique(d$time[d$status == 1 & d$time <= tau]))
  exits <- sort(unique(d$time[d$time <= tau]))
  g <- ate(fy, treatment = "a", data = d, times = events, estimator = "GFORMULA",
           se = TRUE, iid = TRUE, verbose = FALSE)
  a <- suppressWarnings(ate(fy, treatment = fa, censor = fc, data = d, times = exits,
                            estimator = "AIPTW", known.nuisance = TRUE, se = TRUE,
                            iid = TRUE, verbose = FALSE))
  ac <- function(adj) {
    r <- suppressWarnings(adjusted_rmst(adj, to = tau))
    c(r$rmst[r$group == 0], r$rmst[r$group == 1])
  }
  direct <- adjustedsurv(data = d, variable = "a", ev_time = "time", event = "status",
                         method = "direct", outcome_model = fy, conf_int = FALSE)
  aiptw <- suppressWarnings(adjustedsurv(data = d, variable = "a", ev_time = "time",
                                         event = "status", method = "aiptw",
                                         outcome_model = fy, treatment_model = fa,
                                         censoring_model = fc_cox, conf_int = FALSE))
  list(name = s$name, censor = s$censor, tau = tau, exits = exits,
       direct = area(g, "GFORMULA", events), aiptw = area(a, "AIPTW", exits),
       adjustedcurves_direct = ac(direct), adjustedcurves_aiptw = ac(aiptw))
}

out <- list(
  versions = list(R = as.character(getRversion()),
                  adjustedCurves = as.character(packageVersion("adjustedCurves")),
                  riskRegression = as.character(packageVersion("riskRegression")),
                  survival = as.character(packageVersion("survival")),
                  prodlim = as.character(packageVersion("prodlim")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  scenarios = lapply(ref$scenarios[1:2], scenario))
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, na = "null"))
