# The R side of the tier 3 benchmark of treatment weights over periods and
# the marginal structural model: one process runs one method on one size and
# writes the numbers the Rust side writes, so that ../tier1/compare.R can
# check that both solved the same problem. The data file comes from the Rust
# program (crates/epistat-causal/benches/tier3_msm.rs).
#
# msm_pooled: ipw::ipwtm with pooled models and stabilised weights, then glm
# of the outcome in each period on the cumulative treatment and the period;
# the coefficients are compared. msm_period: WeightIt::weightitMSM with a
# model per period on the data in wide form, then glm_weightit of the outcome
# at the end with the M-estimation variance; the coefficients and their
# standard errors are compared.
#
# Usage: Rscript msm.R N METHOD SCRATCH
# Environment: OUT (results, default SCRATCH/out) and REPS (timed repetitions,
# default 3).
suppressMessages({
  library(data.table)
  library(ipw)
  library(WeightIt)
})
args <- commandArgs(TRUE)
n <- as.integer(args[1]); method <- args[2]; scratch <- args[3]
out <- Sys.getenv("OUT", file.path(scratch, "out"))
reps <- as.integer(Sys.getenv("REPS", "3"))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
d <- as.data.frame(fread(file.path(scratch, sprintf("msmd_%d.csv", n))))
tight <- glm.control(epsilon = 1e-14, maxit = 100)
timed <- function(f) {
  times <- numeric(reps)
  for (i in seq_len(reps)) {
    t0 <- proc.time()[["elapsed"]]
    value <- f()
    times[i] <- proc.time()[["elapsed"]] - t0
  }
  list(times = times, value = value)
}
r <- if (method == "msm_pooled") {
  timed(function() {
    w <- suppressWarnings(ipwtm(exposure = a, family = "binomial", link = "logit",
                                numerator = ~ factor(period) + lag1,
                                denominator = ~ factor(period) + x + l + lag1,
                                id = id, timevar = period, type = "all", data = d))
    d$w <- w$ipw.weights
    m <- suppressWarnings(glm(yt ~ cum + factor(period), binomial, d, weights = w,
                              control = tight))
    c(setNames(unname(coef(m)), paste0("b", seq_along(coef(m)) - 1)))
  })
} else if (method == "msm_period") {
  timed(function() {
    wide <- reshape(d[, c("id", "period", "x", "l", "a", "cum", "y")], idvar = "id",
                    timevar = "period", direction = "wide", v.names = c("l", "a", "cum"))
    forms <- list(a.1 ~ x + l.1, a.2 ~ x + l.2 + a.1, a.3 ~ x + l.3 + a.2,
                  a.4 ~ x + l.4 + a.3)
    fit <- weightitMSM(forms, data = wide, method = "glm", stabilize = TRUE,
                       num.formula = list(~1, ~a.1, ~a.2, ~a.3), control = tight)
    m <- glm_weightit(y ~ cum.4, data = wide, weightit = fit, family = binomial,
                      vcov = "asympt", control = tight)
    b <- unname(coef(m))
    c(setNames(b, paste0("b", seq_along(b) - 1)),
      setNames(sqrt(diag(vcov(m))), paste0("se", seq_along(b) - 1)))
  })
} else {
  stop("unknown method ", method)
}
values <- r$value
fwrite(data.table(name = names(values), value = sprintf("%.17g", as.numeric(values))),
       file.path(out, sprintf("r_%s_%d.csv", method, n)), quote = FALSE)
path <- file.path(out, "r_times.csv")
fwrite(data.table(n = n, method = method, reps = length(r$times),
                  median_s = median(r$times), min_s = min(r$times)),
       path, append = file.exists(path))
