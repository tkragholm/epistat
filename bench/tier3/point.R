# The R side of the tier 3 benchmark of the estimators for a treatment given
# once: one process runs one method on one size and writes the numbers the Rust
# side writes, so that ../tier1/compare.R can check that both solved the same
# problem. The data file comes from the Rust program
# (crates/epistat-causal/benches/tier3_point.rs).
#
# Usage: Rscript point.R N METHOD SCRATCH
# Environment: OUT (results, default SCRATCH/out) and REPS (timed repetitions,
# default 3).
suppressMessages({
  library(data.table)
  library(stdReg)
  library(WeightIt)
})
args <- commandArgs(TRUE)
n <- as.integer(args[1]); method <- args[2]; scratch <- args[3]
out <- Sys.getenv("OUT", file.path(scratch, "out"))
reps <- as.integer(Sys.getenv("REPS", "3"))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
d <- as.data.frame(fread(file.path(scratch, sprintf("ptd_%d.csv", n))))
timed <- function(f) {
  times <- numeric(reps)
  for (i in seq_len(reps)) {
    t0 <- proc.time()[["elapsed"]]
    value <- f()
    times[i] <- proc.time()[["elapsed"]] - t0
  }
  list(times = times, value = value)
}
tight <- glm.control(epsilon = 1e-14, maxit = 100)
r <- switch(method,
  gcomp = timed(function() {
    fit <- glm(y ~ a * x1 + x2, family = binomial, data = d, control = tight)
    s <- stdGlm(fit, data = d, X = "a", x = c(1, 0))
    c(mean1 = s$est[1], mean0 = s$est[2],
      se_mean1 = sqrt(s$vcov[1, 1]), se_mean0 = sqrt(s$vcov[2, 2]))
  }),
  ipw = timed(function() {
    w <- weightit(a ~ x1 + x2, data = d, method = "glm", estimand = "ATE",
                  control = tight)
    f <- lm_weightit(y ~ 0 + factor(a), data = d, weightit = w)
    v <- vcov(f)
    c(mean1 = coef(f)[[2]], mean0 = coef(f)[[1]],
      se_mean1 = sqrt(v[2, 2]), se_mean0 = sqrt(v[1, 1]))
  }),
  dr_clever = timed(function() {
    e <- fitted(glm(a ~ x1 + x2, family = binomial, data = d, control = tight))
    d$h1 <- d$a / e
    d$h0 <- (1 - d$a) / (1 - e)
    fit <- glm(y ~ a * x1 + x2 + h1 + h0, family = binomial, data = d, control = tight)
    d1 <- transform(d, a = 1, h1 = 1 / e, h0 = 0)
    d0 <- transform(d, a = 0, h1 = 0, h0 = 1 / (1 - e))
    c(mean1 = mean(predict(fit, d1, type = "response")),
      mean0 = mean(predict(fit, d0, type = "response")))
  }),
  stop("unknown method ", method))
values <- setNames(unname(r$value),
                   c("mean1", "mean0", "se_mean1", "se_mean0")[seq_along(r$value)])
fwrite(data.table(name = names(values), value = sprintf("%.17g", as.numeric(values))),
       file.path(out, sprintf("r_%s_%d.csv", method, n)), quote = FALSE)
path <- file.path(out, "r_times.csv")
fwrite(data.table(n = n, method = method, reps = length(r$times),
                  median_s = median(r$times), min_s = min(r$times)),
       path, append = file.exists(path))
