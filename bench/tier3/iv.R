# The R side of the tier 3 benchmark of the instrumental variable estimators:
# one process runs one method on one size and writes the numbers the Rust side
# writes, so that ../tier1/compare.R can check that both solved the same problem.
# The data file comes from the Rust program
# (crates/epistat-causal/benches/tier3_iv.rs).
#
# Usage: Rscript iv.R N METHOD SCRATCH
# Environment: OUT (results, default SCRATCH/out) and REPS (timed repetitions,
# default 3).
suppressMessages({library(data.table); library(AER); library(sandwich); library(ivmodel)})
args <- commandArgs(TRUE)
n <- as.integer(args[1]); method <- args[2]; scratch <- args[3]
out <- Sys.getenv("OUT", file.path(scratch, "out"))
reps <- as.integer(Sys.getenv("REPS", "3"))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
d <- fread(file.path(scratch, sprintf("ivd_%d.csv", n)))
timed <- function(f) {
  times <- numeric(reps)
  for (i in seq_len(reps)) {
    t0 <- proc.time()[["elapsed"]]
    value <- f()
    times[i] <- proc.time()[["elapsed"]] - t0
  }
  list(times = times, value = value)
}
r <- switch(method,
  iv_2sls = timed(function() {
    fit <- ivreg(y ~ a1 + a2 + x | z1 + z2 + z3 + x, data = d)
    s <- summary(fit, vcov. = sandwich, diagnostics = TRUE)
    coef(fit)[c("a1", "a2", "(Intercept)", "x")]
  }),
  iv_tsri = timed(function() {
    v <- residuals(lm(a1 ~ x + z1 + z3, data = d))
    coef(glm(yb ~ a1 + x + v, family = binomial, data = cbind(d, v = v)))[
      c("a1", "(Intercept)", "x", "v")]
  }),
  iv_weak = timed(function() {
    fit <- ivmodel(Y = d$y, D = d$a1, Z = cbind(d$z1, d$z3), X = d$x)
    c(AR.test(fit, beta0 = 0.5)$Fstat, drop(CLR(fit, beta0 = 0.5)$test.stat))
  }),
  stop("unknown method ", method))
values <- setNames(unname(r$value), paste0("coef", seq_along(r$value) - 1))
fwrite(data.table(name = names(values), value = sprintf("%.17g", as.numeric(values))),
       file.path(out, sprintf("r_%s_%d.csv", method, n)), quote = FALSE)
path <- file.path(out, "r_times.csv")
fwrite(data.table(n = n, method = method, reps = length(r$times),
                  median_s = median(r$times), min_s = min(r$times)),
       path, append = file.exists(path))
