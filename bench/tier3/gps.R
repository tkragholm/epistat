# The R side of the tier 3 benchmark of the generalised propensity score
# weights: one process runs one method on one size and writes the numbers the
# Rust side writes, so that ../tier1/compare.R can check that both solved the
# same problem. The data file comes from the Rust program
# (crates/epistat-causal/benches/tier3_gps.rs).
#
# Usage: Rscript gps.R N METHOD SCRATCH
# Environment: OUT (results, default SCRATCH/out) and REPS (timed repetitions,
# default 3).
suppressMessages({library(data.table); library(WeightIt)})
args <- commandArgs(TRUE)
n <- as.integer(args[1]); method <- args[2]; scratch <- args[3]
out <- Sys.getenv("OUT", file.path(scratch, "out"))
reps <- as.integer(Sys.getenv("REPS", "3"))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
d <- as.data.frame(fread(file.path(scratch, sprintf("gpsd_%d.csv", n))))
d$a <- factor(d$a)
if (method != "gps_levels") stop("unknown method ", method)
timed <- function(f) {
  times <- numeric(reps)
  for (i in seq_len(reps)) {
    t0 <- proc.time()[["elapsed"]]
    value <- f()
    times[i] <- proc.time()[["elapsed"]] - t0
  }
  list(times = times, value = value)
}
r <- timed(function() {
  W <- weightit(a ~ x1 + x2, data = d, method = "glm", estimand = "ATE")
  fit <- glm_weightit(y ~ a, data = d, weightit = W)
  list(coef = unname(coef(fit)), se = unname(sqrt(diag(vcov(fit)))))
})
values <- c(setNames(r$value$coef, paste0("coef", 0:2)), setNames(r$value$se, paste0("se", 0:2)))
fwrite(data.table(name = names(values), value = sprintf("%.17g", as.numeric(values))),
       file.path(out, sprintf("r_%s_%d.csv", method, n)), quote = FALSE)
path <- file.path(out, "r_times.csv")
fwrite(data.table(n = n, method = method, reps = length(r$times),
                  median_s = median(r$times), min_s = min(r$times)),
       path, append = file.exists(path))
