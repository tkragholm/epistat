# The R side of the tier 3 benchmark of regression-based mediation: one process
# runs one method on one size and writes the numbers the Rust side writes, so
# that ../tier1/compare.R can check that both solved the same problem. The data
# file comes from the Rust program
# (crates/epistat-causal/benches/tier3_mediation.rs).
#
# Usage: Rscript mediation.R N METHOD SCRATCH
# Environment: OUT (results, default SCRATCH/out) and REPS (timed repetitions,
# default 3).
suppressMessages({library(data.table); library(regmedint)})
args <- commandArgs(TRUE)
n <- as.integer(args[1]); method <- args[2]; scratch <- args[3]
out <- Sys.getenv("OUT", file.path(scratch, "out"))
reps <- as.integer(Sys.getenv("REPS", "3"))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
d <- as.data.frame(fread(file.path(scratch, sprintf("med_%d.csv", n))))
if (method != "med_linear_logistic") stop("unknown method ", method)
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
  f <- regmedint(data = d, yvar = "y", avar = "a", mvar = "m", cvar = c("x", "g"),
                 a0 = 0, a1 = 1, m_cde = 0, c_cond = c(mean(d$x), mean(d$g)),
                 mreg = "linear", yreg = "logistic", interaction = TRUE)
  summary(f)$summary_myreg
})
effects <- c("cde", "pnde", "tnie", "tnde", "pnie", "te")
values <- c(setNames(r$value[effects, "est"], effects),
            setNames(r$value[effects, "se"], paste0("se_", effects)))
fwrite(data.table(name = names(values), value = sprintf("%.17g", as.numeric(values))),
       file.path(out, sprintf("r_%s_%d.csv", method, n)), quote = FALSE)
path <- file.path(out, "r_times.csv")
fwrite(data.table(n = n, method = method, reps = length(r$times),
                  median_s = median(r$times), min_s = min(r$times)),
       path, append = file.exists(path))
