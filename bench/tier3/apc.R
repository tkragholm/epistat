# The R side of the tier 3 benchmark of epistat-survival's age-period-cohort
# model, in the layout of bench/tier2/bench.R: one process runs one method on
# one size and writes the numbers the Rust side writes
# (crates/epistat-survival/benches/tier3_apc.rs describes the method and
# writes the data file).
#
# Usage: Rscript apc.R N METHOD SCRATCH
# Environment: OUT (results, default SCRATCH/out) and REPS (timed repetitions,
# default 3).
#
# apc: Epi::apc.fit with its defaults (ACP, five knots, person-time weights).
suppressMessages({library(Epi); library(data.table)})
args <- commandArgs(TRUE)
n <- as.integer(args[1]); method <- args[2]; scratch <- args[3]
out <- Sys.getenv("OUT", file.path(scratch, "out"))
reps <- as.integer(Sys.getenv("REPS", "3"))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
d <- as.data.frame(fread(file.path(scratch, sprintf("apc_%d.csv", n))))
stopifnot(method == "apc")
times <- numeric(reps)
for (i in seq_len(reps)) {
  t0 <- proc.time()[["elapsed"]]
  r <- apc.fit(d, npar = c(A = 5, P = 5, C = 5), print.AOV = FALSE)
  times[i] <- proc.time()[["elapsed"]] - t0
}
values <- c(drift = r$Drift[1, 1], deviance = r$Anova[4, "Mod. dev."])
fwrite(data.table(name = names(values), value = sprintf("%.17g", values)),
       file.path(out, sprintf("r_%s_%d.csv", method, n)), quote = FALSE)
path <- file.path(out, "r_times.csv")
fwrite(data.table(n = n, method = method, reps = reps, median_s = median(times),
                  min_s = min(times)), path, append = file.exists(path))
