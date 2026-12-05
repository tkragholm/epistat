# The R side of the tier 3 benchmark of g-estimation of a structural nested
# mean model: one process runs one method on one size and writes the numbers
# the Rust side writes, so that ../tier1/compare.R can check that both solved
# the same problem. The data file comes from the Rust program
# (crates/epistat-causal/benches/tier3_snm.rs).
#
# Usage: Rscript snm.R N METHOD SCRATCH
# Environment: OUT (results, default SCRATCH/out) and REPS (timed repetitions,
# default 3).
suppressMessages({
  library(data.table)
  library(DTRreg)
  library(gesttools)
})
args <- commandArgs(TRUE)
n <- as.integer(args[1]); method <- args[2]; scratch <- args[3]
out <- Sys.getenv("OUT", file.path(scratch, "out"))
reps <- as.integer(Sys.getenv("REPS", "3"))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
d <- as.data.frame(fread(file.path(scratch, sprintf("snmd_%d.csv", n))))
if (!method %in% c("gest", "gest_log")) stop("unknown method ", method)
timed <- function(f) {
  times <- numeric(reps)
  for (i in seq_len(reps)) {
    t0 <- proc.time()[["elapsed"]]
    value <- f()
    times[i] <- proc.time()[["elapsed"]] - t0
  }
  list(times = times, value = value)
}
# The log blip of y > 1.5 by gesttools, on the data in long form with one
# treatment model with every term by stage, which is one per stage.
if (method == "gest_log") {
  long <- data.frame(id = rep(seq_len(n), each = 2), time = rep(1:2, n),
                     Y = rep(as.numeric(d$y > 1.5), each = 2), A = c(rbind(d$a1, d$a2)),
                     L = c(rbind(d$x1, d$x2)))
}
r <- if (method == "gest_log") timed(function() {
  fit <- suppressMessages(suppressWarnings(gestSingle(
    long, idvar = "id", timevar = "time", Yn = "Y", An = "A",
    outcomemodels = list("Y ~ A + L + A:L", "Y ~ A + L + A:L"),
    propensitymodel = "A ~ L * as.factor(time)", type = 4, EfmVar = "L")))
  unname(fit$psi)
}) else timed(function() {
  fit <- suppressMessages(DTRreg(d$y, blip.mod = list(~x1, ~x2),
                                 treat.mod = list(a1 ~ x1, a2 ~ x2),
                                 tf.mod = list(~x1, ~x1 + x2), data = d, method = "gest",
                                 weight = "none", var.estim = "sandwich", dtr = FALSE))
  unname(unlist(fit$psi))
})
values <- setNames(r$value, paste0("psi", seq_along(r$value) - 1))
fwrite(data.table(name = names(values), value = sprintf("%.17g", as.numeric(values))),
       file.path(out, sprintf("r_%s_%d.csv", method, n)), quote = FALSE)
path <- file.path(out, "r_times.csv")
fwrite(data.table(n = n, method = method, reps = length(r$times),
                  median_s = median(r$times), min_s = min(r$times)),
       path, append = file.exists(path))
