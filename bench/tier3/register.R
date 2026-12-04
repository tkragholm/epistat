# The R side of the tier 3 benchmark of epistat-register's hospital stays and
# as-of lookup, in the layout of bench/tier2/bench.R: one process runs one
# method on one size and writes the numbers the Rust side writes
# (crates/epistat-register/benches/tier3_register.rs describes the methods and
# writes the data file).
#
# Usage: Rscript register.R N METHOD SCRATCH
# Environment: OUT (results, default SCRATCH/out) and REPS (timed repetitions,
# default 3).
#
# stays: a contact begins a stay when its start is after the cumulative
#   maximum end of the person's earlier contacts plus one day.
# asof: data.table's rolling join to the nearest start, kept within 365 days.
suppressMessages(library(data.table))
args <- commandArgs(TRUE)
n <- as.integer(args[1]); method <- args[2]; scratch <- args[3]
out <- Sys.getenv("OUT", file.path(scratch, "out"))
reps <- as.integer(Sys.getenv("REPS", "3"))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
setDTthreads(0)
timed <- function(f) {
  times <- numeric(reps)
  for (i in seq_len(reps)) {
    t0 <- proc.time()[["elapsed"]]
    value <- f()
    times[i] <- proc.time()[["elapsed"]] - t0
  }
  list(times = times, value = value)
}
finish <- function(times, values) {
  d <- data.table(name = names(values), value = sprintf("%.17g", as.numeric(values)))
  fwrite(d, file.path(out, sprintf("r_%s_%d.csv", method, n)), quote = FALSE)
  path <- file.path(out, "r_times.csv")
  row <- data.table(n = n, method = method, reps = length(times),
                    median_s = median(times), min_s = min(times))
  fwrite(row, path, append = file.exists(path))
}
d <- fread(file.path(scratch, sprintf("st_%d.csv", n)))
for (j in names(d)) set(d, j = j, value = as.numeric(d[[j]]))
if (method == "stays") {
  r <- timed(function() {
    x <- copy(d)
    x[, reach := shift(cummax(end), fill = -Inf), by = person]
    x[, stay := cumsum(start > reach + 1)]
    x[, .(s = min(start), e = max(end)), by = stay]
  })
  finish(r$times, c(stays = nrow(r$value), days = sum(r$value$e - r$value$s)))
} else if (method == "asof") {
  r <- timed(function() {
    rec <- d[, .(person, day = start)]
    q <- data.table(person = 0:(n - 1), day = 11500)
    got <- rec[q, on = .(person, day), roll = "nearest", mult = "last", .(found = x.day)]
    got[!is.na(found) & abs(found - 11500) <= 365]
  })
  finish(r$times, c(found = nrow(r$value), day_sum = sum(r$value$found)))
} else {
  stop("unknown method ", method)
}
