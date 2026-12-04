# The R side of the benchmarks of sparse binary data
# (crates/epistat-glm/benches/tier2_sparse.rs and
# crates/epistat-epi/benches/tier2_fisher.rs): detect_separation of
# detectseparation, confint() on a logistic glm, logistf with its profile
# penalised likelihood intervals and without them, and fisher.test over many tables. The
# files are written by the Rust programs (METHOD=gen_sbin and gen_fish). One
# process runs one method on one size and writes the numbers the Rust side
# writes.
#
# Usage: Rscript sparse_bench.R N METHOD SCRATCH
# Environment: OUT (results, default SCRATCH/out) and REPS (timed
# repetitions, default 3).
suppressMessages({ library(data.table); library(detectseparation); library(logistf) })
args <- commandArgs(TRUE)
n <- as.integer(args[1]); method <- args[2]; scratch <- args[3]
out <- Sys.getenv("OUT", file.path(scratch, "out"))
reps <- as.integer(Sys.getenv("REPS", "3"))
dir.create(out, showWarnings = FALSE, recursive = TRUE)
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
limits <- function(ci) {
  ci <- matrix(ci, ncol = 2)
  v <- c(rbind(ci[, 1], ci[, 2]))
  names(v) <- c(rbind(sprintf("lower%d", seq_len(nrow(ci)) - 1),
                      sprintf("upper%d", seq_len(nrow(ci)) - 1)))
  v
}

if (method == "fisher") {
  d <- fread(file.path(scratch, sprintf("fish_%d.csv", n)))
  r <- timed(function() {
    s <- c(0, 0)
    for (i in seq_len(nrow(d))) {
      t <- fisher.test(matrix(c(d$a[i], d$c[i], d$b[i], d$d[i]), 2))
      s <- s + c(t$p.value, t$conf.int[1])
    }
    s
  })
  finish(r$times, c(sum_p = r$value[1], sum_lower = r$value[2]))
} else {
  d <- fread(file.path(scratch, sprintf("sbin_%d.csv", n)))
  if (method == "separation") {
    r <- timed(function() glm(y ~ e + z + d, family = binomial(), data = d,
                              method = "detect_separation"))
    inf <- which(is.infinite(r$value$coefficients)) - 1
    finish(r$times, setNames(inf, sprintf("infinite%d", seq_along(inf) - 1)))
  } else if (method == "profile_confint") {
    fit <- suppressWarnings(glm(y ~ e + z + d, family = binomial(), data = d))
    r <- timed(function() suppressMessages(suppressWarnings(confint(fit))))
    finish(r$times, limits(r$value))
  } else if (method == "firth") {
    r <- timed(function() logistf(y ~ e + z + d, data = d))
    v <- c(setNames(coef(r$value), sprintf("coef%d", 0:3)),
           limits(cbind(r$value$ci.lower, r$value$ci.upper)))
    finish(r$times, v)
  } else if (method == "firth_fit") {
    r <- timed(function() logistf(y ~ e + z + d, data = d, pl = FALSE))
    finish(r$times, setNames(coef(r$value), sprintf("coef%d", 0:3)))
  } else stop("unknown method ", method)
}
