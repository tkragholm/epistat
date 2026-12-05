# Reference values for epistat_inference::simulation: rsimsum::simsum's mean
# estimate, bias, empirical and model standard errors, relative error in the
# model standard error and coverage, with their Monte Carlo standard errors.
# The replicates are the mean of 30 normal values with its usual standard
# error, the same with a standard error 20 percent too small, and a
# difference whose true value changes from replicate to replicate, at the
# levels 0.95 and 0.9.
# Run: Rscript simsum.R > simsum.json
suppressMessages({
  library(jsonlite)
  library(rsimsum)
})
set.seed(20261205)
reps <- 400
draws <- replicate(reps, {
  x <- rnorm(30, 0.5, 2)
  c(mean(x), sd(x) / sqrt(30))
})
truth <- runif(reps, -1, 1)
shifted <- truth + rnorm(reps, 0.05, 0.3)
cases <- list(
  list(name = "mean", b = draws[1, ], se = draws[2, ], true = 0.5, level = 0.95),
  list(name = "small_se", b = draws[1, ], se = 0.8 * draws[2, ], true = 0.5, level = 0.95),
  list(name = "per_replicate", b = shifted, se = rep(0.28, reps) + 0.04 * draws[2, ],
       true = truth, level = 0.9)
)
out <- lapply(cases, function(case) {
  data <- data.frame(b = case$b, se = case$se, truth = case$true)
  s <- simsum(data, estvarname = "b", se = "se", true = if (length(case$true) == 1) case$true else "truth",
              control = list(level = case$level))
  t <- tidy(s)
  get <- function(stat) list(value = t$est[t$stat == stat], mcse = t$mcse[t$stat == stat])
  list(name = case$name, estimates = I(case$b), se = I(case$se), truth = I(case$true),
       level = case$level, nsim = t$est[t$stat == "nsim"], mean = get("thetamean"),
       bias = get("bias"), empse = get("empse"), modelse = get("modelse"),
       relerror = get("relerror"), cover = get("cover"))
})
cat(toJSON(list(r = R.version.string, rsimsum = as.character(packageVersion("rsimsum")),
                cases = out), auto_unbox = TRUE, digits = I(17), na = "null"))
