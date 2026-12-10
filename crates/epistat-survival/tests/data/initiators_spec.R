# The Initiators specification against TrialEmulation::initiators(estimand_type
# = "PP") on a person-period table: the follow-up time interacted with the
# assigned treatment, trials started only between a first and a last period,
# and the summary of the weights of the expanded trials.
#
# The table is simulated as in trial_msm.R, with fewer persons. For each
# analysis the file holds the outcome model's coefficients with their names,
# its cluster-robust covariance, and n, sum, min, max, mean, standard
# deviation and effective sample size of the weights of data_preparation's
# expanded trials. Numbers are written with 17 digits.
# Run: Rscript initiators_spec.R > initiators_spec.json
suppressMessages({
  library(jsonlite)
  library(data.table)
  library(TrialEmulation)
  library(sandwich)
})
set.seed(20261210)
n <- 300
periods <- 0:6
rows <- vector("list", n)
for (i in seq_len(n)) {
  x1 <- rbinom(1, 1, 0.5)
  age <- runif(1, 30, 60)
  a_prev <- 0
  x2 <- rnorm(1)
  ever <- 0
  out <- list()
  for (p in periods) {
    x2 <- 0.6 * x2 + 0.3 * a_prev + rnorm(1, 0, 0.8)
    pa <- plogis(if (a_prev == 1) 1.2 + 0.5 * x2 else -1.3 + 0.6 * x2 + 0.4 * x1)
    a <- rbinom(1, 1, pa)
    y <- rbinom(1, 1, plogis(-3.2 - 0.5 * a + 0.35 * x2 + 0.3 * x1 + 0.1 * p))
    cens <- rbinom(1, 1, plogis(-3 + 0.4 * x1 + 0.3 * x2))
    out[[length(out) + 1]] <- data.frame(id = i, period = p, treatment = a, x1 = x1,
      x2 = round(x2, 4), age_s = round((age + p) / 60, 4), outcome = y,
      censored = cens, eligible = as.integer(ever == 0))
    ever <- ever + a
    a_prev <- a
    if (y == 1 || cens == 1) break
  }
  rows[[i]] <- do.call(rbind, out)
}
d <- do.call(rbind, rows)

common <- list(id = "id", period = "period", treatment = "treatment",
  outcome = "outcome", eligible = "eligible", estimand_type = "PP",
  outcome_cov = ~x1 + x2 + age_s, switch_d_cov = ~x1 + x2 + age_s,
  switch_n_cov = ~x1)

analysis <- function(name, prep_args, fit_args) {
  dir <- tempfile(); dir.create(dir)
  prep <- do.call(data_preparation, c(list(d), common, prep_args,
    list(data_dir = dir, quiet = TRUE)))
  dir2 <- tempfile(); dir.create(dir2)
  fit <- do.call(initiators, c(list(d), common, prep_args, fit_args,
    list(data_dir = dir2, quiet = TRUE)))
  w <- prep$data$weight
  list(
    name = name,
    msm_names = names(coef(fit$model)),
    msm_coef = as.numeric(coef(fit$model)),
    msm_vcov = as.numeric(fit$robust$matrix),
    weights = list(n = length(w), sum = sum(w), min = min(w), max = max(w),
      mean = mean(w), sd = sd(w), ess = sum(w)^2 / sum(w^2))
  )
}

out <- list(
  versions = list(R = as.character(getRversion()),
    TrialEmulation = as.character(packageVersion("TrialEmulation")),
    sandwich = as.character(packageVersion("sandwich")),
    jsonlite = as.character(packageVersion("jsonlite"))),
  data = as.list(d),
  analyses = list(
    analysis("interaction", list(),
      list(model_var = "assigned_treatment",
        include_followup_time = ~followup_time + I(followup_time^2) +
          assigned_treatment:followup_time,
        include_trial_period = ~trial_period)),
    analysis("periods", list(first_period = 1, last_period = 4,
        use_censor_weights = TRUE, cense = "censored",
        cense_d_cov = ~x1 + x2 + age_s, cense_n_cov = ~x1, pool_cense = "none"),
      list(model_var = "assigned_treatment"))))
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, na = "null"))
