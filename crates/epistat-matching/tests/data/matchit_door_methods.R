# The methods and options of treatment::match_groups beyond the core ones,
# checked against MatchIt 4.8.2's matchit() on lalonde: mahvars, a variable
# ratio, Mahalanobis distances, a distance matrix, discard and reestimate,
# the covariate balancing propensity score, genetic matching with its
# weights pinned, CEM with k:k pairs, cardinality and profile matching, and
# sampling weights.
#
# The data are those of matchit_door.R: lalonde with 1e-6 times the row
# number added to age, so that no two units share a propensity score. The
# sampling weights are 0.5 + (row mod 7) / 4, by 1-based row.
#
# Every run is matchit() with the options named in its comment, and the file
# holds what the test compares: the weights with normalize = FALSE and
# TRUE, the distance, match.matrix as 0-based rows, the subclass of every
# row, and the discarded rows. Genetic matching orders the matches of one
# focal unit in a way of its own, so the test compares them as sets.
#
# Genetic matching's search draws from R's generator, so its weights are
# pinned to 1 by a range of relative width 2e-9 (Domains), and the crate's
# search, with a population of 0, evaluates its starting weights, which are
# 1. The match for those weights is then determined. The run is 1:1 without
# replacement. With a ratio of 2 and replacement, matchit() and the crate
# chose different controls among untreated units that differ only in the
# jittered age; r_genetic.rs checks those forms on data jittered more.
#
# Cardinality matching's optimum is a size, not a set: units that are
# interchangeable can be swapped. The file holds the numbers of treated and
# untreated units HiGHS selected, and the weights.
#
# Run from the crate directory:
#   PATH=/opt/homebrew/opt/r/bin:$PATH Rscript tests/data/matchit_door_methods.R
suppressMessages({
  library(MatchIt)
  library(jsonlite)
})
set.seed(20261128)

data(lalonde, package = "MatchIt")
d <- lalonde
d$age <- d$age + 1e-6 * seq_len(nrow(d))
d$sw <- 0.5 + (seq_len(nrow(d)) %% 7) / 4
fml <- treat ~ age + educ + race + married + nodegree + re74 + re75
num <- treat ~ age + educ + married + nodegree + re74 + re75
ids <- rownames(d)
row0 <- function(names) match(names, ids) - 1L

ps <- glm(fml, data = d, family = binomial)$fitted.values
pair_matrix <- abs(outer(ps[d$treat == 1], ps[d$treat == 0], "-"))

# The just-identified covariate balancing score for the ATT is the root of
# its balance conditions, sum over the treated of x minus sum over the
# untreated of x exp(x'b), with x the design of the formula and its
# intercept. CBPS() stops short of it at optim()'s tolerance, so the root is
# found here by Newton's method on the standardised design (the same column
# space, so the same scores), from the logistic fit, until no step exceeds
# 1e-13, and matchit() is run on it as a score.
cbps_root <- function() {
  x <- model.matrix(fml, d)
  x[, -1] <- scale(x[, -1])
  t <- d$treat == 1
  b <- coef(glm.fit(x, d$treat, family = binomial()))
  for (i in 1:100) {
    e <- as.vector(exp(x[!t, ] %*% b))
    f <- colSums(x[t, , drop = FALSE]) - colSums(x[!t, , drop = FALSE] * e)
    jac <- -crossprod(x[!t, , drop = FALSE] * e, x[!t, , drop = FALSE])
    step <- solve(jac, f)
    b <- b - step
    if (max(abs(step)) < 1e-13) break
  }
  stopifnot(max(abs(step)) < 1e-13)
  as.vector(plogis(x %*% b))
}
ps_cbps <- cbps_root()

run <- function(name, args) {
  args$data <- d
  m <- suppressWarnings(do.call(matchit, args))
  raw <- suppressWarnings(do.call(matchit, c(args, list(normalize = FALSE))))
  out <- list(name = name, weights_raw = unname(raw$weights),
              weights = unname(m$weights))
  if (!is.null(m$distance)) out$distance <- unname(m$distance)
  if (!is.null(m$match.matrix)) {
    mm <- m$match.matrix
    out$matches <- lapply(seq_len(nrow(mm)), function(i) {
      got <- mm[i, ]
      list(focal = row0(rownames(mm)[i]), matched = I(row0(got[!is.na(got)])))
    })
  }
  if (!is.null(m$subclass)) {
    out$subclass <- as.list(unname(ifelse(is.na(m$subclass), NA, as.integer(m$subclass))))
  }
  out$discarded <- I(which(m$discarded) - 1L)
  out
}

runs <- list(
  # mahvars: the Mahalanobis distance of four covariates within a caliper of
  # 0.25 standard deviations of the propensity score.
  run("mahvars", list(fml, method = "nearest", mahvars = ~ age + educ + re74 + re75,
                      caliper = 0.25)),
  # A variable ratio of 2 on average, 1 to 3 per treated unit.
  run("variable_ratio", list(fml, method = "nearest", ratio = 2, min.controls = 1,
                             max.controls = 3)),
  run("variable_ratio_atc", list(fml, method = "nearest", ratio = 2, min.controls = 1,
                                 max.controls = 3, estimand = "ATC")),
  # Mahalanobis distances of the numeric covariates.
  run("mahalanobis", list(num, method = "nearest", distance = "mahalanobis")),
  run("robust_mahalanobis", list(num, method = "nearest", distance = "robust_mahalanobis")),
  # A distance matrix of the absolute differences of the propensity
  # scores: matched in the data order, as matchit() matches a matrix.
  run("matrix", list(fml, method = "nearest", distance = pair_matrix)),
  run("matrix_optimal", list(fml, method = "optimal", distance = pair_matrix, tol = 1e-9)),
  # discard and reestimate.
  run("discard_both", list(fml, method = "nearest", discard = "both")),
  run("discard_treated_atc", list(fml, method = "nearest", discard = "treated",
                                  estimand = "ATC")),
  run("discard_control_reestimate", list(fml, method = "nearest", discard = "control",
                                         reestimate = TRUE)),
  run("discard_treated_subclass", list(fml, method = "subclass", discard = "treated")),
  # The covariate balancing propensity score, just identified: matchit()'s
  # own fit, and nearest neighbour matching on the root of its conditions.
  run("cbps_exact", list(fml, method = "nearest", distance = "cbps",
                         distance.options = list(method = "exact"))),
  run("cbps_exact_root", list(fml, method = "nearest", distance = ps_cbps)),
  # Genetic matching with the weights pinned to 1, the numeric covariates
  # and the propensity score as matching variables.
  run("genetic", list(num, method = "genetic", pop.size = 6, max.generations = 1,
                      wait.generations = 1,
                      Domains = cbind(rep(1 - 1e-9, 7), rep(1 + 1e-9, 7)),
                      starting.values = rep(1, 7))),
  # CEM with k:k pairs on the Mahalanobis distance, matchit()'s default.
  run("cem_k2k", list(fml, method = "cem", k2k = TRUE)),
  run("cem_k2k_atc", list(fml, method = "cem", k2k = TRUE, estimand = "ATC")),
  # Sampling weights: in the propensity model, and in the weights of
  # subclasses and strata.
  run("sampling_nearest", list(fml, method = "nearest", s.weights = ~sw)),
  run("sampling_subclass_ate", list(fml, method = "subclass", estimand = "ATE",
                                    s.weights = ~sw)),
  run("sampling_exact", list(treat ~ race + married + nodegree, method = "exact",
                             s.weights = ~sw)),
  run("sampling_full_atc", list(fml, method = "full", estimand = "ATC", s.weights = ~sw,
                                tol = 1e-9))
)

# Cardinality and profile matching: the sizes of the subsets.
cardinality <- function(name, args) {
  args$data <- d
  args$method <- "cardinality"
  args$solver <- "highs"
  m <- suppressWarnings(do.call(matchit, args))
  w <- m$weights
  list(name = name,
       selected_treated = sum(w > 0 & d$treat == 1),
       selected_control = sum(w > 0 & d$treat == 0),
       weights = unname(w))
}
cardinality_runs <- list(
  cardinality("cardinality", list(num, ratio = 1, tols = 0.1)),
  cardinality("profile_att", list(num, ratio = NA, tols = 0.1))
)

out <- list(
  versions = list(r = R.version.string,
                  matchit = as.character(packageVersion("MatchIt")),
                  optmatch = as.character(packageVersion("optmatch")),
                  matching = as.character(packageVersion("Matching")),
                  cbps = as.character(packageVersion("CBPS")),
                  highs = as.character(packageVersion("highs")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  data = list(id = ids, treat = d$treat, age = d$age, educ = d$educ,
              race = as.character(d$race), married = d$married,
              nodegree = d$nodegree, re74 = d$re74, re75 = d$re75, sw = d$sw,
              ps = unname(ps), ps_cbps = ps_cbps),
  runs = runs,
  cardinality = cardinality_runs
)
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
write_json(out, file.path(dirname(script), "matchit_door_methods.json"), digits = 17,
           na = "null", auto_unbox = TRUE)
