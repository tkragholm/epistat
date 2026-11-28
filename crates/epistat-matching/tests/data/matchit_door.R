# Treatment-group matching through the front door, treatment::match_groups,
# checked against MatchIt 4.8.2's matchit() on lalonde.
#
# lalonde has units with identical covariates and so identical propensity
# scores, and matchit() breaks ties between candidates at one distance by a
# rule that is not its documented row order (see matchit_nearest.R). The
# data here add 1e-6 times the row number to age, which separates every
# score (the smallest gap is about 4e-9, far above the 1e-12 to which the
# crate's fit agrees with glm's) and changes no covariate in a way that
# matters.
#
# The runs, each under the ATT and the ATC, on a logistic propensity score
# of age, educ, race, married, nodegree, re74 and re75:
#   nearest 1:1 without replacement (the default), 1:1 with replacement,
#   1:2 without replacement, 1:1 with a caliper of 0.2 standard deviations;
#   optimal 1:1 on the score, whose optimum is not unique: pairs on a line
#   can be exchanged at no cost (crossing pairs), and lalonde's Mahalanobis
#   distances have near ties as well, so its total distance is compared;
#   full matching, also under the ATE;
#   subclassification into 6 subclasses, also under the ATE.
# Optimal and full matching are run with tol = 1e-9, so that optmatch's
# rounding of the distances to integers does not leave it short of the
# optimum, as its default of 1e-3 does here.
# For every run the file holds the weights with normalize = FALSE and
# TRUE, the distance (for a score distance), match.matrix as 0-based rows
# (for pairs) and the subclass of every row (for subclasses). Full matching
# on one score has many optima too, since two subclasses of one treated and
# one control unit can exchange their controls at no cost, so for optimal
# and full matching the total distance is written as well: the sum over
# pairs, or over subclasses of the distances between their treated and
# control units.
#
# Run from the crate directory:
#   PATH=/opt/homebrew/opt/r/bin:$PATH Rscript tests/data/matchit_door.R
suppressMessages({
  library(MatchIt)
  library(jsonlite)
})
set.seed(20261128)

data(lalonde, package = "MatchIt")
d <- lalonde
d$age <- d$age + 1e-6 * seq_len(nrow(d))
fml <- treat ~ age + educ + race + married + nodegree + re74 + re75
ids <- rownames(d)
row0 <- function(names) match(names, ids) - 1L

run <- function(name, method, estimand, ratio = 1, replace = FALSE,
                caliper = NULL, distance = "glm") {
  args <- list(fml, data = d, method = method, distance = distance,
               estimand = estimand)
  if (method %in% c("nearest", "optimal")) args$ratio <- ratio
  if (method == "nearest") args$replace <- replace
  if (method %in% c("optimal", "full")) args$tol <- 1e-9
  if (!is.null(caliper)) args$caliper <- caliper
  m <- suppressWarnings(do.call(matchit, args))
  raw <- suppressWarnings(do.call(matchit, c(args, list(normalize = FALSE))))
  out <- list(name = name, method = method, estimand = estimand,
              ratio = ratio, replace = replace,
              caliper = if (is.null(caliper)) NA else caliper,
              distance_kind = distance,
              weights_raw = unname(raw$weights),
              weights = unname(m$weights))
  if (!is.null(m$distance)) out$distance <- unname(m$distance)
  if (!is.null(m$match.matrix)) {
    mm <- m$match.matrix
    out$matches <- lapply(seq_len(nrow(mm)), function(i) {
      got <- mm[i, ]
      list(focal = row0(rownames(mm)[i]), matched = as.list(row0(got[!is.na(got)])))
    })
    pairs <- which(!is.na(mm), arr.ind = TRUE)
    out$total <- sum(abs(m$distance[match(rownames(mm)[pairs[, 1]], ids)] -
                         m$distance[match(mm[pairs], ids)]))
  }
  if (method %in% c("full", "subclass")) {
    out$subclass <- as.list(unname(ifelse(is.na(m$subclass), NA, as.integer(m$subclass))))
    if (method == "full") {
      sub <- m$subclass
      out$total <- sum(vapply(levels(sub), function(s) {
        members <- which(sub == s)
        t <- members[d$treat[members] == 1]
        c <- members[d$treat[members] == 0]
        sum(abs(outer(m$distance[t], m$distance[c], "-")))
      }, numeric(1)))
    }
  }
  out
}

runs <- list()
for (est in c("ATT", "ATC")) {
  tag <- tolower(est)
  runs <- c(runs, list(
    run(paste0("nearest_", tag), "nearest", est),
    run(paste0("nearest_replace_", tag), "nearest", est, replace = TRUE),
    run(paste0("nearest_ratio2_", tag), "nearest", est, ratio = 2),
    run(paste0("nearest_caliper_", tag), "nearest", est, caliper = 0.2),
    run(paste0("optimal_", tag), "optimal", est),
    run(paste0("full_", tag), "full", est),
    run(paste0("subclass_", tag), "subclass", est)
  ))
}
runs <- c(runs, list(run("full_ate", "full", "ATE"), run("subclass_ate", "subclass", "ATE")))

out <- list(
  versions = list(r = R.version.string,
                  matchit = as.character(packageVersion("MatchIt")),
                  optmatch = as.character(packageVersion("optmatch")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  data = list(id = ids, treat = d$treat, age = d$age, educ = d$educ,
              race = as.character(d$race), married = d$married,
              nodegree = d$nodegree, re74 = d$re74, re75 = d$re75),
  runs = runs
)
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
write_json(out, file.path(dirname(script), "matchit_door.json"), digits = 17,
           na = "null", auto_unbox = TRUE)
