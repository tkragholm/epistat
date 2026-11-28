# Balance on the result of treatment::match_groups, Matched::balance,
# checked against MatchIt 4.8.2's summary.matchit() and cobalt 5.1.0's
# bal.tab() on lalonde.
#
# The data are those of matchit_door.R: lalonde with 1e-6 times the row
# number added to age, so that no two units share a propensity score and
# nearest neighbour matching has one answer, and the sampling weights of
# matchit_door_methods.R, 0.5 + (row mod 7) / 4 by 1-based row.
#
# The runs, each on a logistic propensity score of age, educ, race,
# married, nodegree, re74 and re75:
#   nearest_att      1:1 nearest neighbour, the default;
#   nearest_atc      the same under the ATC;
#   full_ate         full matching under the ATE, tol = 1e-9;
#   subclass_att     subclassification into 6 subclasses;
#   sampling_nearest 1:1 nearest neighbour with the sampling weights.
# Full matching on one score has many optima, since two subclasses of one
# treated and one control unit can exchange their controls at no cost, and
# the crate's optimum is not optmatch's unit by unit. The full_ate run is
# therefore summarised on the crate's subclasses and weights, which
# r_matched_balance.rs writes to matchit_balance_full.json when run with
# --ignored: matchit()'s subclass and weights are replaced by them, and
# summary() and bal.tab() read the rest of the object as usual.
#
# For each run the file holds the weights matchit() gives (normalize =
# TRUE, its default), and from summary(m, un = TRUE, improvement = TRUE) the tables of
# all and matched data (for subclassification, across subclasses), the
# percent improvement and the sample sizes, and the summary as print()
# writes it 200 characters wide; from summary(m, standardize =
# FALSE) the eQQ mean and maximum; and from bal.tab(m, un = TRUE,
# disp.v.ratio = TRUE, disp.ks = TRUE, thresholds = c(m = 0.1, v = 2, ks =
# 0.05)) the balance table, across subclasses for subclassification, and
# except for subclassification, whose tallies bal.tab() gives by subclass,
# the three tallies and the variables with the greatest imbalance. A
# statistic R leaves out is null.
#
# Run from the crate directory:
#   PATH=/opt/homebrew/opt/r/bin:$PATH Rscript tests/data/matchit_balance.R
suppressMessages({
  library(MatchIt)
  library(cobalt)
  library(jsonlite)
})
set.seed(20261128)
options(width = 200)

data(lalonde, package = "MatchIt")
d <- lalonde
d$age <- d$age + 1e-6 * seq_len(nrow(d))
d$sw <- 0.5 + (seq_len(nrow(d)) %% 7) / 4
fml <- treat ~ age + educ + race + married + nodegree + re74 + re75

table_of <- function(m) {
  if (is.null(m)) return(NULL)
  out <- list(term = rownames(m))
  for (column in colnames(m)) out[[column]] <- unname(m[, column])
  out
}

tally_of <- function(t) {
  if (is.null(t)) return(NA)
  list(label = rownames(t), count = unname(t$count))
}

imbalance_of <- function(t) {
  if (is.null(t)) return(NA)
  list(variable = as.character(t[1, 1]), value = unname(t[1, 2]),
       label = as.character(t[1, 3]))
}

# The printed summary from its first table on, without the call.
printed <- function(s) {
  s$call <- NULL
  lines <- capture.output(print(s))
  lines[seq(grep("^Summary of Balance", lines)[1], length(lines))]
}

run <- function(name, args, door = NULL) {
  m <- suppressWarnings(do.call(matchit, c(list(fml, data = d), args)))
  if (!is.null(door)) {
    # The crate's subclasses and weights in place of optmatch's.
    m$subclass <- factor(door$subclass)
    m$weights <- door$weights
  }
  s <- summary(m, un = TRUE, improvement = TRUE)
  raw <- summary(m, un = TRUE, standardize = FALSE)
  b <- bal.tab(m, un = TRUE, disp.v.ratio = TRUE, disp.ks = TRUE,
               thresholds = c(m = 0.1, v = 2, ks = 0.05))
  matched <- if (!is.null(s$sum.across)) s$sum.across else s$sum.matched
  raw_matched <- if (!is.null(raw$sum.across)) raw$sum.across else raw$sum.matched
  balance <- if (is.null(b[["Balance"]])) b[["Balance.Across.Subclass"]] else b[["Balance"]]
  cobalt <- list(term = rownames(balance), type = as.character(balance$Type))
  for (column in setdiff(names(balance), "Type")) {
    values <- balance[[column]]
    cobalt[[column]] <- if (is.character(values)) values else unname(values)
  }
  list(
    name = name,
    printed = printed(s),
    weights = unname(m$weights),
    all = table_of(s$sum.all),
    matched = table_of(matched),
    improvement = table_of(s$reduction),
    nn = table_of(s$nn),
    all_raw = table_of(raw$sum.all),
    matched_raw = table_of(raw_matched),
    cobalt = cobalt,
    tally_m = tally_of(b[["Balanced.mean.diffs"]]),
    tally_v = tally_of(b[["Balanced.variance.ratios"]]),
    tally_ks = tally_of(b[["Balanced.ks.statistics"]]),
    max_m = imbalance_of(b[["Max.Imbalance.mean.diffs"]]),
    max_v = imbalance_of(b[["Max.Imbalance.variance.ratios"]]),
    max_ks = imbalance_of(b[["Max.Imbalance.ks.statistics"]])
  )
}

script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
door_full <- fromJSON(file.path(dirname(script), "matchit_balance_full.json"))

runs <- list(
  run("nearest_att", list()),
  run("nearest_atc", list(estimand = "ATC")),
  run("full_ate", list(method = "full", estimand = "ATE", tol = 1e-9), door_full),
  run("subclass_att", list(method = "subclass")),
  run("sampling_nearest", list(s.weights = ~sw))
)

out <- list(
  versions = list(r = R.version.string,
                  matchit = as.character(packageVersion("MatchIt")),
                  cobalt = as.character(packageVersion("cobalt")),
                  optmatch = as.character(packageVersion("optmatch")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  data = list(id = rownames(d), treat = d$treat, age = d$age, educ = d$educ,
              race = as.character(d$race), married = d$married,
              nodegree = d$nodegree, re74 = d$re74, re75 = d$re75, sw = d$sw),
  runs = runs
)
write_json(out, file.path(dirname(script), "matchit_balance.json"), digits = 17,
           na = "null", auto_unbox = TRUE)
