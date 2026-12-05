# Positivity diagnostics checked against R: the propensities of each arm,
# their type 7 quantiles (quantile's default), the counts and weights below
# and above bounds, MatchIt's discard = "both" for the common support, and
# table() of covariate cells by arm.
#
# The data are those of aipw.R, read from aipw.json, with its case weights
# and every seventh person given weight 0, who is left out of every summary.
# The propensity is the fit of glm(a ~ x1 + x2, binomial) to everyone. The
# cells are those of x2 by round(x1). Persons removed by MatchIt are those of
# matchit(method = NULL, distance = e, discard = "both") on the persons of
# positive weight. The versions are in the file. Numbers are written with 17
# digits.
# Run: Rscript positivity.R > positivity.json
suppressMessages({
  library(jsonlite)
  library(MatchIt)
})
ref <- fromJSON("aipw.json")
X <- ref$x
a <- ref$treatment
n <- length(a)
w <- ref$scenarios$weights[[which(ref$scenarios$weighted)[1]]]
w[seq_len(n) %% 7 == 0] <- 0
d <- data.frame(a = a, x1 = X[, 2], x2 = X[, 3])
e <- unname(fitted(glm(a ~ x1 + x2, family = binomial, data = d)))
probs <- c(0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1)
bounds <- c(0.3, 0.6)

pos <- w > 0
m <- matchit(a ~ x1 + x2, data = d[pos, ], method = NULL, distance = e[pos], discard = "both")
discarded <- rep(FALSE, n)
discarded[pos] <- m$discarded

arm <- function(t) {
  k <- pos & a == t
  list(n = sum(k), weight = sum(w[k]), min = min(e[k]), max = max(e[k]),
       quantiles = unname(quantile(e[k], probs)),
       n_below = sum(k & e < bounds[1]), weight_below = sum(w[k & e < bounds[1]]),
       n_above = sum(k & e > bounds[2]), weight_above = sum(w[k & e > bounds[2]]),
       n_outside_support = sum(k & discarded), weight_outside_support = sum(w[k & discarded]))
}

code1 <- round(d$x1) - min(round(d$x1))
tab <- table(x2 = d$x2[pos], x1 = code1[pos], a = d$a[pos])
cells <- as.data.frame(tab, stringsAsFactors = FALSE)
cells <- reshape(cells, idvar = c("x2", "x1"), timevar = "a", direction = "wide")
cells <- cells[cells$Freq.0 + cells$Freq.1 > 0, ]
empty <- cells[cells$Freq.0 == 0 | cells$Freq.1 == 0, ]
cell_weight <- function(x2, x1, t) sum(w[pos & d$x2 == x2 & code1 == x1 & d$a == t])
empty_cells <- lapply(seq_len(nrow(empty)), function(r) {
  x2 <- as.integer(empty$x2[r]); x1 <- as.integer(empty$x1[r])
  list(codes = c(x2, x1), n_treated = empty$Freq.1[r], n_controls = empty$Freq.0[r],
       weight_treated = cell_weight(x2, x1, 1), weight_controls = cell_weight(x2, x1, 0))
})

out <- list(
  versions = list(r = R.version.string, MatchIt = as.character(packageVersion("MatchIt")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  weight = w, propensity = e, probabilities = probs, bounds = bounds,
  treated = arm(1), controls = arm(0),
  common_support = c(max(min(e[pos & a == 1]), min(e[pos & a == 0])),
                     min(max(e[pos & a == 1]), max(e[pos & a == 0]))),
  cell_codes = list(x2 = d$x2, x1 = code1),
  n_cells = nrow(cells), empty_cells = empty_cells)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
