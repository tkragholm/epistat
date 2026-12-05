# Reference values for epistat_epi::bounds::ate_bounds: the bounds on the
# average effect of a binary treatment on a binary outcome without
# assumptions (Manski 1990), under monotone treatment response and monotone
# treatment selection in either direction, alone and together (Manski 1997,
# Manski and Pepper 2000), within strata averaged by their shares or by given
# weights, with delta-method standard errors of the ends.
#
# No CRAN package computes the Manski or Manski-Pepper bounds, so the closed
# forms are written out here. Each unobserved mean, m1 = E[Y(1) | A = 0] and
# m0 = E[Y(0) | A = 1], lies in [0, 1] cut by the assumptions; the bounds are
# the extremes of the effect over those intervals. The standard errors take
# the derivative of each end by the cell shares by central differences of
# step 1e-5, an algorithm independent of the analytic derivatives of the
# Rust code.
#
# Run from the crate directory:
#   Rscript tests/data/bounds.R
suppressMessages(library(jsonlite))
set.seed(20261205)

# One stratum: cells (treated cases, treated non-cases, untreated cases,
# untreated non-cases) as shares or counts; the ends of the risks and the
# effect, or NULL when the assumptions contradict the data.
stratum_ends <- function(x, response, selection) {
  n <- sum(x); q <- x / n
  p <- (x[1] + x[2]) / n
  r1 <- if (x[1] + x[2] > 0) x[1] / (x[1] + x[2]) else NA
  r0 <- if (x[3] + x[4] > 0) x[3] / (x[3] + x[4]) else NA
  m1 <- c(0, 1); m0 <- c(0, 1)
  cut_low <- function(m, v) if (is.na(v)) m else c(max(m[1], v), m[2])
  cut_high <- function(m, v) if (is.na(v)) m else c(m[1], min(m[2], v))
  if (response == "increasing") { m1 <- cut_low(m1, r0); m0 <- cut_high(m0, r1) }
  if (response == "decreasing") { m1 <- cut_high(m1, r0); m0 <- cut_low(m0, r1) }
  if (selection == "increasing") { m1 <- cut_high(m1, r1); m0 <- cut_low(m0, r0) }
  if (selection == "decreasing") { m1 <- cut_low(m1, r1); m0 <- cut_high(m0, r0) }
  if (m1[1] > m1[2] || m0[1] > m0[2]) return(NULL)
  risk1 <- q[1] + (1 - p) * m1
  risk0 <- q[3] + p * m0
  c(effect_lower = risk1[1] - risk0[2], effect_upper = risk1[2] - risk0[1],
    risk1_lower = risk1[1], risk1_upper = risk1[2],
    risk0_lower = risk0[1], risk0_upper = risk0[2])
}

# The ends over strata: `cells` a matrix of one row per stratum, `weights`
# NULL for the stratum shares.
all_ends <- function(cells, weights, response, selection) {
  n <- rowSums(cells)
  w <- if (is.null(weights)) n / sum(n) else weights / sum(weights)
  out <- 0
  for (s in seq_len(nrow(cells))) {
    if (w[s] == 0) next
    e <- stratum_ends(cells[s, ], response, selection)
    if (is.null(e)) return(NULL)
    out <- out + w[s] * e
  }
  out
}

h <- 1e-5

# The standard errors. With the stratum shares, the ends are a function of
# the shares of all cells in one multinomial sample; with given weights, of
# each stratum's cell shares, the strata sampled separately.
all_se <- function(cells, weights, response, selection) {
  total <- sum(cells)
  if (is.null(weights)) {
    pi <- as.vector(t(cells)) / total
    f <- function(v) {
      m <- matrix(v, ncol = 4, byrow = TRUE)
      size <- rowSums(m)
      out <- 0
      for (s in seq_len(nrow(m))) if (size[s] > 0) out <- out + size[s] * stratum_ends(m[s, ] / size[s], response, selection)
      out
    }
    # Only the cells with persons vary in a sample.
    keep <- which(pi > 0)
    g <- sapply(keep, function(c) {
      up <- pi; up[c] <- up[c] + h; down <- pi; down[c] <- down[c] - h
      (f(up) - f(down)) / (2 * h)
    })
    second <- g^2 %*% pi[keep]
    first <- g %*% pi[keep]
    return(sqrt(pmax(as.vector(second - first^2), 0) / total))
  }
  w <- weights / sum(weights)
  v <- 0
  for (s in seq_len(nrow(cells))) {
    if (w[s] == 0) next
    q <- cells[s, ] / sum(cells[s, ])
    keep <- which(q > 0)
    g <- sapply(keep, function(c) {
      up <- q; up[c] <- up[c] + h; down <- q; down[c] <- down[c] - h
      (stratum_ends(up, response, selection) - stratum_ends(down, response, selection)) / (2 * h)
    })
    second <- g^2 %*% q[keep]
    first <- g %*% q[keep]
    v <- v + w[s]^2 * as.vector(second - first^2) / sum(cells[s, ])
  }
  sqrt(pmax(v, 0))
}

directions <- c("none", "increasing", "decreasing")

one <- function(name, cells, weights = NULL) {
  cells <- matrix(cells, ncol = 4, byrow = TRUE)
  results <- list()
  for (response in directions) for (selection in directions) {
    e <- all_ends(cells, weights, response, selection)
    se <- if (is.null(e)) NULL else all_se(cells, weights, response, selection)
    results[[length(results) + 1]] <- list(
      response = response, selection = selection,
      ends = if (is.null(e)) NULL else unname(e),
      se = if (is.null(se)) NULL else unname(se))
  }
  list(name = name, cells = unname(split(cells, row(cells))),
       weights = weights, results = results)
}

# Five strata of a cohort with confounding: the treated share and the risks
# rise with the stratum. The last stratum has no treated persons.
size <- c(120, 260, 340, 180, 60)
treated <- c(rbinom(4, size[1:4], c(0.2, 0.35, 0.5, 0.65)), 0)
cases1 <- rbinom(5, treated, c(0.15, 0.22, 0.3, 0.42, 0.5))
cases0 <- rbinom(5, size - treated, c(0.1, 0.18, 0.24, 0.35, 0.4))
strata <- as.vector(rbind(cases1, treated - cases1, cases0, size - treated - cases0))

cases <- list(
  one("treated_higher", c(30, 70, 40, 260)),
  one("treated_lower", c(12, 88, 66, 234)),
  one("zero_cell", c(0, 45, 9, 146)),
  one("strata_shares", strata),
  one("strata_given", strata, weights = c(1, 2, 1, 3, 0.5)),
  one("given_zero", strata, weights = c(1, 0, 2, 1, 0))
)
out <- list(r = R.version.string, cases = cases)
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), null = "null", pretty = FALSE),
           "tests/data/bounds.json")
