# Reference values for epistat_epi::bounds::sensitivity: the bounds on the
# risk difference when, within each stratum, each unobserved mean of a
# potential outcome is within delta of its observed mean, with delta-method
# standard errors, and the tipping point, the smallest delta at which the
# bounds hold 0. No CRAN package computes them, so the closed form is written
# out here; the tipping point is found by uniroot on the end that excludes 0,
# and the standard errors by central differences of step 1e-5, as in
# bounds.R. The tables are those of bounds.json.
#
# Run from the crate directory, after bounds.R:
#   Rscript tests/data/bounds_sensitivity.R
suppressMessages(library(jsonlite))

stratum_ends <- function(x, delta) {
  n <- sum(x); q <- x / n
  p <- (x[1] + x[2]) / n
  r1 <- if (x[1] + x[2] > 0) x[1] / (x[1] + x[2]) else NA
  r0 <- if (x[3] + x[4] > 0) x[3] / (x[3] + x[4]) else NA
  m1 <- if (is.na(r1)) c(0, 1) else c(max(0, r1 - delta), min(1, r1 + delta))
  m0 <- if (is.na(r0)) c(0, 1) else c(max(0, r0 - delta), min(1, r0 + delta))
  risk1 <- q[1] + (1 - p) * m1
  risk0 <- q[3] + p * m0
  c(risk1[1] - risk0[2], risk1[2] - risk0[1], risk1, risk0)
}

all_ends <- function(cells, weights, delta) {
  n <- rowSums(cells)
  w <- if (is.null(weights)) n / sum(n) else weights / sum(weights)
  out <- 0
  for (s in seq_len(nrow(cells))) if (w[s] > 0) out <- out + w[s] * stratum_ends(cells[s, ], delta)
  out
}

h <- 1e-5
all_se <- function(cells, weights, delta) {
  total <- sum(cells)
  if (is.null(weights)) {
    pi <- as.vector(t(cells)) / total
    f <- function(v) {
      m <- matrix(v, ncol = 4, byrow = TRUE)
      size <- rowSums(m)
      out <- 0
      for (s in seq_len(nrow(m))) if (size[s] > 0) out <- out + size[s] * stratum_ends(m[s, ] / size[s], delta)
      out
    }
    keep <- which(pi > 0)
    g <- sapply(keep, function(c) {
      up <- pi; up[c] <- up[c] + h; down <- pi; down[c] <- down[c] - h
      (f(up) - f(down)) / (2 * h)
    })
    return(sqrt(pmax(as.vector(g^2 %*% pi[keep] - (g %*% pi[keep])^2), 0) / total))
  }
  w <- weights / sum(weights)
  v <- 0
  for (s in seq_len(nrow(cells))) {
    if (w[s] == 0) next
    q <- cells[s, ] / sum(cells[s, ])
    keep <- which(q > 0)
    g <- sapply(keep, function(c) {
      up <- q; up[c] <- up[c] + h; down <- q; down[c] <- down[c] - h
      (stratum_ends(up, delta) - stratum_ends(down, delta)) / (2 * h)
    })
    v <- v + w[s]^2 * as.vector(g^2 %*% q[keep] - (g %*% q[keep])^2) / sum(cells[s, ])
  }
  sqrt(pmax(v, 0))
}

tipping <- function(cells, weights) {
  at <- all_ends(cells, weights, 0)
  if (at[1] > 0) {
    uniroot(function(d) all_ends(cells, weights, d)[1], c(0, 1), tol = 1e-15, maxiter = 1000)$root
  } else if (at[2] < 0) {
    uniroot(function(d) all_ends(cells, weights, d)[2], c(0, 1), tol = 1e-15, maxiter = 1000)$root
  } else 0
}

deltas <- c(0, 0.02, 0.07, 0.15, 0.4, 1)
reference <- fromJSON("tests/data/bounds.json", simplifyVector = FALSE)
cases <- lapply(reference$cases, function(case) {
  cells <- do.call(rbind, lapply(case$cells, unlist))
  weights <- if (is.null(case$weights)) NULL else unlist(case$weights)
  list(name = case$name, cells = unname(split(cells, row(cells))), weights = weights,
       tipping = tipping(cells, weights),
       results = lapply(deltas, function(d) list(
         delta = d, ends = unname(all_ends(cells, weights, d)),
         se = unname(all_se(cells, weights, d)))))
})
out <- list(r = R.version.string, cases = cases)
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), null = "null", pretty = FALSE),
           "tests/data/bounds_sensitivity.json")
