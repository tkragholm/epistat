# Reference values for the risk ratio bounds of epistat_epi::bounds
# (Bounds::risk_ratio): the smallest and largest E[Y(1)] / E[Y(0)] over the
# shares of response types that reproduce the data, found by enumerating
# the vertices of the polytope of type shares. A ratio of two linear
# functions over a polytope on which the denominator is positive takes its
# extremes at vertices; a vertex with E[Y(0)] = 0 and E[Y(1)] > 0 makes the
# ratio unbounded above.
#
# With an instrument, the sixteen types of Balke and Pearl and the twelve
# without defiers, beside bpbounds' ratios of the risk ends (crrlb, crrub,
# monocrrlb, monocrrub); the natural bounds, which bpbounds does not give,
# as the ratio of their ends. Without an instrument, the types of each arm
# under every combination of monotone assumptions; over strata, the set of
# pairs (E[Y(1)], E[Y(0)]) is the weighted sum of the strata's sets, whose
# convex hull is formed stratum by stratum from the vertices.
#
# causaloptim takes effects that are sums and differences of counterfactual
# probabilities only, so it has no ratio objective to compare with.
#
# Run from the crate directory:
#   Rscript tests/data/bounds_risk_ratio.R
suppressMessages({
  library(jsonlite)
  library(bpbounds)
})

eps <- 1e-12

# The pairs (c1'l, c0'l) at the vertices of { l >= 0 : A l = g }.
vertices <- function(A, g, c1, c0) {
  qa <- qr(t(A))
  keep <- qa$pivot[seq_len(qa$rank)]
  A <- A[keep, , drop = FALSE]
  g <- g[keep]
  m <- nrow(A)
  out <- NULL
  for (S in combn(ncol(A), m, simplify = FALSE)) {
    B <- A[, S, drop = FALSE]
    if (abs(det(B)) < 1e-10) next
    l <- solve(B, g)
    if (any(l < -eps)) next
    out <- rbind(out, c(sum(c1[S] * l), sum(c0[S] * l)))
  }
  if (is.null(out)) NULL else unique(round(out, 14))
}

# The extremes of the ratio over the convex hull of the pairs `v`; NULL when
# E[Y(0)] is 0 throughout, NA for an upper end without bound.
ratio <- function(v) {
  if (all(v[, 2] <= eps)) return(NULL)
  pos <- v[, 2] > eps
  upper <- if (any(!pos & v[, 1] > eps)) NA else max(v[pos, 1] / v[pos, 2])
  c(min(v[pos, 1] / v[pos, 2]), upper)
}

# Instrument: cells q_z(x, y) at 4 z + 2 x + y, type (x0, x1, y0, y1).
iv_types <- function(no_defiers) {
  cols <- NULL
  c1 <- NULL
  c0 <- NULL
  for (x0 in 0:1) for (x1 in 0:1) {
    if (no_defiers && x0 == 1 && x1 == 0) next
    for (y0 in 0:1) for (y1 in 0:1) {
      col <- numeric(8)
      for (z in 0:1) {
        x <- if (z == 0) x0 else x1
        y <- if (x == 1) y1 else y0
        col[4 * z + 2 * x + y + 1] <- 1
      }
      cols <- cbind(cols, col)
      c1 <- c(c1, y1)
      c0 <- c(c0, y0)
    }
  }
  list(A = unname(cols), c1 = c1, c0 = c0)
}

iv <- function(case) {
  counts <- lapply(case$counts, unlist)
  q <- numeric(8)
  for (z in 0:1) {
    k <- counts[[z + 1]]
    q[4 * z + 1:4] <- c(k[4], k[3], k[2], k[1]) / sum(k)
  }
  p <- array(0, dim = c(2, 2, 2))
  for (z in 0:1) for (x in 0:1) for (y in 0:1) p[x + 1, y + 1, z + 1] <- q[4 * z + 2 * x + y + 1]
  b <- suppressWarnings(bpbounds(as.table(p), fmt = "trivariate"))
  sharp <- function(no_defiers) {
    t <- iv_types(no_defiers)
    ratio(vertices(t$A, q, t$c1, t$c0))
  }
  r1 <- c(max(q[c(4, 8)]), min(1 - q[c(3, 7)]))
  r0 <- c(max(q[c(2, 6)]), min(1 - q[c(1, 5)]))
  natural <- if (r1[1] > r1[2] || r0[1] > r0[2]) NULL else
    c(r1[1] / r0[2], if (r0[1] <= 0) NA else r1[2] / r0[1])
  na <- function(v) if (is.null(v) || !is.finite(v)) NA else v
  list(name = case$name,
       natural = if (is.null(natural)) NULL else I(natural),
       sharp = if (b$inequality) I(sharp(FALSE)) else NULL,
       sharp_crr = if (b$inequality) I(c(na(b$crrlb), na(b$crrub))) else NULL,
       monotone = if (b$monoinequality) I(sharp(TRUE)) else NULL,
       monotone_crr = if (b$monoinequality) I(c(na(b$monocrrlb), na(b$monocrrub))) else NULL)
}

# Without an instrument: one stratum's pairs (E[Y(1)], E[Y(0)]) at the
# vertices of the shares of arm and type (y0, y1) that reproduce its cells
# (treated cases, treated non-cases, untreated cases, untreated non-cases),
# under the assumptions.
stratum_pairs <- function(x, response, selection) {
  q <- x / sum(x)
  arm <- c(q[3] + q[4], q[1] + q[2])
  sel <- if (arm[1] > 0 && arm[2] > 0) selection else "none"
  cols <- NULL
  c1 <- NULL
  c0 <- NULL
  for (a in 0:1) for (y0 in 0:1) for (y1 in 0:1) {
    if (response == "increasing" && y1 < y0) next
    if (response == "decreasing" && y1 > y0) next
    y <- if (a == 1) y1 else y0
    col <- numeric(6)
    # Rows: untreated non-cases, untreated cases, treated non-cases, treated
    # cases; then E[Y(1) | A = 1] - E[Y(1) | A = 0] and the same for Y(0).
    col[2 * a + y + 1] <- 1
    s <- if (a == 1) 1 else -1
    if (sel != "none") col[5:6] <- s * c(y1, y0) / arm[a + 1]
    cols <- cbind(cols, col)
    c1 <- c(c1, y1)
    c0 <- c(c0, y0)
  }
  g <- c(q[4], q[3], q[2], q[1], 0, 0)
  if (sel == "none") {
    cols <- cols[1:4, , drop = FALSE]
    g <- g[1:4]
  } else {
    slack <- if (sel == "increasing") -1 else 1
    cols <- cbind(cols, c(0, 0, 0, 0, slack, 0), c(0, 0, 0, 0, 0, slack))
    c1 <- c(c1, 0, 0)
    c0 <- c(c0, 0, 0)
  }
  v <- vertices(unname(cols), g, c1, c0)
  if (is.null(v)) return(NULL)
  v
}

# The vertices of the hull of the weighted sum of the strata's sets.
hull_sum <- function(sets, w) {
  acc <- matrix(c(0, 0), 1)
  for (s in seq_along(sets)) {
    if (w[s] == 0) next
    v <- sets[[s]] * w[s]
    acc <- do.call(rbind, lapply(seq_len(nrow(v)), function(i) sweep(acc, 2, v[i, ], "+")))
    acc <- unique(round(acc, 14))
    if (nrow(acc) > 2) acc <- acc[chull(acc), , drop = FALSE]
  }
  acc
}

directions <- c("none", "increasing", "decreasing")
ate <- function(case) {
  cells <- do.call(rbind, lapply(case$cells, unlist))
  n <- rowSums(cells)
  weights <- if (is.null(case$weights)) n else unlist(case$weights)
  w <- weights / sum(weights)
  results <- list()
  for (response in directions) for (selection in directions) {
    sets <- lapply(seq_len(nrow(cells)), function(s)
      if (w[s] > 0) stratum_pairs(cells[s, ], response, selection) else matrix(0, 1, 2))
    rr <- if (any(sapply(sets, is.null))) NULL else ratio(hull_sum(sets, w))
    results[[length(results) + 1]] <- list(response = response, selection = selection,
                                           risk_ratio = if (is.null(rr)) NULL else I(rr))
  }
  list(name = case$name, results = results)
}

ivcases <- fromJSON("tests/data/bounds_iv.json", simplifyVector = FALSE)$cases
atecases <- fromJSON("tests/data/bounds.json", simplifyVector = FALSE)$cases
out <- list(r = R.version.string, bpbounds = as.character(packageVersion("bpbounds")),
            iv = lapply(ivcases, iv), ate = lapply(atecases, ate))
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), null = "null", na = "null",
                  pretty = FALSE),
           "tests/data/bounds_risk_ratio.json")
