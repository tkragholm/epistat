# Reference values for epistat_epi::bounds::intersection: the intersection
# bounds of Chernozhukov, Lee and Rosen (2013) for a finite set of bounding
# functions, written out from the paper's Algorithm 1, with its adaptive
# inequality selection, and the interval for the parameter from the
# inversion of its test (Section 6), found here by a grid and bisection.
# Stata's clrbound is not available to run, and no R package implements
# the method.
#
# The normal draws are passed in: draw r of coordinate j is
# qnorm(frac(r * a_j)), with a_j the fractional part of the square root of
# the j-th prime, so that the Rust test forms the same draws without
# storing them.
#
# Three kinds of case: functions given with a covariance (the loadings are
# the gradients times the symmetric square root of the covariance); the
# functions of each end of the bounds on a treatment effect under monotone
# assumptions, within strata, with derivatives by central differences of
# step 1e-6; and the functions of the bounds with a binary instrument, whose
# lists are checked against bpbounds' ends.
#
# Run from the crate directory:
#   Rscript tests/data/bounds_intersection.R
suppressMessages({
  library(jsonlite)
  library(bpbounds)
})

primes <- c(2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
normals <- function(R, d) {
  sapply(seq_len(d), function(j) {
    a <- sqrt(primes[j])
    a <- a - floor(a)
    x <- (1:R) * a
    qnorm(x - floor(x))
  })
}
draws <- 2000

# The method for lower estimates `lower`, upper estimates `upper`, loadings
# G (one row per function, lower then upper), sample size n and draws Z.
clr <- function(lower, upper, G, n, Z, level = 0.95, adaptive = TRUE) {
  nl <- length(lower)
  nu <- length(upper)
  K <- nl + nu
  R <- nrow(Z)
  s <- sqrt(rowSums(G^2))
  s[s <= 64 * .Machine$double.eps * max(s)] <- 0
  sign <- c(rep(1, nl), rep(-1, nu))
  W <- Z %*% t(G)
  for (v in seq_len(K)) W[, v] <- if (s[v] > 0) sign[v] * W[, v] / s[v] else -Inf
  crit <- function(members, p) {
    if (length(members) == 0 || all(s[members] == 0)) return(rep(0, length(p)))
    sups <- sort(do.call(pmax, as.data.frame(W[, members, drop = FALSE])))
    sups[pmin(pmax(ceiling(p * R), 1), R)]
  }
  gamma <- 1 - 0.1 / log(n)
  ps <- c(0.5, level, (1 + level) / 2)
  side <- function(x, sv, offset) {
    all <- seq_along(x)
    sel <- all
    if (adaptive) {
      k <- crit(all + offset, gamma)
      top <- max(x - k * sv)
      sel <- all[x >= top - 2 * k * sv]
    }
    k <- crit(sel + offset, ps)
    list(analog = max(x), values = sapply(k, function(kk) max(x - kk * sv)),
         selected = I(sel - 1))
  }
  lo <- if (nl > 0) side(lower, s[seq_len(nl)], 0) else NULL
  up <- if (nu > 0) side(-upper, s[nl + seq_len(nu)], nl) else NULL
  end <- function(e, sign) {
    if (is.null(e)) return(NULL)
    list(analog = sign * e$analog, estimate = sign * e$values[1],
         limit = sign * e$values[2], selected = e$selected)
  }
  set <- if (!is.null(lo) && !is.null(up)) {
    if (lo$values[3] <= -up$values[3]) c(lo$values[3], -up$values[3]) else NULL
  } else {
    c(if (is.null(lo)) NA else lo$values[2], if (is.null(up)) NA else -up$values[2])
  }
  kt <- crit(seq_len(K), gamma)
  test <- function(theta) {
    t <- c(lower - theta, theta - upper)
    keep <- seq_len(K)
    if (adaptive) {
      M <- max(t - kt * s)
      keep <- which(t >= M - 2 * kt * s)
    }
    k <- crit(keep, level)
    max(t - k * s) <= 0
  }
  all <- c(lower, upper)
  margin <- 10 * max(s) + 1e-3
  grid <- seq(min(all) - margin, max(all) + margin, length.out = 4001)
  accepted <- vapply(grid, test, logical(1))
  interval <- NULL
  if (any(accepted)) {
    edge <- function(out, inside) {
      for (i in 1:200) {
        m <- (out + inside) / 2
        if (m == out || m == inside) break
        if (test(m)) inside <- m else out <- m
      }
      inside
    }
    first <- min(which(accepted))
    last <- max(which(accepted))
    interval <- c(if (first == 1) NA else edge(grid[first - 1], grid[first]),
                  if (last == length(grid)) NA else edge(grid[last + 1], grid[last]))
  }
  list(lower = end(lo, 1), upper = end(up, -1), set_interval = if (is.null(set)) NULL else I(set),
       interval = if (is.null(interval)) NULL else I(interval))
}

# The symmetric square root of a covariance, eigenvalues up to 64 d eps of
# the largest set to 0.
root <- function(C) {
  e <- eigen(C, symmetric = TRUE)
  d <- nrow(C)
  v <- e$values
  v[v <= 64 * d * .Machine$double.eps * max(v)] <- 0
  e$vectors %*% diag(sqrt(v), d) %*% t(e$vectors)
}

rows <- function(m) unname(split(m, row(m)))

general <- function(name, lower, upper, gradients, covariance, n, level = 0.95,
                    adaptive = TRUE) {
  Z <- normals(draws, ncol(covariance))
  G <- gradients %*% root(covariance)
  list(name = name, lower = I(lower), upper = I(upper), gradients = rows(gradients),
       covariance = rows(covariance), sample_size = n, level = level,
       adaptive = adaptive, draws = draws,
       result = clr(lower, upper, G, n, Z, level, adaptive))
}

# Functions given directly: two near-tied lower functions and a third far
# below, two upper functions, correlated.
B <- matrix(c(2, 1, 0, 0, 1,
              1, 2, 0, 1, 0,
              0, 1, 3, 0, 0,
              1, 0, 0, 2, 1,
              0, 0, 1, 1, 2), 5, byrow = TRUE)
covariance <- B %*% t(B) / 40000
direct <- c(0.20, 0.21, 0.12, 0.60, 0.62)
# Functions of a parameter of three coordinates: four lower and two upper,
# so that the covariance of the functions is singular.
P <- matrix(c(1, 0, 0,
              0, 1, 0,
              0.5, 0.5, 0,
              1, -1, 1,
              0, 0, 1,
              1, 1, 1), 6, byrow = TRUE)
omega <- matrix(c(4, 1, 0, 1, 3, 1, 0, 1, 2), 3) / 10000
beta <- c(0.3, 0.32, 0.35)

# The bounds on a treatment effect. A stratum's cells are (treated cases,
# treated non-cases, untreated cases, untreated non-cases); its functions are
# functions of those shares (or counts) through ratios.
stratum_functions <- function(x, response, selection) {
  has1 <- x[1] + x[2] > 0
  has0 <- x[3] + x[4] > 0
  r1 <- function(q) q[1] / (q[1] + q[2])
  r0 <- function(q) q[3] / (q[3] + q[4])
  p <- function(q) (q[1] + q[2]) / sum(q)
  # The candidates of each unobserved mean, the response's before the
  # selection's; the constant only where no risk bounds that side.
  m1 <- list(low = list(), up = list())
  m0 <- list(low = list(), up = list())
  if (response == "increasing") {
    if (has0) m1$low <- c(m1$low, r0)
    if (has1) m0$up <- c(m0$up, r1)
  }
  if (response == "decreasing") {
    if (has0) m1$up <- c(m1$up, r0)
    if (has1) m0$low <- c(m0$low, r1)
  }
  if (selection == "increasing") {
    if (has1 && has0) m1$up <- c(m1$up, r1)
    if (has0 && has1) m0$low <- c(m0$low, r0)
  }
  if (selection == "decreasing") {
    if (has1 && has0) m1$low <- c(m1$low, r1)
    if (has0 && has1) m0$up <- c(m0$up, r0)
  }
  zero <- function(q) 0
  one <- function(q) 1
  if (!length(m1$low)) m1$low <- list(zero)
  if (!length(m1$up)) m1$up <- list(one)
  if (!length(m0$low)) m0$low <- list(zero)
  if (!length(m0$up)) m0$up <- list(one)
  risk1 <- function(m) lapply(m, function(f) function(q) q[1] / sum(q) + (1 - p(q)) * f(q))
  risk0 <- function(m) lapply(m, function(f) function(q) q[3] / sum(q) + p(q) * f(q))
  difference <- function(a, b) {
    out <- list()
    for (f in a) for (g in b) out[[length(out) + 1]] <- local({
      f <- f
      g <- g
      function(q) f(q) - g(q)
    })
    out
  }
  l1 <- risk1(m1$low)
  u1 <- risk1(m1$up)
  l0 <- risk0(m0$low)
  u0 <- risk0(m0$up)
  list(difference(l1, u0), difference(u1, l0), l1, u1, l0, u0)
}

# Central differences carry a rounding error of about eps / h = 2e-10; a
# derivative below 1e-8 is 0, as for a function that is identically 0, such
# as min(r0, r1) - min(r0, r1) where both ends choose the same risk.
h <- 1e-6
gradient <- function(f, v) {
  g <- sapply(seq_along(v), function(c) {
    up <- v
    up[c] <- up[c] + h
    down <- v
    down[c] <- down[c] - h
    (f(up) - f(down)) / (2 * h)
  })
  g[abs(g) < 1e-8] <- 0
  g
}

# The values and loadings of the functions of end `e` over strata, the
# first stratum's choice varying slowest.
ate_end <- function(cells, weights, response, selection, e) {
  n <- rowSums(cells)
  w <- if (is.null(weights)) n / sum(n) else weights / sum(weights)
  keep <- which(w > 0)
  total <- sum(n[keep])
  funs <- lapply(keep, function(s) stratum_functions(cells[s, ], response, selection)[[e]])
  sizes <- sapply(funs, length)
  count <- prod(sizes)
  values <- numeric(count)
  G <- matrix(0, count, 4 * length(keep))
  for (index in 0:(count - 1)) {
    rest <- index
    pick <- integer(length(keep))
    for (j in rev(seq_along(keep))) {
      pick[j] <- rest %% sizes[j] + 1
      rest <- rest %/% sizes[j]
    }
    chosen <- lapply(seq_along(keep), function(j) funs[[j]][[pick[j]]])
    values[index + 1] <- sum(sapply(seq_along(keep), function(j)
      w[keep[j]] * chosen[[j]](cells[keep[j], ])))
    if (is.null(weights)) {
      pi <- as.vector(t(cells[keep, , drop = FALSE])) / total
      E <- function(v) {
        out <- 0
        for (j in seq_along(keep)) {
          part <- v[4 * (j - 1) + 1:4]
          out <- out + sum(part) * chosen[[j]](part)
        }
        out
      }
      g <- gradient(E, pi)
      G[index + 1, ] <- (g - sum(pi * g)) * sqrt(pi) / sqrt(total)
    } else {
      for (j in seq_along(keep)) {
        q <- cells[keep[j], ] / n[keep[j]]
        g <- gradient(chosen[[j]], q)
        G[index + 1, 4 * (j - 1) + 1:4] <- w[keep[j]] * (g - sum(q * g)) * sqrt(q) /
          sqrt(n[keep[j]])
      }
    }
  }
  list(values = values, loadings = G, n = total)
}

ate <- function(name, cells, weights, response, selection) {
  cells <- matrix(cells, ncol = 4, byrow = TRUE)
  results <- lapply(c(1, 3, 5), function(e) {
    lo <- ate_end(cells, weights, response, selection, e)
    up <- ate_end(cells, weights, response, selection, e + 1)
    Z <- normals(draws, ncol(lo$loadings))
    clr(lo$values, up$values, rbind(lo$loadings, up$loadings), lo$n, Z)
  })
  list(name = name, cells = rows(cells), weights = weights, response = response,
       selection = selection, draws = draws,
       effect = results[[1]], risk1 = results[[2]], risk0 = results[[3]])
}

# The bounds with an instrument. Cells in the order q_0(0,0), q_0(0,1),
# q_0(1,0), q_0(1,1), q_1(0,0), ..., q_1(1,1); a function is a constant and
# eight coefficients.
lin <- function(const, coef) list(const = const, coef = coef)
share <- function(z, x, y) { a <- numeric(8); a[4 * z + 2 * x + y + 1] <- 1; lin(0, a) }
rest <- function(z, x, y) { a <- numeric(8); a[4 * z + 2 * x + y + 1] <- -1; lin(1, a) }
bp <- list(
  effect_low = list(
    lin(-1, c(0, 0, 0, 1, 1, 0, 0, 0)), lin(-1, c(1, 0, 0, 0, 0, 0, 0, 1)),
    lin(0, c(0, 0, 0, 0, 0, -1, -1, 0)), lin(0, c(0, -1, -1, 0, 0, 0, 0, 0)),
    lin(0, c(1, -1, -1, 0, -1, 0, -1, 0)), lin(0, c(-1, 0, -1, 0, 1, -1, -1, 0)),
    lin(0, c(0, -1, 0, -1, 0, -1, -1, 1)), lin(0, c(0, -1, -1, 1, 0, -1, 0, -1))),
  effect_up = list(
    lin(1, c(0, -1, 0, 0, 0, 0, -1, 0)), lin(1, c(0, 0, -1, 0, 0, -1, 0, 0)),
    lin(0, c(1, 0, 0, 1, 0, 0, 0, 0)), lin(0, c(0, 0, 0, 0, 1, 0, 0, 1)),
    lin(0, c(1, 0, -1, 1, 1, 0, 1, 0)), lin(0, c(1, 0, 1, 0, 1, 0, -1, 1)),
    lin(0, c(0, 1, 0, 1, 1, -1, 0, 1)), lin(0, c(1, -1, 0, 1, 0, 1, 0, 1))),
  risk1_low = list(share(0, 1, 1), share(1, 1, 1),
                   lin(0, c(1, 0, 0, 1, -1, 0, -1, 0)), lin(0, c(0, 1, 0, 1, 0, -1, -1, 0))),
  risk1_up = list(rest(0, 1, 0), rest(1, 1, 0),
                  lin(0, c(0, 1, 0, 1, 1, 0, 0, 1)), lin(0, c(1, 0, 0, 1, 0, 1, 0, 1))),
  risk0_low = list(share(0, 0, 1), share(1, 0, 1),
                   lin(0, c(0, 1, 1, 0, -1, 0, -1, 0)), lin(0, c(0, 1, 0, 1, -1, 0, 0, -1))),
  risk0_up = list(rest(0, 0, 0), rest(1, 0, 0),
                  lin(0, c(0, 1, 0, 1, 0, 1, 1, 0)), lin(0, c(0, 1, 1, 0, 0, 1, 0, 1))))
minus <- function(a, b) {
  out <- list()
  for (f in a) for (g in b) out[[length(out) + 1]] <- lin(f$const - g$const, f$coef - g$coef)
  out
}
iv_lists <- function(model) {
  if (model == "balke_pearl") {
    return(list(bp$effect_low, bp$effect_up, bp$risk1_low, bp$risk1_up,
                bp$risk0_low, bp$risk0_up))
  }
  if (model == "natural") {
    r1 <- list(list(share(0, 1, 1), share(1, 1, 1)), list(rest(0, 1, 0), rest(1, 1, 0)))
    r0 <- list(list(share(0, 0, 1), share(1, 0, 1)), list(rest(0, 0, 0), rest(1, 0, 0)))
  } else {
    r1 <- list(list(share(1, 1, 1)), list(rest(1, 1, 0)))
    r0 <- list(list(share(0, 0, 1)), list(rest(0, 0, 0)))
  }
  list(minus(r1[[1]], r0[[2]]), minus(r1[[2]], r0[[1]]), r1[[1]], r1[[2]], r0[[1]], r0[[2]])
}

iv <- function(name, counts, model) {
  # Counts per level in the order of Counts2x2: treated cases, treated
  # non-cases, untreated cases, untreated non-cases.
  q <- numeric(8)
  n <- numeric(2)
  for (z in 0:1) {
    k <- counts[[z + 1]]
    n[z + 1] <- sum(k)
    q[4 * z + 1:4] <- c(k[4], k[3], k[2], k[1]) / sum(k)
  }
  lists <- iv_lists(model)
  value <- function(f) f$const + sum(f$coef * q)
  load <- function(f) {
    out <- numeric(8)
    for (z in 0:1) {
      i <- 4 * z + 1:4
      out[i] <- (f$coef[i] - sum(f$coef[i] * q[i])) * sqrt(q[i]) / sqrt(n[z + 1])
    }
    out
  }
  Z <- normals(draws, 8)
  results <- lapply(c(1, 3, 5), function(e) {
    lo <- lists[[e]]
    up <- lists[[e + 1]]
    clr(sapply(lo, value), sapply(up, value),
        rbind(t(sapply(lo, load)), t(sapply(up, load))), sum(n), Z)
  })
  if (model == "balke_pearl") {
    # The lists give bpbounds' ends where the inequalities hold.
    p <- array(0, dim = c(2, 2, 2))
    for (z in 0:1) for (x in 0:1) for (y in 0:1) p[x + 1, y + 1, z + 1] <- q[4 * z + 2 * x + y + 1]
    b <- suppressWarnings(bpbounds(as.table(p), fmt = "trivariate"))
    if (b$inequality) {
      ends <- c(max(sapply(lists[[1]], value)), min(sapply(lists[[2]], value)),
                max(sapply(lists[[3]], value)), min(sapply(lists[[4]], value)),
                max(sapply(lists[[5]], value)), min(sapply(lists[[6]], value)))
      want <- c(b$bplb, b$bpub, b$p11low, b$p11upp, b$p10low, b$p10upp)
      stopifnot(max(abs(ends - want)) < 1e-14)
    }
  }
  list(name = name, counts = counts, model = model, draws = draws,
       effect = results[[1]], risk1 = results[[2]], risk0 = results[[3]])
}

strata <- c(5, 18, 10, 87, 14, 66, 21, 159, 53, 118, 43, 126)
# The tables of the reference of iv_bounds.
ivcases <- fromJSON("tests/data/bounds_iv.json", simplifyVector = FALSE)$cases
counts <- function(name) {
  case <- Filter(function(c) c$name == name, ivcases)[[1]]
  lapply(case$counts, unlist)
}
vitamin <- counts("vitamin_a")
compliance <- counts("compliance_60")
defiers <- counts("defiers")
tighter <- counts("sharp_tighter")
violated <- counts("violated")

out <- list(
  r = R.version.string, bpbounds = as.character(packageVersion("bpbounds")),
  general = list(
    general("direct", direct[1:3], direct[4:5], diag(5), covariance, 800),
    general("direct_level_90", direct[1:3], direct[4:5], diag(5), covariance, 800,
            level = 0.9),
    general("direct_no_selection", direct[1:3], direct[4:5], diag(5), covariance, 800,
            adaptive = FALSE),
    general("lower_only", direct[1:3], numeric(0), diag(3), covariance[1:3, 1:3], 800),
    general("parameter", as.vector(P[1:4, ] %*% beta), as.vector(P[5:6, ] %*% beta) + 0.1,
            P, omega, 2500)),
  ate = list(
    ate("increasing_decreasing", c(24, 76, 50, 150), NULL, "increasing", "decreasing"),
    ate("decreasing_increasing", c(24, 76, 50, 150), NULL, "decreasing", "increasing"),
    ate("both_increasing", c(30, 70, 40, 260), NULL, "increasing", "increasing"),
    ate("manski_zero_cell", c(0, 45, 9, 146), NULL, "none", "none"),
    ate("strata_shares", strata, NULL, "increasing", "decreasing"),
    ate("strata_given", strata, c(1, 2, 1), "decreasing", "increasing")),
  iv = list(
    iv("vitamin_a_natural", vitamin, "natural"),
    iv("vitamin_a_sharp", vitamin, "balke_pearl"),
    iv("compliance_sharp", compliance, "balke_pearl"),
    iv("compliance_no_defiers", compliance, "no_defiers"),
    iv("defiers_natural", defiers, "natural"),
    iv("tighter_sharp", tighter, "balke_pearl"),
    iv("violated_sharp", violated, "balke_pearl")))
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), null = "null", na = "null",
                  pretty = FALSE),
           "tests/data/bounds_intersection.json")
