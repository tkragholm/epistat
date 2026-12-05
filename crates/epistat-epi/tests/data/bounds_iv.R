# Reference values for epistat_epi::bounds::instrument::iv_bounds: the sharp
# bounds of Balke and Pearl on the average effect and on the two risks, with
# and without defiers, and the instrumental and monotonicity inequalities,
# from bpbounds::bpbounds; and the natural bounds, which bpbounds does not
# report, from their closed form. Standard errors take the derivative of
# each end by the shares P(X = x, Y = y | Z = z) by central differences of
# step 1e-6 through bpbounds itself (through the closed form for the natural
# bounds), with the persons sampled within each level of the instrument.
#
# Run from the crate directory:
#   Rscript tests/data/bounds_iv.R
suppressMessages({
  library(jsonlite)
  library(bpbounds)
})
set.seed(20261206)

# Cells of one level of the instrument in the order of Counts2x2:
# (treated cases, treated non-cases, untreated cases, untreated non-cases).
# q[z + 1, ] holds P(X = x, Y = y | Z = z) in the order (x, y) = (0, 0),
# (0, 1), (1, 0), (1, 1).
shares <- function(counts) {
  q <- t(sapply(counts, function(k) c(k[4], k[3], k[2], k[1]) / sum(k)))
  unname(q)
}

sharp <- function(q, mono = FALSE) {
  # bpbounds' table has dimensions x, y, z.
  p <- array(0, dim = c(2, 2, 2), dimnames = list(x = c(0, 1), y = c(0, 1), z = c(0, 1)))
  for (z in 0:1) for (x in 0:1) for (y in 0:1) p[x + 1, y + 1, z + 1] <- q[z + 1, 2 * x + y + 1]
  b <- suppressWarnings(bpbounds(as.table(p), fmt = "trivariate"))
  if (mono) {
    c(b$monobplb, b$monobpub, b$monop11low, b$monop11upp, b$monop10low, b$monop10upp)
  } else {
    c(b$bplb, b$bpub, b$p11low, b$p11upp, b$p10low, b$p10upp)
  }
}

natural <- function(q) {
  r1 <- c(max(q[, 4]), min(1 - q[, 3]))
  r0 <- c(max(q[, 2]), min(1 - q[, 1]))
  c(r1[1] - r0[2], r1[2] - r0[1], r1, r0)
}

h <- 1e-6
se <- function(f, q, n) {
  v <- 0
  for (z in 1:2) {
    keep <- which(q[z, ] > 0)
    g <- sapply(keep, function(c) {
      up <- q; up[z, c] <- up[z, c] + h; down <- q; down[z, c] <- down[z, c] - h
      (f(up) - f(down)) / (2 * h)
    })
    w <- q[z, keep]
    v <- v + (as.vector(g^2 %*% w) - as.vector(g %*% w)^2) / n[z]
  }
  sqrt(pmax(v, 0))
}

one <- function(name, counts) {
  q <- shares(counts)
  n <- sapply(counts, sum)
  p <- array(0, dim = c(2, 2, 2), dimnames = list(x = c(0, 1), y = c(0, 1), z = c(0, 1)))
  for (z in 0:1) for (x in 0:1) for (y in 0:1) p[x + 1, y + 1, z + 1] <- q[z + 1, 2 * x + y + 1]
  b <- suppressWarnings(bpbounds(as.table(p), fmt = "trivariate"))
  nat <- natural(q)
  crossed <- nat[3] > nat[4] || nat[5] > nat[6]
  list(name = name, counts = counts,
       instrumental = b$inequality, monotonicity = b$monoinequality,
       natural = if (crossed) NULL else nat,
       natural_se = if (crossed) NULL else se(natural, q, n),
       sharp = if (b$inequality) sharp(q) else NULL,
       sharp_se = if (b$inequality) se(sharp, q, n) else NULL,
       monotone = if (b$monoinequality) sharp(q, TRUE) else NULL,
       monotone_se = if (b$monoinequality) se(function(v) sharp(v, TRUE), q, n) else NULL)
}

# A trial in which the control arm cannot get the treatment, as the vitamin
# A trial of Sommer and colleagues that Balke and Pearl analyse, with death
# as the case.
vitamin <- list(c(0, 0, 74, 11514), c(12, 9663, 34, 2385))

# Simulated trials: compliance types and risks drawn, persons sampled within
# each arm of the randomisation.
trial <- function(n, types, risk) {
  # types: never takers, compliers, always takers; risk: Y(0), Y(1) by type.
  lapply(0:1, function(z) {
    k <- rmultinom(1, n, types)[, 1]
    x <- c(0, z, 1)
    out <- c(0, 0, 0, 0)
    for (j in 1:3) {
      cases <- rbinom(1, k[j], risk[j, x[j] + 1])
      if (x[j] == 1) out <- out + c(cases, k[j] - cases, 0, 0)
      else out <- out + c(0, 0, cases, k[j] - cases)
    }
    out
  })
}
risk <- rbind(c(0.30, 0.25), c(0.40, 0.20), c(0.20, 0.10))

cases <- list(
  one("vitamin_a", vitamin),
  one("compliance_60", trial(800, c(0.25, 0.6, 0.15), risk)),
  one("compliance_30", trial(500, c(0.5, 0.3, 0.2), risk)),
  # Defiers: more treated at Z = 0 than at Z = 1 among the cases, but the
  # instrumental inequalities hold.
  one("defiers", list(c(30, 70, 50, 150), c(20, 100, 60, 120))),
  # Shares at which the sharp bounds are narrower than the natural ones at
  # both ends.
  one("sharp_tighter", list(c(104, 48, 8, 136), c(36, 64, 156, 72))),
  # The treated are cases at Z = 0 and non-cases at Z = 1, beyond what any
  # compliance can explain: the instrumental inequalities fail, and the
  # natural bounds of the risk with the treatment cross.
  one("violated", list(c(60, 0, 20, 20), c(0, 60, 20, 20)))
)
out <- list(r = R.version.string, bpbounds = as.character(packageVersion("bpbounds")),
            cases = cases)
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), null = "null", pretty = FALSE),
           "tests/data/bounds_iv.json")
