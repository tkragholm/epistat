# Prescription sequence symmetry analysis written out in base R, for
# epistat_epi::sequence_symmetry: the pairs counted person by person, the
# exact interval and p-value of the crude ratio from stats::binom.test, the
# null-effect ratio by the day-by-day sums of Tsiropoulos et al. (2009), as
# Lai et al. (2017) give them, the adjusted interval as the crude one divided
# by the null-effect ratio and its p-value from binom.test at P_a.
# Simulated populations of first uses with rising incidence of the marker and
# an effect of the index drug. Run from the crate directory:
#   Rscript tests/data/sequence_symmetry.R > tests/data/sequence_symmetry.json
suppressMessages(library(jsonlite))
set.seed(20261204)
simulate <- function(n, days, effect) {
  index <- ifelse(runif(n) < 0.4, sample(-200:days, n, replace = TRUE), NA)
  # The marker's incidence rises over the period.
  marker <- ifelse(runif(n) < 0.4, floor(days * sqrt(runif(n))) - 100, NA)
  # Some index users start the marker soon after.
  hit <- !is.na(index) & runif(n) < effect
  marker[hit] <- index[hit] + sample(c(0, 0, 0, 0:60), sum(hit), replace = TRUE)
  list(index = index, marker = marker)
}
analyse <- function(pop, first, last, window, level) {
  inp <- function(x) ifelse(!is.na(x) & x >= first & x <= last, x, NA)
  a <- inp(pop$index); b <- inp(pop$marker)
  both <- !is.na(a) & !is.na(b)
  gap <- b[both] - a[both]
  n_ab <- sum(gap > 0 & gap <= window); n_ba <- sum(gap < 0 & -gap <= window)
  same <- sum(gap == 0); outside <- sum(abs(gap) > window)
  # Day-by-day sums over the period.
  M <- tabulate(b[!is.na(b)] - first + 1, nbins = last - first + 1)
  I <- tabulate(a[!is.na(a)] - first + 1, nbins = last - first + 1)
  U <- length(M); num <- 0; den <- 0
  for (m in which(I > 0)) {
    after <- if (m < U) sum(M[(m + 1):min(m + window, U)]) else 0
    before <- if (m > 1) sum(M[max(m - window, 1):(m - 1)]) else 0
    num <- num + I[m] * after; den <- den + I[m] * (before + after)
  }
  pa <- num / den; nsr <- num / (den - num)
  t <- binom.test(n_ab, n_ab + n_ba, conf.level = level)
  lim <- t$conf.int / (1 - t$conf.int)
  list(first = first, last = last, window = window, level = level,
       index_first = n_ab, marker_first = n_ba, same_day = same, outside_window = outside,
       crude = n_ab / n_ba, crude_lower = lim[1], crude_upper = lim[2], crude_p = t$p.value,
       num = num, den = den, pa = pa, nsr = nsr,
       adjusted = n_ab / n_ba / nsr, adjusted_lower = lim[1] / nsr,
       adjusted_upper = lim[2] / nsr,
       adjusted_p = binom.test(n_ab, n_ab + n_ba, p = pa)$p.value)
}
p1 <- simulate(4000, 1500, 0.05)
p2 <- simulate(1500, 800, 0)
cases <- list(
  c(list(population = 0), analyse(p1, 0, 1400, 365, 0.95)),
  c(list(population = 0), analyse(p1, 100, 1200, 90, 0.95)),
  c(list(population = 0), analyse(p1, 0, 1400, 30, 0.9)),
  c(list(population = 1), analyse(p2, 0, 700, 180, 0.99))
)
cat(toJSON(list(
  r_version = R.version.string,
  populations = list(p1, p2), cases = cases
), digits = NA, auto_unbox = TRUE, na = "null"))
