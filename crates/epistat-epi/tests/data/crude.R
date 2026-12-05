# Reference values for epistat_epi::crude: the crude risk difference and risk
# ratio of two groups from one record per person, from
# stats::prop.test(correct = FALSE) and epiR::epi.2by2(method = "cohort.count").
#
# Run from the crate directory:
#   Rscript tests/data/crude.R
#
# Each case is a treatment and an outcome per person, as 0/1. Values are
# written with 17 significant digits.
suppressMessages({
  library(jsonlite)
  library(epiR)
})
set.seed(20261205)

num <- function(x) if (length(x) == 0 || is.na(x) || !is.finite(x)) NULL else unname(as.numeric(x))

one <- function(name, treated, case, level = 0.95) {
  a <- sum(treated == 1 & case == 1); b <- sum(treated == 1 & case == 0)
  c <- sum(treated == 0 & case == 1); d <- sum(treated == 0 & case == 0)
  pt <- suppressWarnings(prop.test(c(a, c), c(a + b, c + d), correct = FALSE,
                                    conf.level = level))
  # epi.2by2 3.0.1 stops with an error on a table with a zero cell.
  e <- tryCatch(suppressWarnings(epi.2by2(as.table(matrix(c(a, b, c, d), 2, byrow = TRUE)),
                                          method = "cohort.count", conf.level = level,
                                          units = 1)),
                error = function(err) NULL)
  na <- data.frame(est = NA, lower = NA, upper = NA)
  rr <- if (is.null(e)) na else e$massoc.detail$RR.strata.wald
  rd <- if (is.null(e)) na else e$massoc.detail$ARisk.strata.wald
  list(name = name, level = level, treated = as.integer(treated), case = as.integer(case),
       cells = c(a, b, c, d),
       prop_test = list(estimate = num(pt$estimate[1] - pt$estimate[2]),
                        lower = num(pt$conf.int[1]), upper = num(pt$conf.int[2])),
       epi_rd = list(estimate = num(rd$est), lower = num(rd$lower), upper = num(rd$upper)),
       epi_rr = list(estimate = num(rr$est), lower = num(rr$lower), upper = num(rr$upper)))
}

n <- 400
z <- rbinom(n, 1, 0.45)
y <- rbinom(n, 1, ifelse(z == 1, 0.32, 0.21))
small_z <- rep(c(1, 0), c(12, 13))
small_y <- c(rep(c(1, 0), c(5, 7)), rep(c(1, 0), c(2, 11)))
none_z <- rep(c(1, 0), c(10, 15))
none_y <- c(rep(c(1, 0), c(3, 7)), rep(0, 15))

cases <- list(
  one("cohort", z, y),
  one("cohort_90", z, y, level = 0.90),
  one("small", small_z, small_y),
  one("no_unexposed_cases", none_z, none_y)
)
out <- list(r = R.version.string, epiR = as.character(packageVersion("epiR")), cases = cases)
writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), null = "null", pretty = FALSE),
           "tests/data/crude.json")
