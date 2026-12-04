# Calendar-year overlaps of closed intervals of days with a floor and a cap,
# for epistat-register::person_time::calendar_year_overlaps_with, counted day
# by day in base R: the days of the interval from the floor to the cap,
# tabulated by calendar year, for every year from that of the start to that of
# the end. Run from the crate directory:
#   Rscript tests/data/year_overlaps_reference.R > tests/data/year_overlaps_reference.json
suppressMessages(library(jsonlite))
set.seed(20261204)
n <- 500
origin <- as.Date("1970-01-01")
start <- sample(9000:12000, n, replace = TRUE)
end <- start + sample(c(0:5, sample(0:2500, 40)), n, replace = TRUE)
floor <- ifelse(runif(n) < 0.3, NA, start + sample(-400:900, n, replace = TRUE))
cap <- ifelse(runif(n) < 0.3, NA, start + sample(-100:1500, n, replace = TRUE))
year_of <- function(d) as.integer(format(origin + d, "%Y"))
rows <- lapply(seq_len(n), function(i) {
  years <- year_of(start[i]):year_of(end[i])
  lo <- max(start[i], floor[i], na.rm = TRUE)
  hi <- min(end[i], cap[i], na.rm = TRUE)
  days <- if (hi >= lo) lo:hi else integer(0)
  counts <- table(factor(year_of(days), levels = years))
  len <- ifelse((years %% 4 == 0 & years %% 100 != 0) | years %% 400 == 0, 366, 365)
  list(year = I(years), overlap = I(as.integer(counts)), length = I(len))
})
cat(toJSON(list(
  r_version = R.version.string, start = start, end = end, floor = floor, cap = cap,
  year = lapply(rows, `[[`, "year"), overlap = lapply(rows, `[[`, "overlap"),
  length = lapply(rows, `[[`, "length")
), digits = NA, auto_unbox = TRUE, na = "null"))
