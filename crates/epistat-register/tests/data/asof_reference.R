# Records in force at a date, for epistat-register::asof, by rolling joins of
# data.table. Records are dated rows of 300 keys with repeated days; queries
# are dated keys, some of a key with no records. A rolling join takes the row
# beside the matched day, so each tie rule is compared on the records with one
# row per key and day: the last row of each day for `Ties::Last` and the first
# for `Ties::First`. Strict policies query one day off (days are integers), and
# the year policies query the last or first day of a year. The nearest record
# within a gap is the nearest record kept when it lies within the gap.
# Run from the crate directory:
#   Rscript tests/data/asof_reference.R > tests/data/asof_reference.json
suppressMessages({library(data.table); library(jsonlite)})
set.seed(20261204)
keys <- 300
rec <- rbindlist(lapply(0:(keys - 1), function(k) {
  m <- sample(0:12, 1)
  if (m == 0) return(NULL)
  days <- sort(sample(c(0:1500, rep(c(400, 800, 1200), 60)), m, replace = TRUE))
  data.table(k = k, d = days)
}))
rec[, row := .I - 1L]
nq <- 2000
q <- data.table(k = sample(0:(keys - 1), nq, replace = TRUE),
                d = sample(-60:1600, nq, replace = TRUE))
q[sample(nq, 20), d := NA]
last_of_day <- rec[!duplicated(rec[, .(k, d)], fromLast = TRUE)]
first_of_day <- rec[!duplicated(rec[, .(k, d)])]
roll <- function(tab, at, how) {
  qq <- data.table(k = q$k, d = at)
  tab[qq, on = .(k, d), roll = how, x.row]
}
year_of <- function(d) as.integer(format(as.Date(d, origin = "1970-01-01"), "%Y"))
day_of <- function(y, m, dd) as.numeric(as.Date(sprintf("%04d-%02d-%02d", y, m, dd)))
yq <- year_of(q$d)
nearest <- function(tab, gap) {
  got <- roll(tab, q$d, "nearest")
  if (!is.na(gap)) {
    dist <- abs(rec$d[got + 1] - q$d)
    got[!is.na(got) & dist > gap] <- NA
  }
  got
}
on_or_before_else_after <- function(tab) {
  got <- roll(tab, q$d, Inf)
  after <- roll(tab, q$d, -Inf)
  ifelse(is.na(got), after, got)
}
cases <- list(
  list(policy = "on_or_before", ties = "last", year = FALSE, gap = NA, row = roll(last_of_day, q$d, Inf)),
  list(policy = "on_or_before", ties = "first", year = FALSE, gap = NA, row = roll(first_of_day, q$d, Inf)),
  list(policy = "before", ties = "last", year = FALSE, gap = NA, row = roll(last_of_day, q$d - 1, Inf)),
  list(policy = "on_or_after", ties = "first", year = FALSE, gap = NA, row = roll(first_of_day, q$d, -Inf)),
  list(policy = "on_or_after", ties = "last", year = FALSE, gap = NA, row = roll(last_of_day, q$d, -Inf)),
  list(policy = "after", ties = "first", year = FALSE, gap = NA, row = roll(first_of_day, q$d + 1, -Inf)),
  list(policy = "on_or_before", ties = "last", year = FALSE, gap = 120, row = roll(last_of_day, q$d, 120)),
  list(policy = "on_or_after", ties = "first", year = FALSE, gap = 120, row = roll(first_of_day, q$d, -120)),
  list(policy = "nearest", ties = "last", year = FALSE, gap = NA, row = nearest(last_of_day, NA)),
  list(policy = "nearest", ties = "first", year = FALSE, gap = NA, row = nearest(first_of_day, NA)),
  list(policy = "nearest", ties = "last", year = FALSE, gap = 45, row = nearest(last_of_day, 45)),
  list(policy = "on_or_before_else_after", ties = "last", year = FALSE, gap = NA,
       row = on_or_before_else_after(last_of_day)),
  list(policy = "on_or_before", ties = "last", year = TRUE, gap = NA,
       row = roll(last_of_day, day_of(yq, 12, 31), Inf)),
  list(policy = "before", ties = "last", year = TRUE, gap = NA,
       row = roll(last_of_day, day_of(yq, 1, 1) - 1, Inf)),
  list(policy = "on_or_after", ties = "first", year = TRUE, gap = NA,
       row = roll(first_of_day, day_of(yq, 1, 1), -Inf)),
  list(policy = "after", ties = "first", year = TRUE, gap = NA,
       row = roll(first_of_day, day_of(yq, 12, 31) + 1, -Inf))
)
# A query without a day has no record.
cases <- lapply(cases, function(c) { c$row[is.na(q$d)] <- NA; c$row <- I(c$row); c })
cat(toJSON(list(
  r_version = R.version.string,
  data_table_version = as.character(packageVersion("data.table")),
  keys = keys, record_key = rec$k, record_day = rec$d,
  query_key = q$k, query_day = q$d, cases = cases
), digits = NA, auto_unbox = TRUE, na = "null"))
