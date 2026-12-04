# Hospital stays for epistat-register::stays by an overlap graph: each contact
# is the closed interval [start, end + gap], data.table::foverlaps lists the
# pairs of contacts of a person whose intervals overlap, and the stays are the
# connected components of igraph. A contact with no discharge covers every
# later day, so it is given an end beyond all contacts and its stay has no end.
# Simulated contacts include overlapping, nested, touching, same-day and open
# ones. Run from the crate directory:
#   Rscript tests/data/stays_reference.R > tests/data/stays_reference.json
suppressMessages({library(data.table); library(igraph); library(jsonlite)})
set.seed(20261204)
n <- 400
rows <- list()
for (p in 0:(n - 1)) {
  k <- sample(0:8, 1)
  t <- sample(0:30, 1)
  for (i in seq_len(k)) {
    t <- t + sample(c(0, 0, 1, 1, 2, 3, 5, 8, 15), 1)
    len <- sample(c(0, 0, 1, 2, 3, 6, 12), 1)
    e <- if (runif(1) < 0.03) NA else t + len
    rows[[length(rows) + 1]] <- data.frame(id = p, start = t, end = e)
  }
}
d <- do.call(rbind, rows)
d <- d[order(d$id, d$start), ]
d$row <- seq_len(nrow(d)) - 1
far <- max(d$start) + 1000
stays_for <- function(gap) {
  x <- data.table(id = d$id, row = d$row, s = d$start,
                  e = ifelse(is.na(d$end), far, d$end + gap))
  setkey(x, id, s, e)
  pairs <- foverlaps(x, x, by.x = c("id", "s", "e"), by.y = c("id", "s", "e"),
                     type = "any")[row != i.row]
  g <- make_empty_graph(nrow(d), directed = FALSE)
  g <- add_edges(g, as.vector(t(as.matrix(pairs[, .(row + 1, i.row + 1)]))))
  comp <- components(g)$membership
  # Number the stays in order of their first row.
  stay <- match(comp, unique(comp)) - 1
  first <- tapply(d$start, stay, min)
  open <- tapply(is.na(d$end), stay, any)
  last <- suppressWarnings(tapply(d$end, stay, max, na.rm = TRUE))
  last[open] <- NA
  list(gap = gap, stay_of_row = I(stay), start = I(as.numeric(first)),
       end = I(as.numeric(last)))
}
cat(toJSON(list(
  r_version = R.version.string, persons = n,
  data_table_version = as.character(packageVersion("data.table")),
  igraph_version = as.character(packageVersion("igraph")),
  id = d$id, start = d$start, end = d$end,
  cases = list(stays_for(0), stays_for(1), stays_for(4))
), digits = NA, auto_unbox = TRUE, na = "null"))
