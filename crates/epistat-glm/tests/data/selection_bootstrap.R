# Reference values for epistat_glm::selection_bootstrap: step() both ways by
# AIC on 30 resamples of the rows of the logistic case of stepwise.json,
# drawn by R's sample(), with the terms selected, the coefficient of x1 and
# the number of resamples that select each term. The resamples are written as counts
# per row, which the Rust test feeds to the same aggregation as its own
# draws.
# Run: Rscript selection_bootstrap.R > selection_bootstrap.json
suppressMessages(library(jsonlite))
ref <- fromJSON("stepwise.json", simplifyVector = TRUE, simplifyMatrix = TRUE)
case <- ref$cases[ref$cases$name == "binomial_logit", ]
X <- case$x[[1]]
n <- nrow(X)
d <- data.frame(y = case$y[[1]], x1 = X[, 2], x2 = X[, 3], x3 = X[, 4], x4 = X[, 5],
                f = factor(ifelse(X[, 6] == 1, "b", ifelse(X[, 7] == 1, "c", "a"))))
ctl <- glm.control(epsilon = 1e-12, maxit = 100)
set.seed(20261208)
B <- 30
idx <- replicate(B, sample.int(n, n, replace = TRUE))
selected <- vector("list", B)
x1 <- rep(NA_real_, B)
for (b in seq_len(B)) {
  # Rows in the order of the data, each as often as drawn, as the Rust
  # resample lays them out.
  db <- d[sort(idx[, b]), ]
  fit <- glm(y ~ x1 + x2 + x3 + x4 + f + x1:x2, family = binomial, data = db, control = ctl)
  s <- step(fit, trace = 0)
  selected[[b]] <- I(attr(terms(s), "term.labels"))
  if ("x1" %in% names(coef(s))) x1[b] <- coef(s)[["x1"]]
}
labels <- c("(Intercept)", "x1", "x2", "x3", "x4", "f", "x1:x2")
inclusion <- sapply(labels, function(t) {
  if (t == "(Intercept)") B else sum(sapply(selected, function(s) t %in% s))
})
cat(toJSON(list(r = R.version.string, x = X, names = case$names[[1]], terms = case$terms[[1]],
                y = case$y[[1]], counts = lapply(seq_len(B), function(b) tabulate(idx[, b], n)),
                selected = selected, x1 = x1, inclusion = unname(inclusion),
                inclusion_terms = labels),
           digits = NA, auto_unbox = TRUE, null = "null", na = "null"))
