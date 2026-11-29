# How glmnet rescales penalty.factor, read from its solutions: with
# standardize = FALSE and the lasso, the KKT condition of an active column j
# is |x_j' r| / n = lambda f_j, so the effective factor of each column is
# |x_j' r| / (n lambda). The output shows that glmnet multiplies the factors
# by nvars / sum(f), with nvars the columns of x (its intercept is not one)
# and a factor of 0 counted: (0, 1, 1, 1, 1) becomes 1.25 each, (0, 0, 1, 1, 1)
# 5/3, and factors that sum to nvars are kept.
# Run: Rscript glmnet_penalty_factor.R   (glmnet 5.2)
suppressMessages(library(glmnet))
set.seed(1); n <- 200; p <- 5
x <- matrix(rnorm(n*p), n, p); y <- drop(x %*% c(1, -0.5, 0.3, 0.6, 0.8)) + rnorm(n)
kkt <- function(pf, lam) {
  f <- glmnet(x, y, lambda = lam, penalty.factor = pf, standardize = FALSE, control = list(thresh = 1e-16))
  b <- as.numeric(coef(f))
  r <- y - b[1] - x %*% b[-1]
  g <- abs(drop(crossprod(x, r)) / n)
  act <- b[-1] != 0
  cat("pf", pf, " active", act, "\n  effective factor", round(g / lam, 6), "\n  ratio to given", round(g/lam/pf, 6), "\n")
}
kkt(c(0, 1, 1, 1, 1), 0.05)
kkt(c(0, 1, 2, 1, 1), 0.05)
kkt(c(0, 0, 1, 1, 1), 0.05)
kkt(c(1, 1, 1, 1, 1), 0.05)
