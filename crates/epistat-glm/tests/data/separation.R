# Separation of binomial fits, checked with detectseparation's linear
# programme (Konis 2007): whether the data are separated, whether the
# separation is complete, and which coefficients are infinite with their sign.
# Run: Rscript separation.R > separation.json
suppressMessages({library(jsonlite); library(detectseparation)})
set.seed(20261204)

one <- function(name, x, y, weights = rep(1, length(y)), x_r = x) {
  colnames(x_r) <- paste0("c", seq_len(ncol(x_r)))
  fit <- glm(y ~ x_r - 1, family = binomial(), weights = weights,
             method = "detect_separation",
             control = list(separation_type = TRUE))
  coefs <- unname(fit$coefficients)
  # The solution of the linear programme itself, on the rows of positive
  # weight, with each row of 0 < y < 1 entered once as a success and once
  # as a failure, as detect_separation enters them.
  keep <- weights > 0
  xk <- x[keep, , drop = FALSE]; yk <- y[keep]
  mid <- yk > 0 & yk < 1
  xs <- rbind(xk[yk == 1, , drop = FALSE], xk[yk == 0, , drop = FALSE],
              xk[mid, , drop = FALSE], xk[mid, , drop = FALSE])
  ys <- c(yk[yk == 1], yk[yk == 0], rep(0, sum(mid)), rep(1, sum(mid)))
  qx <- qr(xs)
  kept <- sort(qx$pivot[seq_len(qx$rank)])
  raw <- rep(NA_real_, ncol(x))
  raw[kept] <- unname(detectseparation:::separator_ROI(xs[, kept, drop = FALSE], ys)$beta)
  code <- ifelse(is.na(coefs), "aliased",
          ifelse(coefs == Inf, "plus", ifelse(coefs == -Inf, "minus", "finite")))
  list(name = name, x = unname(x), y = y, weights = weights,
       separated = isTRUE(fit$outcome),
       complete = if (isTRUE(fit$outcome)) isTRUE(fit$complete) else FALSE,
       limits = code, beta = raw)
}

cases <- list()
# Complete separation by one continuous covariate.
z <- rnorm(30)
cases[[1]] <- one("complete", cbind(1, z), as.numeric(z > 0.2))
# The 2 x 2 table with no event among 44 unexposed and 7 among 36 exposed.
e <- c(rep(0, 44), rep(1, 36))
yy <- c(rep(0, 44), rep(1, 7), rep(0, 29))
cases[[2]] <- one("quasi_table", cbind(1, e), yy)
# No separation: a logistic model with two covariates.
x1 <- rnorm(80); x2 <- rbinom(80, 1, 0.5)
y3 <- rbinom(80, 1, plogis(-0.3 + 0.8 * x1 + 0.5 * x2))
cases[[3]] <- one("none", cbind(1, x1, x2), y3)
# Quasi-complete separation by one level of a three-level factor, with a
# continuous covariate that is not separated.
f <- sample(0:2, 90, replace = TRUE)
x4 <- rnorm(90)
y4 <- rbinom(90, 1, plogis(-0.2 + 0.6 * x4))
y4[f == 2] <- 1
cases[[4]] <- one("quasi_factor", cbind(1, as.numeric(f == 1), as.numeric(f == 2), x4), y4)
# Proportions with trials: a row with 0 < y < 1 cannot be separated.
x5 <- c(-2, -1, 0, 1, 2, 3)
cases[[5]] <- one("proportions_none", cbind(1, x5), c(0, 0.25, 0.5, 0.5, 0.75, 1),
                  weights = c(4, 4, 4, 4, 4, 4))
cases[[6]] <- one("proportions_quasi", cbind(1, x5), c(0, 0, 0.5, 1, 1, 1),
                  weights = c(3, 5, 4, 2, 6, 1))
# Rows of weight 0 leave the remaining rows separated.
x7 <- c(-3, -2, -1, 0.5, 1, 2, 3, -0.5)
cases[[7]] <- one("zero_weights", cbind(1, x7), c(0, 0, 0, 1, 1, 1, 0, 1),
                  weights = c(1, 1, 1, 1, 1, 1, 0, 0))
# An aliased column: the third is the sum of the first two.
x8 <- rnorm(40)
y8 <- as.numeric(x8 > 0)
cases[[8]] <- one("aliased", cbind(1, x8, 1 + x8), y8)
# A covariate on a large scale separates the outcome. detectseparation reads
# a coefficient below its tolerance of 1e-3 in the box [-1, 1] as finite, so
# on this scale it calls the coefficient of `inc` finite; its answer on the
# column in units of 1e5, which is the same model, is recorded instead.
inc <- round(runif(50, 1e5, 9e5))
x9 <- cbind(1, inc, rnorm(50))
cases[[9]] <- one("large_scale", x9, as.numeric(inc > 5e5),
                  x_r = cbind(1, inc / 1e5, x9[, 3]))
# No separation with every row distinct and a large sample.
x10 <- rnorm(400); x11 <- rnorm(400)
y10 <- rbinom(400, 1, plogis(0.4 * x10 - 0.7 * x11))
cases[[10]] <- one("none_large", cbind(1, x10, x11), y10)

cat(toJSON(list(versions = list(R = R.version.string,
                                detectseparation = as.character(packageVersion("detectseparation")),
                                ROI = as.character(packageVersion("ROI")),
                                jsonlite = as.character(packageVersion("jsonlite"))),
                cases = cases),
           digits = I(17), auto_unbox = TRUE, na = "null"))
