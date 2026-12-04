# Profile likelihood intervals of a logistic model with a dummy without
# events: the dummy's coefficient goes to -Inf and the others stay finite,
# their profiles those of the rows the dummy does not mark. The limits are
# found precisely, as profile.R finds them; each constrained fit drifts
# along the dummy until the deviance changes by less than 1e-14 of itself.
# confint() is not compared on separated data.
# Run, in this directory: Rscript profile_separated.R > profile_separated.json
suppressMessages({library(jsonlite); library(MASS)})
source("profile_precise.R")
set.seed(20261204)

n <- 200
z <- rnorm(n)
e <- rbinom(n, 1, 0.4)
d <- c(rep(1, 12), rep(0, n - 12))
y <- rbinom(n, 1, plogis(-0.5 + 0.8 * z + 0.6 * e))
y[d == 1] <- 0
x <- cbind(1, z, e, d)
f <- suppressWarnings(glm(y ~ x - 1, family = binomial(),
                          control = glm.control(epsilon = 1e-14, maxit = 500)))
p <- suppressWarnings(precise(f, x, y, rep(1, n), rep(0, n), 0.95))
case <- list(name = "quasi_separated", family = "binomial", link = "logit",
             x = unname(x), y = y, weights = rep(1, n), offset = rep(0, n),
             level = 0.95, coefficients = unname(coef(f)), deviance = deviance(f),
             r_lower = num(rep(NA, 4)), r_upper = num(rep(NA, 4)),
             lower = num(p[, 1]), upper = num(p[, 2]))

cat(toJSON(list(versions = list(R = R.version.string, MASS = as.character(packageVersion("MASS")),
                                jsonlite = as.character(packageVersion("jsonlite"))),
                cases = list(case)),
           digits = I(17), auto_unbox = TRUE, na = "null"))
