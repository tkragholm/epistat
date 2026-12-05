# Natural and interventional effects by the parametric g-formula, the exact
# value of the g-formula written out in R for the Monte Carlo estimates of
# gformula_mediation.
#
# Two data sets of n persons with baseline covariates x and g, each laid out
# as two periods of person-period rows:
#
#   confounded  a binary exposure a, a binary confounder l that it affects,
#               a binary mediator m and a binary outcome y. The time-varying
#               variables are (L, X): period 0 holds (0, a), period 1 holds
#               (l, m), and y is the outcome at period 1.
#   point       a binary exposure, a normal mediator and a continuous
#               outcome, with the one time-varying variable X: a at period
#               0 and m at period 1.
#
# The models are those of the Rust test, fitted with glm to the rows of
# period 1: l ~ lag(X) + x + g, m ~ lag(X) + l + x + g and
# y ~ lag(X) + m + lag(X):m + l + x + g, logistic, for the confounded data;
# m ~ lag(X) + x + g, normal with variance sum r^2 / n, and
# y ~ lag(X) + m + lag(X):m + x + g, linear, for the point data. Each person
# contributes, for the nested mean y(e, k) of the exposure at a_e and the
# mediator drawn under a_k,
#
#   confounded  sum_l' P(l' | a_k) sum_m P(m | a_k, l') sum_l P(l | a_e) P(Y = 1 | a_e, m, l)
#   point       E[Y | a_e, E[M | a_k]], exact as the outcome is linear in m
#
# with every probability given x and g, and the nested mean is the mean
# over persons. The product a:m is put after m in the outcome model's
# coefficients, as the Rust terms order them. The controlled direct effect
# at m* is the mean of sum_l P(l | a) P(Y = 1 | a, m*, l) less that at a*.
# The versions are in the file. Numbers are written with 17 digits.
# Run: Rscript gformula_mediation.R > gformula_mediation.json
suppressMessages(library(jsonlite))
set.seed(20261208)
n <- 1500
x <- round(rnorm(n), 3)
g <- rbinom(n, 1, 0.4)
a <- rbinom(n, 1, plogis(0.3 * x - 0.2 * g))
l <- rbinom(n, 1, plogis(-0.5 + 0.8 * a + 0.3 * x))
m <- rbinom(n, 1, plogis(-0.3 + 0.9 * a + 0.6 * l + 0.4 * x - 0.3 * g))
y <- rbinom(n, 1, plogis(-1 + 0.4 * a + 0.5 * m + 0.3 * a * m + 0.5 * l + 0.4 * x))
mc <- round(0.6 * a + 0.4 * x - 0.3 * g + rnorm(n), 4)
yc <- round(0.5 + 0.4 * a + 0.7 * mc + 0.3 * a * mc + 0.5 * x - 0.2 * g + rnorm(n), 4)

fl <- glm(l ~ a + x + g, family = binomial)
fm <- glm(m ~ a + l + x + g, family = binomial)
fy <- glm(y ~ a + m + a:m + l + x + g, family = binomial)
pl <- function(av) plogis(cbind(1, av, x, g) %*% coef(fl))
pm <- function(av, lv) plogis(cbind(1, av, lv, x, g) %*% coef(fm))
by <- coef(fy)[c(1, 2, 3, 7, 4, 5, 6)]
py <- function(av, mv, lv) plogis(cbind(1, av, mv, av * mv, lv, x, g) %*% by)
q <- function(av, mv) pl(av) * py(av, mv, 1) + (1 - pl(av)) * py(av, mv, 0)
nested <- function(ae, ak) {
  g1 <- pl(ak) * pm(ak, 1) + (1 - pl(ak)) * pm(ak, 0)
  mean(g1 * q(ae, 1) + (1 - g1) * q(ae, 0))
}
confounded <- list(
  a = a, l = l, m = m, y = y,
  coef = list(unname(coef(fl)), unname(coef(fm)), unname(by)),
  nested = c(nested(1, 1), nested(1, 0), nested(0, 1), nested(0, 0)),
  cde = mean(q(1, 1) - q(0, 1)))

gm <- glm(mc ~ a + x + g)
gy <- glm(yc ~ a + mc + a:mc + x + g)
em <- function(av) cbind(1, av, x, g) %*% coef(gm)
bc <- coef(gy)[c(1, 2, 3, 6, 4, 5)]
ey <- function(av, mv) cbind(1, av, mv, av * mv, x, g) %*% bc
point <- list(
  m = mc, y = yc,
  coef = list(unname(coef(gm)), unname(bc)),
  rmse = sqrt(mean(residuals(gm)^2)),
  nested = c(mean(ey(1, em(1))), mean(ey(1, em(0))), mean(ey(0, em(1))),
             mean(ey(0, em(0)))))

out <- list(
  versions = list(r = R.version.string, jsonlite = as.character(packageVersion("jsonlite"))),
  x = x, g = g, confounded = confounded, point = point)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null"))
