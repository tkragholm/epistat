# Reference values for epistat_glm::calibration: the Hosmer-Lemeshow test of
# ResourceSelection::hoslem.test with its observed and expected counts, the
# same statistic on groups of equal size by rank, and the calibration
# intercept and slope of rms::val.prob with its unreliability test, and the
# intercept with the slope fixed at 1, for a well calibrated prediction, a
# miscalibrated one and one with tied risks.
# Run: Rscript calibration.R > calibration.json
suppressMessages({
  library(ResourceSelection)
  library(rms)
  library(jsonlite)
})
set.seed(20261206)
n <- 400
x1 <- rnorm(n)
x2 <- rbinom(n, 1, 0.4)
y <- rbinom(n, 1, plogis(-0.5 + 0.8 * x1 + 0.6 * x2))
fit <- glm(y ~ x1 + x2, family = binomial, control = glm.control(epsilon = 1e-12))

# Groups of equal size: the rows sorted by risk, ties in row order, row r of
# n (from 0) in group floor(r g / n).
equal_size <- function(p, y, g) {
  r <- rank(p, ties.method = "first") - 1
  grp <- floor(r * g / length(p))
  obs <- tapply(y, grp, sum)
  ex <- tapply(p, grp, sum)
  m <- tapply(p, grp, length)
  chisq <- sum((obs - ex)^2 / ex + ((m - obs) - (m - ex))^2 / (m - ex))
  G <- length(m)
  list(observed = unname(obs), expected = unname(ex), n = unname(m),
       lower = unname(tapply(p, grp, min)), upper = unname(tapply(p, grp, max)),
       statistic = chisq, df = G - 2, p = pchisq(chisq, G - 2, lower.tail = FALSE))
}

hoslem <- function(p, y, g) {
  h <- hoslem.test(y, p, g = g)
  qq <- unique(quantile(p, probs = seq(0, 1, 1 / g)))
  cuts <- cut(p, breaks = qq, include.lowest = TRUE)
  list(observed = unname(h$observed[, 2]), expected = unname(h$expected[, 2]),
       n = unname(as.vector(table(cuts))), breaks = unname(qq),
       statistic = unname(h$statistic), df = unname(h$parameter),
       p = pchisq(unname(h$statistic), unname(h$parameter), lower.tail = FALSE))
}

line <- function(p, y) {
  v <- val.prob(p, y, pl = FALSE)
  # glm's default controls, which calibration_line uses, so that the two
  # take the same iterations; val.prob's lrm.fit agrees with them to 1e-12.
  recal <- glm(y ~ qlogis(p), family = binomial)
  stopifnot(max(abs(coef(recal) - v[c("Intercept", "Slope")])) < 1e-12)
  large <- glm(y ~ 1, offset = qlogis(p), family = binomial)
  list(intercept = unname(v["Intercept"]), slope = unname(v["Slope"]),
       se = unname(sqrt(diag(vcov(recal)))),
       u_chisq = unname(v["U:Chi-sq"]), u_p = unname(v["U:p"]),
       large = unname(coef(large)), large_se = unname(sqrt(vcov(large)[1, 1])))
}

case <- function(name, p, y, groups) {
  list(name = name, p = p, y = y,
       hoslem = lapply(groups, function(g) c(list(g = g), hoslem(p, y, g))),
       equal = lapply(groups, function(g) c(list(g = g), equal_size(p, y, g))),
       line = line(p, y))
}

p <- unname(fitted(fit))
miscal <- plogis(0.3 + 1.4 * qlogis(p))
tied <- round(p, 1)
tied[tied == 0] <- 0.05
tied[tied == 1] <- 0.95

cases <- list(
  case("fitted", p, y, c(10, 5)),
  case("miscalibrated", miscal, y, c(10, 8)),
  case("tied", tied, y, c(10, 4))
)

cat(toJSON(list(r = R.version.string,
                resource_selection = as.character(packageVersion("ResourceSelection")),
                rms = as.character(packageVersion("rms")), cases = cases),
           digits = NA, auto_unbox = TRUE, null = "null", na = "null"))
