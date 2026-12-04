# Reference values for epistat_glm::hypotheses: joint Wald tests of named
# coefficients and of linear hypotheses (car::linearHypothesis, whose F
# is lmtest::waldtest's for the fit without the coefficients), linear combinations (multcomp::glht without adjustment)
# and the robust coefficient table (lmtest::coeftest), each with the
# model-based covariance and the sandwiches of sandwich::vcovHC and vcovCL.
# Run: Rscript hypotheses.R > hypotheses.json
suppressMessages({
  library(sandwich)
  library(lmtest)
  library(car)
  library(multcomp)
  library(jsonlite)
})
set.seed(20261207)
G <- 90
sizes <- sample(1:4, G, replace = TRUE)
id <- rep(seq_len(G), sizes)
n <- length(id)
u <- rep(rnorm(G, 0, 0.3), sizes)
x1 <- rnorm(n)
x2 <- rbinom(n, 1, 0.45)
f <- sample(0:2, n, replace = TRUE)
expo <- runif(n, 0.5, 2)
X <- cbind(1, x1, x2, f == 1, f == 2) * 1
colnames(X) <- c("(Intercept)", "x1", "x2", "fb", "fc")
y_pois <- rpois(n, expo * exp(0.2 + 0.3 * x1 - 0.2 * x2 + 0.3 * (f == 1) + u))
y_gauss <- 1 + 0.6 * x1 + 0.4 * x2 + 0.5 * x1 * x2 + rnorm(n) * (1 + 0.5 * abs(x1))
Xg <- cbind(1, x1, x2, x1 * x2)
colnames(Xg) <- c("(Intercept)", "x1", "x2", "x1:x2")

vec <- function(m) as.vector(t(m))

covariances <- function(fit) {
  list(model = vcov(fit), hc0 = vcovHC(fit, type = "HC0"), hc1 = vcovHC(fit, type = "HC1"),
       hc3 = vcovHC(fit, type = "HC3"),
       cl_count = vcovCL(fit, cluster = id, type = "HC0", cadjust = TRUE),
       cl_hc1 = vcovCL(fit, cluster = id, type = "HC1", cadjust = TRUE))
}

# Each combination as a named weight vector over the coefficients.
combination_rows <- function(combos, names) {
  t(sapply(combos, function(cmb) {
    r <- setNames(rep(0, length(names)), names)
    r[names(cmb)] <- cmb
    r
  }))
}

one <- function(name, fit, names, combos, covs, df_rule) {
  V <- covariances(fit)[covs]
  L <- combination_rows(combos, names(coef(fit)))
  per <- lapply(names(V), function(k) {
    v <- V[[k]]
    lh <- linearHypothesis(fit, names, vcov. = v, test = "Chisq")
    wf <- linearHypothesis(fit, names, vcov. = v, test = "F")
    lc <- linearHypothesis(fit, L, vcov. = v, test = "Chisq")
    g <- glht(fit, linfct = L, vcov = v, df = df_rule(k))
    s <- summary(g, test = adjusted("none"))
    ci <- confint(g, calpha = univariate_calpha())$confint
    list(covariance = k, wald_chisq = lh[2, "Chisq"], wald_chisq_p = lh[2, "Pr(>Chisq)"],
         wald_f = wf[2, "F"], wald_f_p = wf[2, "Pr(>F)"], wald_f_df2 = wf[2, "Res.Df"],
         joint_chisq = lc[2, "Chisq"], joint_p = lc[2, "Pr(>Chisq)"],
         estimate = unname(s$test$coefficients), se = unname(s$test$sigma),
         p = unname(s$test$pvalues), lower = unname(ci[, "lwr"]), upper = unname(ci[, "upr"]))
  })
  list(name = name, combos = lapply(combos, function(cmb) as.list(cmb)), tested = names,
       per = per)
}

pois <- glm(y_pois ~ X - 1, family = poisson, offset = log(expo),
            control = glm.control(epsilon = 1e-12, maxit = 100))
names(pois$coefficients) <- colnames(X)
lm1 <- lm(y_gauss ~ Xg - 1)
names(lm1$coefficients) <- colnames(Xg)

combos_pois <- list(c(x1 = 1, x2 = 1), c(fb = 1, fc = -1), c(x1 = 2))
combos_gauss <- list(c(x1 = 1, `x1:x2` = 1), c(x2 = 1, `x1:x2` = -0.5))

cases <- list(
  one("poisson", pois, c("fb", "fc"), combos_pois,
      c("model", "hc0", "hc1", "hc3", "cl_count", "cl_hc1"), function(k) 0),
  # glht on an lm uses t on the residual degrees of freedom with the model
  # covariance; with a sandwich epistat refers to the normal, so df = 0.
  one("gaussian", lm1, c("x2", "x1:x2"), combos_gauss, c("model", "hc3", "cl_hc1"),
      function(k) if (k == "model") lm1$df.residual else 0)
)

ct_lm <- coeftest(lm1, vcov = vcovHC(lm1, type = "HC3"))
ct_glm <- coeftest(glm(y_gauss ~ Xg - 1), vcov = vcovHC(glm(y_gauss ~ Xg - 1), type = "HC3"))
coeftests <- list(
  lm = list(estimate = unname(ct_lm[, 1]), se = unname(ct_lm[, 2]),
            statistic = unname(ct_lm[, 3]), p = unname(ct_lm[, 4]),
            lower = unname(coefci(lm1, vcov = vcovHC(lm1, type = "HC3"))[, 1]),
            df = lm1$df.residual),
  glm = list(statistic = unname(ct_glm[, 3]), p = unname(ct_glm[, 4])))

cat(toJSON(list(r = R.version.string, sandwich = as.character(packageVersion("sandwich")),
                lmtest = as.character(packageVersion("lmtest")),
                car = as.character(packageVersion("car")),
                multcomp = as.character(packageVersion("multcomp")),
                x = unname(X), y_pois = y_pois, offset = log(expo), id = id,
                xg = unname(Xg), y_gauss = y_gauss, cases = cases, coeftest = coeftests),
           digits = NA, auto_unbox = TRUE, null = "null", na = "null"))
