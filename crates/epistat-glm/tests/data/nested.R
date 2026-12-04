# Reference values for epistat_glm::nested: anova(m0, m1, test = "Chisq" or
# "F") of two nested GLM fits and drop1(fit, test = "Chisq" or "F") with a
# three-level factor dropped as one term, for each family, with prior weights
# and offsets.
# Run: Rscript nested.R > nested.json
suppressMessages({
  library(MASS)
  library(jsonlite)
})
set.seed(20261205)
n <- 240
x1 <- rnorm(n)
x2 <- rbinom(n, 1, 0.45)
f <- factor(sample(c("a", "b", "c"), n, replace = TRUE))
expo <- runif(n, 0.5, 3)
off <- log(expo)
w <- sample(1:3, n, replace = TRUE)
m <- sample(1:6, n, replace = TRUE)
eta <- 0.2 + 0.35 * x1 - 0.3 * x2 + 0.25 * (f == "b") - 0.15 * (f == "c")

d <- data.frame(x1 = x1, x2 = x2, f = f, off = off, w = w, m = m)
d$y_pois <- rpois(n, expo * exp(eta))
d$y_bin <- rbinom(n, m, plogis(eta)) / m
d$y_nb <- rnbinom(n, mu = expo * exp(eta), size = 2)
d$y_gauss <- 1 + 0.8 * x1 - 0.5 * x2 + 0.3 * (f == "b") + rnorm(n)
d$y_gamma <- rgamma(n, shape = 3, rate = 3 / (expo * exp(eta)))

one <- function(name, response, family, weights = NULL, offset = TRUE, tests, fixed = FALSE) {
  d$wt <- if (is.null(weights)) rep(1, n) else d[[weights]]
  rhs1 <- "x1 + x2 + f"
  rhs0 <- "x1"
  o <- if (offset) " + offset(off)" else ""
  f1 <- as.formula(paste(response, "~", rhs1, o))
  f0 <- as.formula(paste(response, "~", rhs0, o))
  ctl <- glm.control(epsilon = 1e-12, maxit = 100)
  m1 <- glm(f1, family = family, data = d, weights = wt, control = ctl)
  m0 <- glm(f0, family = family, data = d, weights = wt, control = ctl)
  disp <- if (fixed) 1 else NULL
  anovas <- lapply(tests, function(test) {
    a <- anova(m0, m1, test = test, dispersion = disp)
    stat <- if (test == "F") a[2, "F"] else a[2, "Deviance"] / (if (fixed) 1 else summary(m1)$dispersion)
    p <- a[2, ncol(a)]
    list(test = test, df = a[2, "Df"], deviance = a[2, "Deviance"], statistic = stat, p = p)
  })
  drops <- lapply(tests, function(test) {
    dr <- if (fixed) drop1(m1, test = test, scale = 1) else drop1(m1, test = test)
    stat_col <- if (test == "F") "F value" else intersect(c("LRT", "scaled dev."), names(dr))
    list(test = test, terms = rownames(dr)[-1], df = dr$Df[-1], deviance = dr$Deviance,
         aic = if ("AIC" %in% names(dr)) dr$AIC else NULL,
         statistic = dr[[stat_col]][-1], p = dr[[ncol(dr)]][-1])
  })
  list(name = name, x = unname(model.matrix(m1)), x0 = unname(model.matrix(m0)),
       y = m1$y, weights = if (is.null(weights)) NULL else d[[weights]],
       offset = if (offset) d$off else NULL,
       deviance = c(m0$deviance, m1$deviance), anova = anovas, drop1 = drops)
}

cases <- list(
  one("poisson_log", "y_pois", poisson(), weights = "w", tests = "Chisq"),
  one("binomial_logit", "y_bin", binomial(), weights = "m", offset = FALSE, tests = "Chisq"),
  one("negbin_log", "y_nb", negative.binomial(2), tests = "Chisq", fixed = TRUE),
  one("quasipoisson_log", "y_pois", quasipoisson(), tests = c("Chisq", "F")),
  one("gaussian_identity", "y_gauss", gaussian(), weights = "w", offset = FALSE,
      tests = c("Chisq", "F")),
  one("gamma_log", "y_gamma", Gamma(link = "log"), tests = c("Chisq", "F"))
)

cat(toJSON(list(r = R.version.string, mass = as.character(packageVersion("MASS")),
                cases = cases),
           digits = NA, auto_unbox = TRUE, null = "null", na = "null"))
