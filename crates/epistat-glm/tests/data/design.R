# Reference values for epistat_glm::design: model.matrix() of a numeric
# column, a character factor, an integer set id with a chosen reference
# level and the interaction of the numeric column with the factor, its
# column names and the term label of each column, and drop1() of a Poisson
# fit on it. A second design codes every level of the factor, as in a model
# without an intercept.
# Run: Rscript design.R > design.json
suppressMessages(library(jsonlite))
set.seed(20261210)
n <- 120
age <- round(rnorm(n, 50, 10), 1)
grade <- sample(c("high", "low", "mid"), n, replace = TRUE)
set <- sample(c(7L, 2L, 11L, 5L), n, replace = TRUE)
eta <- -2 + 0.04 * age + 0.3 * (grade == "mid") - 0.2 * (set == 11L)
y <- rpois(n, exp(eta))
d <- data.frame(y, age, grade = factor(grade), set = relevel(factor(set), ref = "5"))
labels <- function(m) {
  a <- attr(m, "assign")
  c("(Intercept)", attr(terms(formula(m_formula)), "term.labels"))[a + 1]
}
m_formula <- y ~ age + grade + set + age:grade
m <- model.matrix(m_formula, d)
fit <- glm(m_formula, family = poisson, data = d, control = glm.control(epsilon = 1e-12, maxit = 100))
dr <- drop1(fit, test = "Chisq")
m0 <- model.matrix(~ 0 + grade, d)
cat(toJSON(list(
  r = R.version.string,
  age = age, grade = grade, set = set, y = y,
  x = unname(m), names = colnames(m), terms = labels(m),
  drop1 = list(terms = rownames(dr)[-1], df = dr$Df[-1], deviance = dr$Deviance,
               aic = dr$AIC, statistic = dr$LRT[-1], p = dr$`Pr(>Chi)`[-1]),
  all_levels = list(x = unname(m0), names = colnames(m0))),
  digits = NA, auto_unbox = TRUE))
