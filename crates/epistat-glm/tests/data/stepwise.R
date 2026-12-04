# Reference values for epistat_glm::stepwise: add1(fit, scope, test = ...),
# step() backward, forward and
# both ways by AIC and by BIC (k = log(n)) with terms forced in, with an
# interaction that step() keeps or adds only with its main effects, and
# backward elimination by p-value written as the loop of drop1 calls it is
# in R, for a logistic, a weighted Gaussian and a Poisson model with offset.
# Run: Rscript stepwise.R > stepwise.json
suppressMessages(library(jsonlite))
set.seed(20261207)
n <- 300
d <- data.frame(x1 = rnorm(n), x2 = rnorm(n), x3 = rnorm(n), x4 = rbinom(n, 1, 0.4),
                f = factor(sample(c("a", "b", "c"), n, replace = TRUE)))
d$off <- log(runif(n, 0.5, 2))
# Positive weights: R counts rows of weight 0 in the Gaussian likelihood of
# drop1 and in its AIC, which is infinite with them, where epistat does not.
d$w <- sample(c(1, 2, 3), n, replace = TRUE, prob = c(0.6, 0.25, 0.15))
eta <- -0.3 + 0.7 * d$x1 + 0.35 * d$x2 + 0.3 * d$x1 * d$x2 + 0.25 * (d$f == "b")
d$y_bin <- rbinom(n, 1, plogis(eta))
d$y_gauss <- 1 + 0.6 * d$x1 + 0.25 * d$x3 - 0.4 * d$x4 + rnorm(n)
d$y_pois <- rpois(n, exp(d$off + 0.2 + 0.3 * d$x1 + 0.2 * d$x1 * d$x2 - 0.2 * d$x4))

ctl <- glm.control(epsilon = 1e-12, maxit = 100)
upper <- ~ x1 + x2 + x3 + x4 + f + x1:x2

design <- function(resp) {
  mf <- model.frame(update(upper, paste(resp, "~ .")), d)
  X <- model.matrix(update(upper, paste(resp, "~ .")), mf)
  labels <- c("(Intercept)", attr(terms(upper), "term.labels"))[attr(X, "assign") + 1]
  list(x = unname(X), names = colnames(X), terms = labels)
}

path <- function(fit) {
  a <- fit$anova
  list(step = I(trimws(as.character(a$Step))), df = I(a$Df), deviance = I(a$Deviance),
       resid_df = I(a$`Resid. Df`), resid_dev = I(a$`Resid. Dev`), aic = I(a$AIC),
       terms = I(attr(terms(fit), "term.labels")), coef = as.list(coef(fit)))
}

table <- function(t) {
  stat_col <- intersect(c("LRT", "scaled dev.", "F value"), names(t))
  list(terms = I(rownames(t)[-1]), df = I(t$Df[-1]), deviance = I(t$Deviance),
       aic = I(t$AIC), statistic = I(t[[stat_col]][-1]), p = I(t[[ncol(t)]][-1]))
}

# Backward elimination by p-value: drop the term of largest p-value while it
# exceeds alpha, among the terms drop1 may drop.
eliminate <- function(fit, test, alpha, lower = ~ 1) {
  dropped <- character()
  repeat {
    scope <- drop.scope(fit, lower)
    if (!length(scope)) break
    t <- drop1(fit, scope, test = test)
    p <- t[[ncol(t)]][-1]
    if (max(p) <= alpha) break
    worst <- rownames(t)[-1][which.max(p)]
    dropped <- c(dropped, worst)
    fit <- update(fit, paste("~ . -", worst))
  }
  list(dropped = I(dropped), terms = I(attr(terms(fit), "term.labels")),
       deviance = deviance(fit))
}

# step() and update() refit by evaluating the call again in the caller's
# frame, so the family and the weights are global.
one <- function(name, resp, family, weights = NULL, offset = FALSE, tests) {
  d$wt <<- if (is.null(weights)) rep(1, n) else d[[weights]]
  fam <<- family
  o <- if (offset) " + offset(off)" else ""
  full_f <- as.formula(paste(resp, "~ x1 + x2 + x3 + x4 + f + x1:x2", o))
  null_f <- as.formula(paste(resp, "~ 1", o))
  small_f <- as.formula(paste(resp, "~ x1 + x4", o))
  full <- glm(full_f, family = fam, data = d, weights = wt, control = ctl)
  small <- glm(small_f, family = fam, data = d, weights = wt, control = ctl)
  null <- glm(null_f, family = fam, data = d, weights = wt, control = ctl)
  nn <- sum(d$wt > 0)
  add_tables <- lapply(tests, function(test) {
    c(list(test = test), table(add1(small, upper, test = test)))
  })
  steps <- list(
    c(list(direction = "backward", k = 2, lower = I(character()), start = "full"),
      path(step(full, direction = "backward", trace = 0))),
    c(list(direction = "forward", k = 2, lower = I(character()), start = "null"),
      path(step(null, scope = list(lower = ~ 1, upper = upper), direction = "forward", trace = 0))),
    c(list(direction = "both", k = 2, lower = I("x4"), start = "full"),
      path(step(full, scope = list(lower = ~ x4, upper = upper), direction = "both", trace = 0))),
    c(list(direction = "both", k = log(nn), lower = I(character()), start = "full"),
      path(step(full, scope = list(lower = ~ 1, upper = upper), direction = "both", k = log(nn),
                trace = 0))),
    c(list(direction = "both", k = 2, lower = I(character()), start = "small"),
      path(step(small, scope = list(lower = ~ 1, upper = upper), direction = "both", trace = 0)))
  )
  elim <- lapply(tests, function(test) {
    c(list(test = test, alpha = 0.1), eliminate(full, test, 0.1))
  })
  c(design(resp), list(name = name, y = d[[resp]],
    weights = if (is.null(weights)) NULL else d[[weights]],
    offset = if (offset) d$off else NULL, add1 = add_tables,
    step = steps, eliminate = elim))
}

cases <- list(
  one("binomial_logit", "y_bin", binomial(), tests = "Chisq"),
  one("gaussian_identity", "y_gauss", gaussian(), weights = "w", tests = c("Chisq", "F")),
  one("poisson_log", "y_pois", poisson(), offset = TRUE, tests = "Chisq")
)

cat(toJSON(list(r = R.version.string, cases = cases),
           digits = NA, auto_unbox = TRUE, null = "null", na = "null"))
