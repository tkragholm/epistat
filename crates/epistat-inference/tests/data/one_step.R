# Reference values for epistat_inference::one_step: the mean of an outcome
# missing at random, from a linear outcome model fitted to the complete
# cases and a logistic model of response, as the augmented inverse
# probability weighted estimator written out, with the standard error of its
# influence function, sd(D) / sqrt(n), and clustered in groups of five by
# the G / (G - 1) rule of sandwich::vcovCL. There is no R function for the
# one-step correction itself.
# Run: Rscript one_step.R > one_step.json
suppressMessages(library(jsonlite))
set.seed(20261205)
n <- 500
x1 <- rnorm(n)
x2 <- rbinom(n, 1, 0.4)
y <- 1 + x1 - 0.5 * x2 + rnorm(n)
r <- rbinom(n, 1, plogis(0.5 + 0.8 * x1 - 0.4 * x2))
outcome <- lm(y ~ x1 + x2, subset = r == 1)
response <- glm(r ~ x1 + x2, family = binomial)
m <- unname(predict(outcome, newdata = data.frame(x1, x2)))
pi <- unname(fitted(response))
y_obs <- ifelse(r == 1, y, 0)
plug_in <- mean(m)
d <- r * (y_obs - m) / pi + m - plug_in
estimate <- plug_in + mean(d)
se <- sd(d) / sqrt(n)
cluster <- rep(seq_len(n / 5), each = 5)
g <- length(unique(cluster))
sums <- tapply(d - mean(d), cluster, sum)
se_cluster <- sqrt(g / (g - 1) * sum(sums^2) / n^2)
cat(toJSON(list(r = R.version.string, y = I(y_obs), observed = I(r), m = I(m), pi = I(pi),
                cluster = I(cluster - 1), plug_in = plug_in, estimate = estimate, se = se,
                se_cluster = se_cluster, complete_case = mean(y[r == 1])),
           auto_unbox = TRUE, digits = I(17)))
