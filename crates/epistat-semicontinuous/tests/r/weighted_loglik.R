# The data of tests/it/weighted_loglik.rs: a semicontinuous outcome on one
# covariate with weights 1, 2, 3. Run from tests/:
# Rscript r/weighted_loglik.R
set.seed(4)
n <- 200
x <- round(rnorm(n), 3)
pos <- rbinom(n, 1, plogis(0.5 + 0.8 * x))
y <- ifelse(pos == 1, round(rgamma(n, shape = 2, scale = exp(1 + 0.4 * x) / 2), 3), 0)
w <- rep(c(1, 2, 3), length.out = n)
write.csv(data.frame(y, x, w), "reference/weighted_loglik.csv", row.names = FALSE)
# A weighted glm's logLik is that of the rows repeated w times.
rep_i <- rep(seq_len(n), w)
b_w <- glm(I(y > 0) ~ x, family = binomial, weights = w)
b_r <- glm(I(y > 0) ~ x, family = binomial, data = data.frame(y = y[rep_i], x = x[rep_i]))
stopifnot(all.equal(as.numeric(logLik(b_w)), as.numeric(logLik(b_r))))
