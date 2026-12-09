# The data of tests/it/drdid_rc_sign.rs and its reference values, from
# DRDID 1.4.1. Run from this folder: Rscript generate_drdid_rc_sign_reference.R
suppressMessages(library(DRDID))
set.seed(20261209)
n <- 200
x1 <- round(rnorm(n), 4)
x2 <- rbinom(n, 1, 0.4)
d <- rbinom(n, 1, plogis(-0.3 + 0.6 * x1 - 0.4 * x2))
post <- rbinom(n, 1, 0.5)
y <- round(1 + 0.8 * x1 + 0.5 * x2 + 0.7 * post + 0.4 * d + 1.2 * d * post +
  0.6 * x1 * post + rnorm(n), 4)
write.csv(data.frame(y, d, post, x1, x2), "drdid_rc_sign.csv", row.names = FALSE, quote = FALSE)
cov <- cbind(1, x1, x2)
cat(sprintf("DRDID %s\n", packageVersion("DRDID")))
r1 <- drdid_rc1(y, post, d, cov)
r <- drdid_rc(y, post, d, cov)
cat(sprintf("drdid_rc1 att %.12f se %.12f\n", r1$ATT, r1$se))
cat(sprintf("drdid_rc  att %.12f se %.12f\n", r$ATT, r$se))
