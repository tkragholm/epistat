# Reference values for epistat_glm::conditional_poisson: the Poisson model
# with one intercept per family conditioned out, as gnm(eliminate = ) and
# fixest::fepois give it.
# Run: Rscript conditional_poisson.R > conditional_poisson.json
suppressMessages({
  library(gnm)
  library(fixest)
  library(jsonlite)
})
set.seed(20261204)

G <- 300
sizes <- sample(1:4, G, replace = TRUE, prob = c(0.15, 0.4, 0.3, 0.15))
fam <- rep(seq_len(G), sizes)
n <- length(fam)
u <- rep(rnorm(G, 0, 0.7), sizes)
x1 <- rnorm(n)
x2 <- rbinom(n, 1, 0.4)
famx <- rep(rnorm(G), sizes)
t <- runif(n, 0.5, 3)
y <- rpois(n, t * exp(-0.5 + 0.4 * x1 - 0.3 * x2 + 0.2 * famx + u))
w <- sample(1:3, n, replace = TRUE)
d <- data.frame(y, x1, x2, famx, t, fam = factor(fam), w)

run <- function(weights) {
  wv <- if (is.null(weights)) rep(1, n) else weights
  d$wv <- wv
  g <- gnm(y ~ x1 + x2 + offset(log(t)), eliminate = fam, family = poisson,
           data = d, weights = wv, tolerance = 1e-12, iterMax = 200)
  fp <- fepois(y ~ x1 + x2 + famx + offset(log(t)) | fam, data = d, weights = ~wv,
               glm.tol = 1e-12, fixef.tol = 1e-11, notes = FALSE)
  ll_full <- as.numeric(logLik(fp))
  list(weights = weights,
       coef = unname(coef(g)), se_model = unname(sqrt(diag(vcov(g)))),
       fepois_coef = unname(coef(fp)),
       se_iid = unname(se(fp, vcov = "iid")),
       se_cluster = unname(se(fp, vcov = ~fam)),
       nobs = nobs(fp), n_groups = unname(fp$fixef_sizes),
       removed = length(fp$obs_selection$obsRemoved))
}

cat(toJSON(list(r = R.version.string, gnm = as.character(packageVersion("gnm")),
                fixest = as.character(packageVersion("fixest")),
                x = unname(cbind(x1, x2, famx)), y = y, offset = log(t), family = fam,
                cases = list(run(NULL), run(w))),
           digits = NA, auto_unbox = TRUE, null = "null"))
