# Shared log-normal frailty Cox models against coxme::coxme with one random
# intercept, Surv(...) ~ x1 + x2 + (1 | cluster), and against survival::coxph
# with frailty(cluster, distribution = "gaussian") as a second reference for
# the penalised fit.
#
# The data sets are those of frailty.R, read from frailty.json, so this script
# writes no data. Fits at a fixed variance use coxme's vfixed with the inner
# Newton iteration run to eps = 1e-12. "dense" fits set sparse = c(1e9, 0.02),
# so that coxme uses the whole frailty block of the information; "sparse" fits
# keep coxme's default, which for 50 or more clusters, none holding 2% of the
# rows, keeps only the diagonal of that block. For each: the coefficients, the
# covariance of the coefficients (vcov), the random effects (ranef), and the
# log likelihoods: coxme's Integrated and Penalized, and the partial log
# likelihood (Penalized plus the penalty).
#
# Estimates: the variance that maximises coxme's Integrated log likelihood,
# or the restricted criterion below, by optimize() on log variance with the
# fits at fixed variances. coxme's own
# search, BFGS with a relative tolerance of 1e-5, is not precise enough to be
# a reference.
#
# The versions of R and the packages are in the output. Numbers are written
# with 17 significant digits.
# Run: Rscript frailty_lognormal.R > frailty_lognormal.json
suppressMessages({ library(jsonlite); library(survival); library(coxme) })

ref <- fromJSON("frailty.json")
datasets <- lapply(ref$datasets, as.data.frame)

# coxme reads the rule for its sparse form from the control list, which
# overrides its own sparse argument.
tight <- function(sparse) {
  coxme.control(eps = 1e-12, iter.max = 200,
                sparse = if (sparse) c(50, 0.02) else c(1e9, 0.02))
}

# The random effects in the order of the cluster labels; coxme puts the
# levels of its sparse part first.
in_order <- function(fit) {
  b <- ranef(fit)[[1]]
  unname(b[order(as.numeric(names(b)))])
}

formula_for <- function(d, random) {
  lhs <- if (any(d$start > 0)) "Surv(start, time, status)" else "Surv(time, status)"
  rhs <- "x1 + x2"
  if (any(d$stratum != 0)) rhs <- paste(rhs, "+ strata(stratum)")
  if (any(d$offset != 0)) rhs <- paste(rhs, "+ offset(offset)")
  as.formula(paste(lhs, "~", rhs, "+", random))
}

fixed <- function(name, dname, ties, variance, sparse = FALSE) {
  d <- datasets[[dname]]
  fit <- coxme(formula_for(d, "(1 | cluster)"), data = d, ties = ties,
               weights = weight, vfixed = list(cluster = variance),
               control = tight(sparse))
  list(name = name, dataset = dname, ties = ties, sparse = sparse,
       variance = variance,
       coef = unname(fixef(fit)), var = c(unname(as.matrix(vcov(fit)))),
       frail = in_order(fit),
       integrated = unname(fit$loglik["Integrated"]),
       penalised = unname(fit$loglik["Penalized"]),
       partial = unname(fit$loglik["Penalized"] + fit$penalty),
       iter = fit$iter)
}

second <- function(name, dname, ties, variance) {
  d <- datasets[[dname]]
  frail <- sprintf("frailty(cluster, distribution = \"gaussian\", theta = %.17g, sparse = FALSE)",
                   variance)
  fit <- coxph(formula_for(d, frail), data = d, ties = ties, weights = weight,
               control = coxph.control(eps = 1e-12, iter.max = 500))
  p <- 2
  list(name = name, dataset = dname, ties = ties, variance = variance,
       coef = unname(coef(fit))[1:p], var = c(fit$var[1:p, 1:p]),
       frail = unname(coef(fit))[-(1:p)], partial = fit$loglik[2])
}

# The restricted criterion integrates the coefficients out as well: with the
# whole information H = L D L' that coxme factorises (hmat), its log
# determinant replaces that of the frailty block alone,
# Penalized - (q / 2) log(variance) - (1 / 2) sum(log(diag(D))).
criterion <- function(fit, variance, restricted) {
  if (!restricted) return(unname(fit$loglik["Integrated"]))
  q <- length(ranef(fit)[[1]])
  unname(fit$loglik["Penalized"]) - 0.5 * q * log(variance) -
    0.5 * sum(log(diag(fit$hmat)))
}

estimate <- function(name, dname, ties, sparse = FALSE, restricted = FALSE,
                     lower = 1e-3, upper = 10) {
  d <- datasets[[dname]]
  ipl <- function(lv) {
    fit <- coxme(formula_for(d, "(1 | cluster)"), data = d, ties = ties,
                 weights = weight, vfixed = list(cluster = exp(lv)),
                 control = tight(sparse))
    criterion(fit, exp(lv), restricted)
  }
  o <- optimize(function(lv) -ipl(lv), c(log(lower), log(upper)), tol = 1e-9)
  list(name = name, dataset = dname, ties = ties, sparse = sparse,
       restricted = restricted, variance = exp(o$minimum), integrated = -o$objective)
}

fits <- list(
  fixed("kidney efron", "kidney", "efron", 0.5),
  fixed("kidney breslow", "kidney", "breslow", 0.5),
  fixed("sim50 efron dense", "sim50", "efron", 0.6),
  fixed("sim50 breslow dense", "sim50", "breslow", 0.6),
  fixed("sim50_entry efron dense", "sim50_entry", "efron", 0.6),
  fixed("sim50_entry breslow dense", "sim50_entry", "breslow", 0.6),
  fixed("sim50_none breslow small", "sim50_none", "breslow", 1e-4),
  fixed("sim50_none efron small", "sim50_none", "efron", 0.01),
  fixed("sim500 efron dense", "sim500", "efron", 0.4),
  fixed("sim500 breslow sparse", "sim500", "breslow", 0.4, TRUE)
)
seconds <- list(
  second("kidney efron coxph", "kidney", "efron", 0.5),
  second("sim50_entry breslow coxph", "sim50_entry", "breslow", 0.6)
)
estimates <- list(
  estimate("kidney efron estimate", "kidney", "efron"),
  estimate("sim50 breslow estimate", "sim50", "breslow"),
  estimate("sim50_entry efron estimate", "sim50_entry", "efron"),
  estimate("sim500 efron sparse estimate", "sim500", "efron", TRUE),
  estimate("kidney efron restricted", "kidney", "efron", restricted = TRUE),
  estimate("sim50_entry breslow restricted", "sim50_entry", "breslow", restricted = TRUE),
  estimate("sim500 efron sparse restricted", "sim500", "efron", TRUE, restricted = TRUE)
)

out <- list(
  versions = list(r = R.version.string, coxme = as.character(packageVersion("coxme")),
                  bdsmatrix = as.character(packageVersion("bdsmatrix")),
                  survival = as.character(packageVersion("survival")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  fits = fits,
  seconds = seconds,
  estimates = estimates
)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null"))
