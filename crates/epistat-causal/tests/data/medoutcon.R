# Efficient one-step and TML estimators of interventional and natural
# direct and indirect effects, from the R package medoutcon (Diaz, Hejazi,
# Rudolph and van der Laan 2021), pinned to a GitHub commit:
#
#   remotes::install_github("tlverse/sl3@0e8f2365bcbe54010b8120c04a7a2dcfc8119227")
#   remotes::install_github("nhejazi/medoutcon@307b576790e52c70d05fef8af00e9a88a2147e06")
#
# Every nuisance learner is sl3's Lrnr_glm, a main-terms glm, logistic for a
# variable of 0 and 1 and linear otherwise. medoutcon draws its folds with
# origami::make_folds; here that function is replaced by one that returns
# the folds of the vector `fold`, so that the crate runs on the same folds.
# The propensity bounds are medoutcon's default, [0.005, 0.995].
#
# For each scenario and estimator, medoutcon is called once per contrast
# (a', a*) in 11, 10, 01, 00 for the mean E[Y(a', G(a*))], and the
# variances of the means and of the effects pnde = 10 - 00, tnie = 11 - 10,
# tnde = 11 - 01, pnie = 01 - 00 and te = 11 - 00 are var() of the
# influence functions over n (the n - 1 divisor). The largest condition
# number of the information matrices of the glm fits of every fold is
# written for the tolerance, with the smallest probability 1 - q of the
# all-ones intercept model medoutcon fits for the natural effects.
#
# The versions are in the file. Numbers are written with 17 digits.
# Run: Rscript medoutcon.R > medoutcon.json
suppressMessages({
  library(jsonlite)
  library(medoutcon)
  library(sl3)
})
stopifnot(packageDescription("medoutcon")$RemoteSha ==
            "307b576790e52c70d05fef8af00e9a88a2147e06",
          packageDescription("sl3")$RemoteSha == "0e8f2365bcbe54010b8120c04a7a2dcfc8119227")
set.seed(20261205)
n <- 400
w1 <- round(rnorm(n), 3)
w2 <- rbinom(n, 1, 0.5)
a <- rbinom(n, 1, plogis(-0.2 + 0.5 * w1 - 0.4 * w2))
z <- rbinom(n, 1, plogis(-0.3 + 0.9 * a + 0.4 * w1))
m1 <- round(0.5 * a + 0.6 * z + 0.3 * w1 - 0.2 * w2 + rnorm(n), 4)
m2 <- rbinom(n, 1, plogis(-0.2 + 0.7 * a + 0.5 * z + 0.3 * w2))
yc <- round(0.5 + 0.4 * a + 0.7 * m1 + 0.3 * a * m1 + 0.6 * z + 0.5 * w1 + rnorm(n), 4)
yb <- rbinom(n, 1, plogis(-1 + 0.4 * a + 0.5 * m1 + 0.4 * m2 + 0.5 * z + 0.4 * w1))
mn <- round(0.5 * a + 0.3 * w1 - 0.2 * w2 + rnorm(n), 4)
yn <- round(0.5 + 0.4 * a + 0.7 * mn + 0.3 * a * mn + 0.5 * w1 + rnorm(n), 4)
fold <- sample(rep(1:5, length.out = n))
W <- data.frame(w1 = w1, w2 = w2)

given <- lapply(1:5, function(v) origami::make_fold(v, which(fold != v), which(fold == v)))
utils::assignInNamespace("make_folds", function(...) given, "origami")

# fit_nuisance_v takes the predictions of b at z = 0 and z = 1 in the
# pseudo-outcome sum_z b(a', z, M, W) q(z | a', W) from a loop over the
# values of Z. Here the loop runs over sort(unique(train_data$Z)), so b(a', 0)
# pairs with q(0 | a', W) and b(a', 1) with q(1 | a', W), as in the
# estimator compared with.
patched <- medoutcon:::fit_nuisance_v
lines <- deparse(body(patched))
stopifnot(length(grep("unique(train_data$Z)", lines, fixed = TRUE)) == 3)
lines <- gsub("unique(train_data$Z)", "sort(unique(train_data$Z))", lines, fixed = TRUE)
body(patched) <- parse(text = paste(lines, collapse = "\n"))[[1]]
utils::assignInNamespace("fit_nuisance_v", patched, "medoutcon")

# The fluctuations of the targeted estimator are glm2 fits at glm.control's
# tolerance of 1e-8 on the deviance; here they run on to 1e-14, so that they
# solve their score equations as the crate's roots do.
invisible(trace(glm2::glm2, quote(control <- list(epsilon = 1e-14, maxit = 100)),
                       at = 1, print = FALSE, where = asNamespace("glm2")))

glm_learner <- Lrnr_glm$new()
bounds <- c(0.005, 0.995)
contrasts <- list(c(1, 1), c(1, 0), c(0, 1), c(0, 0))

# The condition number of the weighted information matrix of a glm fit.
kappa_of <- function(X, y, binary) {
  f <- suppressWarnings(glm.fit(cbind(1, X), y, family = if (binary) binomial() else gaussian()))
  v <- if (binary) f$fitted.values * (1 - f$fitted.values) else rep(1, length(y))
  kappa(crossprod(cbind(1, X) * sqrt(v)), exact = TRUE)
}

scenario <- function(name, M, Z, Y) {
  M <- as.matrix(M)
  binary_y <- all(Y %in% c(0, 1))
  ys <- (Y - min(Y)) / (max(Y) - min(Y))
  X <- as.matrix(W)
  kap <- 0
  for (v in 1:5) {
    tr <- fold != v
    designs <- list(list(X[tr, ], a[tr], TRUE), list(cbind(M, X)[tr, ], a[tr], TRUE),
                    list(cbind(M, if (!is.null(Z)) Z, a, X)[tr, ], ys[tr], binary_y))
    if (!is.null(Z)) {
      designs <- c(designs, list(list(cbind(a, X)[tr, ], Z[tr], TRUE),
                                 list(cbind(a, M, X)[tr, ], Z[tr], TRUE),
                                 list(cbind(Z, a, X)[tr, ], ys[tr], FALSE)))
    }
    for (d in designs) kap <- max(kap, kappa_of(d[[1]], d[[2]], d[[3]]))
  }
  one <- if (is.null(Z)) {
    f <- suppressWarnings(glm.fit(cbind(1, a, X), rep(1, n), family = binomial()))
    min(f$fitted.values)
  } else 1
  run <- function(estimator) {
    fits <- lapply(contrasts, function(k) {
      suppressWarnings(suppressMessages(medoutcon(
        W = W, A = a, Z = Z, M = M, Y = Y, contrast = k,
        g_learners = glm_learner, h_learners = glm_learner, b_learners = glm_learner,
        q_learners = glm_learner, r_learners = glm_learner, u_learners = glm_learner,
        v_learners = glm_learner, estimator = estimator,
        estimator_args = list(cv_folds = 5L, max_iter = 10L, tiltmod_tol = 2),
        g_bounds = bounds)))
    })
    theta <- sapply(fits, `[[`, "theta")
    eif <- sapply(fits, `[[`, "eif")
    L <- rbind(diag(4), c(0, 1, 0, -1), c(1, -1, 0, 0), c(1, 0, -1, 0), c(0, 0, 1, -1),
               c(1, 0, 0, -1))
    combined <- eif %*% t(L)
    list(estimator = estimator, est = unname(drop(L %*% theta)),
         var = unname(apply(combined, 2, var) / n),
         iterations = if (estimator == "tmle") sapply(fits, `[[`, "n_iter") else NULL)
  }
  list(name = name, m = unname(M), z = Z, y = Y, kappa = kap, one = one,
       fits = list(run("onestep"), run("tmle")))
}

scenarios <- list(
  scenario("interventional, continuous outcome", m1, z, yc),
  scenario("interventional, binary outcome, two mediators", cbind(m1, m2), z, yb),
  scenario("natural, continuous outcome", mn, NULL, yn))

out <- list(
  versions = list(r = R.version.string,
                  medoutcon = packageDescription("medoutcon")$RemoteSha,
                  sl3 = packageDescription("sl3")$RemoteSha,
                  origami = as.character(packageVersion("origami")),
                  glm2 = as.character(packageVersion("glm2")),
                  jsonlite = as.character(packageVersion("jsonlite"))),
  w1 = w1, w2 = w2, a = a, fold = fold - 1, scenarios = scenarios)
cat(toJSON(out, digits = I(17), auto_unbox = TRUE, null = "null", na = "null",
           matrix = "rowmajor"))
