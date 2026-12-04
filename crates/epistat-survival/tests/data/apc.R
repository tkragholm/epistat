# Age-period-cohort models from Epi::apc.fit (Carstensen 2007), for
# epistat_survival::apc. The glm fits inside apc.fit run with epsilon 1e-11,
# the smallest at which every fit converges, so that the reference is
# converged well past the comparison tolerance.
# Cases: Epi::testisDK by single years of age and period under the four
# parametrisations with one shared drift fit (ACP, APC, AdCP, AdPC), with
# and without reference points, drift weights by person-time and by events,
# other knot counts and level; and testisDK in five-year cells from age 15
# to 64, where every cell has events, with the weights Y^2/D.
# Run from the crate directory:
#   Rscript tests/data/apc.R > tests/data/apc.json
suppressMessages({library(Epi); library(jsonlite)})
apc_fit <- Epi::apc.fit
tight_glm <- stats::glm
formals(tight_glm)$control <- list(epsilon = 1e-11, maxit = 100)
environment(apc_fit) <- list2env(list(glm = tight_glm), parent = asNamespace("Epi"))

data(testisDK)
fine <- testisDK
coarse <- subset(testisDK, A >= 15 & A < 65)
coarse <- aggregate(cbind(D, Y) ~ I(floor(A / 5) * 5 + 2.5) + I(floor((P - 1943) / 5) * 5 + 1945.5),
                    data = coarse, FUN = sum)
names(coarse) <- c("A", "P", "D", "Y")
stopifnot(all(coarse$D > 0))

run <- function(data, name, parm, dr, npar, alpha, ref.p = NULL, ref.c = NULL) {
  args <- list(data = data, parm = parm, dr.extr = dr, npar = npar, alpha = alpha,
               print.AOV = FALSE)
  if (!is.null(ref.p)) args$ref.p <- ref.p
  if (!is.null(ref.c)) args$ref.c <- ref.c
  f <- suppressMessages(capture.output(r <- do.call(apc_fit, args)))
  curve <- function(m) list(at = unname(m[, 1]), estimate = unname(m[, 2]),
                            lower = unname(m[, 3]), upper = unname(m[, 4]))
  aov <- r$Anova
  list(data = name, parm = parm, dr = dr, npar = unname(npar), level = 1 - alpha,
       ref_p = ref.p, ref_c = ref.c,
       age = curve(r$Age), per = curve(r$Per), coh = curve(r$Coh),
       drift = unname(r$Drift),
       ref = unname(r$Ref),
       knots = list(age = unname(r$Knots$Age), per = unname(r$Knots$Per),
                    coh = unname(r$Knots$Coh)),
       model_df = unname(as.numeric(aov[, "Mod. df."])),
       model_deviance = unname(as.numeric(aov[, "Mod. dev."])),
       test_df = unname(as.numeric(aov[, "Test df."])),
       test_deviance = unname(as.numeric(aov[, "Test dev."])),
       test_p = unname(as.numeric(aov[, "Pr(>Chi)"])))
}
cases <- list(
  run(fine, "fine", "ACP", "Y", c(A = 5, P = 5, C = 5), 0.05),
  run(fine, "fine", "APC", "D", c(A = 6, P = 4, C = 5), 0.05, ref.p = 1970, ref.c = 1940),
  run(fine, "fine", "AdCP", "Y", c(A = 4, P = 4, C = 4), 0.1, ref.c = 1950),
  run(fine, "fine", "AdPC", "Y", c(A = 5, P = 3, C = 6), 0.05, ref.p = 1980),
  run(coarse, "coarse", "ACP", "R", c(A = 4, P = 4, C = 4), 0.05)
)
cat(toJSON(list(
  r_version = R.version.string, epi_version = as.character(packageVersion("Epi")),
  data = list(fine = as.list(fine), coarse = as.list(coarse)),
  cases = cases
), digits = NA, auto_unbox = TRUE, na = "null", null = "null"))
