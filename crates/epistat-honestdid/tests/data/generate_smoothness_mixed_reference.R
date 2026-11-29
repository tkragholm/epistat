# The smoothness (Delta SD) reference for targets whose weights have both
# signs, and for conditional sets whose accepted grid points form several runs.
#
# Run from the crate root:  Rscript tests/data/generate_smoothness_mixed_reference.R
#
# Writes honest_did_smoothness_mixed_ref.json in the layout of
# honest_did_smoothness_ref.json, so the same tests read both. For
# BCdata_EventStudy (4 pre and 4 post periods) and LWdata_EventStudy (9 pre
# and 23 post periods) and post-period weights of both signs, it records over
# a grid of M:
#
# - createSensitivityResults(method = "FLCI", Mvec = M) and, for the weights
#   and half-length behind it, findOptimalFLCI at each M;
# - createSensitivityResults(method = "C-F", Mvec = M) for DeltaSD and its
#   sign and monotone variants, with the theta grid each interval is read
#   from and the number of separate runs of accepted grid points, from
#   computeConditionalCS_DeltaSD(B,M) with hybrid_flag = "FLCI", the function
#   createSensitivityResults calls; the script checks the two agree;
# - the identified set of .compute_IDset_DeltaSD at the estimated
#   coefficients, and whether its linear programs were feasible.
#
# At small M most sign-restricted and monotone sets have several runs.

library(HonestDiD)
library(jsonlite)

stopifnot(packageVersion("HonestDiD") == "0.2.8")
cat(R.version.string, "\n")
for (p in c("HonestDiD", "CVXR", "Rglpk", "jsonlite")) {
  cat(p, as.character(packageVersion(p)), "\n")
}

out_path <- "tests/data/honest_did_smoothness_mixed_ref.json"
alpha <- 0.05

identified_set <- function(betahat, num_pre, num_post, l_vec, m) {
  feasible <- TRUE
  id <- withCallingHandlers(
    HonestDiD:::.compute_IDset_DeltaSD(M = m, trueBeta = betahat, l_vec = l_vec,
                                       numPrePeriods = num_pre,
                                       numPostPeriods = num_post),
    warning = function(w) {
      if (grepl("Solver did not find an optimum", conditionMessage(w))) {
        feasible <<- FALSE
        invokeRestart("muffleWarning")
      }
    }
  )
  list(feasible = feasible, lb = as.numeric(id$id.lb), ub = as.numeric(id$id.ub))
}

flci_case <- function(betahat, sigma, num_pre, num_post, l_vec, m) {
  r <- findOptimalFLCI(betahat = betahat, sigma = sigma, M = m,
                       numPrePeriods = num_pre, numPostPeriods = num_post,
                       l_vec = l_vec, alpha = alpha)
  list(lb = as.numeric(r$FLCI[1]), ub = as.numeric(r$FLCI[2]),
       half_length = as.numeric(r$optimalHalfLength),
       optimal_vec = as.numeric(r$optimalVec), status = r$status)
}

conditional_case <- function(betahat, sigma, num_pre, num_post, l_vec, m, delta) {
  args <- list(betahat = betahat, sigma = sigma, numPrePeriods = num_pre,
               numPostPeriods = num_post, l_vec = l_vec, alpha = alpha, M = m,
               hybrid_flag = "FLCI")
  grid <- suppressWarnings(switch(delta,
    DeltaSD = do.call(computeConditionalCS_DeltaSD, args),
    DeltaSDPB = do.call(computeConditionalCS_DeltaSDB,
                        c(args, biasDirection = "positive")),
    DeltaSDNB = do.call(computeConditionalCS_DeltaSDB,
                        c(args, biasDirection = "negative")),
    DeltaSDI = do.call(computeConditionalCS_DeltaSDM,
                       c(args, monotonicityDirection = "increasing")),
    DeltaSDD = do.call(computeConditionalCS_DeltaSDM,
                       c(args, monotonicityDirection = "decreasing"))
  ))
  accepted <- grid$grid[grid$accept == 1]
  runs <- rle(grid$accept)
  list(lb = if (length(accepted)) min(accepted) else NA,
       ub = if (length(accepted)) max(accepted) else NA,
       accepted_runs = sum(runs$values == 1),
       grid_lb = min(grid$grid), grid_ub = max(grid$grid),
       grid_step = diff(grid$grid)[1], grid_points = nrow(grid))
}

delta_args <- list(
  DeltaSD = list(),
  DeltaSDPB = list(biasDirection = "positive"),
  DeltaSDNB = list(biasDirection = "negative"),
  DeltaSDI = list(monotonicityDirection = "increasing"),
  DeltaSDD = list(monotonicityDirection = "decreasing")
)

# createSensitivityResults over the whole grid of M, one row per M.
summary_rows <- function(data, num_pre, num_post, l_vec, m_values, method, delta) {
  args <- c(list(betahat = data$betahat, sigma = data$sigma,
                 numPrePeriods = num_pre, numPostPeriods = num_post,
                 method = method, Mvec = m_values, l_vec = l_vec, alpha = alpha),
            delta_args[[delta]])
  r <- suppressWarnings(do.call(createSensitivityResults, args))
  stopifnot(nrow(r) == length(m_values), all(r$M == m_values))
  r
}

run_dataset <- function(name, data, m_values, flci_targets, conditional_targets,
                        deltas) {
  betahat <- data$betahat
  sigma <- data$sigma
  num_pre <- length(data$prePeriodIndices)
  num_post <- length(data$postPeriodIndices)
  targets <- c(flci_targets,
               conditional_targets[setdiff(names(conditional_targets), names(flci_targets))])
  cases <- list()
  for (target in names(targets)) {
    l_vec <- targets[[target]]
    t0 <- Sys.time()
    flci_rows <- if (target %in% names(flci_targets)) {
      summary_rows(data, num_pre, num_post, l_vec, m_values, "FLCI", "DeltaSD")
    }
    cf_rows <- if (target %in% names(conditional_targets)) {
      lapply(setNames(deltas, deltas), function(delta) {
        summary_rows(data, num_pre, num_post, l_vec, m_values, "C-F", delta)
      })
    }
    for (i in seq_along(m_values)) {
      m <- m_values[i]
      case <- list(target = target, l_vec = l_vec, m = m,
                   identified = identified_set(betahat, num_pre, num_post, l_vec, m))
      if (!is.null(flci_rows)) {
        case$flci <- flci_case(betahat, sigma, num_pre, num_post, l_vec, m)
        stopifnot(identical(flci_rows$lb[i], case$flci$lb),
                  identical(flci_rows$ub[i], case$flci$ub))
      }
      if (!is.null(cf_rows)) {
        case$conditional <- lapply(setNames(deltas, deltas), function(delta) {
          r <- conditional_case(betahat, sigma, num_pre, num_post, l_vec, m, delta)
          stopifnot(identical(cf_rows[[delta]]$lb[i], r$lb),
                    identical(cf_rows[[delta]]$ub[i], r$ub))
          r
        })
      }
      cases[[length(cases) + 1]] <- case
    }
    cat(sprintf("  %s %s: %.1f s\n", name, target,
                as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  }
  list(name = name, betahat = betahat, sigma = sigma, num_pre = num_pre,
       num_post = num_post, cases = cases)
}

data(BCdata_EventStudy)
data(LWdata_EventStudy)

all_deltas <- c("DeltaSD", "DeltaSDPB", "DeltaSDNB", "DeltaSDI", "DeltaSDD")

bc_mixed <- list(
  second_minus_third = c(0, 1, -1, 0),
  first_minus_last = c(1, 0, 0, -1),
  late_minus_early = c(-0.5, -0.5, 0.5, 0.5),
  uneven = c(-0.3, 0.8, -0.2, 0.6),
  alternating = c(1, -1, 1, -1),
  negative_first = c(-1, 0, 0, 0)
)
bc <- run_dataset("BCdata_EventStudy", BCdata_EventStudy,
                  m_values = c(0, 0.02, 0.05, 0.1, 0.2),
                  flci_targets = bc_mixed,
                  conditional_targets = bc_mixed[c("second_minus_third", "uneven")],
                  deltas = all_deltas)

lw_post <- 23
lw_mixed <- list(
  second_minus_first = c(-1, 1, rep(0, lw_post - 2)),
  late_minus_early = c(rep(-1 / 5, 5), rep(0, lw_post - 10), rep(1 / 5, 5))
)
lw <- run_dataset("LWdata_EventStudy", LWdata_EventStudy,
                  m_values = c(0, 0.5, 1.5),
                  flci_targets = lw_mixed,
                  conditional_targets = lw_mixed["second_minus_first"],
                  deltas = "DeltaSD")

write_json(
  list(
    source = "HonestDiD 0.2.8 createSensitivityResults(method = \"FLCI\" and \"C-F\", Mvec), with findOptimalFLCI and computeConditionalCS_DeltaSD(B,M) for the weights and grids",
    r_version = R.version.string,
    alpha = alpha,
    folded_normal_draws = 1e6,
    datasets = list(bc, lw)
  ),
  out_path, digits = NA, auto_unbox = TRUE, pretty = FALSE
)
cat("wrote", out_path, "\n")
