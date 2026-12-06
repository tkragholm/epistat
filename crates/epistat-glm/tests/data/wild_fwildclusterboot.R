# Reference values for epistat_glm::wild from fwildclusterboot::boottest on
# the cases of wild.json, with every Rademacher pattern used (B = 2^G). The
# Webb case is left out: boottest draws Webb weights instead of using every
# pattern.
# Run: Rscript wild_fwildclusterboot.R > wild_fwildclusterboot.json
suppressMessages({
  library(fwildclusterboot)
  library(fixest)
  library(jsonlite)
})

d <- fromJSON("wild.json", simplifyVector = TRUE)
out <- list()
for (i in seq_len(nrow(d$cases))) {
  cs <- d$cases[i, ]
  X <- cs$x[[1]]
  k <- ncol(X)
  intercept <- all(X[, 1] == 1)
  df <- data.frame(y = cs$y[[1]], cl = cs$cluster[[1]])
  df$w <- if (is.null(cs$weights[[1]])) 1 else cs$weights[[1]]
  covariates <- if (intercept) 2:k else 1:k
  for (j in covariates) df[[paste0("x", j)]] <- X[, j]
  fixed <- !is.null(cs$firm[[1]])
  if (fixed) df$firm <- cs$firm[[1]]
  formula <- as.formula(paste("y ~", paste0("x", covariates, collapse = " + "),
                              if (fixed) "| firm" else ""))
  # Singletons stay, as the Rust test keeps them.
  fit <- feols(formula, data = df, weights = ~w, notes = FALSE, fixef.rm = "none")
  names_x <- c(if (intercept) "(Intercept)", paste0("x", covariates))
  G <- length(unique(df$cl))
  variants <- cs$variants[[1]]
  for (v in seq_len(nrow(variants))) {
    variant <- variants[v, ]
    if (variant$weights != "rademacher") next
    a <- variant$a[[1]]
    set.seed(1)
    bt <- suppressWarnings(suppressMessages(boottest(
      fit, param = names_x[a != 0], R = a[a != 0], r = variant$value, B = 2^G,
      clustid = "cl", type = "rademacher", impose_null = variant$impose_null,
      p_val_type = if (variant$tails == "equal") "equal-tailed" else "two-tailed",
      conf_int = FALSE, engine = "R", nthreads = 1)))
    out[[length(out) + 1]] <- list(case = cs$name, variant = v - 1,
      statistic = bt$t_stat, p_value = bt$p_val, statistics = sort(as.vector(bt$t_boot)))
  }
}
cat(toJSON(list(r = R.version.string,
                fwildclusterboot = as.character(packageVersion("fwildclusterboot")),
                fixest = as.character(packageVersion("fixest")), results = out),
           digits = NA, auto_unbox = TRUE))
