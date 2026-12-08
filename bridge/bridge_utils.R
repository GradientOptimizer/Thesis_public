# Shared helpers for fit_cfa.R and fit_fmm.R (sourced by both).
#
# Contract with Python (bridge/latent_features.py):
#   Rscript fit_xxx.R --model M4.1 --data <csv> --out <json> [--seed 2026] [--workers 11]
#   The CSV holds one training fold: the model's indicators, already log-transformed and
#   standardized by the Python transformer (standardize = True, the fold's own means and SDs; the
#   equal-loading constraints assume a common standardized scale), complete cases only.
#   The outcome y is never written to it.
#   The JSON holds the fitted parameters; on failure it holds status = "error" and R exits 1.

suppressPackageStartupMessages(expr = library(jsonlite))

# Command-line arguments as a named list: --model M3 --data a.csv -> list(model = "M3", data = "a.csv").
parse_args <- function() {
  a <- commandArgs(trailingOnly = TRUE)
  if (length(x = a) %% 2 != 0) stop("arguments must come in --name value pairs")
  keys <- sub(pattern = "^--", replacement = "", x = a[c(TRUE, FALSE)])
  stats::setNames(object = as.list(x = a[c(FALSE, TRUE)]), nm = keys)
}

# The model's entry of model_specs.json, plus the shared FMM settings.
read_spec <- function(model, bridge_dir) {
  specs <- jsonlite::fromJSON(txt = file.path(bridge_dir, "model_specs.json"), simplifyVector = TRUE)
  if (is.null(x = specs$models[[model]])) {
    stop("unknown model '", model, "'; known: ", paste(names(x = specs$models), collapse = ", "))
  }
  spec <- specs$models[[model]]
  spec$name <- model
  spec$fmm <- specs$fmm
  spec
}

# The training fold as a numeric matrix with the model's indicators, in the spec's order.
read_data <- function(path, spec) {
  d <- utils::read.csv(file = path, check.names = FALSE)
  missing_cols <- setdiff(x = spec$indicators, y = names(x = d))
  if (length(x = missing_cols) > 0) stop("data lack indicators: ", paste(missing_cols, collapse = ", "))
  x <- as.matrix(x = d[spec$indicators])
  if (anyNA(x = x)) stop("data contain missing values; delete incomplete patients before calling R")
  x
}

# lavaan syntax: indicators sharing a loading label share a lavaan label (equal loadings).
cfa_syntax <- function(spec) {
  lab <- paste0("l", match(x = spec$loading, table = unique(x = spec$loading)))
  lines <- vapply(X = seq_along(along.with = spec$factors), FUN.VALUE = character(1), FUN = function(j) {
    i <- which(x = spec$owner == j)
    paste(spec$factors[j], "=~", paste(paste0(lab[i], "*", spec$indicators[i]), collapse = " + "))
  })
  paste(lines, collapse = "\n")
}

# The CFA (maximum likelihood, factor variances fixed at 1), as in the CFA notebooks.
fit_cfa_core <- function(x, spec) {
  fit <- lavaan::cfa(model = cfa_syntax(spec = spec), data = as.data.frame(x = x), estimator = "ML",
                     std.lv = TRUE, meanstructure = TRUE)
  if (!identical(x = lavaan::lavNames(object = fit, type = "ov"), y = spec$indicators) ||
      !identical(x = lavaan::lavNames(object = fit, type = "lv"), y = spec$factors)) {
    stop("lavaan ordered the indicators or factors differently from the spec")
  }
  fit
}

# CFA parameters in the bridge's format; lambda has one column per factor.
cfa_parameters <- function(fit) {
  est <- lavaan::lavInspect(object = fit, what = "est")
  list(lambda = unclass(x = est$lambda), nu = as.vector(x = est$nu),
       theta = diag(x = est$theta), psi = unclass(x = est$psi))
}

software_versions <- function() {
  pk <- c("lavaan", "OpenMx", "jsonlite")
  v <- vapply(X = pk, FUN.VALUE = character(1), FUN = function(p) {
    if (requireNamespace(package = p, quietly = TRUE)) as.character(utils::packageVersion(pkg = p)) else NA_character_
  })
  c(list(R = paste(R.version$major, R.version$minor, sep = ".")), as.list(x = v))
}

write_result <- function(result, path) {
  writeLines(text = jsonlite::toJSON(x = result, digits = NA, auto_unbox = TRUE, matrix = "rowmajor",
                                     null = "null", na = "null"),
             con = path)
}

# Runs main(); on any error writes {status: "error", message} and exits with status 1.
run_safely <- function(main) {
  tryCatch(expr = main(), error = function(e) {
    args <- tryCatch(expr = parse_args(), error = function(e2) list())
    if (!is.null(x = args$out)) write_result(result = list(status = "error", message = conditionMessage(e)), path = args$out)
    message("ERROR: ", conditionMessage(e))
    quit(save = "no", status = 1)
  })
}
