# Fits the CFA of one factor model (M3, M4 or M4.1) to one training fold and writes its parameters.
#
#   Rscript fit_cfa.R --model M4.1 --data fold.csv --out params.json [--lavpredict TRUE]
#
# --lavpredict TRUE also writes lavaan's own regression Factor scores, used only to verify the
# Python scoring formula (ML_bridge_v1).

BRIDGE_DIR <- dirname(normalizePath(sub(pattern = "^--file=", replacement = "",
                                        x = grep(pattern = "^--file=", x = commandArgs(trailingOnly = FALSE), value = TRUE))))
source(file.path(BRIDGE_DIR, "bridge_utils.R"))
suppressPackageStartupMessages(expr = library(lavaan))

main <- function() {
  args <- parse_args()
  spec <- read_spec(model = args$model, bridge_dir = BRIDGE_DIR)
  x    <- read_data(path = args$data, spec = spec)

  fit <- fit_cfa_core(x = x, spec = spec)
  par <- cfa_parameters(fit = fit)
  std <- lavaan::standardizedSolution(object = fit)
  std_loadings <- std$est.std[std$op == "=~"]

  result <- c(
    list(status = "ok", method = "CFA", model = spec$name, n = nrow(x = x),
         indicators = spec$indicators, factors = spec$factors),
    par,
    list(loglik = unname(lavaan::fitMeasures(object = fit, fit.measures = "logl")),
         converged = lavaan::lavInspect(object = fit, what = "converged"),
         admissible = max(abs(x = std_loadings)) <= 1 && min(par$theta) > 0 &&
                      min(eigen(x = par$psi, symmetric = TRUE, only.values = TRUE)$values) > 0,
         std_loadings = I(std_loadings),
         versions = software_versions())
  )
  if (isTRUE(x = as.logical(x = args$lavpredict))) {
    result$lavpredict_scores <- unclass(x = lavaan::lavPredict(object = fit, method = "regression"))
  }
  write_result(result = result, path = args$out)
}

run_safely(main = main)
