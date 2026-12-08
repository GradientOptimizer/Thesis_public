# Fits the 2-class factor mixture model (FMM-2 / SP-FA) of one factor model (M3, M4 or M4.1) to one
# training fold and writes its parameters.
#
#   Rscript fit_fmm.R --model M4.1 --data fold.csv --out params.json [--seed 2026] [--workers 11]
#
# Model and search are those of FMM_R_2fv1 / FMM_R_M41_M42 (code taken from their cells fmm-spec and
# fmm-starts): strict invariance; class 1 is the reference (factor means 0, variances 1); classes 2..K
# have free factor means and covariances (Cholesky). Starting values for the shared measurement part
# come from the fold's own CFA; the class part is drawn at random, all draws made before fitting.
#
# Fallback rule (agreed for cross-validation):
#   1. K = 2 from n_starts random starts.
#   2. At least one admissible start -> the best admissible solution (replication counts are reported,
#      not enforced).
#   3. No admissible start -> a second round of n_starts starts with a new seed.
#   4. Still none -> K = 1 (the CFA itself).
# Output canonical form: class 1 = the wider class, with factor means 0 and variances 1; class 2 = the
# narrower class (the orientation of the FMM notebooks). This only re-expresses the same distribution.

BRIDGE_DIR <- dirname(normalizePath(sub(pattern = "^--file=", replacement = "",
                                        x = grep(pattern = "^--file=", x = commandArgs(trailingOnly = FALSE), value = TRUE))))
source(file.path(BRIDGE_DIR, "bridge_utils.R"))
suppressPackageStartupMessages(expr = {
  library(lavaan)
  library(OpenMx)
  library(parallel)
  library(mvtnorm)
})
mxOption(key = "Number of Threads", value = 1)

# ---------------------------------------------------------------- model (from fmm-spec)
build_class <- function(k, indicators, factors, owner, loading, start) {
  p <- length(x = indicators); f <- length(x = factors)
  load_free  <- matrix(data = FALSE, nrow = p, ncol = f); load_free[cbind(1:p, owner)] <- TRUE
  load_label <- matrix(data = NA_character_, nrow = p, ncol = f)
  load_label[cbind(1:p, owner)] <- loading      # a shared label makes loadings equal
  load_value <- matrix(data = 0, nrow = p, ncol = f); load_value[cbind(1:p, owner)] <- start$lambda

  parts <- list(
    mxMatrix(type = "Full", nrow = p, ncol = f, free = load_free, values = load_value,
             labels = load_label, name = "L"),
    mxMatrix(type = "Diag", nrow = p, ncol = p, free = TRUE, values = start$theta,
             labels = paste0("th_", indicators), lbound = 1e-4, name = "Th"),
    mxMatrix(type = "Full", nrow = 1, ncol = p, free = TRUE, values = start$nu,
             labels = paste0("nu_", indicators), name = "nu"),
    mxMatrix(type = "Full", nrow = 1, ncol = f, free = k > 1,
             values = if (k > 1) start$alpha[k, ] else 0,
             labels = paste0("a", k, "_", factors), name = "al"))
  if (k == 1) {
    psi_free <- matrix(data = TRUE, nrow = f, ncol = f); diag(x = psi_free) <- FALSE
    psi_label <- outer(X = factors, Y = factors, FUN = function(a, b) paste0("r1_", pmin(a, b), "_", pmax(a, b)))
    psi_value <- start$phi; diag(x = psi_value) <- 1
    parts <- c(parts, list(mxMatrix(type = "Symm", nrow = f, ncol = f, free = psi_free, values = psi_value,
                                    labels = psi_label, lbound = -0.99, ubound = 0.99, name = "Psi")))
  } else {
    chol_label <- outer(X = factors, Y = factors, FUN = function(a, b) paste0("c", k, "_", a, "_", b))
    chol_label[upper.tri(x = chol_label)] <- NA
    parts <- c(parts, list(
      mxMatrix(type = "Lower", nrow = f, ncol = f, free = TRUE, values = start$chol[[k]],
               labels = chol_label, name = "Ch"),
      mxAlgebra(expression = Ch %*% t(Ch), name = "Psi")))
  }
  mxModel(paste0("class", k), parts,
          mxAlgebra(expression = L %*% Psi %*% t(L) + Th, name = "cov"),
          mxAlgebra(expression = nu + al %*% t(L), name = "mean"),
          mxExpectationNormal(covariance = "cov", means = "mean", dimnames = indicators),
          mxFitFunctionML(vector = TRUE))
}

build_fmm <- function(x, spec, K, start) {
  classes <- lapply(X = seq_len(length.out = K), FUN = build_class,
                    indicators = spec$indicators, factors = spec$factors, owner = spec$owner,
                    loading = spec$loading, start = start)
  mxModel("fmm", classes, mxData(observed = x, type = "raw"),
          mxMatrix(type = "Full", nrow = K, ncol = 1, free = c(FALSE, rep(x = TRUE, times = K - 1)),
                   values = c(0, start$w), labels = paste0("w", 1:K), name = "w"),
          mxExpectationMixture(components = paste0("class", 1:K), weights = "w", scale = "softmax"),
          mxFitFunctionML())
}

# ---------------------------------------------------------------- search (from fmm-starts)
random_start <- function(base, f, K) {
  start <- base
  start$alpha <- rbind(0, matrix(data = rnorm(n = (K - 1) * f), nrow = K - 1, ncol = f))
  start$chol  <- c(list(NULL), lapply(X = 2:K, FUN = function(k) diag(x = runif(n = f, min = 0.3, max = 1.2), nrow = f)))
  start$w     <- rnorm(n = K - 1, mean = 0, sd = 0.5)
  start
}

extract <- function(fit, K) {
  ev <- function(name) mxEvalByName(name = name, model = fit, compute = TRUE)
  prefix <- paste0("class", 1:K, ".")
  e <- exp(x = as.vector(x = ev("w")))
  list(K = K, loglik = -fit$output$fit / 2, status = fit$output$status$code, w = e / sum(e),
       alpha = lapply(X = prefix, FUN = function(pf) as.vector(x = ev(paste0(pf, "al")))),
       psi = lapply(X = prefix, FUN = function(pf) ev(paste0(pf, "Psi"))),
       lambda = ev(paste0(prefix[1], "L")), theta = diag(x = ev(paste0(prefix[1], "Th"))),
       nu = as.vector(x = ev(paste0(prefix[1], "nu"))))
}

is_admissible <- function(par, lim) {
  par$status %in% c(0, 1) &&
    min(sapply(X = par$psi, FUN = function(s) min(eigen(x = s, symmetric = TRUE, only.values = TRUE)$values))) > lim$psi_min_eigen &&
    min(par$theta) > lim$theta_min
}

fit_one <- function(job) {
  fit <- tryCatch(expr = suppressWarnings(expr = mxRun(model = build_fmm(x = X_FIT, spec = SPEC, K = job$K, start = job$start),
                                                        silent = TRUE, suppressWarnings = TRUE)),
                  error = function(e) NULL)
  if (is.null(x = fit)) return(NULL)
  tryCatch(expr = extract(fit = fit, K = job$K), error = function(e) NULL)
}

# One round of random starts; returns every result plus which ones are admissible.
run_round <- function(seed, n_starts, K, base, cluster) {
  set.seed(seed = seed)
  jobs <- lapply(X = seq_len(length.out = n_starts), FUN = function(s) list(K = K, start = random_start(base = base, f = length(x = SPEC$factors), K = K)))
  res <- if (is.null(x = cluster)) lapply(X = jobs, FUN = fit_one) else parallel::parLapplyLB(cl = cluster, X = jobs, fun = fit_one)
  ll  <- sapply(X = res, FUN = function(r) if (is.null(x = r)) NA else r$loglik)
  adm <- sapply(X = res, FUN = function(r) !is.null(x = r) && is_admissible(par = r, lim = SPEC$fmm))
  list(res = res, ll = ll, adm = adm)
}

# ---------------------------------------------------------------- canonical form
# Class 1 = the wider class (larger sum of log factor variances, a criterion that does not depend on
# the factor scale), re-expressed so that its factor means are 0 and its variances 1.
canonicalise <- function(par) {
  K <- par$K
  if (K > 1) {
    width <- sapply(X = par$psi, FUN = function(p) sum(log(x = diag(x = p))))
    ord <- order(width, decreasing = TRUE)
    par$w <- par$w[ord]; par$alpha <- par$alpha[ord]; par$psi <- par$psi[ord]
  }
  a <- par$alpha[[1]]
  d <- sqrt(x = diag(x = par$psi[[1]]))
  D_inv <- diag(x = 1 / d, nrow = length(x = d))
  par$nu     <- as.vector(x = par$nu + par$lambda %*% a)
  par$lambda <- par$lambda %*% diag(x = d, nrow = length(x = d))
  par$alpha  <- lapply(X = par$alpha, FUN = function(al) as.vector(x = D_inv %*% (al - a)))
  par$psi    <- lapply(X = par$psi, FUN = function(p) D_inv %*% p %*% D_inv)
  par
}

mixture_posteriors <- function(x, par) {
  logd <- sapply(X = seq_len(length.out = par$K), FUN = function(k) {
    mu <- as.vector(x = par$nu + par$lambda %*% par$alpha[[k]])
    sigma <- par$lambda %*% par$psi[[k]] %*% t(x = par$lambda) + diag(x = par$theta, nrow = length(x = par$theta))
    log(x = par$w[k]) + mvtnorm::dmvnorm(x = x, mean = mu, sigma = sigma, log = TRUE)
  })
  logd <- matrix(data = logd, nrow = nrow(x = x))
  top  <- apply(X = logd, MARGIN = 1, FUN = max)
  dens <- exp(x = logd - top)
  list(z = dens / rowSums(x = dens), loglik = sum(top + log(x = rowSums(x = dens))))
}

# ---------------------------------------------------------------- main
main <- function() {
  args <- parse_args()
  SPEC  <<- read_spec(model = args$model, bridge_dir = BRIDGE_DIR)
  X_FIT <<- read_data(path = args$data, spec = SPEC)
  seed    <- if (is.null(x = args$seed)) 2026L else as.integer(x = args$seed)
  workers <- if (is.null(x = args$workers)) max(1L, min(11L, parallel::detectCores() - 1L)) else as.integer(x = args$workers)
  K <- SPEC$fmm$K; n_starts <- SPEC$fmm$n_starts

  # Starting values for the shared measurement part: the fold's own CFA (equal-label loadings averaged,
  # because lavaan's equal loadings can differ in the last digits and OpenMx needs one value per label).
  cfa  <- fit_cfa_core(x = X_FIT, spec = SPEC)
  cpar <- cfa_parameters(fit = cfa)
  base <- list(lambda = stats::ave(cpar$lambda[cbind(seq_along(along.with = SPEC$indicators), SPEC$owner)], SPEC$loading),
               theta = cpar$theta, nu = cpar$nu, phi = cpar$psi)

  cluster <- NULL
  if (workers > 1) {
    cluster <- parallel::makeCluster(spec = workers)
    on.exit(expr = parallel::stopCluster(cl = cluster), add = TRUE)
    invisible(x = parallel::clusterEvalQ(cl = cluster, expr = {
      suppressPackageStartupMessages(expr = library(OpenMx)); mxOption(key = "Number of Threads", value = 1)
    }))
    parallel::clusterExport(cl = cluster, varlist = c("X_FIT", "SPEC", "build_class", "build_fmm", "extract"),
                            envir = globalenv())
  }

  rounds <- list(run_round(seed = seed, n_starts = n_starts, K = K, base = base, cluster = cluster))
  if (!any(rounds[[1]]$adm) && isTRUE(x = SPEC$fmm$second_round)) {
    rounds[[2]] <- run_round(seed = seed + 1L, n_starts = n_starts, K = K, base = base, cluster = cluster)
  }
  last <- rounds[[length(x = rounds)]]

  if (any(last$adm)) {
    ll_ok <- last$ll[last$adm]
    best  <- last$res[last$adm][[which.max(x = ll_ok)]]
    replications <- sum(abs(x = ll_ok - max(ll_ok)) < SPEC$fmm$ll_tol)
    fallback <- FALSE
  } else {                                     # step 4: K = 1, the CFA itself
    f <- length(x = SPEC$factors)
    best <- list(K = 1L, loglik = unname(lavaan::fitMeasures(object = cfa, fit.measures = "logl")), w = 1,
                 alpha = list(rep(x = 0, times = f)), psi = list(cpar$psi), lambda = cpar$lambda,
                 theta = cpar$theta, nu = cpar$nu)
    replications <- NA_integer_
    fallback <- TRUE
  }

  par <- canonicalise(par = best)
  post <- mixture_posteriors(x = X_FIT, par = par)
  if (abs(x = post$loglik - best$loglik) > 1e-4) {
    stop(sprintf("canonical form changed the log-likelihood (%.6f vs %.6f)", post$loglik, best$loglik))
  }

  result <- list(
    status = "ok", method = "FMM-2", model = SPEC$name, n = nrow(x = X_FIT),
    indicators = SPEC$indicators, factors = SPEC$factors,
    K_requested = K, K_used = par$K,
    w = I(par$w),                                  # I(): stays a JSON array even when K = 1
    alpha = do.call(what = rbind, args = par$alpha),
    psi = par$psi,
    lambda = par$lambda, nu = par$nu, theta = par$theta,
    loglik = best$loglik,
    diagnostics = list(
      seed = seed, workers = workers, rounds = length(x = rounds), starts_per_round = n_starts,
      admissible_starts = I(sapply(X = rounds, FUN = function(r) sum(r$adm))),
      failed_starts = I(sapply(X = rounds, FUN = function(r) sum(is.na(x = r$ll)))),
      replications = replications,
      class_pct = I(100 * colMeans(x = post$z)),
      # sum of log factor variances per class (canonical scale); class 1 >= class 2 by construction,
      # a small gap means the wide/narrow labelling could flip between folds
      class_width = I(sapply(X = par$psi, FUN = function(p) sum(log(x = diag(x = p))))),
      fallback_to_K1 = fallback),
    versions = software_versions())
  write_result(result = result, path = args$out)
}

run_safely(main = main)
