# Functions of rGARCH, called from Python through rpy2 or Rscript (see backend.py).
# The names start with "tsbench_", as rpy2 defines them in R's global environment.
# http://www.unstarched.net/r-examples/rugarch/a-short-introduction-to-the-rugarch-package/

suppressMessages(suppressWarnings(library(rugarch)))

tsbench_rgarch_spec <- function(q, p, include_mean, distribution, coef = NULL) {
  #' Specification of a GARCH(q, p) with a constant mean
  #'
  #' @param q Number of ARCH terms (alpha)
  #' @param p Number of GARCH terms (beta)
  #' @param include_mean Whether the returns have a constant mean mu
  #' @param distribution rugarch's distribution.model, such as "norm"
  #' @param coef Named parameters to fix, or NULL to leave them free
  spec <- ugarchspec(
    variance.model = list(model = "sGARCH", garchOrder = c(q, p)),
    mean.model = list(armaOrder = c(0, 0), include.mean = include_mean),
    distribution.model = distribution
  )
  if (!is.null(coef)) setfixed(spec) <- as.list(unlist(coef))
  spec
}

tsbench_rgarch_train <- function(series, q, p, include_mean, distribution, solver) {
  #' Estimated parameters, as a named list such as mu, omega, alpha1, beta1
  spec <- tsbench_rgarch_spec(q, p, include_mean, distribution)
  fit <- ugarchfit(spec, as.numeric(series), solver = solver)
  if (is.null(fit@fit$convergence) || fit@fit$convergence != 0) {
    stop("rugarch could not estimate the GARCH parameters.")
  }
  as.list(coef(fit))
}

tsbench_rgarch_forecast <- function(series, coef, n_ahead, q, p, include_mean,
                                    distribution) {
  #' Forecasts of the mean and of the standard deviation after the series
  spec <- tsbench_rgarch_spec(q, p, include_mean, distribution, coef)
  forecast <- ugarchforecast(spec, data = as.numeric(series), n.ahead = n_ahead)
  list(mean = as.numeric(fitted(forecast)), sigma = as.numeric(sigma(forecast)))
}
