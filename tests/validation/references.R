# Paths of R's reference simulators, given the innovations, for the validation
# tests (see backend.py). The names start with "tsbench_", as rpy2 defines them
# in R's global environment.

suppressMessages(suppressWarnings(library(rugarch)))

tsbench_validation_arma_path <- function(innovations, ar, ma) {
  #' ARMA path of stats::arima.sim, from zero initial values
  #'
  #' @param innovations The innovations, with their variance
  #' @param ar,ma The coefficients of the recursion, without the leading 1
  burn <- length(ar) + length(ma)
  model <- list(ar = as.numeric(ar), ma = as.numeric(ma))
  path <- arima.sim(model, n = length(innovations), innov = as.numeric(innovations),
                    n.start = max(burn, 1), start.innov = rep(0, max(burn, 1)))
  list(path = as.numeric(path))
}

tsbench_validation_garch_path <- function(z, mu, omega, alpha, beta) {
  #' GARCH path of rugarch::ugarchpath, from zero returns and variances
  #'
  #' @param z The standardized innovations
  #' @param mu,omega,alpha,beta The parameters of the GARCH(q, p)
  q <- length(alpha)
  p <- length(beta)
  m <- max(p, q)
  fixed <- c(list(mu = mu, omega = omega),
             setNames(as.list(alpha), paste0("alpha", seq_len(q))),
             setNames(as.list(beta), paste0("beta", seq_len(p))))
  spec <- ugarchspec(
    variance.model = list(model = "sGARCH", garchOrder = c(q, p)),
    mean.model = list(armaOrder = c(0, 0), include.mean = TRUE),
    distribution.model = "norm",
    fixed.pars = fixed
  )
  path <- ugarchpath(spec, n.sim = length(z), n.start = 0, m.sim = 1,
                     presigma = rep(0, m), prereturns = rep(mu, m),
                     preresiduals = rep(0, m),
                     custom.dist = list(name = "sample",
                                        distfit = matrix(as.numeric(z), ncol = 1)))
  list(returns = as.numeric(fitted(path)), sigma = as.numeric(sigma(path)))
}
