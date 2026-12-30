Validation
==========

A benchmark on simulated data is only as good as its simulations. The
generators of TSbench are checked against reference implementations and
against the theory of their processes, by the tests of ``tests/validation``,
which run with every change of the code. Run them with::

   python -m pytest tests/validation            # needs arch
   python -m pytest tests/validation --run-R    # and R, with rugarch

The checks would have found the two errors of version 0.1.5:

- **ARMA** counted its noise twice, and ignored ``variance``. With a unit
  noise variance, its autocovariances were four times their theoretical
  values, more than 100 standard errors away.
- **GARCH** ran its recursion on the standard deviation instead of the
  variance. With that recursion, ``C = 1``, ``A = [0.05]`` and ``B = [0.9]``
  give a variance of 2.57 instead of 20, more than 2000 standard errors away,
  and the paths differ from arch's.

Same innovations, same path
---------------------------

Given the innovations that a generator draws, a reference implementation
simulates the same path, to rounding errors:

.. list-table::
   :header-rows: 1

   * - Generator
     - Reference
     - Setting
   * - ``ARMA``, with ``drift``, ``variance`` and ``d``
     - ``statsmodels.tsa.arima_process.arma_generate_sample``, and R's
       ``stats::arima.sim``
     - From zero initial values, without burn-in. The drift enters the
       autoregression, and ``d`` integrates the path.
   * - ``ARMA`` with several dimensions
     - ``arma_generate_sample``, dimension by dimension
     - On innovations with covariance ``variance * corr_mat``.
   * - ``GARCH(1, 1)``
     - ``arch``'s ``simulate``
     - Without burn-in, from the variance ``C``.
   * - ``GARCH(q, p)``
     - R's ``rugarch::ugarchpath``
     - From zero returns and variances. arch starts the first ``max(p, q)``
       variances at ``C``: its path meets that of TSbench after a few hundred
       observations.
   * - ``VEC_GARCH`` with diagonal weights, and ``DCC_GARCH`` with constant
       identity correlations
     - ``arch``, margin by margin
     - The margins are then independent GARCH(1, 1).

Definitions
-----------

No package simulates the multivariate models as TSbench defines them. Their
recursions are recomputed from the outputs of the generators:

- ``VEC_GARCH``: ``H[t] = C + A * (e[t-1] e[t-1]^T) + B * H[t-1]``, entry by
  entry, from ``H[0] = C``. With positive semi-definite weights,
  ``VEC_SPD_GARCH`` gives the same path.
- ``VEC_SPD_GARCH``, with other weights: the symmetric part of the recursion,
  whose diagonal is translated by the smallest amount that makes it positive
  definite, with a margin.
- ``DCC_GARCH``: each variance follows its GARCH, and the correlation follows
  Tse and Tsui (2002), from the correlation of the last two standardized
  returns: ``R[t] = (1 - theta1 - theta2) R0 + theta1 Psi[t-1] +
  theta2 R[t-1]``.

Theory
------

On long paths, after the first observations, the moments are compared with
their theoretical values: the autocovariances of ARMA, from statsmodels'
``arma_acovf``; the variance, the kurtosis and the autocorrelations of the
squares of a GARCH(1, 1) (Bollerslev, 1986; He and Teräsvirta, 1999); the
unconditional covariance ``C / (1 - A - B)`` of the diagonal VEC-GARCH(1, 1).
The margins of ``VEC_GARCH`` and ``DCC_GARCH`` are univariate GARCH
processes, with the moments of their GARCH, and the standardized returns of
``DCC_GARCH`` have the conditional correlation ``R[t]``.

The standard errors come from batch means: the path is cut into 40 batches,
long compared with its dependence. A test fails when an estimate is more than
4 standard errors away from the theory. The estimates of the tests:

.. list-table::
   :header-rows: 1

   * - Process
     - Moment
     - Theory
     - Estimate
     - Standard error
     - Distance
   * - ARMA(2,1)
     - autocovariance at lag 0
     - 2.4167
     - 2.4253
     - 0.0104
     - +0.8
   * - ARMA(2,1)
     - autocovariance at lag 1
     - 1.6900
     - 1.6971
     - 0.0091
     - +0.8
   * - ARMA(2,1)
     - autocovariance at lag 2
     - 0.6633
     - 0.6667
     - 0.0072
     - +0.5
   * - ARMA(2,1), drift 0.4
     - mean
     - 0.8000
     - 0.8009
     - 0.0067
     - +0.1
   * - GARCH(1,1), 0.2, 0.1, 0.8
     - variance
     - 2.0000
     - 1.9956
     - 0.0119
     - -0.4
   * - GARCH(1,1), 0.2, 0.1, 0.8
     - kurtosis
     - 3.3529
     - 3.3810
     - 0.0372
     - +0.8
   * - GARCH(1,1), 0.2, 0.1, 0.8
     - autocorrelation of the squares at lag 1
     - 0.1400
     - 0.1371
     - 0.0039
     - -0.8
   * - GARCH(1,1), 0.2, 0.1, 0.8
     - autocorrelation of the squares at lag 2
     - 0.1260
     - 0.1272
     - 0.0054
     - +0.2
   * - GARCH(1,1), 1.0, 0.05, 0.9
     - variance
     - 20.0000
     - 19.9889
     - 0.1159
     - -0.1
   * - GARCH(1,1), 1.0, 0.05, 0.9
     - kurtosis
     - 3.1622
     - 3.1772
     - 0.0168
     - +0.9
   * - GARCH(1,1), 1.0, 0.05, 0.9
     - autocorrelation of the squares at lag 1
     - 0.0725
     - 0.0702
     - 0.0024
     - -1.0
   * - GARCH(1,1), 1.0, 0.05, 0.9
     - autocorrelation of the squares at lag 2
     - 0.0689
     - 0.0680
     - 0.0033
     - -0.3
   * - VEC-GARCH(1,1), dim 2
     - covariance (1, 1)
     - 2.0000
     - 1.9926
     - 0.0119
     - -0.6
   * - VEC-GARCH(1,1), dim 2
     - covariance (1, 2)
     - 0.2273
     - 0.2255
     - 0.0064
     - -0.3
   * - VEC-GARCH(1,1), dim 2
     - covariance (2, 2)
     - 2.3077
     - 2.2991
     - 0.0165
     - -0.5
   * - VEC-GARCH(1,1), dim 2
     - kurtosis of margin 1
     - 3.3529
     - 3.3117
     - 0.0245
     - -1.7
   * - VEC-GARCH(1,1), dim 2
     - kurtosis of margin 2
     - 3.4032
     - 3.3462
     - 0.0264
     - -2.2
   * - DCC-GARCH, dim 2
     - variance of margin 1
     - 2.0000
     - 1.9376
     - 0.0455
     - -1.4
   * - DCC-GARCH, dim 2
     - kurtosis of margin 1
     - 3.3529
     - 3.2662
     - 0.0503
     - -1.7
   * - DCC-GARCH, dim 2
     - variance of margin 2
     - 10.0000
     - 10.1564
     - 0.2110
     - +0.7
   * - DCC-GARCH, dim 2
     - kurtosis of margin 2
     - 3.1622
     - 3.2034
     - 0.0408
     - +1.0
   * - DCC-GARCH, dim 2
     - mean of u1 u2 minus the conditional correlation
     - 0.0000
     - 0.0024
     - 0.0088
     - +0.3

The table comes from ``python -m tests.validation.report``.

References
----------

- Bollerslev, T. (1986). Generalized autoregressive conditional
  heteroskedasticity. *Journal of Econometrics*, 31(3), 307–327.
- He, C. and Teräsvirta, T. (1999). Fourth moment structure of the GARCH(p, q)
  process. *Econometric Theory*, 15(6), 824–846.
- Tse, Y. K. and Tsui, A. K. C. (2002). A multivariate generalized
  autoregressive conditional heteroscedasticity model with time-varying
  correlations. *Journal of Business & Economic Statistics*, 20(3), 351–362.
