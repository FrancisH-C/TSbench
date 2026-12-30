Case study
==========

How well do the usual forecasters predict the volatility of a portfolio when
the correlation of its assets changes over time? And would real data, which
never show the true volatility, tell which forecaster is best? A simulation
answers both, since it knows the true volatility. This study runs on TSbench
from end to end:

- a generator of its own, built on ``DCC_GARCH``, draws 100 replications of
  each scenario;
- four forecasters, two of them built on ``ArchModel``, are estimated again
  every day on a rolling window, and forecast the next day;
- the experiment scores the forecasts against the true volatility and against
  the returns, as real data would;
- Diebold-Mariano tests and model confidence sets compare the forecasters in
  every replication.

The code is in ``examples/case_study``: ``models.py`` holds the generator and
the forecasters, ``run.py`` the experiment, and ``report.py`` makes the tables
and the figures of this page.

Design
------

**The assets.** Two assets follow GARCH(1, 1) processes, with a constant
:math:`C`, an ARCH weight :math:`A` and a GARCH weight :math:`B`:

.. list-table::
   :header-rows: 1

   * - Asset
     - :math:`C`
     - :math:`A`
     - :math:`B`
     - Unconditional variance
   * - 1
     - 0.02
     - 0.08
     - 0.90
     - 1
   * - 2
     - 0.05
     - 0.05
     - 0.93
     - 2.5

Their conditional correlation follows the DCC of Tse and Tsui (2002), as
``DCC_GARCH`` implements it:

.. math::

   R_t = (1 - \theta_1 - \theta_2) R_0 + \theta_1 \Psi_{t-1} + \theta_2 R_{t-1},

where :math:`\Psi_{t-1}` is the correlation of the last two standardized
returns, and :math:`R_0` has the correlation 0.5. There are two scenarios:

- **Constant correlation**: :math:`\theta_1 = \theta_2 = 0`, so that the
  correlation stays at 0.5;
- **Dynamic correlation**: :math:`\theta_1 = 0.05` and
  :math:`\theta_2 = 0.93`, so that it moves in wide and persistent swings.
  Over a long path, its mean is 0.35, not 0.5: the correlation of two
  returns, :math:`\Psi_{t-1}`, is on average smaller than the correlation
  of the process. It stays between 0.03 and 0.63 on 90% of the days, and
  reaches -0.3 and 0.8.

**The portfolio** holds both assets with equal weights :math:`w`. Its true
conditional variance, :math:`w' H_t w`, with :math:`H_t` the conditional
covariance matrix of the assets, is known to the simulation alone.

**The forecasters** predict the mean and the standard deviation of the return
of the portfolio:

- **Historical**: the mean and the standard deviation of the returns of the
  window;
- **RiskMetrics**: the exponential smoothing of J.P. Morgan and Reuters (1996),
  :math:`\sigma^2_t = 0.06\, r^2_{t-1} + 0.94\, \sigma^2_{t-1}`, an
  ``ArchModel`` with fixed parameters;
- **GARCH**: a GARCH(1, 1) of the returns of the portfolio, an ``ArchModel``;
- **CCC**: a GARCH(1, 1) of each asset, by ``ArchModel``, with the constant
  correlation of their standardized residuals (Bollerslev, 1990). It is the
  right model in the constant scenario, and it is wrong in the dynamic one.

**The protocol.** Each replication draws 1500 days, after a burn-in of 500.
Every day from day 1001 on, each forecaster is estimated on the last 1000 days,
and forecasts the next day: 500 forecasts one day ahead. The experiment sets
this up with a rolling window on the timestamps:

.. literalinclude:: ../../examples/case_study/run.py
   :language: python
   :pyobject: config

**The scores** are those of the experiment, with QLIKE (Patton, 2011):

- the QLIKE of the forecast variance against the true variance, which only a
  simulation gives;
- the QLIKE against the squared return, the proxy of the variance that real
  data give. On average, it ranks the forecasts as the true variance would
  (Patton, 2011);
- the log score and the CRPS of the Gaussian forecast distribution
  (Gneiting and Raftery, 2007).

The forecasters are then compared with the CCC in every replication, by the
QLIKE against the true variance and against its proxy: by Diebold-Mariano
tests at level 5%, with the correction of Harvey, Leybourne and Newbold (1997),
and by model confidence sets at level 10% (Hansen, Lunde and Nason, 2011).

Results
-------

.. figure:: case_study/paths.png
   :alt: True and forecast volatilities and correlations over 500 days, in the
         two scenarios.

   The first replication of each scenario: the true volatility of the
   portfolio and its forecasts, left, and the true correlation of the assets
   and that of the CCC, right.

In the first replication of the constant scenario, the CCC follows the true
volatility closely, the GARCH of the portfolio more loosely, and RiskMetrics
overreacts to the last returns. In the dynamic scenario, the true correlation
swings between 0 and 0.7, while the CCC holds it near its mean: its forecasts
of the volatility miss in both directions.

The mean of each score over the replications, with its standard error:

.. include:: case_study/scores.inc

Against the true volatility
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each forecaster is compared with the CCC replication by replication, which is
more precise than comparing the means of the scores. The difference of their
QLIKE, with its standard error over the replications, and the shares of the
replications in which a Diebold-Mariano test finds the forecaster better, or
worse, than the CCC, at level 5%:

.. include:: case_study/differences.inc

When the correlation is constant, the CCC, the right model, is the best. When
the correlation moves, a GARCH of the returns of the portfolio halves the
QLIKE of the CCC, and a test on a single replication finds it better in 85%
of them: a multivariate model whose correlation is wrong does worse than a
univariate model of the portfolio, whose volatility absorbs the movements of
the correlation. RiskMetrics, with no parameter to estimate, is about as good
as the CCC there, and the historical volatility is far behind in both
scenarios.

The model confidence sets tell the same story: they hold the CCC in 98% of
the replications of the constant scenario, and the GARCH in 95% of those of
the dynamic one, with one or two models on average. The share of the
replications whose set holds each model, at level 10%, and the mean number of
models in the set:

.. include:: case_study/sets.inc

Against the returns, as with real data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Real data do not show the true volatility: the squared return stands in for
it. On average over the replications, the QLIKE against the squared return
ranks the forecasters as the true variance does, as Patton (2011) shows: its
differences have the same sign and about the same size. But in a single
replication, the squared return is so noisy that a test of 500 days seldom
separates the forecasters. It finds the GARCH worse than the CCC in 7% of
the replications of the constant scenario, instead of 93% against the true
variance, and better in 13% of those of the dynamic scenario, instead of 85%.
Even the historical volatility, whose QLIKE is 7 to 20 times that of the CCC,
is found worse in only 54% and 65% of them. The model confidence sets keep
more than three models of four. Pooled over the 100 replications, 50 000 days,
the squared returns do separate the GARCH from the CCC: their mean
differences are four and five standard errors from zero.

.. figure:: case_study/proxy.png
   :alt: QLIKE of the GARCH minus that of the CCC in each replication, against
         the true variance and against the squared return.

   The QLIKE of the GARCH minus that of the CCC, in each replication. On the
   dashed diagonal, the squared return would say what the true variance says.

The points scatter around the diagonal: the squared return does not mislead
on average, but it adds much more noise than the differences between the
forecasters. The log score and the CRPS, which score the whole forecast
distribution against the returns, rank the forecasters nearly as the QLIKE
against the squared return does, with differences as small.

What it shows
-------------

- A misspecified multivariate model can lose to a simpler univariate one:
  with a moving correlation, the GARCH of the portfolio beats the CCC.
- Against squared returns, 500 days rarely tell good volatility forecasters
  apart, even when the true variance shows that one has half the loss of the
  other. A study on real data that finds no significant difference says little
  about the forecasters; a simulation of the same design measures the power of
  its tests. Realized variances from intraday data, a far less noisy proxy
  (Andersen and Bollerslev, 1998), or longer samples, would raise it.
- In TSbench, such a study takes a generator and forecasters of a few dozen
  lines each, and one experiment: the true volatility is a feature of the
  series, scored like any other.

Reproduce
---------

From the root of the repository, with the ``arch`` extra installed::

   python examples/case_study/run.py --replications 100 --block 4 --workers 25
   python examples/case_study/report.py

The study estimates GARCH models 300 000 times: about 12 hours of computing,
an hour on 25 workers. Each block of 4 replications has its own seed, so that
the results do not depend on the number of workers, and is saved as soon as it
is done, so that a run that stops resumes where it stopped. ``run.py`` writes
the results in ``examples/case_study/results``, and ``report.py`` the tables
and the figures of this page. In 2 of the 300 000 estimations, the optimizer
of arch did not converge, and the model kept the parameters of the day before
(see ``RobustArchModel`` in ``models.py``).

References
----------

- Andersen, T. G. and Bollerslev, T. (1998). Answering the skeptics: yes,
  standard volatility models do provide accurate forecasts. *International
  Economic Review*, 39(4), 885-905.
- Bollerslev, T. (1990). Modelling the coherence in short-run nominal
  exchange rates: a multivariate generalized ARCH model. *The Review of
  Economics and Statistics*, 72(3), 498-505.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy.
  *Journal of Business & Economic Statistics*, 13(3), 253-263.
- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
  prediction, and estimation. *Journal of the American Statistical
  Association*, 102(477), 359-378.
- Hansen, P. R., Lunde, A. and Nason, J. M. (2011). The model confidence set.
  *Econometrica*, 79(2), 453-497.
- Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of
  prediction mean squared errors. *International Journal of Forecasting*,
  13(2), 281-291.
- J.P. Morgan and Reuters (1996). *RiskMetrics: technical document*, 4th
  edition.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect
  volatility proxies. *Journal of Econometrics*, 160(1), 246-256.
- Tse, Y. K. and Tsui, A. K. C. (2002). A multivariate generalized
  autoregressive conditional heteroscedasticity model with time-varying
  correlations. *Journal of Business & Economic Statistics*, 20(3), 351-362.
