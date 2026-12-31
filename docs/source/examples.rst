Examples
========

Each script under ``examples/experiments/`` is a **runnable experiment**: it
builds an ``ExperimentConfig`` and runs it (see :doc:`quickstart` for the config
shape, and :doc:`more` for how data is stored). Run them with ``python``:

.. code:: shell

   python examples/experiments/minimal.py     # generate a series, then forecast it
   python examples/experiments/benchmark.py   # score forecasters against a known DGP
   python examples/experiments/monte_carlo.py # the same, over many replications of the DGP
   python examples/experiments/comparison.py  # test whether a forecaster is more accurate
   python examples/experiments/volatility.py  # volatility forecasts of arch models
   python examples/experiments/template.py    # annotated full template (every config knob)

The :doc:`case_study`, in ``examples/case_study/``, puts these pieces together
in a complete study, with a generator and forecasters of its own.

``minimal.py`` — generate, then forecast
----------------------------------------------------

Generate a series with an ARMA model, then train and forecast it.

.. literalinclude:: ../../examples/experiments/minimal.py
   :language: python

``benchmark.py`` — score against a known DGP
----------------------------------------------------

Use an ARMA process as the data-generating "truth", hold out the tail of the
series, and score a Constant baseline and an ARMA forecaster against the actual
values with MAE / RMSE. The ``Oracle`` forecasts with the true process and its
parameters: no forecaster does better on average, so its scores are the floor
of the others.

.. literalinclude:: ../../examples/experiments/benchmark.py
   :language: python

``monte_carlo.py`` — replications of the DGP
----------------------------------------------------

Draw 50 independent series from an ARMA(2,1) process, score a Constant
baseline, an ARMA(2,1) and a misspecified AR(1) on each of them, and summarize
the metrics over the replications. Comparing the forecasters replication by
replication, from ``Experiment.results_frame()``, is more precise than comparing
their means. ``Experiment.excess_summary()`` gives the loss of each forecaster
in excess of that of the ``Oracle``, which forecasts with the true process: the
part of its loss that a better model could remove.

.. literalinclude:: ../../examples/experiments/monte_carlo.py
   :language: python

``comparison.py`` — significance of a difference
----------------------------------------------------

Refit a Constant baseline, an ARMA(2,1) and an AR(1) on a rolling, expanding
window and forecast one step ahead at each of 100 timestamps. Then test every
pair of forecasters, and each against the baseline, with the Diebold-Mariano
test, and find the model confidence set at level 10%.

.. literalinclude:: ../../examples/experiments/comparison.py
   :language: python

``volatility.py`` — volatility forecasts of arch models
----------------------------------------------------------

An ``ArchModel`` simulates 30 replications of a GJR-GARCH with Student t
errors. A GARCH and an EGARCH with normal errors and the GJR-GARCH with t errors
forecast the last 20 points of each, and their forecasts of the volatility are
scored against the true conditional standard deviation of the series, by QLIKE.
It needs the ``arch`` extra.

.. literalinclude:: ../../examples/experiments/volatility.py
   :language: python

``template.py`` — every config knob
----------------------------------------------------

An annotated, copy-paste starting point that covers the full config surface,
including the advanced escape hatches: a custom ``initialize``, an ``Output``
transform, and the ``Process``-based pre/run-process stages.

.. literalinclude:: ../../examples/experiments/template.py
   :language: python
