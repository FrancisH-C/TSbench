Quickstart
==========

Installation
------------

See :doc:`installation` for dependency extras, R support, and alternative
environment setups.

#. Clone the package

   .. code:: shell

      git clone "https://github.com/FrancisH-C/TSbench"

#. Create and activate a virtual environment

   .. code:: shell

      python -m venv .venv
      source .venv/bin/activate

#. Run the installation from the package root folder

   .. code:: shell

      python -m pip install -e .

Basics
------

Dataset
~~~~~~~

The collection of all the data stored in a single path is called the
``dataset``.

The data
~~~~~~~~

The ``datatype`` tells the structure of the data: all the data of a
``datatype`` has the same ``features``. A ``datatype`` is a collection of
time series, each with its own ``ID``. It can be stored in several files,
named by its ``split_pattern``.

The Metadata
~~~~~~~~~~~~

Every dataset has ``metadata`` that gives information about every
``datatype``. Here is a simple example metadata information.

::

   datatype = "Stocks"
   split_pattern = ["date1", "date2"]
   IDs = ["ABC", "XYZ"]
   features = ["side", "quantity", "price"]

Here, the data is in two files, one for each name of ``split_pattern``.

Usage
-----

Use exactly one loader per datatype.

Initialization
~~~~~~~~~~~~~~

.. code:: python

   import pandas as pd
   from TSbench import LoaderTSdf

.. code:: python

   path = "data/quickstart/"
   datatype = "Stock"
   loader = LoaderTSdf(path, datatype)

Add data
~~~~~~~~

The data is a DataFrame indexed by ``(ID, timestamp, dim)``. Three ways to add
data are presented, starting with the most useful.

#. Add ID

   Create a DataFrame with features

   .. code:: python

      d_ID = {"feature0": list(range(10)), "feature1": list(range(10,20))}

      df_ID = pd.DataFrame(data=d_ID)
      print(df_ID)

   Add it to a given ID. Without a ``timestamp`` column, the rows are numbered
   from 0, and without a ``dim`` column, the series has one dimension, ``"0"``.

   .. code:: python

      ID = "added_ID"
      loader.add_data(df_ID, ID=ID, collision="overwrite")
      print(loader.df) # in memory

#. Add feature

   It is easier to add every feature at once than to use ``add_feature``. Here,
   we add a feature to ``added_ID``. The feature is missing (``NaN``) at the
   timestamps that the DataFrame does not have.

   Create a DataFrame

   .. code:: python

      ID = "added_ID"
      feature = "added_feature"
      d_feature = {"timestamp": list(range(4)), feature: list(range(10, 14))}
      df_feature = pd.DataFrame(data=d_feature)

   .. code:: python

      loader.add_feature(df_feature, ID=ID, feature=feature)
      print(loader.df)

#. Add several IDs

   Create a DataFrame with a column ``ID``

   .. code:: python

      d_IDs = {
          "ID": ["name1"] * 5 + ["name2"] * 5,
          "timestamp": list(range(5)) * 2,
          "feature0": list(range(10)),
          "feature1": list(range(10, 20)),
      }
      df_IDs = pd.DataFrame(data=d_IDs)
      print(df_IDs)

   .. code:: python

      loader.add_data(df_IDs)
      print(loader.df)
      print(loader.metadata)

Read and write data
~~~~~~~~~~~~~~~~~~~

#. Write data on disk

   Don't forget to write the previous changes on disk.

   .. code:: python

      loader.write()

#. Read data

   .. code:: python

      read_loader = LoaderTSdf(path, datatype, permission="read")

   .. code:: python

      print(read_loader.df)

   Select a part of the data

   .. code:: python

      print(read_loader.get_timeseries(IDs=["name1"], features=["feature0"], end=2))

#. Read metadata

   An important note about metadata, is that it is unordered. Thus, the
   order can change without notice.

   .. code:: python

      print(read_loader.metadata)

#. Remove the dataset

   Remove the data for future runs

   .. code:: python

      loader.rm_dataset()

Experiments
-----------

An ``Experiment`` runs the generate → train → forecast → output pipeline from a
typed ``ExperimentConfig``. The config is assembled from small dataclasses:
``General`` (paths, parallelism), one ``Stage`` per generate/train/forecast
step, and an optional ``Output`` (metrics). They provide defaults, validation,
and editor autocomplete.

.. code:: python

   from numpy.random import Generator, PCG64

   from TSbench.experiment import Experiment, ExperimentConfig, General, Stage, Output
   from TSbench.metrics import mae, rmse
   from TSbench.TSmodels import ARMA, Constant

   model = ARMA(
       lag=1, rg=Generator(PCG64(1234)), dim_label=["d0"], feature_label=["feature"]
   )
   baseline = Constant(
       rg=Generator(PCG64(5678)), dim_label=["d0"], feature_label=["feature"]
   )

   config = ExperimentConfig(
       general=General(data_path="data/exp/"),
       generate=Stage(models=[model], params={"N": 100}),
       # Train on the first 80 points and forecast the last 20, so the forecast
       # overlaps the generated values and can be scored.
       train=Stage(models=[model, baseline], input_loaders_params={"end_index": 80}),
       forecast=Stage(
           models=[model, baseline],
           params={"T": 20},
           input_loaders_params={"end_index": 80},
       ),
       output=Output(metrics=[mae, rmse]),
   )

   exp = Experiment(config)
   exp.run()              # no flags = run every configured stage
   print(exp.results)     # {ID: {model: {feature: {metric_name: value}}}}
   exp.results_frame()    # the same, one row per ID, model, feature and metric

``run()`` with no arguments auto-detects and runs every configured stage; pass
explicit flags (e.g. ``run(generate=True)``) to run a subset. The only path the
experiment reads or writes is the dataset directory named in ``General`` (see
:doc:`more` for how data is stored). For complete, runnable scripts, see
:doc:`examples`.

Metrics
~~~~~~~

A metric is a function ``(y_true, y_pred) -> float``, scored on every feature
that a model forecasts. ``TSbench.metrics`` provides point metrics (``mae``,
``rmse``, ``mase``, ...), ``qlike`` for variance forecasts, and scores of
probabilistic forecasts (``crps_gaussian``, ``log_score_gaussian``,
``crps_ensemble``, ``pinball_loss``, ``interval_score``, ``coverage``). Give a
dict to score each feature with its own metrics:

.. code:: python

   from functools import partial

   from TSbench.metrics import crps_gaussian, mae, mase, qlike_std

   output = Output(
       metrics={
           "returns": [mae, partial(mase, m=5), crps_gaussian],
           "vol": [qlike_std],
       }
   )

The experiment gives a metric two more arguments when it takes them by name:

- ``y_train``, the actual values before the first forecast, which ``mase``
  uses to scale the error by that of the naive forecast;
- ``std``, the forecast standard deviation, so that a model that forecasts a
  mean and a standard deviation, such as ``rGARCH`` and ``ArchModel`` with
  ``returns`` and ``vol``, is scored as a Gaussian forecast. ``Output.std_features`` names the
  feature that holds the deviation of each feature (``{"returns": "vol"}`` by
  default). A model without that forecast gets the other metrics only.

The ``vol`` feature of the GARCH models holds the conditional standard
deviation: ``qlike_std`` is QLIKE of its square, the variance. A metric with
other arguments takes them from ``functools.partial``, which also names it in
the results, such as ``"mase(m=5)"``.

Monte Carlo replications
~~~~~~~~~~~~~~~~~~~~~~~~

A metric computed on one generated series depends on that draw. With
``replications``, every model of the generate stage draws that many independent
series, and every forecaster is trained, run and scored on each of them:

.. code:: python

   config = ExperimentConfig(
       general=General(data_path="data/exp/"),
       generate=Stage(models=[model], params={"N": 100}, replications=50, seed=1),
       train=Stage(models=[model, baseline], input_loaders_params={"end_index": 80}),
       forecast=Stage(
           models=[model, baseline],
           params={"T": 20},
           input_loaders_params={"end_index": 80},
       ),
       output=Output(metrics=[mae, rmse]),
   )

   exp = Experiment(config)
   exp.run()
   exp.summary()          # n, mean, std and standard error of each metric
   exp.results_frame()    # one row per replication, model, feature and metric

Replication ``k`` of a series is stored under the ID ``f"{ID}_rep{k}"``. With a
``seed``, it draws from a generator seeded from the seed, the ID of the series
and ``k``: it is the same whatever the number of replications, the other models
or the order in which they run. Without a seed, the replications follow one
another in the generator of each model.

Comparing forecasters
~~~~~~~~~~~~~~~~~~~~~

A smaller error is not always a significant one. ``diebold_mariano()`` tests,
for every pair of models of the forecast stage, the null hypothesis that they
are equally accurate (Diebold and Mariano, 1995), with the small-sample
correction of Harvey, Leybourne and Newbold (1997). It matches ``dm.test`` of
the R package forecast.

.. code:: python

   table = exp.diebold_mariano()                    # every pair of forecasters
   table = exp.diebold_mariano(baseline="Constant") # each model against Constant
   table = exp.diebold_mariano(loss="absolute", alternative="less")

Each row holds a series, a pair ``model_1`` and ``model_2``, the number ``n`` of
timestamps, ``mean_difference`` (the mean loss of ``model_1`` minus that of
``model_2``), the ``statistic`` and the ``p_value``.

The test assumes that every forecast is made ``h`` steps ahead (``h=1`` by
default). A rolling window on the timestamp axis with ``test_size=1`` makes one
one-step-ahead forecast at every timestamp; without one, the forecasts are the
steps ``1, ..., T`` from a single origin, which do not share a horizon. With
replications, every replication is tested, and the share of replications that
reject estimates the size or the power of the test:

.. code:: python

   table = exp.diebold_mariano(baseline="Constant")
   rejected = table["p_value"] < 0.05
   rejected.groupby([table["series"], table["model_1"]]).mean()

``TSbench.metrics.diebold_mariano`` runs the same test on arrays.

Model confidence set
~~~~~~~~~~~~~~~~~~~~

With more than two forecasters, testing every pair multiplies the tests. The
model confidence set of Hansen, Lunde and Nason (2011) is the set of models
that holds the best of them with probability at least ``1 - alpha``: starting
from every model, it eliminates the worst model while the test of equal
accuracy rejects. It gives the same p-values as ``arch.bootstrap.MCS`` of the
Python package arch from the same bootstrap samples.

.. code:: python

   table = exp.model_confidence_set(alpha=0.1, seed=1)

Each row holds a series, a ``model``, its ``mean_loss``, its MCS ``p_value``
and whether the set at level ``alpha`` holds it (``included``). The variances
and the distribution of the statistic come from a block bootstrap of the
timestamps (``bootstrap="stationary"`` by default, with blocks of mean length
``block_size``), with ``reps`` samples. ``statistic`` is ``"range"`` (the
largest standardized difference between two models of the set) or ``"max"``
(between a model and the set). With replications, every replication has its
set, and the share of replications whose set holds a model estimates how often
the procedure keeps it:

.. code:: python

   table.groupby(["series", "model"])["included"].mean()

``TSbench.metrics.model_confidence_set`` computes the set from a matrix of
losses, one column per model.
