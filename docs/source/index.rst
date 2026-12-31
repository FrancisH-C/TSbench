Welcome to TSbench's documentation!
===================================

TSbench is a Python framework for benchmarking models that generate and forecast
time series.

The source code is at https://github.com/FrancisH-C/TSbench.

Purpose
-------

Generate time series from a known process, forecast them, and score the
forecasts against that process. An experiment runs these steps from one
configuration, over many replications if needed, and tests whether a forecaster
is more accurate than another.

The package also stores the series: its loaders add, remove, select and format
time series, and process them in parallel.

Start with the :doc:`quickstart`, then see the :doc:`examples`.

Contents
--------

.. toctree::
   :maxdepth: 2

   Home <self>
   quickstart
   installation
   examples
   case_study
   validation
   more
   api
