# TSbench

[![PyPI](https://img.shields.io/pypi/v/TSbench.svg)](https://pypi.org/project/TSbench/)
[![Tests](https://github.com/FrancisH-C/TSbench/actions/workflows/python-package.yml/badge.svg)](https://github.com/FrancisH-C/TSbench/actions/workflows/python-package.yml)
[![Docs](https://github.com/FrancisH-C/TSbench/actions/workflows/docs.yml/badge.svg)](https://francish-c.github.io/TSbench/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/FrancisH-C/TSbench/blob/main/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

A Python framework for benchmarking time series forecasting and generation models.

TSbench enables a unified *generate-and-benchmark* workflow where models serve as both data generators and forecasters, enabling closed-loop evaluation against known data generating processes (DGPs). This is a methodology well-established in econometrics but lacking a dedicated open-source tool — existing benchmark frameworks only compare forecasters on fixed real datasets, making it impossible to isolate model error from data complexity.

**Key features:**

- **Dual generate/forecast models** — the same model (ARMA, Constant, ArchModel) generates synthetic data *and* forecasts it, enabling evaluation where the true DGP is known. The GARCH models only generate, and rGARCH and the Keras models only forecast
- **Volatility models of `arch`** — `ArchModel` estimates, forecasts and simulates the univariate models of the `arch` package: GARCH, GJR-GARCH, EGARCH, APARCH and others, with normal, Student t, skewed t or GED errors
- **Forecasters of `sktime`** — `SktimeModel` brings any `sktime` forecaster into an experiment, such as exponential smoothing, ARIMA, Theta or the wrappers of statsforecast, with the standard deviation of its forecast when the forecaster has prediction intervals
- **Models of `Darts`** — `DartsModel` does the same for the models of `Darts`: statistical models, regressions on lagged values and, with PyTorch, neural networks such as N-BEATS, with the standard deviation of a probabilistic forecast
- **Models of `statsforecast`** — `StatsForecastModel` does the same for the fast statistical models of `statsforecast`: AutoARIMA, AutoETS, AutoCES, AutoTheta, MSTL, Croston and others
- **Foundation models of Chronos** — `ChronosModel` forecasts with the pretrained models of Chronos (Chronos-3, Chronos-2, Chronos-Bolt and the original Chronos) from the past of a series alone, without estimation, with the standard deviation from their quantiles and, for Chronos-3 and Chronos-2, the dimensions of a series forecast jointly
- **Foundation model TimesFM** — `TimesFMModel` forecasts with TimesFM 2.5, the pretrained model of Google Research, from the past of a series alone, with the standard deviation from its quantiles
- **Multivariate GARCH family** — VEC-GARCH, VEC-SPD-GARCH, and DCC-GARCH generators, rare in the Python ecosystem
- **Structured time series storage** — `(ID, timestamp, dim)` MultiIndex Parquet-backed data layer with metadata tracking
- **Cross-language integration** — R model wrappers (rGARCH, with R's rugarch, through rpy2 or Rscript) for direct Python/R comparison
- **The oracle** — `Oracle` forecasts a series with the process that generated it and its parameters: the conditional mean and volatility of ARMA, GARCH, VEC-GARCH, DCC-GARCH and `ArchModel`. No forecaster does better on average, so its scores are the floor against which to measure the others: `Experiment.excess_summary()` gives the loss of each forecaster in excess of that of the oracle, replication by replication
- **Validated generators** — the paths of ARMA and GARCH are those of statsmodels, `arch`, rugarch and R's `arima.sim` on the same innovations, and every generator has the moments of its process: see the [validation page](https://francish-c.github.io/TSbench/validation.html)
- **Reproducible experiments** — seeded RNG (PCG64), Monte Carlo replications of the data-generating process, configurable pipeline, parallel processing via joblib
- **Metrics for point, volatility and probabilistic forecasts** — MASE, QLIKE, CRPS, log score, pinball loss and interval score, checked against R's `scoringRules` and `forecast`, scored on each feature of a forecast
- **Forecast comparison** — Diebold-Mariano tests between forecasters, with the Harvey-Leybourne-Newbold correction, checked against R's `forecast::dm.test`, and the model confidence set of Hansen, Lunde and Nason, checked against `arch`

## Quick Start

Set up a virtual environment and install TSbench from PyPI:

```shell
python -m venv .venv
source .venv/bin/activate
python -m pip install TSbench
```

The bracketed extras are optional and can be combined (e.g. `"TSbench[arch,notebook]"`):

```shell
python -m pip install "TSbench[notebook]"      # + ipywidgets, for visualize_loader
python -m pip install "TSbench[arch]"          # + arch, for ArchModel
python -m pip install "TSbench[sktime]"        # + sktime, for SktimeModel
python -m pip install "TSbench[darts]"         # + Darts, without PyTorch, for DartsModel
python -m pip install "TSbench[statsforecast]" # + statsforecast, for StatsForecastModel
python -m pip install "TSbench[chronos]"       # + chronos-forecasting and PyTorch, for ChronosModel
python -m pip install "TSbench[timesfm]"       # + timesfm and PyTorch, for TimesFMModel
python -m pip install "TSbench[R]"             # + rpy2, for rGARCH (see R Integration below)
python -m pip install "TSbench[keras]"         # + TensorFlow, for the Keras models
python -m pip install "TSbench[all]"           # everything (test + docs + notebook + R + keras + arch + sktime + darts + statsforecast + chronos + timesfm)
```

For development, install from a clone of the repository, in editable mode:

```shell
git clone https://github.com/FrancisH-C/TSbench
cd TSbench
python -m pip install -e .[test]     # + test suite dependencies (pytest)
python -m pip install -e .[docs]     # + Sphinx documentation toolchain
python -m pip install -e .[all]      # everything
```

For virtual environment setup (including Windows/conda and a Jupyter kernel), see the [installation guide](https://francish-c.github.io/TSbench/installation.html).

Generate and forecast with an ARMA model:

```python
from numpy.random import Generator, PCG64
from TSbench import TSmodels

# Define an ARMA(1,1) model with a reproducible seed
model = TSmodels.ARMA(
    lag=1,
    rg=Generator(PCG64(1234)),
    dim_label=["price"],
    feature_label=["value"],
)

# Generate 100 time steps of synthetic data
data = model.generate(100)
print(data.head())

# Train the model on its own generated data
model.set_data(data=model.loader.get_df())
model.train()

# Forecast the next 5 steps
forecast = model.forecast(T=5)
print(forecast)
```

## Documentation

Full documentation is available at **[francish-c.github.io/TSbench](https://francish-c.github.io/TSbench/)**.

A [case study](https://francish-c.github.io/TSbench/case_study.html) runs TSbench from end to end: forecasters of the volatility of a portfolio whose correlation changes, scored over 100 replications against the true volatility and against the returns, and compared by Diebold-Mariano tests and model confidence sets.

Example notebooks:

- [TSdata usage](https://github.com/FrancisH-C/TSbench/blob/main/notebooks/TSdata/example_TSdata.ipynb) — loading, storing, and querying time series data
- [TSmodels usage](https://github.com/FrancisH-C/TSbench/blob/main/notebooks/TSmodels/example_TSmodels.ipynb) — defining, generating, training, and forecasting
- [Experiment pipeline](https://github.com/FrancisH-C/TSbench/blob/main/notebooks/experiment/example_experiment.ipynb) — configuring and running a full experiment

## R Integration

TSbench can use R models (rGARCH, which trains and forecasts GARCH with the R package `rugarch`). R runs either in the Python process through `rpy2` (Linux), or in a new `Rscript` process at every call, which needs only R (Linux and Windows). Both need R (≥ 4.5.0) and the CRAN packages `rugarch` and `jsonlite`. On Ubuntu, the default repositories ship an older R, so a recent R must be installed from CRAN first.

The quick path on Linux, once a recent R is installed:

```shell
R -e 'install.packages(c("jsonlite","rugarch"), repos="https://cloud.r-project.org")'
python -m pip install "TSbench[R]"
```

On Windows, install R from CRAN, put its `bin` directory on the `PATH` (or set `R_HOME`), then:

```shell
Rscript -e "install.packages(c('jsonlite','rugarch'), repos='https://cloud.r-project.org')"
python -m pip install TSbench
```

For the complete step-by-step guide on Ubuntu, Windows and other systems see [Installing R support](https://francish-c.github.io/TSbench/installation.html).

## Running Tests

For development, install the test dependencies in a clone of the repository, then run the suite from its root:

```shell
python -m pip install -e .[test]

python -m pytest -x -s                # default suite (skips R + performance)
python -m pytest --run-R              # also run R-dependent tests
python -m pytest --run-performance    # also run performance tests
python -m pytest --run-all            # everything
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/FrancisH-C/TSbench/blob/main/CONTRIBUTING.md) for guidelines.

## Citation

If you use TSbench in your research, please cite it:

```bibtex
@software{huot-chantal_tsbench,
  author = {Huot-Chantal, Francis and Bastin, Fabian},
  title = {{TSbench}: Time Series Benchmark in Python},
  url = {https://github.com/FrancisH-C/TSbench},
  license = {MIT}
}
```

See [CITATION.cff](https://github.com/FrancisH-C/TSbench/blob/main/CITATION.cff) for the full citation metadata.

## License

[MIT](https://github.com/FrancisH-C/TSbench/blob/main/LICENSE)
