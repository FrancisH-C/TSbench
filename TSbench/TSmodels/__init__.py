"""BaseModel's subclasses and implemented timeseries models."""

import importlib.util

from TSbench.TSmodels.ARMA import ARMA
from TSbench.TSmodels.GARCH import DCC_GARCH, GARCH, VEC_GARCH, VEC_SPD_GARCH
from TSbench.TSmodels.models import ForecastingModel, GeneratorModel, Model
from TSbench.TSmodels.simple import Constant

# R is needed only to train or forecast: rpy2 and R are imported on first use
from TSbench.TSmodels.R import rGARCH

# the packages of the adapters are imported when an adapter is created
from TSbench.TSmodels.adapters import (
    ArchModel,
    ChronosModel,
    DartsModel,
    SktimeModel,
    StatsForecastModel,
    TimesFMModel,
)
from TSbench.TSmodels.oracle import Oracle
from TSbench.TSmodels.point_process import Deterministic, PointProcess

__all__ = [
    "ARMA",
    "GARCH",
    "VEC_GARCH",
    "VEC_SPD_GARCH",
    "DCC_GARCH",
    "ForecastingModel",
    "GeneratorModel",
    "Model",
    "rGARCH",
    "ArchModel",
    "ChronosModel",
    "DartsModel",
    "SktimeModel",
    "StatsForecastModel",
    "TimesFMModel",
    "Constant",
    "Oracle",
    "Deterministic",
    "PointProcess",
]

# KerasModel needs the optional keras package
if importlib.util.find_spec("keras") is not None:
    from TSbench.TSmodels.deep_learning import KerasModel

    __all__ += ["KerasModel"]
