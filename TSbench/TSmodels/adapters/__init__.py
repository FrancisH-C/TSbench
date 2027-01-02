"""Models of other Python packages, adapted to TSbench."""

from TSbench.TSmodels.adapters.arch_model import ArchModel
from TSbench.TSmodels.adapters.chronos_model import ChronosModel
from TSbench.TSmodels.adapters.darts_model import DartsModel
from TSbench.TSmodels.adapters.sktime_model import SktimeModel
from TSbench.TSmodels.adapters.statsforecast_model import StatsForecastModel
from TSbench.TSmodels.adapters.timesfm_model import TimesFMModel

__all__ = [
    "ArchModel",
    "ChronosModel",
    "DartsModel",
    "SktimeModel",
    "StatsForecastModel",
    "TimesFMModel",
]
