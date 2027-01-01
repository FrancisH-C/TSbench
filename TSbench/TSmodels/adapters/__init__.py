"""Models of other Python packages, adapted to TSbench."""

from TSbench.TSmodels.adapters.arch_model import ArchModel
from TSbench.TSmodels.adapters.darts_model import DartsModel
from TSbench.TSmodels.adapters.sktime_model import SktimeModel

__all__ = ["ArchModel", "DartsModel", "SktimeModel"]
