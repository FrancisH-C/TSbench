"""The pretrained forecasting models of Chronos, from the package chronos."""

from __future__ import annotations

import importlib
from statistics import NormalDist
from types import ModuleType
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.adapters._series import SeriesAdapter

# the quantiles that every model of Chronos forecasts without interpolation
QUANTILES = [0.1, 0.9]


def _chronos() -> ModuleType:
    """Return the module ``chronos``.

    Raises:
        ImportError: If chronos-forecasting is not installed, with how to
            install it.

    """
    try:
        return importlib.import_module("chronos")
    except ImportError as error:
        raise ImportError(
            "ChronosModel needs the package chronos-forecasting: "
            "pip install 'TSbench[chronos]'."
        ) from error


class ChronosModel(SeriesAdapter):
    """A pretrained forecasting model of the Chronos family.

    Chronos models are foundation models: pretrained on many series, they
    forecast a new series from its past alone, without estimation
    (zero-shot). The package chronos-forecasting loads the four generations
    from the Hugging Face Hub: Chronos-3, such as ``amazon/chronos-3-tiny``,
    Chronos-2, Chronos-Bolt, such as ``amazon/chronos-bolt-small``, and the
    original Chronos, such as ``amazon/chronos-t5-small``. ChronosModel gives
    them to TSbench, to compare them with the other forecasters of an
    experiment.

    `train` estimates nothing: it loads the model. `forecast` forecasts each
    dimension from the data the model holds, its context, or from its last
    ``context_length`` observations. The forecast is the point forecast of
    Chronos: the median for Chronos-3, Chronos-2 and Chronos-Bolt, and the mean
    of the sampled paths for the original Chronos, which draws them with the
    random generator of PyTorch (``torch.manual_seed`` makes them
    reproducible).

    With ``std=True``, the model also forecasts the standard deviation of the
    forecast as the second feature: the distance between the 10 % and 90 %
    quantiles of Chronos, divided by that of the normal law. It is exact when
    the forecast distribution is normal, and approximate otherwise.

    With ``joint=True``, Chronos-3 and Chronos-2 forecast the dimensions of a
    series together, as one multivariate series, instead of each on its own.

    Args:
        model (str or pipeline): The model: its name on the Hugging Face Hub,
            such as "amazon/chronos-bolt-small", or a local path, which
            ``BaseChronosPipeline.from_pretrained`` loads, or a pipeline
            already loaded, which several models can share. Default is
            "amazon/chronos-3-tiny", the fastest model of Chronos-3 on CPU.
        std (bool): Whether to forecast the standard deviation too. Default is
            False.
        device (str): Where the model runs, such as "cpu" (default) or "cuda".
        joint (bool): Whether to forecast the dimensions together. Default is
            False.
        context_length (int, optional): Number of the last observations that
            the model reads. Default is all of them, up to the context that the
            model supports.
        **model_args: Arguments for `ForecastingModel`, such as ``dim``. The
            first entry of ``feature_label`` names the forecast feature, and
            the second, with ``std=True``, its standard deviation. Default is
            ["returns"], or ["returns", "vol"] with ``std=True``. The default
            ``name`` is the name of the model, such as "chronos-3-tiny".

    Raises:
        ImportError: If `model` is a name or a path and chronos-forecasting is
            not installed.

    Examples:
        >>> arma = ARMA(ar=[1, -0.6], ma=[1])
        >>> arma.generate(500)
        >>> model = ChronosModel("amazon/chronos-3-tiny", std=True)
        >>> model.set_data(arma.get_data())
        >>> model.train()
        >>> model.forecast(5)

    """

    model: Union[str, Any]
    device: str
    joint: bool
    context_length: Optional[int]

    def __init__(
        self,
        model: Union[str, Any] = "amazon/chronos-3-tiny",
        std: bool = False,
        device: str = "cpu",
        joint: bool = False,
        context_length: Optional[int] = None,
        **model_args,
    ) -> None:
        if isinstance(model, str):
            _chronos()
            default_name = model.rstrip("/").split("/")[-1]
        elif hasattr(model, "predict_quantiles"):
            self._pipeline = model
            default_name = "Chronos"
        else:
            raise TypeError(
                "`model` must be the name or the path of a model of Chronos, or "
                f"a pipeline of chronos-forecasting, not {type(model).__name__}."
            )
        if context_length is not None and context_length < 1:
            raise ValueError("`context_length` must be at least 1.")
        self.model = model
        self.device = device
        self.joint = joint
        self.context_length = context_length
        if "name" not in model_args:
            model_args["name"] = default_name
        super().__init__(std=std, **model_args)

    @property
    def pipeline(self) -> Any:
        """The pipeline of chronos-forecasting, loaded on first use."""
        if not hasattr(self, "_pipeline"):
            self._pipeline = _chronos().BaseChronosPipeline.from_pretrained(
                self.model, device_map=self.device
            )
        return self._pipeline

    def train(self) -> "ChronosModel":
        """Load the model: a pretrained model estimates nothing.

        Returns:
            ChronosModel: The model.

        """
        _ = self.pipeline
        return self

    def _inputs(self) -> list[Any]:
        """Return the contexts of the dimensions, as Chronos reads them.

        One array per dimension, or, with ``joint=True``, one array of shape
        ``(dim, n)``, whose dimensions have NaN where they are missing.

        """
        series = self._series()
        if self.joint:
            values = [pd.concat(series, axis=1).to_numpy(dtype=float).T]
        else:
            values = [y.to_numpy(dtype=float) for y in series]
        if self.context_length is not None:
            values = [v[..., -self.context_length :] for v in values]
        try:
            torch = importlib.import_module("torch")
        except ImportError:
            return values
        return [torch.tensor(v, dtype=torch.float32) for v in values]

    def _check_joint(self) -> None:
        """Refuse to forecast jointly with a univariate model of Chronos."""
        if not self.joint:
            return
        try:
            chronos = importlib.import_module("chronos")
        except ImportError:
            return
        univariate = (chronos.ChronosPipeline, chronos.ChronosBoltPipeline)
        if isinstance(self.pipeline, univariate):
            raise ValueError(
                f"{type(self.pipeline).__name__} forecasts univariate series "
                "only: `joint=True` needs Chronos-3 or Chronos-2."
            )

    def forecast(
        self,
        T: int,
        reset_timestamp: bool = False,
        collision: str = "overwrite",
    ) -> AnyData:
        """Forecast `T` observations after the data the model holds.

        Args:
            T (int): Number of observations to forecast.
            reset_timestamp (bool): Whether the timestamps start at 0 or after
                the last timestamp of the model's data (default).
            collision (str): What to do with the model's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.

        Returns:
            AnyData: The data of the model, which holds the `T` forecasts, with
                the features `feature_label`.

        Raises:
            ValueError: If ``joint=True`` and the model is univariate.

        """
        self._check_joint()
        quantiles, point = self.pipeline.predict_quantiles(
            self._inputs(), prediction_length=T, quantile_levels=QUANTILES
        )
        # (dim, T, quantiles) and (dim, T), whichever form Chronos returns
        quantiles = np.concatenate(
            [
                np.asarray(q, dtype=float).reshape(-1, T, len(QUANTILES))
                for q in quantiles
            ]
        )
        point = np.concatenate(
            [np.asarray(p, dtype=float).reshape(-1, T) for p in point]
        )
        mean = point.T
        data: Any = mean
        if self.std:
            z = NormalDist().inv_cdf(QUANTILES[1])
            std = (quantiles[..., 1] - quantiles[..., 0]).T / (2 * z)
            data = [mean, std]
        return self.set_data(
            data=data, reset_timestamp=reset_timestamp, collision=collision
        )
