"""The pretrained forecasting model TimesFM 2.5, from the package timesfm."""

from __future__ import annotations

import importlib
from statistics import NormalDist
from types import ModuleType
from typing import Any, Optional, Union

import numpy as np

from TSbench.TSdata.data import AnyData
from TSbench.TSmodels.adapters._series import SeriesAdapter

# the options of the forecasts that TimesFM recommends
DEFAULT_CONFIG = {
    "normalize_inputs": True,
    "use_continuous_quantile_head": True,
    "force_flip_invariance": True,
    "infer_is_positive": True,
    "fix_quantile_crossing": True,
}
# the options that TimesFMModel sets itself, before each forecast
ADAPTER_OPTIONS = (
    "max_context",
    "max_horizon",
    "per_core_batch_size",
    "return_backcast",
)
# TimesFM 2.5 reads at most CONTEXT_LIMIT observations and forecasts, together,
# and forecasts by patches of HORIZON_PATCH observations
CONTEXT_LIMIT = 16384
HORIZON_PATCH = 128
# the quantile forecasts of TimesFM are the mean, then the quantiles at 10 %,
# 20 %, ..., 90 %: the indexes of the 10 % and 90 % quantiles
Q10, Q90 = 1, 9


def _timesfm() -> ModuleType:
    """Return the module ``timesfm``.

    Raises:
        ImportError: If timesfm is not installed, with how to install it.

    """
    try:
        return importlib.import_module("timesfm")
    except ImportError as error:
        raise ImportError(
            "TimesFMModel needs the package timesfm: pip install 'TSbench[timesfm]'."
        ) from error


class TimesFMModel(SeriesAdapter):
    """The pretrained forecasting model TimesFM 2.5, of Google Research.

    TimesFM is a foundation model: pretrained on many series, it forecasts a
    new series from its past alone, without estimation (zero-shot). The
    package timesfm loads TimesFM 2.5, whose weights are under the Apache 2.0
    license, from the Hugging Face Hub. TimesFMModel gives it to TSbench, to
    compare it with the other forecasters of an experiment.

    `train` estimates nothing: it loads the model. `forecast` forecasts each
    dimension from the data the model holds, its context, or from its last
    ``context_length`` observations. Before each forecast, TimesFMModel sets
    the options of the model for it, with ``compile``: a model shared by
    several TimesFMModel forecasts with the options of each. The forecast is
    the point forecast of TimesFM, the median.

    With ``std=True``, the model also forecasts the standard deviation of the
    forecast as the second feature: the distance between the 10 % and 90 %
    quantiles of TimesFM, divided by that of the normal law. It is exact when
    the forecast distribution is normal, and approximate otherwise.

    Args:
        model (str or model): The model: its name on the Hugging Face Hub or
            a local path, which ``TimesFM_2p5_200M_torch.from_pretrained``
            loads, or a model of timesfm already loaded, which several models
            can share. Default is "google/timesfm-2.5-200m-pytorch", whose
            weights take 925 MB.
        std (bool): Whether to forecast the standard deviation too. Default is
            False.
        context_length (int, optional): Number of the last observations that
            the model reads. Default is all of them, up to the context that
            TimesFM supports, 16384 observations and forecasts together.
        torch_compile (bool): Whether PyTorch compiles the model when it loads
            it. Default is False: the compilation takes seconds for each size
            of the inputs, which changes with the data without
            ``context_length``, and pays off on a GPU only.
        forecast_config (dict, optional): Options of ``timesfm.ForecastConfig``,
            which replace those that TimesFM recommends: ``normalize_inputs``,
            ``use_continuous_quantile_head``, ``force_flip_invariance``,
            ``infer_is_positive`` and ``fix_quantile_crossing``, all True. The
            options ``max_context``, ``max_horizon``, ``per_core_batch_size``
            and ``return_backcast`` are set by TimesFMModel.
        **model_args: Arguments for `ForecastingModel`, such as ``dim``. The
            first entry of ``feature_label`` names the forecast feature, and
            the second, with ``std=True``, its standard deviation. Default is
            ["returns"], or ["returns", "vol"] with ``std=True``. The default
            ``name`` is the name of the model, such as
            "timesfm-2.5-200m-pytorch".

    Raises:
        ImportError: If timesfm is not installed.
        TypeError: If `model` is not a model of timesfm, or if
            `forecast_config` has an option that ``ForecastConfig`` does not.
        ValueError: If `context_length` is below 1, or if `forecast_config`
            sets an option of TimesFMModel.

    Examples:
        >>> arma = ARMA(ar=[1, -0.6], ma=[1])
        >>> arma.generate(500)
        >>> model = TimesFMModel(std=True)
        >>> model.set_data(arma.get_data())
        >>> model.train()
        >>> model.forecast(5)

    """

    model: Union[str, Any]
    context_length: Optional[int]
    torch_compile: bool
    forecast_config: dict[str, Any]

    def __init__(
        self,
        model: Union[str, Any] = "google/timesfm-2.5-200m-pytorch",
        std: bool = False,
        context_length: Optional[int] = None,
        torch_compile: bool = False,
        forecast_config: Optional[dict[str, Any]] = None,
        **model_args,
    ) -> None:
        timesfm = _timesfm()
        if isinstance(model, str):
            default_name = model.rstrip("/").split("/")[-1]
        elif hasattr(model, "compile") and hasattr(model, "forecast"):
            self._pipeline = model
            default_name = "TimesFM"
        else:
            raise TypeError(
                "`model` must be the name or the path of a model of TimesFM, or "
                f"a model of timesfm, not {type(model).__name__}."
            )
        if context_length is not None and context_length < 1:
            raise ValueError("`context_length` must be at least 1.")
        config = {**DEFAULT_CONFIG, **(forecast_config or {})}
        fixed = sorted(set(config).intersection(ADAPTER_OPTIONS))
        if fixed:
            raise ValueError(
                f"TimesFMModel sets {', '.join(fixed)} itself: "
                "`context_length` sets the context."
            )
        # an option that ForecastConfig does not have raises a TypeError
        timesfm.ForecastConfig(**config)
        self.model = model
        self.context_length = context_length
        self.torch_compile = torch_compile
        self.forecast_config = config
        if "name" not in model_args:
            model_args["name"] = default_name
        super().__init__(std=std, **model_args)

    @property
    def pipeline(self) -> Any:
        """The model of timesfm, loaded on first use.

        Raises:
            ImportError: If PyTorch is not installed.

        """
        if not hasattr(self, "_pipeline"):
            loader = getattr(_timesfm(), "TimesFM_2p5_200M_torch", None)
            if loader is None:
                raise ImportError(
                    "TimesFMModel needs PyTorch to load TimesFM: "
                    "pip install 'TSbench[timesfm]'."
                )
            self._pipeline = loader.from_pretrained(
                self.model, torch_compile=self.torch_compile
            )
        return self._pipeline

    def train(self) -> "TimesFMModel":
        """Load the model: a pretrained model estimates nothing.

        Returns:
            TimesFMModel: The model.

        """
        _ = self.pipeline
        return self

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

        """
        inputs = [y.to_numpy(dtype=float) for y in self._series()]
        if self.context_length is not None:
            inputs = [x[-self.context_length :] for x in inputs]
        # the same context for every forecast with context_length, so that a
        # compiled model keeps the size of its inputs; TimesFM masks the
        # missing start of shorter series, which does not change the forecast
        context = self.context_length or max(len(x) for x in inputs)
        horizon = -(-T // HORIZON_PATCH) * HORIZON_PATCH
        config = _timesfm().ForecastConfig(
            max_context=min(context, CONTEXT_LIMIT - horizon),
            max_horizon=T,
            per_core_batch_size=len(inputs),
            **self.forecast_config,
        )
        self.pipeline.compile(config)
        point, quantiles = self.pipeline.forecast(horizon=T, inputs=inputs)
        # (dim, T) and (dim, T, mean and 9 quantiles)
        mean = np.asarray(point, dtype=float).reshape(-1, T).T
        data: Any = mean
        if self.std:
            quantiles = np.asarray(quantiles, dtype=float)
            z = NormalDist().inv_cdf(0.9)
            std = (quantiles[..., Q90] - quantiles[..., Q10]).T / (2 * z)
            data = [mean, std]
        return self.set_data(
            data=data, reset_timestamp=reset_timestamp, collision=collision
        )
