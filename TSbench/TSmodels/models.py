"""Model module defing BaseClass and subclasses."""

from __future__ import annotations

import inspect
import json
import math
import os
import pickle
from abc import abstractmethod
from typing import Any, Optional, Type, TypeVar

import numpy as np
import pandas as pd
from numpy.random import PCG64, Generator

from TSbench.TSdata.data import AnyData, Data, size
from TSbench.TSdata.TSloader import LoaderTSdf, TSloader
from TSbench.TSmodels.point_process import Deterministic, PointProcess
from TSbench.TSmodels.utils.corr_mat import Corr_mat


class BaseModel:
    """Abstract Base model class.

    For model generating outputs or forecasting timeseries.
    Each `Basemodel` subclass needs to evaluate what to do when its
    parameters are undefined. They can have default, infer it using
    other model specific parameters or raise an error.

    Args:
        loader (TSloader, optional): Where the model keeps its data. Default is
            a loader that keeps it in memory.
        name (str, optional): Name of the model, under which it keeps its data.
            Default is the name of its class, with "-" for "_".
        dim (int): Dimension of the model. Default is 1.
        lag (int): How much lag the model uses. Default is 1.
        rg (Generator, optional): Random generator. Default is a new
            `Generator(PCG64())`.
        corr_mat (np.ndarray, optional): Correlation matrix of the noise between
            dimensions, kept as a `Corr_mat`. Default is the identity.
        point_process (PointProcess, optional): Generates the timestamps.
            Default is `Deterministic`: 0, 1, 2, ...
        dim_label (np.ndarray, optional): Names of the dimensions. Default is
            "0", "1", ...
        feature_label (np.ndarray, optional): Name of the feature, a single one.
            Default is ["returns"].

    """

    loader: TSloader
    name: str
    dim: int
    lag: int
    rg: Generator
    corr_mat: Corr_mat
    point_process: PointProcess
    dim_label: np.ndarray
    feature_label: np.ndarray

    def __init__(
        self,
        loader: Optional[TSloader] = None,
        name: Optional[str] = None,
        dim: int = 1,
        lag: int = 1,
        rg: Optional[Generator] = None,
        corr_mat: Optional[np.ndarray] = None,
        point_process: Optional[PointProcess] = None,
        dim_label: Optional[np.ndarray] = None,
        feature_label: Optional[np.ndarray] = None,
    ) -> None:
        self.dim = dim
        self.lag = lag

        if loader is None:
            # in memory, so that a model neither writes nor reads files
            loader = LoaderTSdf(path=None, datatype="Simulated")
        self.loader = loader

        self.set_name(name)
        self.set_random_generator(rg)
        self.set_corr_mat(corr_mat)
        self.set_feature_label(feature_label)
        self.set_dim_label(dim_label=dim_label)
        self.set_point_process(point_process)

    def set_name(self, name: Optional[str] = None) -> None:
        self._name = name

    def set_point_process(self, point_process: Optional[PointProcess] = None) -> None:
        if point_process is None:
            point_process = Deterministic()
        self.point_process = point_process

    def set_random_generator(self, rg: Optional[Generator] = None) -> None:
        if rg is None:
            rg = Generator(PCG64())
        self.rg = rg

    def set_corr_mat(self, mat: Optional[np.ndarray] = None) -> None:
        if mat is None:
            self.corr_mat = Corr_mat(dim=self.dim, rg=self.rg)
            # `Corr_mat` starts from a random matrix
            self.corr_mat.uncorrelated()
        elif mat is not None:
            self.corr_mat = Corr_mat(mat=mat, rg=self.rg)

    def set_feature_label(self, feature_label: Optional[np.ndarray] = None) -> None:
        if feature_label is None:
            feature_label = np.array(["returns"])
        if len(feature_label) != 1:
            raise ValueError("Need 'feature_label' with 1 entry")
        self.feature_label = feature_label

    def set_dim_label(self, dim_label: Optional[np.ndarray] = None) -> None:
        if dim_label is None:
            dim_label = np.array(list(map(str, np.arange(self.dim))))
        elif len(dim_label) != self.dim:
            raise ValueError("Dimension mismatch between `dim_label` and `dim`")

        self.dim_label = dim_label

    def __str__(self) -> str:
        """Model basic string info."""
        if self._name is None:
            self._name = type(self).__name__.replace("_", "-")
        return self._name

    def __repr__(self) -> str:
        """Model representation."""
        return str(self)

    def get_timestamp(
        self,
        start: Optional[int] = None,
        start_index: Optional[int] = None,
        end: Optional[int | str] = None,
        end_index: Optional[int] = None,
    ) -> np.ndarray:
        return self.loader.get_timestamp(
            start=start,
            start_index=start_index,
            end=end,
            end_index=end_index,
            IDs=np.array([str(self)]),
        )

    def get_data(
        self,
        tstype: Type[Data] = pd.DataFrame,
        start: Optional[int | str] = None,
        start_index: Optional[int] = None,
        end: Optional[int | str] = None,
        end_index: Optional[int] = None,
        timestamps: Optional[slice | np.ndarray] = None,
        dims: Optional[np.ndarray] = None,
        features: Optional[np.ndarray] = None,
    ) -> Data:
        """Get the model's data.

        For format LoaderTSdf return the time series For format other
        than LoaderTSdf, returns only the observations of the time
        series.

        """
        return self.loader.get_timeseries(
            IDs=np.array([str(self)]),
            start=start,
            start_index=start_index,
            end=end,
            end_index=end_index,
            timestamps=timestamps,
            dims=dims,
            features=features,
            tstype=tstype,
        )

    def set_data(
        self,
        data: Optional[AnyData] = None,
        reset_timestamp: bool = True,
        collision: str = "overwrite",
    ) -> AnyData:
        """Set model's data using loader.

        For format LoaderTSdf set the timeseries. For data of type
        other than LoaderTSdf, it assumes that data represents
        observations of the timeseries.

        Args:
            data (AnyData, optional): The data. None or empty data removes the
                model's data. Of a DataFrame that has every feature of
                `feature_label` among its columns, the model keeps these
                features, in this order: a model can take a series with more
                features than its own, such as a forecaster of the returns of
                a GARCH series, which also holds "vol".
            reset_timestamp (bool): For data without timestamps, such as an
                array, whether they start at 0 (default) or after the last
                timestamp of the model's data. A DataFrame with timestamps,
                such as one from a loader, keeps them, so that a forecast
                continues after them.
            collision (str): See `TSloader.add_data`.

        """
        if data is None or size(data) == 0:
            self.point_process.set_current_timestamp(current_timestamp=0)
            self.loader.add_data(data=None, ID=str(self), collision=collision)
            return self.get_data()
        if isinstance(data, pd.DataFrame) and set(self.feature_label) <= set(
            data.columns
        ):
            # the features of the model, by name
            data = data[list(self.feature_label)]
        if reset_timestamp:
            self.point_process.set_current_timestamp(current_timestamp=0)
        else:
            self.point_process.set_current_timestamp(
                current_timestamp=self.get_timestamp(start_index=-1)[0] + 1
            )
        timestamp = self.point_process.generate_timestamp(nb_points=size(data))

        self.loader.add_data(
            data=data,
            ID=str(self),
            timestamp=timestamp,
            collision=collision,
            dim_label=self.dim_label,
            feature_label=self.feature_label,
        )
        return self.get_data()

    def register_data(
        self,
        loader: TSloader,
        ID: Optional[str] = None,
        append_to_feature: Optional[str] = None,
        feature_label: Optional[np.ndarray] = None,
        collision="update",
    ) -> AnyData:
        """Record outputs from model to an external loader.

        Record data under given ID (used for data forecast).
        If None, it records under its own name (used for data generated)

        Args:
            loader (TSloader): Loader where to record the data.
            ID (str, optional): ID of the data. Default is the model's name.
            append_to_feature (str, optional): Suffix added to every feature
                name, after "_".
            feature_label (np.ndarray, optional): Feature names. Default is the
                model's `feature_label`.
            collision (str, optional): See `TSloader.add_data`.

        """
        ## record with ID and feature_label from the model (used for generated data)
        data = self.get_data()
        if ID is None:
            ID = str(self)

        if feature_label is None:
            feature_label = self.feature_label
        if append_to_feature is not None:
            feature_label = np.array(
                [feature + "_" + append_to_feature for feature in feature_label]
            )

        if data.shape[1] != len(feature_label):
            raise ValueError("Need the same length of data as the lenght of feature .")

        loader.add_data(
            data=data, ID=ID, feature_label=feature_label, collision=collision
        )
        return loader.df

    def params(self) -> dict[str, Any]:
        """Constructor arguments that describe the model.

        `type(model)(**model.params())` builds the same model. The loader, the
        random generator and the point process are left out, so that the new
        model gets its own.

        Returns:
            dict[str, Any]: Arguments for the constructor.

        """
        names = []
        for cls in type(self).__mro__:
            init = cls.__dict__.get("__init__")
            if init is None:
                continue
            for parameter in inspect.signature(init).parameters.values():
                if parameter.kind in (
                    parameter.POSITIONAL_OR_KEYWORD,
                    parameter.KEYWORD_ONLY,
                ) and parameter.name not in names:
                    names.append(parameter.name)

        params = {
            name: getattr(self, name)
            for name in names
            if name not in ("self", "loader", "rg", "point_process")
            and hasattr(self, name)
        }
        params["name"] = self._name
        params["corr_mat"] = self.corr_mat.mat
        return params

    def save_model(self, filename: str) -> None:
        """Save model.

        If to be reuse in Python, "pickle" is prefered.

        Caution: With json there is loss of information. Only the parameters
        of `params` that JSON can hold are saved: numbers, strings, arrays and
        lists of them.

        Args:
            filename (str): Name of pickle file where to save.
        """
        _, ext = os.path.splitext(filename)
        if ext == ".pkl" or ext == ".pickle":
            with open(filename, "wb") as f:
                pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        elif ext == ".json":
            params = {}
            for name, value in self.params().items():
                if isinstance(value, np.ndarray):
                    value = value.tolist()
                elif isinstance(value, np.generic):
                    value = value.item()
                try:
                    json.dumps(value)
                except (TypeError, ValueError):
                    continue  # such as a list of GARCH models or a callable
                params[name] = value
            with open(filename, "w") as f:
                json.dump(params, f, sort_keys=True, indent=4)
        else:
            raise ValueError("Unsupported extension type.")

    SubModel = TypeVar("SubModel", bound="BaseModel")

    @classmethod
    def load_model(cls: Type[SubModel], filename: str) -> SubModel:
        """Load model.

        "pickle" is prefered to load the exact model.

        Caution: json does not differentiate between list and array. Lists
        that are not empty are read back as arrays.

        Args:
            filename (str): Name of pickle file where to save.
        """
        _, ext = os.path.splitext(filename)
        if ext == ".pkl" or ext == ".pickle":
            with open(filename, "rb") as f:
                return pickle.load(f)
        elif ext == ".json":
            with open(filename, "r") as f:
                params = json.load(f)
            return cls(
                **{
                    name: np.array(value)
                    if isinstance(value, list) and len(value) > 0
                    else value
                    for name, value in params.items()
                }
            )
        else:
            raise ValueError("Unsupported extension type.")


class GeneratorModel(BaseModel):
    """Model used to generate timeseries.

    For model generating outputs.

    Args:
        **model_args: Arguments for `BaseModel`, such as `dim`, `lag` and
            `corr_mat`.

    """

    def __init__(self, **model_args) -> None:
        super().__init__(**model_args)

    def init_length(self) -> int:
        """Length to initialize `self.timeseries`."""
        return self.lag

    @abstractmethod
    def generate(
        self, N: int, reset_timestamp: bool = True, collision: str = "overwrite"
    ) -> AnyData:
        """Generate `N` observations.

        Args:
            N (int): Number of observations to generate.
            reset_timestamp (bool): Whether the timestamps start at 0 (default)
                or after the last timestamp of the model's data.
            collision (str): What to do with the model's data, as in
                `TSloader.add_data`. The default, 'overwrite', replaces it.

        Returns:
            AnyData: The data of the model, which holds the generated series.
        """
        pass

    def conditional_forecast(self, history: np.ndarray, T: int) -> np.ndarray:
        """Optimal forecast of the next `T` observations, knowing the process.

        `Oracle` forecasts with it. The forecasts of the returns are their
        conditional means, and those of the volatility features the conditional
        standard deviations (or the Cholesky factor of the conditional
        covariance, for features such as "vol0" and "vol1").

        Args:
            history (np.ndarray): The observations of the series, of shape
                `(n, dim, features)`, with the features of `feature_label`, in
                this order.
            T (int): Number of observations to forecast.

        Returns:
            np.ndarray: The forecasts, of shape `(T, dim, features)`, with the
                features of `oracle_feature_label`.

        Raises:
            NotImplementedError: If the model has no oracle forecast.

        """
        raise NotImplementedError(
            f"{type(self).__name__} has no oracle forecast (conditional_forecast)"
        )

    def oracle_feature_label(self) -> np.ndarray:
        """Features of `conditional_forecast`.

        Those of the model, and "vol", the conditional standard deviation, for a
        model with no volatility feature.

        Returns:
            np.ndarray: The names of the features.

        """
        features = list(self.feature_label)
        if not any(str(feature).startswith("vol") for feature in features):
            features.append("vol")
        return np.array(features)


class ForecastingModel(BaseModel):
    """Model used to forecast timeseries.

    For all model forecasting timeseries.

    Args:
        **model_args: Arguments for `BaseModel`, such as `dim`, `lag` and
            `corr_mat`.

    """

    def __init__(self, **model_args) -> None:
        super().__init__(**model_args)

    @abstractmethod
    def train(self) -> "BaseModel":
        """Train the model on the data it holds.

        Returns:
            BaseModel: The model, trained.

        """
        pass

    @abstractmethod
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
            AnyData: The data of the model, which holds the `T` forecasts.
        """
        pass

    def rolling_forecast(
        self,
        T: int,
        batch_size: int = 1,
        window_size: int = 0,
        train: bool = False,
        side: str = "before",
    ) -> AnyData:
        """Rolling forecast a timeseries.

        rounding (default = "before") : Control the behavior when
            T/batch_size != 0, does it stop 'before' T (default) or
            'after' T.

        window_size (default = 0) : How much data to preserve. By
            default 0 to keep all data, i.e. doing an expanding window
            forecast.

        """
        # How to round forecast
        if side == "before":
            T = math.floor(T / batch_size) * batch_size

        # start at last forecast timestamp
        rolling_forecast = pd.DataFrame()
        for _ in range(0, T, batch_size):
            # input
            self.set_data(self.get_data(start_index=-window_size))
            if train:
                self.train()
            self.forecast(batch_size, reset_timestamp=False, collision="update")

            # output
            forecast = self.get_data(start_index=-batch_size)
            rolling_forecast = pd.concat([rolling_forecast, forecast])
        self.set_data(rolling_forecast)
        return self.get_data()


class Model(GeneratorModel, ForecastingModel):
    """Model class.

    For model generating outputs and forecasting data.

    Args:
        **model_args: Arguments for `BaseModel`, such as `dim`, `lag` and
            `corr_mat`.
    """

    def __init__(self, **model_args) -> None:
        super().__init__(**model_args)
