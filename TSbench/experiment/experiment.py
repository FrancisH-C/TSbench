import inspect
import itertools
import re
import zlib

from TSbench.TSdata.TSloader import LoaderTSdf, LoadersProcess
from TSbench.experiment.config import (
    METRIC_CONTEXT,
    ExperimentConfig,
    metric_name,
    required_metric_arguments,
)
from TSbench.metrics.comparison import (
    diebold_mariano,
    model_confidence_set,
    pointwise_loss,
)
import numpy as np
import pandas as pd
from numpy.random import PCG64, Generator


class Experiment:
    """Benchmarking pipeline.

    Stages: initialize, preprocess, generate, train, forecast, output.
    Configured from a typed :class:`ExperimentConfig`; the config's
    dataclasses (``general``/``generate``/``train``/``forecast``/``output``)
    are read directly as the pipeline's stage definitions, while the built
    ``LoadersProcess`` objects (runtime state) live on attributes.

    """

    def __init__(self, config):
        """Initialize Experiment from a configuration.

        Args:
            config (ExperimentConfig): Typed experiment configuration. Its
                stages are stored as attributes (``self.general``,
                ``self.generate``, ...) and the pre-/run-/output
                ``LoadersProcess`` objects are built on attributes
                (``self._pre_process``, ``self._run_process``,
                ``self._output_process``).

        Raises:
            TypeError: If ``config`` is not an :class:`ExperimentConfig`.

        """
        if not isinstance(config, ExperimentConfig):
            raise TypeError(
                f"Experiment requires an ExperimentConfig; got {type(config).__name__}."
            )
        self.config = config
        self.general = config.general
        self.generate = config.generate
        self.train = config.train
        self.forecast = config.forecast
        self.output = config.output
        self.initialize = config.initialize or self._default_initialize()

        self._configure_device()
        self._pre_process = self._build_process(config.pre_process)
        self._run_process = self._build_process(config.run_process)
        self._output_loader, self._output_process = self._build_output_process()

    def _default_initialize(self):
        """Build the default dataset-restart initialize callable."""
        datatype = self.general.datatype
        path = self.general.data_path

        def initialize():
            LoaderTSdf(datatype=datatype, path=path).restart_dataset()

        return initialize

    def _configure_device(self):
        """Apply device configuration from ``self.general``."""
        import os

        device = self.general.device
        if device is None:
            return
        device = device.lower().strip()
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        elif device.startswith("gpu"):
            parts = device.split(":")
            gpu_id = parts[1] if len(parts) > 1 else "0"
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

    def _build_process(self, process):
        """Build a ``LoadersProcess`` for a pre-/run-process stage.

        Args:
            process (Process | None): Advanced stage config, or ``None`` for
                the default (no per-DataFrame / per-split transform, a fresh
                output loader at ``data_path``).

        Returns:
            LoadersProcess: Process bound to ``self.general``'s paths and
            parallelism options.

        """
        process_df = process.process_df if process is not None else None
        process_split = process.process_split if process is not None else None
        output_loader = process.output_loader if process is not None else None
        if output_loader is None:
            output_loader = LoaderTSdf(
                datatype=self.general.datatype, path=self.general.data_path
            )
        return LoadersProcess(
            data_path=self.general.data_path,
            datatype=self.general.datatype,
            output_loader=output_loader,
            n_jobs=self.general.n_jobs,
            n_input_loaders=self.general.n_input_loaders,
            process_df=process_df,
            process_split=process_split,
        )

    def _build_output_process(self):
        """Build the output loader and its ``LoadersProcess``.

        The output loader is written to ``output_path`` (which defaults to
        ``data_path``) and is reused by ``_evaluate_metrics`` and
        ``get_output_loader``.

        Returns:
            tuple: ``(output_loader, output_process)``.

        """
        output = self.output
        output_loader = output.output_loader
        if output_loader is None:
            output_loader = LoaderTSdf(
                datatype=self.general.datatype, path=self.general.output_path
            )
        process = LoadersProcess(
            data_path=self.general.data_path,
            datatype=self.general.datatype,
            output_loader=output_loader,
            n_jobs=self.general.n_jobs,
            n_input_loaders=self.general.n_input_loaders,
            process_df=output.process_df,
            process_split=output.process_split,
        )
        return output_loader, process

    def configure_run_models(self, generate, train, forecast, write=True):
        """Build a closure that runs generate/train/forecast on a loader.

        The returned closure matches the ``process_split`` signature expected
        by ``LoadersProcess``: it takes a single ``input_loader`` argument.
        The output loader is the run-process loader (``self._run_process``).

        If ``self.train.rolling`` is set, training/forecasting use a sliding
        window along one index axis (ID or timestamp) instead of training
        independently per ID. See ``_rolling_window`` for details.

        Args:
            generate (bool): Whether to run the generation step.
            train (bool): Whether to run the training step.
            forecast (bool): Whether to run the forecasting step.
            write (bool): Whether to write results to disk.

        Returns:
            Callable: A function ``(input_loader) -> None``.

        """
        output_loader = self._run_process.output_loader

        def run_models(input_loader):
            if generate:
                # The dataset is read before generating, so that no model
                # generates from the series of another, which can hold other
                # features.
                source_IDs = input_loader.get_IDs()
                if not self.generate.id_wise:
                    source_df = input_loader.get_df(
                        **self.generate.input_loaders_params
                    )
                loaders = (input_loader, output_loader)
                for model in self.generate.models:
                    if self.generate.id_wise:
                        for ID in source_IDs:
                            df = input_loader.get_df(
                                IDs=ID, **self.generate.input_loaders_params
                            )
                            # features of the other IDs are all NaN for this one
                            df = df.dropna(axis=1, how="all")
                            # one series per source ID, named like the features
                            # of a forecast: f"{feature}_{model}"
                            self._generate_replications(
                                model, f"{ID}_{model}", df, loaders
                            )
                    else:
                        self._generate_replications(
                            model, str(model), source_df, loaders
                        )

            rolling = self.train.rolling

            if rolling and (train or forecast):
                self._rolling_window(
                    input_loader, output_loader, rolling, 0, train, forecast
                )
            else:
                # Standard per-ID train/forecast
                for ID in input_loader.get_IDs():
                    if train:
                        for model in self.train.models:
                            df = input_loader.get_df(
                                IDs=ID, **self.train.input_loaders_params
                            )
                            model.set_data(df)
                            model.train(**self.train.params)
                    if forecast:
                        for model in self.forecast.models:
                            df = input_loader.get_df(
                                IDs=ID, **self.forecast.input_loaders_params
                            )
                            model.set_data(df)
                            model.forecast(**self.forecast.params)
                            model.register_data(
                                output_loader,
                                append_to_feature=str(model),
                                ID=ID,
                            )
            if write:
                output_loader.write()

        return run_models

    def _replication_IDs(self, ID):
        """IDs of the replications of the series ``ID``.

        Without replications, the series keeps its ID. Otherwise, replication
        ``k`` is ``f"{ID}_rep{k}"``, with ``k`` zero-padded so that the IDs
        sort in the order of the replications.
        """
        replications = self.generate.replications
        if replications == 1:
            return [ID]
        width = len(str(replications - 1))
        return [f"{ID}_rep{k:0{width}d}" for k in range(replications)]

    def _split_replication_ID(self, ID):
        """Return ``(series, replication)`` for an ID of the dataset.

        An ID that is not a replication of a series generated by a model of
        the generation stage, such as a source ID of an ``id_wise``
        generation, is its own series, replication 0.
        """
        replications = self.generate.replications
        if replications > 1:
            width = len(str(replications - 1))
            match = re.fullmatch(rf"(.*)_rep(\d{{{width}}})", str(ID))
            if match and int(match.group(2)) < replications:
                series = match.group(1)
                names = [str(model) for model in self.generate.models]
                if series in names or (
                    self.generate.id_wise
                    and any(series.endswith(f"_{name}") for name in names)
                ):
                    return series, int(match.group(2))
        return str(ID), 0

    def _generate_replications(self, model, ID, source_df, loaders):
        """Generate every replication of the series ``ID`` with ``model``.

        Each replication starts from ``source_df``, is generated with the
        generation stage's ``params``, and is registered in every loader of
        ``loaders`` under its ID (see ``_replication_IDs``). With a ``seed``,
        replication ``k`` draws from a generator seeded from the seed, ``ID``
        and ``k``; the model gets its own generator back afterwards.
        """
        seed = self.generate.seed
        rg = model.rg
        try:
            for k, replication_ID in enumerate(self._replication_IDs(ID)):
                if seed is not None:
                    # crc32, unlike hash(), gives the same key in every run
                    seed_sequence = np.random.SeedSequence(
                        seed, spawn_key=(zlib.crc32(ID.encode()), k)
                    )
                    model.set_random_generator(Generator(PCG64(seed_sequence)))
                model.set_data(source_df)
                model.generate(**self.generate.params)
                for loader in loaders:
                    model.register_data(loader, ID=replication_ID)
        finally:
            model.set_random_generator(rg)

    def _axis_values(self, input_loader, axis, unit=None, scope_ids=None):
        """Sorted unique values along the rolling ``axis``.

        For ``axis="ID"`` returns the IDs (restricted to ``scope_ids`` when
        given); for ``axis="timestamp"`` returns the timestamps of the single ID
        ``unit``.
        """
        if axis == "ID":
            ids = list(input_loader.get_IDs())
            if scope_ids is not None:
                scope = set(scope_ids)
                ids = [i for i in ids if i in scope]
            return ids
        return list(input_loader.get_timestamp(IDs=np.array([unit]), unique=True))

    def _iter_windows(self, values, rolling):
        """Yield ``(train_vals, val_vals, test_vals)`` for each window position.

        Honors fixed vs expanding training windows (see :class:`RollingWindow`):
        the test slice slides by ``step_size``; the train slice is the
        ``train_size`` values before the validation slice (fixed) or grows from
        the start capped at ``max_train_size`` (expanding), starting once at
        least ``min_window_size`` (default ``train_size``) values are available.
        """
        n = len(values)
        train_size = rolling.train_size
        val_size = rolling.val_size
        test_size = rolling.test_size
        min_window = rolling.min_window_size or train_size

        first = (min_window if rolling.expanding else train_size) + val_size
        for test_start in range(first, n - test_size + 1, rolling.step_size):
            test_vals = values[test_start : test_start + test_size]
            val_start = test_start - val_size
            val_vals = values[val_start:test_start]
            if rolling.expanding:
                if rolling.max_train_size is None:
                    train_lo = 0
                else:
                    train_lo = max(0, val_start - rolling.max_train_size)
            else:
                train_lo = val_start - train_size
            if train_lo < 0:
                continue
            train_vals = values[train_lo:val_start]
            if len(train_vals) < min_window:
                continue
            yield train_vals, val_vals, test_vals

    def _rolling_window(
        self, input_loader, output_loader, levels, level, train, forecast,
        scope_ids=None,
    ):
        """Nested sliding-window train/forecast along the configured axes.

        ``levels`` is the ``Stage.rolling`` list (outermost first). This
        processes ``levels[level]``: it slides windows along that level's axis,
        (re)fits the train-stage models on each training slice when ``retrain``
        is set, and for each test slice either forecasts directly (the last
        level) or recurses into the next level restricted to that test slice's
        IDs. The model is shared across levels, so a deeper level with
        ``retrain=False`` forecasts with the model an outer level trained (use
        the same model instance in the train and forecast stages).

        See :class:`RollingWindow` for axis and window-sizing semantics.

        Args:
            input_loader: Input loader for the current split.
            output_loader: Output loader for writing forecasts.
            levels (list[RollingWindow]): The nesting (outermost first).
            level (int): Index of the level being processed.
            train (bool): Whether to run training.
            forecast (bool): Whether to run forecasting.
            scope_ids: Restrict to these IDs (set by an outer level); ``None`` =
                all IDs.

        """
        rolling = levels[level]
        axis = rolling.axis
        is_leaf = level == len(levels) - 1

        # Held-fixed grouping: ID axis is a single pass; timestamp axis rolls
        # within each ID (dims kept together).
        if axis == "ID":
            units = [None]
        else:
            units = list(
                input_loader.get_IDs() if scope_ids is None else scope_ids
            )

        for unit in units:
            values = self._axis_values(input_loader, axis, unit, scope_ids)
            for train_vals, val_vals, test_vals in self._iter_windows(values, rolling):
                if train and rolling.retrain:
                    self._fit_window(
                        input_loader, axis, unit, train_vals, val_vals,
                        rolling.min_rows,
                    )
                if forecast:
                    if is_leaf:
                        self._forecast_window(
                            input_loader, output_loader, axis, unit,
                            train_vals, val_vals, test_vals, rolling.min_rows,
                        )
                    else:
                        inner_scope = list(test_vals) if axis == "ID" else [unit]
                        self._rolling_window(
                            input_loader, output_loader, levels, level + 1,
                            train, forecast, scope_ids=inner_scope,
                        )

    def _axis_slice(self, input_loader, axis, unit, vals, params):
        """Loader frame for ``vals`` along ``axis`` (``None`` if ``vals`` empty)."""
        if len(vals) == 0:
            return None
        if axis == "ID":
            return input_loader.get_df(IDs=np.array(list(vals)), **params)
        return input_loader.get_df(
            IDs=unit, timestamps=np.array(list(vals)), **params
        )

    def _fit_window(self, input_loader, axis, unit, train_vals, val_vals, min_rows):
        """Fit the train-stage models on one window's train (+ val) slice."""
        params = self.train.input_loaders_params
        for model in self.train.models:
            train_df = self._axis_slice(input_loader, axis, unit, train_vals, params)
            if train_df is None or (min_rows > 0 and train_df.shape[0] < min_rows):
                continue
            model.set_data(train_df)
            if len(val_vals) and hasattr(model, "set_validation_data"):
                val_df = self._axis_slice(input_loader, axis, unit, val_vals, params)
                if val_df is not None and not (
                    min_rows > 0 and val_df.shape[0] < min_rows
                ):
                    model.set_validation_data(val_df)
            model.train(**self.train.params)

    def _forecast_window(
        self, input_loader, output_loader, axis, unit,
        train_vals, val_vals, test_vals, min_rows,
    ):
        """Forecast one window's test slice and write it to the output loader.

        - ``axis="ID"``: apply each model to each held-out test ID's own series,
          using the forecast stage's ``params``.
        - ``axis="timestamp"``: seed the train+val context, forecast
          ``len(test_vals)`` steps, and place them at the real test timestamps
          (``set_data`` re-stamps from zero, so forecasts are placed explicitly
          to stay aligned with the ground truth for metric pairing).
        """
        if axis == "ID":
            for model in self.forecast.models:
                for ID in test_vals:
                    df = input_loader.get_df(
                        IDs=ID, **self.forecast.input_loaders_params
                    )
                    if min_rows > 0 and df.shape[0] < min_rows:
                        continue
                    model.set_data(df)
                    model.forecast(**self.forecast.params)
                    model.register_data(
                        output_loader, append_to_feature=str(model), ID=ID,
                    )
            return

        context_vals = np.array(list(train_vals) + list(val_vals))
        test_timestamps = np.array(test_vals)
        for model in self.forecast.models:
            model.set_data(input_loader.get_df(IDs=unit, timestamps=context_vals))
            model.forecast(T=len(test_vals))
            predictions = model.get_data(tstype=np.ndarray)
            out_features = np.array(
                [f"{feature}_{model}" for feature in model.feature_label]
            )
            output_loader.add_data(
                data=predictions,
                ID=unit,
                timestamp=test_timestamps,
                dim_label=model.dim_label,
                feature_label=out_features,
                collision="update",
            )

    def _resolve_stages(
        self, initialize, pre_process, generate, train, forecast, output
    ):
        """Resolve which stages to run, auto-detecting when no flag is set.

        If every flag is ``None``, run all stages that have work configured
        (a pre-process transform, configured models, or output). The
        initialization runs if the config gives an ``initialize`` callable,
        or if the experiment generates its own data (a generate stage with
        models, not ``id_wise``): the default initialization deletes the
        dataset, so it never runs on its own over data the experiment reads.
        If any flag is explicitly set, the unspecified flags default to
        ``False``.

        Returns:
            dict: Mapping stage name to bool.

        """
        raw = {
            "initialize": initialize,
            "pre_process": pre_process,
            "generate": generate,
            "train": train,
            "forecast": forecast,
            "output": output,
        }
        if any(v is not None for v in raw.values()):
            return {k: bool(v) for k, v in raw.items()}

        pre = self.config.pre_process
        generates_from_scratch = (
            bool(self.generate.models) and not self.generate.id_wise
        )
        return {
            "initialize": self.config.initialize is not None or generates_from_scratch,
            "pre_process": pre is not None
            and (pre.process_df is not None or pre.process_split is not None),
            "generate": bool(self.generate.models),
            "train": bool(self.train.models),
            "forecast": bool(self.forecast.models),
            "output": True,
        }

    def run(
        self,
        initialize=None,
        pre_process=None,
        generate=None,
        train=None,
        forecast=None,
        output=None,
    ):
        """Execute the experiment pipeline.

        With no arguments, every configured stage runs (auto-detected). Pass
        ``True``/``False`` to any flag to select a subset; the other
        unspecified flags then default to ``False``.

        Without an ``initialize`` callable in the config, the initialization
        deletes the dataset at ``data_path``. With no arguments, it then runs
        only if the experiment generates its own data; see
        ``_resolve_stages``.

        Args:
            initialize (bool, optional): Run the initialization function.
            pre_process (bool, optional): Run the pre-processing stage.
            generate (bool, optional): Run model generation.
            train (bool, optional): Run model training.
            forecast (bool, optional): Run model forecasting.
            output (bool, optional): Run the output/post-processing stage.

        """
        stages = self._resolve_stages(
            initialize, pre_process, generate, train, forecast, output
        )

        if stages["initialize"]:
            self.initialize()

        if stages["pre_process"]:
            self._pre_process.run_process(write=True)

        if stages["generate"] or stages["train"] or stages["forecast"]:
            run_models = self.configure_run_models(
                stages["generate"], stages["train"], stages["forecast"], write=True
            )
            self._run_process.process_split = run_models
            self._run_process.run_process(write=True)

        if stages["output"]:
            self._output_process.reload()
            self._output_process.run_process(write=True)
            self._results = self._evaluate_metrics()

    def compute_metrics(self, y_true, y_pred, feature=None, **context):
        """Evaluate the configured metrics on the given arrays.

        Args:
            y_true (np.ndarray): Ground truth values.
            y_pred (np.ndarray): Predicted values.
            feature (str, optional): The feature of the values, which selects
                its metrics when ``Output.metrics`` is a dict.
            **context: ``y_train`` and ``std``, for the metrics that take them
                (see :class:`Output`). A metric that needs one that is missing
                or None is left out.

        Returns:
            dict: Mapping from metric name (see ``metric_name``) to computed
            value, or empty dict if no metrics apply.

        """
        results = {}
        for fn in self._metrics_of(feature):
            score = _score(fn, y_true, y_pred, context)
            if score is not None:
                results[metric_name(fn)] = score
        return results

    def _metrics_of(self, feature):
        """The metrics scored on ``feature`` (see ``Output.metrics``)."""
        metrics = self.output.metrics
        if not metrics:
            return []
        if isinstance(metrics, dict):
            return metrics.get(feature, [])
        return metrics

    def _evaluate_metrics(self):
        """Compute configured metrics on forecast results.

        For each ID in the output loader, compares the base feature
        (e.g. ``"returns"``) against each forecast feature (e.g.
        ``"returns_ARMA"``). A forecast feature is named
        ``f"{feature}_{model}"`` for a model of the forecast stage, so the
        pairs are found from the models' names: feature and model names may
        contain ``"_"``. Results are keyed by ``(ID, model, metric)``.

        The output data is read from disk, every split of it: see
        ``_output_df``.

        A metric that takes ``y_train`` gets the actual values of the feature
        before its first forecast, and one that takes ``std`` the forecast of
        the feature that ``Output.std_features`` names (see :class:`Output`).

        Returns:
            dict: Nested dict ``{ID: {model: {feature: {metric_name:
            value}}}}``, where ``feature`` is the forecast feature without the
            model's name, or empty dict if no metrics are configured.

        """
        metrics_fns = self.output.metrics
        if not metrics_fns:
            return {}

        results = {}
        try:
            df = self._output_df()
        except Exception:
            return {}

        if df is None or df.empty:
            return {}

        pairs = self._forecast_features(df)
        std_features = self.output.std_features

        for ID in np.unique(df.index.get_level_values("ID")):
            results[ID] = {}
            id_df = df.xs(ID, level="ID")
            for ff, base, model_name in pairs:
                metrics = self._metrics_of(base)
                if not metrics:
                    continue
                y_true = id_df[base].to_numpy(dtype=float)
                y_pred = id_df[ff].to_numpy(dtype=float)
                mask = ~(np.isnan(y_true) | np.isnan(y_pred))
                if mask.sum() == 0:
                    continue
                needs = set().union(*(_accepted_arguments(fn) for fn in metrics))
                y_train = None
                if "y_train" in needs:
                    y_train = self._training_values(id_df[base], id_df[ff])
                std = None
                std_ff = f"{std_features.get(base)}_{model_name}"
                if "std" in needs and std_ff in id_df.columns:
                    std = id_df[std_ff].to_numpy(dtype=float)
                scores = {}
                for fn in metrics:
                    keep = mask
                    context = {"y_train": y_train}
                    if std is not None and "std" in _accepted_arguments(fn):
                        # the values where the deviation is known too
                        keep = mask & ~np.isnan(std)
                        context["std"] = std[keep]
                    if not keep.any():
                        continue
                    score = _score(fn, y_true[keep], y_pred[keep], context)
                    if score is not None:
                        scores[metric_name(fn)] = score
                if scores:
                    results[ID].setdefault(model_name, {})[base] = scores

        return results

    def _training_values(self, actual, forecast):
        """The actual values before the first forecast, in time order.

        Args:
            actual (pd.Series): The actual values of a feature of an ID,
                indexed by ``(timestamp, dim)``.
            forecast (pd.Series): A forecast of them, with the same index.

        Returns:
            np.ndarray: Of shape ``(n,)``, or ``(n, d)`` for ``d`` dimensions:
            one row per timestamp before the first timestamp of the forecast
            where the actual values are known.

        """
        timestamps = forecast.dropna().index.get_level_values("timestamp")
        wide = actual.unstack("dim")
        wide = wide[wide.index < timestamps.min()].dropna()
        values = wide.to_numpy(dtype=float)
        return values[:, 0] if values.shape[1] == 1 else values

    def _forecast_features(self, df):
        """The forecast features of ``df``, with what they forecast.

        Returns:
            list: ``(forecast feature, base feature, model name)`` for every
            feature of ``df`` named ``f"{base}_{model}"``, where ``base`` is
            a feature of ``df`` and ``model`` the name of a model of the
            forecast stage.

        """
        features = df.columns.tolist() if hasattr(df, "columns") else []
        model_names = list(dict.fromkeys(str(m) for m in self.forecast.models))
        pairs = []
        for ff in features:
            for model_name in model_names:
                suffix = "_" + model_name
                base = ff[: -len(suffix)]
                if ff.endswith(suffix) and base in features:
                    pairs.append((ff, base, model_name))
                    break
        return pairs

    def _output_df(self):
        """Return the output data, every split of it.

        The output process writes each split to disk. The experiment's output
        loader holds at most the last split it processed, and none of them
        when joblib workers processed copies of it, with
        ``n_input_loaders > 1``: the splits are read again from disk.

        Returns:
            pd.DataFrame: The output data. For an output loader without a
            path, the data it holds.

        """
        loader = self._output_loader
        if loader.path is None:
            return loader.get_df()
        reader = type(loader)(path=loader.path, datatype=loader.datatype)
        dfs = []
        for split in reader.get_split_pattern():
            reader.set_current_split(split)
            dfs.append(reader.get_df())
        return pd.concat(dfs) if dfs else reader.get_df()

    @property
    def results(self):
        """Metric results from the last ``run(output=True)`` call.

        Returns:
            dict: ``{ID: {model: {metric_name: value}}}``, or empty dict.

        """
        return getattr(self, "_results", {})

    def results_frame(self):
        """Metric results as a table, one row per ID, model, feature and metric.

        A replication of a series (see ``Stage.replications``) is a row of its
        own: ``series`` is the ID of the series without replications, and
        ``replication`` the index of the replication, 0 for a series that is
        not replicated.

        Returns:
            pd.DataFrame: The columns ``series``, ``replication``, ``ID``,
            ``model``, ``feature``, ``metric`` and ``value``, from
            ``results``.

        """
        rows = []
        for ID, per_model in self.results.items():
            series, replication = self._split_replication_ID(ID)
            for model, per_feature in per_model.items():
                for feature, scores in per_feature.items():
                    for metric, value in scores.items():
                        rows.append(
                            (series, replication, ID, model, feature, metric, value)
                        )
        return pd.DataFrame(
            rows,
            columns=[
                "series", "replication", "ID", "model", "feature", "metric",
                "value",
            ],
        )

    def summary(self):
        """Statistics of the metrics over the replications of each series.

        Returns:
            pd.DataFrame: Indexed by ``(series, model, feature, metric)``,
            with the columns ``n`` (number of replications with a value),
            ``mean``, ``std`` (sample standard deviation, NaN for one
            replication) and ``se`` (standard error of the mean,
            ``std / sqrt(n)``).

        """
        values = self.results_frame().groupby(
            ["series", "model", "feature", "metric"], sort=False
        )["value"]
        summary = values.agg(n="count", mean="mean", std="std")
        summary["se"] = summary["std"] / np.sqrt(summary["n"])
        return summary

    def excess_loss(self, reference=None):
        """The loss of each model in excess of that of a reference, the oracle.

        The metrics are losses: lower is better. Against the oracle, which
        forecasts with the true process (see ``TSbench.TSmodels.Oracle``), the
        excess loss of a model is the part of its loss that a better model
        could remove, and its ratio how many times the loss of the oracle it
        is. The excess is computed in each replication, before any average, so
        that the noise that the model and the reference share cancels.

        Args:
            reference (str, optional): The name of the reference model. By
                default, the oracles of the forecast stage: for each series,
                the one that forecasts it.

        Returns:
            pd.DataFrame: One row per ID, model, feature and metric that the
            reference has too, with the columns of ``results_frame``, then
            ``reference`` (its name), ``reference_value`` (its loss),
            ``excess`` (``value - reference_value``) and ``ratio``
            (``value / reference_value``, NaN when the loss of the reference
            is 0). The reference has no row.

        Raises:
            ValueError: If ``reference`` is not given and the forecast stage
                has no oracle.

        """
        if reference is None:
            from TSbench.TSmodels.oracle import Oracle

            references = [
                str(model)
                for model in self.forecast.models
                if isinstance(model, Oracle)
            ]
            if not references:
                raise ValueError(
                    "The forecast stage has no Oracle: give the name of the "
                    "reference model"
                )
        else:
            references = [str(reference)]

        frame = self.results_frame()
        keys = ["ID", "feature", "metric"]
        is_reference = frame["model"].isin(references)
        reference_rows = frame.loc[is_reference, keys + ["model", "value"]]
        reference_rows = reference_rows.rename(
            columns={"model": "reference", "value": "reference_value"}
        )
        excess = frame.loc[~is_reference].merge(reference_rows, on=keys, how="inner")
        excess["excess"] = excess["value"] - excess["reference_value"]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = excess["value"] / excess["reference_value"]
        excess["ratio"] = ratio.where(excess["reference_value"] != 0)
        return excess.reset_index(drop=True)

    def excess_summary(self, reference=None):
        """Statistics of the excess losses over the replications of each series.

        Args:
            reference (str, optional): The reference model, as in
                ``excess_loss``. By default, the oracles of the forecast
                stage.

        Returns:
            pd.DataFrame: Indexed by ``(series, model, feature, metric)``, with
            the columns ``n`` (number of replications), ``mean``, ``std``
            and ``se`` of the excess loss, as in ``summary``, and
            ``mean_ratio``, the mean of the ratios.

        """
        groups = self.excess_loss(reference).groupby(
            ["series", "model", "feature", "metric"], sort=False
        )
        summary = groups["excess"].agg(n="count", mean="mean", std="std")
        summary["se"] = summary["std"] / np.sqrt(summary["n"])
        summary["mean_ratio"] = groups["ratio"].mean()
        return summary

    def diebold_mariano(
        self,
        loss="squared",
        h=1,
        alternative="two-sided",
        small_sample=True,
        variance="acf",
        baseline=None,
    ):
        """Diebold-Mariano tests between the models of the forecast stage.

        For each ID and feature of the output data, every pair of models that
        forecast that feature is tested with
        `TSbench.metrics.diebold_mariano`, on the timestamps where the actual
        values and both forecasts are known. With several dimensions, the loss
        at a timestamp is the mean of the losses of its dimensions.

        The test assumes that every forecast is made ``h`` steps ahead. With a
        rolling window on the timestamp axis that forecasts one timestamp at a
        time (``test_size=1``), every forecast is one step ahead: ``h=1``.
        Without a rolling window, the forecasts are the steps ``1, ..., T``
        from a single origin, which do not share a horizon.

        With replications (see ``Stage.replications``), every replication is
        tested. The share of replications whose p-value is below a level
        estimates how often the test rejects: its size, when the forecasts are
        equally accurate, or its power.

        Args:
            loss: ``"squared"`` (default), ``"absolute"``, ``"qlike"`` (of
                variances, see `TSbench.metrics.qlike`), or a function of
                ``(y_true, y_pred)`` that returns the loss of each value.
            h: The forecast horizon. Default is 1.
            alternative: ``"two-sided"`` (default), ``"less"``, the
                alternative that ``model_1`` is more accurate, or
                ``"greater"``, that it is less accurate.
            small_sample: Use the correction of Harvey, Leybourne and Newbold
                (1997). Default is True.
            variance: ``"acf"`` (default) or ``"bartlett"``: the weights of
                the autocovariances of the loss differential.
            baseline: The name of a model of the forecast stage. If given,
                every other model is tested against it, as ``model_1``, with
                the baseline as ``model_2``. Default is None: every pair, in
                the order of the forecast stage.

        Returns:
            pd.DataFrame: One row per ID, feature and pair of models, with the
            columns ``series``, ``replication`` and ``ID`` (as in
            ``results_frame``), ``feature``, ``model_1``, ``model_2``, ``n``
            (the number of timestamps), ``mean_difference`` (the mean loss of
            ``model_1`` minus that of ``model_2``), ``statistic`` and
            ``p_value``. The statistic and the p-value are NaN when ``n`` is
            not larger than ``h``, or the loss differential is constant.

        Raises:
            ValueError: If ``baseline`` is not a model of the forecast stage.

        """
        model_names = list(dict.fromkeys(str(m) for m in self.forecast.models))
        if baseline is None:
            model_pairs = list(itertools.combinations(model_names, 2))
        elif str(baseline) in model_names:
            model_pairs = [
                (name, str(baseline))
                for name in model_names
                if name != str(baseline)
            ]
        else:
            raise ValueError(
                f"baseline must be a model of the forecast stage, one of "
                f"{model_names}, not {baseline!r}."
            )
        columns = [
            "series", "replication", "ID", "feature", "model_1", "model_2",
            "n", "mean_difference", "statistic", "p_value",
        ]
        try:
            df = self._output_df()
        except Exception:
            return pd.DataFrame(columns=columns)
        if df is None or df.empty:
            return pd.DataFrame(columns=columns)

        forecasts = {}
        for ff, base, model_name in self._forecast_features(df):
            forecasts.setdefault(base, {})[model_name] = ff

        rows = []
        for ID in np.unique(df.index.get_level_values("ID")):
            id_df = df.xs(ID, level="ID")
            series, replication = self._split_replication_ID(ID)
            for base, per_model in forecasts.items():
                for model_1, model_2 in model_pairs:
                    if model_1 not in per_model or model_2 not in per_model:
                        continue
                    # one row per timestamp, one column per dimension
                    wide = id_df[
                        [base, per_model[model_1], per_model[model_2]]
                    ].unstack("dim")
                    y_true = wide[base].to_numpy(dtype=float)
                    y_pred_1 = wide[per_model[model_1]].to_numpy(dtype=float)
                    y_pred_2 = wide[per_model[model_2]].to_numpy(dtype=float)
                    known = ~np.isnan(y_true + y_pred_1 + y_pred_2).any(axis=1)
                    n = int(known.sum())
                    if n == 0:
                        continue
                    if n > h:
                        result = diebold_mariano(
                            y_true[known], y_pred_1[known], y_pred_2[known],
                            loss=loss, h=h, alternative=alternative,
                            small_sample=small_sample, variance=variance,
                        )
                        statistic, p_value, mean_difference, n = result
                    else:
                        statistic = p_value = mean_difference = np.nan
                    rows.append((
                        series, replication, ID, base, model_1, model_2, n,
                        mean_difference, statistic, p_value,
                    ))
        return pd.DataFrame(rows, columns=columns)

    def model_confidence_set(
        self,
        loss="squared",
        alpha=0.1,
        statistic="range",
        reps=1000,
        block_size=None,
        bootstrap="stationary",
        seed=None,
    ):
        """Model confidence sets of the models of the forecast stage.

        For each ID and feature of the output data, the model confidence set
        of Hansen, Lunde and Nason (2011) of the models that forecast that
        feature (see `TSbench.metrics.model_confidence_set`) holds the best of
        them with probability at least ``1 - alpha``. It is computed on the
        timestamps where the actual values and every forecast are known. With
        several dimensions, the loss at a timestamp is the mean of the losses
        of its dimensions.

        The bootstrap keeps the dependence between timestamps, as for a
        sequence of forecasts from a rolling window on the timestamp axis.
        With replications (see ``Stage.replications``), every replication has
        its set, and the share of replications whose set holds a model
        estimates how often the procedure keeps it.

        Args:
            loss: ``"squared"`` (default), ``"absolute"``, ``"qlike"`` (of
                variances, see `TSbench.metrics.qlike`), or a function of
                ``(y_true, y_pred)`` that returns the loss of each value.
            alpha: The level of the sets. Default is 0.1.
            statistic: ``"range"`` (default) or ``"max"``.
            reps: The number of bootstrap samples. Default is 1000.
            block_size: The mean length of a block of the bootstrap. Default
                is the square root of the number of timestamps.
            bootstrap: ``"stationary"`` (default), ``"circular"`` or
                ``"moving block"``.
            seed: The seed of the bootstraps. The bootstrap of an ID and a
                feature draws from a generator seeded from the seed, the ID
                and the feature, so that it does not depend on the other IDs.
                Default is None, a fresh seed.

        Returns:
            pd.DataFrame: One row per ID, feature and model, with the columns
            ``series``, ``replication`` and ``ID`` (as in ``results_frame``),
            ``feature``, ``model``, ``n`` (the number of timestamps),
            ``mean_loss``, ``p_value`` (the MCS p-value) and ``included``
            (whether the set at level ``alpha`` holds the model). The models
            of an ID and a feature are in the order of the forecast stage.

        """
        columns = [
            "series", "replication", "ID", "feature", "model", "n",
            "mean_loss", "p_value", "included",
        ]
        try:
            df = self._output_df()
        except Exception:
            return pd.DataFrame(columns=columns)
        if df is None or df.empty:
            return pd.DataFrame(columns=columns)

        model_names = list(dict.fromkeys(str(m) for m in self.forecast.models))
        forecasts = {}
        for ff, base, model_name in self._forecast_features(df):
            forecasts.setdefault(base, {})[model_name] = ff

        rows = []
        for ID in np.unique(df.index.get_level_values("ID")):
            id_df = df.xs(ID, level="ID")
            series, replication = self._split_replication_ID(ID)
            for base, per_model in forecasts.items():
                models = [name for name in model_names if name in per_model]
                if len(models) < 2:
                    continue
                # one row per timestamp, one column per dimension
                wide = id_df[[base] + [per_model[name] for name in models]]
                wide = wide.unstack("dim")
                y_true = wide[base].to_numpy(dtype=float)
                losses = np.column_stack([
                    pointwise_loss(
                        y_true, wide[per_model[name]].to_numpy(dtype=float), loss
                    )
                    for name in models
                ])
                losses = losses[~np.isnan(losses).any(axis=1)]
                n = len(losses)
                if n < 2:
                    continue
                if seed is None:
                    rg = np.random.default_rng()
                else:
                    rg = Generator(PCG64(np.random.SeedSequence(
                        seed,
                        spawn_key=(zlib.crc32(str(ID).encode()),
                                   zlib.crc32(str(base).encode())),
                    )))
                result = model_confidence_set(
                    losses, alpha=alpha, statistic=statistic, reps=reps,
                    block_size=block_size, bootstrap=bootstrap, seed=rg,
                )
                for k, name in enumerate(models):
                    rows.append((
                        series, replication, ID, base, name, n,
                        float(losses[:, k].mean()), float(result.p_values[k]),
                        k in result.included,
                    ))
        return pd.DataFrame(rows, columns=columns)

    def get_output_loader(self):
        """Return the output loader containing experiment results."""
        return self._output_loader


def _score(metric, y_true, y_pred, context):
    """The metric on the values, with the arguments of ``context`` it takes.

    Returns:
        The score, or None when the metric needs an argument that ``context``
        does not give.

    """
    if any(context.get(name) is None for name in required_metric_arguments(metric)):
        return None
    kwargs = {
        name: context[name]
        for name in _accepted_arguments(metric)
        if context.get(name) is not None
    }
    return metric(y_true, y_pred, **kwargs)


def _accepted_arguments(metric):
    """The arguments of the experiment (see :class:`Output`) a metric takes."""
    try:
        parameters = inspect.signature(metric).parameters
    except (TypeError, ValueError):
        return set()
    return {name for name in METRIC_CONTEXT if name in parameters}
