API
===

.. automodapi:: TSbench.TSdata.TSloader
    :skip: Parallel
    :skip: delayed

.. automodapi:: TSbench.TSdata.DataFormat

.. automodapi:: TSbench.TSdata.DatasetOperations
    :skip: LoaderTSdf
    :no-inheritance-diagram:

..
   The models are documented module by module: TSbench.TSmodels.ARMA and
   TSbench.TSmodels.GARCH name both a class and a subpackage, so that autosummary
   cannot list the methods of these classes from TSbench.TSmodels.

.. automodapi:: TSbench.TSmodels.models
    :skip: Corr_mat
    :skip: Deterministic
    :skip: Generator
    :skip: LoaderTSdf
    :skip: PCG64
    :skip: PointProcess
    :skip: TSloader
    :skip: TypeVar

.. automodapi:: TSbench.TSmodels.ARMA.ARMA
    :skip: ARIMA
    :skip: Model

.. automodapi:: TSbench.TSmodels.GARCH.GARCH
    :skip: GeneratorModel

.. automodapi:: TSbench.TSmodels.GARCH.MGARCH
    :skip: GARCH
    :skip: GeneratorModel

.. automodapi:: TSbench.TSmodels.simple.constant
    :skip: Model

.. automodapi:: TSbench.TSmodels.oracle
    :skip: ForecastingModel
    :skip: GeneratorModel

.. automodapi:: TSbench.TSmodels.R.rGARCH
    :skip: ForecastingModel

.. automodapi:: TSbench.TSmodels.adapters.arch_model
    :skip: Model
    :skip: ModuleType

.. automodapi:: TSbench.TSmodels.adapters.sktime_model
    :skip: SeriesAdapter
    :skip: ModuleType

.. automodapi:: TSbench.TSmodels.adapters.darts_model
    :skip: SeriesAdapter
    :skip: ModuleType

.. automodapi:: TSbench.TSmodels.adapters.statsforecast_model
    :skip: SeriesAdapter
    :skip: ModuleType
    :skip: NormalDist

.. automodapi:: TSbench.TSmodels.adapters.chronos_model
    :skip: SeriesAdapter
    :skip: ModuleType
    :skip: NormalDist

.. automodapi:: TSbench.TSmodels.adapters.timesfm_model
    :skip: SeriesAdapter
    :skip: ModuleType
    :skip: NormalDist

.. automodapi:: TSbench.TSmodels.deep_learning.keras_model
    :skip: ForecastingModel

.. automodapi:: TSbench.TSmodels.point_process
    :skip: Generator
    :skip: PCG64

.. automodapi:: TSbench.TSmodels.utils.corr_mat
    :skip: Generator
    :skip: PCG64

.. automodapi:: TSbench.experiment

.. automodapi:: TSbench.metrics
