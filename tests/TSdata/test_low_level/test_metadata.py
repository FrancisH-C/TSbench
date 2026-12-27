import numpy as np
import pandas as pd

from TSbench.TSdata import DataFormat, LoaderTSdf


def test_metadata():
    path = "data/example_data_format/data"
    datatype = "DataToFormat"
    permission = "overwrite"  # Overwrite is used for repeated execution
    loader = LoaderTSdf(path=path, datatype=datatype, permission=permission)
    loader.restart_dataset()  # fresh re-run
    T = 10  # number of timestamp
    timestamp = list(pd.date_range(start="2021-01-01", periods=T))

    ID = "FromDataFrame"
    d = {"feature0": np.arange(10)}
    d = {"feature0": np.arange(10), "feature1": np.arange(10, 20)}
    df = pd.DataFrame(data=d)

    TSdf = DataFormat.df_to_TSdf(df, ID=ID, timestamp=timestamp)
    loader.add_data(TSdf, ID=ID, collision="overwrite")

    loader.update_metadata()


def test_rm_ID_keeps_the_other_IDs_in_metadata(tmp_path):
    loader = LoaderTSdf(path=str(tmp_path), datatype="x")
    for ID in ("a", "b", "c"):
        loader.add_data(np.ones((4, 2)), ID=ID, dim_label=np.array(["0", "1"]))

    loader.rm_ID("a")

    assert list(loader.metadata.at["x", "IDs"]) == ["b", "c"]
