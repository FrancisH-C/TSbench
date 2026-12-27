import os

import numpy as np
import pandas as pd

from TSbench.TSdata import DatasetOperations, LoaderTSdf


def test_operations():
    path = "data/example_operations/data"
    datatype = "simulated"
    permission = "overwrite"  # Overwrite is used for repeated execution
    loader = LoaderTSdf(path=path, datatype=datatype, permission=permission)
    loader.restart_dataset()  # fresh re-run

    d = {
        "ID": np.hstack((["name1" for _ in range(5)], ["name2" for _ in range(5)])),
        "timestamp": np.arange(10),
        "feature1": np.arange(10, 20),
        "feature2": np.arange(10, 20),
    }
    df = pd.DataFrame(data=d)
    loader.add_data(data=df)

    ID = "added_ID"
    d = {
        "timestamp": np.arange(0, 5),
        "feature1": np.arange(5),
        "feature2": np.arange(10, 15),
    }
    df = pd.DataFrame(data=d)
    loader.add_data(df, ID=ID, collision="overwrite")

    feature = "added_feature"
    d = {"timestamp": np.arange(10), feature: np.arange(10)}
    df = pd.DataFrame(data=d)
    loader.add_feature(df, ID="added_ID", feature=feature)

    loader.write()

    empty_loader = LoaderTSdf(path=path, datatype=datatype, permission=permission)

    empty_loader.rm_datatype()
    assert empty_loader.df is not None and len(empty_loader.df) == 0

    loader.set_metadata(start=["2016-01-01"])
    # loader.append_to_metadata(start=["2016-01-01"])
    # loader.append_to_metadata(test=["0", "0"], test2=["1", "1"])

    loader.write()

    data_path = "data/example_operations/data"
    multiprocess_path = "data/example_multiprocessing"
    multiprocess_datatype = "splitted_data"
    copy_path = "data/example_operations/copy"
    move_path = "data/example_operations/move"
    merge_path = "data/example_operations/example_merge"
    permission = "overwrite"
    data_loader = LoaderTSdf(path=data_path, datatype=datatype, permission=permission)
    multiprocess_loader = LoaderTSdf(
        path=multiprocess_path, datatype=multiprocess_datatype, permission=permission
    )

    # Remove data from previous executions
    data_loader.set_path(copy_path)
    data_loader.rm_dataset()
    data_loader.set_path(move_path)
    data_loader.rm_dataset()
    data_loader.set_path(data_path)

    # Copy the data to `copy_path`
    data_loader.copy_dataset(copy_path)

    data_loader.move_dataset(move_path)

    data_loader.rm_dataset()
    data_loader.set_path(data_path)

    DatasetOperations.merge_dataset([data_loader, multiprocess_loader], merge_path)


def test_merge_dataset_copies_every_loader(tmp_path):
    loaders = []
    for name in ("A", "B", "C"):
        loader = LoaderTSdf(path=str(tmp_path / name), datatype=name)
        loader.add_data(np.arange(5.0), ID="id" + name)
        loader.write()
        loaders.append(loader)

    merge_path = str(tmp_path / "merged")
    merged = DatasetOperations.merge_dataset(loaders, merge_path)

    assert sorted(os.listdir(merge_path)) == [
        "A-1.pqt",
        "B-1.pqt",
        "C-1.pqt",
        "metadata.pqt",
    ]
    assert list(merged.list_datatypes()) == ["A", "B", "C"]
    for name in ("A", "B", "C"):
        reloaded = LoaderTSdf(path=merge_path, datatype=name)
        assert list(reloaded.get_IDs()) == ["id" + name]


def _write_prices(path, filename, dates, close):
    os.makedirs(path, exist_ok=True)
    pd.DataFrame({"Date": dates, "Close": close}).to_csv(
        os.path.join(path, filename), index=False
    )


def _process_prices(df):
    df["ID"] = "SPY"
    return df.rename(columns={"Date": "timestamp"})


def test_initialize_csv_writes_a_split_per_file(tmp_path):
    original_path = str(tmp_path / "original")
    processed_path = str(tmp_path / "input")
    _write_prices(original_path, "SPY-2023.csv", ["2023-01-03", "2023-01-04"], [1, 2])
    _write_prices(original_path, "SPY-2024.csv", ["2024-01-02", "2024-01-03"], [3, 4])

    DatasetOperations.InitializeCSV(
        datatype="stock",
        original_path=original_path,
        processed_path=processed_path,
        process_df=_process_prices,
        split_from_filename=lambda filename: filename[4:8],
    ).initialize()

    assert sorted(os.listdir(processed_path)) == [
        "metadata.pqt",
        "stock-2023.pqt",
        "stock-2024.pqt",
    ]
    loader = LoaderTSdf(path=processed_path, datatype="stock", permission="read")
    assert list(loader.metadata.at["stock", "IDs"]) == ["SPY"]
    assert list(loader.metadata.at["stock", "features"]) == ["Close"]
    assert list(loader.metadata.at["stock", "split_pattern"]) == ["2023", "2024"]
    loader.set_current_split("2024")
    df = loader.load()
    assert list(df.index.get_level_values("timestamp")) == ["2024-01-02", "2024-01-03"]
    assert list(df["Close"]) == [3, 4]


def test_initialize_csv_combines_files_of_a_split(tmp_path):
    original_path = str(tmp_path / "original")
    processed_path = str(tmp_path / "input")
    _write_prices(original_path, "SPY-2023.csv", ["2023-01-03", "2023-01-04"], [1, 2])
    _write_prices(original_path, "SPY-2024.csv", ["2024-01-02", "2024-01-03"], [3, 4])

    DatasetOperations.InitializeCSV(
        datatype="stock",
        original_path=original_path,
        processed_path=processed_path,
        process_df=_process_prices,
        split_from_filename=lambda _filename: "1",
    ).initialize()

    assert sorted(os.listdir(processed_path)) == ["metadata.pqt", "stock-1.pqt"]
    df = LoaderTSdf(path=processed_path, datatype="stock").load().sort_index()
    assert list(df["Close"]) == [1, 2, 3, 4]


def test_initialize_csv_test_mode_writes_nothing(tmp_path, capsys):
    original_path = str(tmp_path / "original")
    processed_path = str(tmp_path / "input")
    _write_prices(original_path, "SPY-2024.csv", ["2024-01-02", "2024-01-03"], [3, 4])
    _write_prices(original_path, "SPY-2023.csv", ["2023-01-03", "2023-01-04"], [1, 2])

    DatasetOperations.InitializeCSV(
        datatype="stock",
        original_path=original_path,
        processed_path=processed_path,
        process_df=_process_prices,
        split_from_filename=lambda filename: filename[4:8],
        test=True,
    ).initialize()

    assert not os.path.exists(processed_path)
    printed = capsys.readouterr().out
    assert "2023-01-03" in printed  # only the first file, in alphabetical order
    assert "2024-01-02" not in printed
