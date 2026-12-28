import importlib

import pytest

PACKAGES = [
    "TSbench",
    "TSbench.TSdata",
    "TSbench.TSmodels",
    "TSbench.metrics",
    "TSbench.experiment",
]


@pytest.mark.parametrize("package", PACKAGES)
def test_every_name_of_all_is_exported(package):
    module = importlib.import_module(package)
    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert missing == []


@pytest.mark.parametrize("package", PACKAGES)
def test_star_import(package):
    namespace = {}
    exec(f"from {package} import *", namespace)
    assert set(importlib.import_module(package).__all__) <= set(namespace)
