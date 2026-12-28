"""TSbench.output.visualize, whose widgets need the optional ipywidgets."""

import importlib
import sys

import pytest


def _import_without_ipywidgets(monkeypatch):
    monkeypatch.setitem(sys.modules, "ipywidgets", None)
    monkeypatch.delitem(sys.modules, "TSbench.output.visualize", raising=False)
    return importlib.import_module("TSbench.output.visualize")


def test_import_without_ipywidgets(monkeypatch):
    visualize = _import_without_ipywidgets(monkeypatch)

    assert callable(visualize.plot_df)


def test_visualize_loader_asks_for_the_notebook_extra(monkeypatch):
    visualize = _import_without_ipywidgets(monkeypatch)

    with pytest.raises(ImportError, match="notebook"):
        visualize.visualize_loader(loader=None)
