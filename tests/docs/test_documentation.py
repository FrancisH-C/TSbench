"""The Python code of the README, the documentation pages and the notebooks runs."""

import json
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from joblib.externals.loky import get_reusable_executor

ROOT = Path(__file__).parents[2]
PAGES = ["README.md", "docs/source/quickstart.rst", "docs/source/more.rst"]
NOTEBOOKS = sorted(
    str(path.relative_to(ROOT).as_posix()) for path in ROOT.glob("notebooks/*/*.ipynb")
)


def _markdown_blocks(text):
    """The Python blocks of a Markdown text, each with its first line."""
    for match in re.finditer(r"^```python\n(.*?)^```", text, re.M | re.S):
        yield text.count("\n", 0, match.start(1)) + 1, match[1]


def _rst_blocks(text):
    """The Python blocks of a reStructuredText text, each with its first line."""
    lines = text.split("\n")
    for number, line in enumerate(lines):
        match = re.match(r"( *)\.\. code(-block)?:: python$", line)
        if match is None:
            continue
        block = []
        for following in lines[number + 1 :]:
            indent = len(following) - len(following.lstrip())
            if following.strip() and indent <= len(match[1]):
                break
            block.append(following)
        yield number + 2, textwrap.dedent("\n".join(block))


def _notebook_blocks(text):
    """The code cells of a notebook, each with its position."""
    for position, cell in enumerate(json.loads(text)["cells"]):
        if cell["cell_type"] == "code":
            yield position, "".join(cell["source"])


BLOCKS = {".md": _markdown_blocks, ".rst": _rst_blocks, ".ipynb": _notebook_blocks}


@pytest.fixture
def new_workers():
    """New joblib workers, in the current directory of the test.

    joblib keeps its workers from one call to the next, in the directory where
    they started, while the documentation uses relative paths.
    """
    get_reusable_executor().shutdown(wait=True)
    yield
    get_reusable_executor().shutdown(wait=True)


@pytest.mark.usefixtures("new_workers")
@pytest.mark.parametrize("name", PAGES + NOTEBOOKS)
def test_code_runs(name, tmp_path, monkeypatch):
    """The blocks run in order, in one namespace, as a reader would run them."""
    monkeypatch.chdir(tmp_path)
    plt.switch_backend("Agg")  # no window
    monkeypatch.setattr(plt, "show", lambda: None)
    path = ROOT / name
    blocks = list(BLOCKS[path.suffix](path.read_text(encoding="utf-8")))
    assert blocks
    namespace = {"__name__": "documentation"}
    for position, source in blocks:
        exec(compile(source, f"{name}:{position}", "exec"), namespace)
    plt.close("all")
