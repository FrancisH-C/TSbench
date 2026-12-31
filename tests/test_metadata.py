"""The metadata of the package agree, and its README reads well on PyPI."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_links_of_the_readme_are_absolute():
    # PyPI shows the README without the other files of the repository
    targets = re.findall(r"\]\(([^)\s]+)\)", _read("README.md"))
    assert targets
    relative = [t for t in targets if not t.startswith(("https://", "http://", "#"))]
    assert relative == []


def test_authors_of_pyproject_are_those_of_the_citation():
    flags = re.MULTILINE | re.DOTALL
    authors = re.search(r"^authors = \[(.*?)\]", _read("pyproject.toml"), flags=flags)
    assert authors, "pyproject.toml: no authors"
    pyproject = re.findall(r"name = \"([^\"]+)\"", authors.group(1))

    citation = _read("CITATION.cff")
    value = r": [\"']?([^\"'\n]+?)[\"']?\s*$"
    given = re.findall("given-names" + value, citation, flags=re.MULTILINE)
    family = re.findall("family-names" + value, citation, flags=re.MULTILINE)
    assert len(given) == len(family)
    assert pyproject == [f"{g} {f}" for g, f in zip(given, family, strict=True)]
