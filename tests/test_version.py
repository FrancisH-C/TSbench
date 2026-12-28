"""The version is the same wherever it is written."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _version(path: str, pattern: str) -> str:
    text = (ROOT / path).read_text(encoding="utf-8")
    versions = re.findall(pattern, text, flags=re.MULTILINE)
    assert len(versions) == 1, f"{path}: expected one version, found {versions}"
    return versions[0]


@pytest.mark.parametrize(
    "path, pattern",
    [
        ("CITATION.cff", r"^version: [\"']?([^\"'\s]+)[\"']?\s*$"),
        ("docs/source/conf.py", r"^release = [\"']([^\"']+)[\"']\s*$"),
    ],
)
def test_version_matches_pyproject(path, pattern):
    pyproject = _version("pyproject.toml", r"^version = [\"']([^\"']+)[\"']\s*$")
    assert _version(path, pattern) == pyproject
