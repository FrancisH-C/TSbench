"""Call the R functions of TSbench, with rpy2 or with Rscript.

- "rpy2" runs R in the Python process: R starts once, and every call is fast.
  rpy2 does not support Windows.
- "Rscript" runs every call in a new R process, exchanging JSON files: it needs
  only R, so it also works on Windows, but every call starts R again.

Both run the same R files of this directory. An R function called here returns
a list of numbers, which comes back as a dict of arrays, and its R warnings
become Python warnings.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import warnings
from typing import Any, Optional

import numpy as np

from TSbench.TSmodels.R.Rpath import Rmodels_path

BACKENDS = ("rpy2", "Rscript")

# R files already sourced in the R session of rpy2
_sourced: set[str] = set()


def default_backend() -> str:
    """Return "rpy2" if it is installed, except on Windows, "Rscript" otherwise."""
    if os.name != "nt" and importlib.util.find_spec("rpy2") is not None:
        return "rpy2"
    return "Rscript"


def check_backend(backend: Optional[str]) -> str:
    """Return the backend to use, `default_backend()` for None.

    Raises:
        ValueError: If `backend` is not one of `BACKENDS`.

    """
    if backend is None:
        return default_backend()
    if backend not in BACKENDS:
        raise ValueError(f"Unknown R backend '{backend}': choose among {BACKENDS}.")
    return backend


def find_rscript() -> str:
    """Return the path of Rscript, from the PATH or from `R_HOME`.

    Raises:
        RuntimeError: If Rscript is not found.

    """
    found = shutil.which("Rscript")
    if found is not None:
        return found
    r_home = os.environ.get("R_HOME")
    if r_home:
        name = "Rscript.exe" if os.name == "nt" else "Rscript"
        for candidate in (
            os.path.join(r_home, "bin", name),
            os.path.join(r_home, "bin", "x64", name),
        ):
            if os.path.isfile(candidate):
                return candidate
    raise RuntimeError(
        "Rscript was not found: install R, then put its bin directory on the PATH "
        "or set R_HOME."
    )


def call_r(
    script: str, function: str, backend: Optional[str] = None, **args: Any
) -> dict[str, np.ndarray]:
    """Call `function`, defined in the R file `script` of this directory.

    Args:
        script (str): Name of the R file, such as "rGARCH.R".
        function (str): Name of the R function.
        backend ({"rpy2", "Rscript"}, optional): How to run R. Default is
            `default_backend()`.
        **args: Arguments of the R function: numbers, strings, booleans, 1-D
            arrays, or dicts of numbers, which become named lists.

    Returns:
        dict[str, np.ndarray]: The list returned by the function, every entry
        as a 1-D array of floats.

    Raises:
        RuntimeError: If R fails.

    Warns:
        UserWarning: For every warning of R.

    """
    sources = [os.path.join(Rmodels_path, name) for name in ("call.R", script)]
    if check_backend(backend) == "rpy2":
        value, messages = _call_rpy2(sources, function, args)
    else:
        value, messages = _call_rscript(sources, function, args)
    for message in messages:
        warnings.warn(f"R: {message.strip()}", stacklevel=2)
    return {
        name: np.atleast_1d(np.asarray(entry, dtype=float))
        for name, entry in value.items()
    }


def _call_rpy2(
    sources: list[str], function: str, args: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    from rpy2 import robjects as ro
    from rpy2.rinterface_lib.embedded import RRuntimeError

    try:
        for path in sources:
            if path not in _sourced:
                ro.r["source"](path)
                _sourced.add(path)
        result = ro.globalenv["tsbench_call"](
            function,
            ro.ListVector({name: _to_r(value) for name, value in args.items()}),
        )
    except RRuntimeError as error:
        raise RuntimeError(f"R failed: {error}") from error
    value = result.rx2("value")
    return {name: list(value.rx2(name)) for name in value.names}, list(
        result.rx2("warnings")
    )


def _to_r(value: Any) -> Any:
    from rpy2 import robjects as ro

    if isinstance(value, dict):
        vector = ro.FloatVector([float(v) for v in value.values()])
        vector.names = ro.StrVector(list(value.keys()))
        return vector
    if isinstance(value, np.ndarray):
        return ro.FloatVector(value.astype(float).ravel())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        return ro.BoolVector([value])
    if isinstance(value, int):
        return ro.IntVector([value])
    if isinstance(value, float):
        return ro.FloatVector([value])
    if isinstance(value, str):
        return ro.StrVector([value])
    raise TypeError(f"Cannot pass {type(value).__name__} to R.")


def _call_rscript(
    sources: list[str], function: str, args: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    with tempfile.TemporaryDirectory() as tmp:
        request = os.path.join(tmp, "request.json")
        result = os.path.join(tmp, "result.json")
        with open(request, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "sources": sources,
                    "fun": function,
                    "args": {name: _to_json(value) for name, value in args.items()},
                },
                f,
            )
        completed = subprocess.run(
            [find_rscript(), os.path.join(Rmodels_path, "run.R"), request, result],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode != 0:
            raise RuntimeError(f"R failed: {completed.stderr.strip()[-2000:]}")
        with open(result, encoding="utf-8") as f:
            output = json.load(f)
    # jsonlite writes a single warning as a string, and no warning as []
    messages = output["warnings"]
    if isinstance(messages, str):
        messages = [messages]
    return output["value"], messages


def _to_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {name: float(v) for name, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.astype(float).ravel().tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
