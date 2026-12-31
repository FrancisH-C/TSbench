# Contributing to TSbench

Thank you for your interest in contributing to TSbench! This document provides guidelines for contributing to the project.

## Getting Started

1. Fork the repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/TSbench.git
   cd TSbench
   ```

2. Install in development mode with test dependencies:
   ```bash
   python -m pip install -e .[test]
   ```

3. Create a branch for your changes:
   ```bash
   git checkout -b my-feature
   ```

## Development Workflow

### Running Tests

```bash
python -m pytest -x -s              # basic tests
python -m pytest --run-R            # include R-dependent tests (requires R)
python -m pytest --run-all          # all tests
python -m pytest --cov=TSbench      # with coverage report
```

### Linting

```bash
ruff check .
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
```

### Building Documentation

```bash
cd docs && make clean && make html
```

The built site will be in `docs/build/html/`.

## Submitting Changes

1. Make sure all tests pass before submitting.
2. Open a pull request against the `dev` branch with a clear description of the changes.
3. Keep pull requests focused on a single change.

## Releasing

Maintainers publish a release in this order:

1. Set the new version in `pyproject.toml`, `docs/source/conf.py` and `CITATION.cff` (`tests/test_version.py` checks that they agree). Merge it into `dev`, then into `main`.
2. Create a GitHub release from `main`, with the tag `v<version>`, such as `v0.4.1`.
3. Publishing the release runs the workflow `.github/workflows/publish.yml`. It builds the package, checks that the tag is the version of the package, and uploads the package to [PyPI](https://pypi.org/project/TSbench/). Zenodo archives the release and gives it a DOI.

A version uploaded to PyPI can never be replaced. To try a release first, run the workflow "Build and publish" by hand, from the Actions tab: it uploads the package to [TestPyPI](https://test.pypi.org/project/TSbench/).

## Reporting Issues

Use the [GitHub issue tracker](https://github.com/FrancisH-C/TSbench/issues) to report bugs or request features. When reporting a bug, please include:

- A minimal reproducible example
- Python version and OS
- The full error traceback

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
