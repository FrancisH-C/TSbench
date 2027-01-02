"""Tables and figures of the case study, from the results of ``run.py``.

Run from the repo root, after ``run.py``::

    python examples/case_study/report.py

It writes the tables, as reStructuredText, and the figures in
``docs/source/case_study/``, which ``docs/source/case_study.rst`` includes.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"
DOCS = HERE.parent.parent / "docs" / "source" / "case_study"

MODELS = ["Historical", "RiskMetrics", "GARCH", "CCC"]
BASELINE = "CCC"
ORACLE = "Oracle"
SCENARIOS = ["Constant", "Dynamic"]
LEVEL = 0.05  # of the Diebold-Mariano tests

# the series in a fixed order: the true values, then the forecasters
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
COLORS = {
    "CCC": "#257de0",
    "GARCH": "#f47230",
    "RiskMetrics": "#00b894",
    "Historical": "#f2a600",
}


def list_table(header: list[str], rows: list[list[str]], widths=None) -> str:
    """A reStructuredText list-table."""
    lines = [".. list-table::", "   :header-rows: 1"]
    if widths:
        lines.append("   :widths: " + " ".join(map(str, widths)))
    lines.append("")
    for row in [header, *rows]:
        lines.append(f"   * - {row[0]}".rstrip())
        lines.extend(f"     - {cell}".rstrip() for cell in row[1:])
    return "\n".join(lines) + "\n"


def mean_se(values: pd.Series, digits: int) -> str:
    """The mean of the values, with its standard error."""
    se = values.std(ddof=1) / np.sqrt(values.count())
    return f"{values.mean():.{digits}f} ({se:.{digits}f})"


# the metrics of the experiment: feature, metric, title and digits
COLUMNS = [
    ("vol", "qlike_std", "QLIKE, true variance", 4),
    ("returns", "qlike_proxy", "QLIKE, squared return", 3),
    ("returns", "log_score_gaussian", "Log score", 3),
    ("returns", "crps_gaussian", "CRPS", 4),
]


def scores_table(metrics: pd.DataFrame) -> str:
    """The mean of every metric over the replications, with its standard error.

    The forecasters, then the oracle, whose scores are the floor.
    """
    columns = COLUMNS
    rows = []
    for scenario in SCENARIOS:
        for k, model in enumerate([*MODELS, ORACLE]):
            row = [scenario if k == 0 else "", model]
            for feature, metric, _, digits in columns:
                values = metrics.loc[
                    (metrics["series"] == scenario)
                    & (metrics["model"] == model)
                    & (metrics["feature"] == feature)
                    & (metrics["metric"] == metric),
                    "value",
                ]
                row.append(mean_se(values, digits))
            rows.append(row)
    header = ["Correlation", "Forecaster"] + [title for *_, title, _ in columns]
    return list_table(header, rows)


def differences_table(sets: pd.DataFrame, tests: pd.DataFrame) -> str:
    """The QLIKE of every forecaster minus that of the CCC, by replication.

    For the true variance and for its proxy: the mean difference over the
    replications, with its standard error, and the shares of replications in
    which a Diebold-Mariano test finds the forecaster better, or worse, than
    the CCC.
    """
    loss = sets.pivot_table(
        index=["series", "target", "replication"], columns="model",
        values="mean_loss",
    )
    rows = []
    for scenario in SCENARIOS:
        first = True
        for model in MODELS:
            if model == BASELINE:
                continue
            row = [scenario if first else "", model]
            first = False
            for target in ("true variance", "squared return"):
                difference = (loss[model] - loss[BASELINE]).loc[scenario, target]
                row.append(mean_se(difference, 4))
                test = tests.query(
                    "series == @scenario and target == @target and model == @model"
                    " and baseline == @BASELINE"
                )
                significant = test["p_value"] < LEVEL
                better = (significant & (test["statistic"] < 0)).mean()
                worse = (significant & (test["statistic"] > 0)).mean()
                row.append(f"{better:.0%} / {worse:.0%}")
            rows.append(row)
    header = [
        "Correlation", "Forecaster",
        "Difference, true variance", "Better / worse, true variance",
        "Difference, squared return", "Better / worse, squared return",
    ]
    return list_table(header, rows)


def excess_table(excess: pd.DataFrame, tests: pd.DataFrame) -> str:
    """The metrics of every forecaster minus those of the oracle.

    The mean of the excess over the replications, with its standard error,
    and the shares of replications in which a Diebold-Mariano test of the
    QLIKE against the squared return finds the forecaster better, or worse,
    than the oracle.
    """
    rows = []
    for scenario in SCENARIOS:
        for k, model in enumerate(MODELS):
            row = [scenario if k == 0 else "", model]
            # the excesses are small: 4 digits for every metric
            for feature, metric, _, _ in COLUMNS:
                values = excess.loc[
                    (excess["series"] == scenario)
                    & (excess["model"] == model)
                    & (excess["feature"] == feature)
                    & (excess["metric"] == metric),
                    "excess",
                ]
                row.append(mean_se(values, 4))
            test = tests.query(
                "series == @scenario and model == @model and baseline == @ORACLE"
            )
            significant = test["p_value"] < LEVEL
            better = (significant & (test["statistic"] < 0)).mean()
            worse = (significant & (test["statistic"] > 0)).mean()
            row.append(f"{better:.0%} / {worse:.0%}")
            rows.append(row)
    header = ["Correlation", "Forecaster"] + [title for *_, title, _ in COLUMNS]
    header.append("Better / worse, squared return")
    return list_table(header, rows)


def sets_table(sets: pd.DataFrame) -> str:
    """The share of replications whose model confidence set holds each model."""
    included = sets.pivot_table(
        index=["series", "target"], columns="model", values="included",
        aggfunc="mean",
    )
    size = sets.groupby(["series", "target", "replication"])["included"].sum()
    size = size.groupby(["series", "target"]).mean()
    rows = []
    for scenario in SCENARIOS:
        for k, target in enumerate(("true variance", "squared return")):
            row = [scenario if k == 0 else "", target.capitalize()]
            row += [f"{included.loc[(scenario, target), m]:.0%}" for m in MODELS]
            row.append(f"{size.loc[(scenario, target)]:.2f}")
            rows.append(row)
    header = ["Correlation", "Against", *MODELS, "Mean size"]
    return list_table(header, rows)


def _style(ax) -> None:
    """Recessive axes: a light grid, no top or right spine."""
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)


def paths_figure(paths: pd.DataFrame, path: Path) -> None:
    """The true and forecast volatility and correlation of a replication."""
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 6.2), sharex=True,
        gridspec_kw={"width_ratios": [1.6, 1]},
    )
    for row, scenario in enumerate(SCENARIOS):
        df = paths[paths["series"] == scenario]
        day = df["timestamp"] - df["timestamp"].min() + 1
        ax = axes[row, 0]
        for model in reversed(MODELS):
            ax.plot(day, df[f"vol_{model}"], color=COLORS[model], linewidth=1.4,
                    label=model)
        ax.plot(day, df["vol"], color=TEXT, linewidth=2, label="True")
        ax.set_ylabel("Volatility of the portfolio", color=TEXT, fontsize=9)
        ax.set_title(f"{scenario} correlation", loc="left", color=TEXT,
                     fontsize=10, fontweight="bold")
        ax = axes[row, 1]
        ax.plot(day, df["corr_CCC"], color=COLORS["CCC"], linewidth=1.4,
                label="CCC")
        ax.plot(day, df["corr"], color=TEXT, linewidth=2, label="True")
        ax.set_ylabel("Correlation of the assets", color=TEXT, fontsize=9)
        ax.set_ylim(-1, 1)
    for ax in axes.flat:
        _style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Day forecast", color=TEXT, fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = [labels.index(name) for name in ["True", *MODELS]]
    fig.legend(
        [handles[k] for k in order], [labels[k] for k in order],
        loc="upper center", ncol=5, frameon=False, fontsize=9,
        labelcolor=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def proxy_figure(sets: pd.DataFrame, path: Path, model: str = "GARCH") -> None:
    """The QLIKE of a forecaster minus that of the CCC, by replication.

    Against the true variance on the horizontal axis, and against the squared
    return on the vertical one. On the diagonal, the proxy would say what the
    true variance says.
    """
    loss = sets.pivot_table(
        index=["series", "target", "replication"], columns="model",
        values="mean_loss",
    )
    difference = (loss[model] - loss[BASELINE]).unstack("target")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, scenario in zip(axes, SCENARIOS, strict=True):
        d = difference.loc[scenario]
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.axvline(0, color=MUTED, linewidth=1)
        low, high = d["true variance"].min(), d["true variance"].max()
        ax.plot([low, high], [low, high], color=MUTED, linewidth=1,
                linestyle="--")
        ax.scatter(d["true variance"], d["squared return"], s=30,
                   color=COLORS[model], edgecolor="white", linewidth=1,
                   zorder=3)
        ax.set_title(f"{scenario} correlation", loc="left", color=TEXT,
                     fontsize=10, fontweight="bold")
        ax.set_xlabel(f"QLIKE of {model} minus CCC, true variance",
                      color=TEXT, fontsize=9)
        ax.set_ylabel(f"QLIKE of {model} minus CCC, squared return",
                      color=TEXT, fontsize=9)
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--docs", type=Path, default=DOCS)
    args = parser.parse_args()

    metrics = pd.read_csv(args.results / "metrics.csv")
    excess = pd.read_csv(args.results / "excess.csv")
    tests = pd.read_csv(args.results / "comparisons.csv")
    sets = pd.read_csv(args.results / "mcs.csv")
    paths = pd.read_csv(args.results / "paths.csv")

    args.docs.mkdir(parents=True, exist_ok=True)
    tables = {
        "scores": scores_table(metrics),
        "differences": differences_table(sets, tests),
        "excess": excess_table(excess, tests),
        "sets": sets_table(sets),
    }
    for name, table in tables.items():
        (args.docs / f"{name}.inc").write_text(table)
        print(table)
    paths_figure(paths, args.docs / "paths.png")
    proxy_figure(sets, args.docs / "proxy.png")
    replications = metrics.groupby("series")["replication"].nunique().to_dict()
    print(f"replications: {replications}; tables and figures in {args.docs}")


if __name__ == "__main__":
    main()
