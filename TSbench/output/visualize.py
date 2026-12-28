from typing import Optional

import matplotlib.pyplot as plt


def visualize_loader(loader):
    try:
        import ipywidgets as widgets
    except ImportError as error:
        raise ImportError(
            "visualize_loader needs ipywidgets, from the 'notebook' extra of TSbench."
        ) from error

    df = None

    def interactive_select(
        start: Optional[int | str] = None,
        end: Optional[int | str] = None,
    ):
        nonlocal df
        df = loader.get_timeseries(
            start=start,
            end=end,
        )

    w = widgets.interact(
        interactive_select,
        start=1,
        end=1,
    )

    return w


def plot_df(df):
    # Define the data
    x = df.index.get_level_values("timestamp")
    y = df
    print(x)
    print(y)

    # Create the plot
    plt.plot(x, y)

    # # Add labels and title
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.title("Simple Line Plot")
    plt.show()
