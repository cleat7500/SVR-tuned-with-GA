import argparse
from pathlib import Path

import matplotlib.dates as mdates
from matplotlib.figure import Figure
import pandas as pd

from load import FORECAST_FILE, TARGET as LOAD_TARGET
from panel import TARGET as PANEL_TARGET


def plot_months(csv_path, actual_path, output_dir, series, target):
    column = f"Predicted {target}"
    predictions = pd.read_csv(
        csv_path, usecols=["Timestamp", column], parse_dates=["Timestamp"], index_col="Timestamp",
    ).sort_index()
    actual = pd.read_csv(actual_path, usecols=["UnixTime", target], thousands=",")
    actual.index = pd.to_datetime(actual.pop("UnixTime"), unit="s")
    actual = actual[target].dropna().sort_index()

    months = predictions.index.to_period("M").unique()
    if series == "panel":
        months = months.union(actual.index.to_period("M").unique())
    for month in months.sort_values():
        first_day = month.start_time
        week_start = first_day + pd.Timedelta(days=(-first_day.weekday()) % 7)
        week_end = week_start + pd.Timedelta(days=7)
        predicted = predictions.loc[
            (predictions.index >= week_start) & (predictions.index < week_end), column
        ]
        has_predictions = predicted.notna().any()
        measured = actual.loc[(actual.index >= week_start) & (actual.index < week_end)]
        figure = Figure(figsize=(14, 4), layout="constrained")
        axis = figure.subplots()
        if series != "panel" or has_predictions:
            axis.plot(
                predicted.index, predicted, marker=".", markersize=2,
                linewidth=1, label="Predicted (30 min)",
            )
        axis.scatter(
            x=measured.index, y=measured, s=12, color="tab:orange", label="Measured (hourly)",
        )
        if not has_predictions and measured.empty:
            axis.text(0.5, 0.5, "No data for this week", ha="center", transform=axis.transAxes)
        elif series == "panel" and not has_predictions:
            axis.text(0.02, 0.95, "No predictions for this week", va="top", transform=axis.transAxes)
        axis.set_title(f"{column} · {month.start_time:%B %Y}")
        axis.set_ylabel("kW")
        axis.set_xlim(week_start, week_end)
        axis.set_xticks(pd.date_range(week_start, periods=7, freq="D"))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
        axis.grid(alpha=0.3)
        axis.legend()
        path = output_dir / f"{series}-predictions-{month}.svg"
        figure.savefig(path)
        print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Plot saved hourly predictions by month.")
    project_dir = Path(__file__).resolve().parents[2]
    project_output = project_dir / "output"
    actual_path = project_dir / "data" / FORECAST_FILE
    parser.add_argument("--output-dir", type=Path, default=project_output)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_months(
        project_output / "load-predictions.csv", actual_path,
        args.output_dir, "load", LOAD_TARGET,
    )
    plot_months(
        project_output / "panel-predictions.csv", actual_path,
        args.output_dir, "panel", PANEL_TARGET,
    )


if __name__ == "__main__":
    main()
