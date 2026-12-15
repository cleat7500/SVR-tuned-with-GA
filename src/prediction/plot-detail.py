import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.dates as mdates
from matplotlib.figure import Figure
import pandas as pd

from load import FORECAST_FILE, TARGET as LOAD_TARGET
from panel import TARGET as PANEL_TARGET


def plot_detail(predictions, measured, series, target, output_dir):
    coverage = predictions.index
    if series == "panel":
        coverage = coverage.union(measured.index)
    if coverage.empty:
        return

    first_day = coverage.min().normalize()
    first_monday = first_day - pd.Timedelta(days=first_day.weekday())
    weeks_by_month = defaultdict(list)
    for start in pd.date_range(first_monday, coverage.max(), freq="W-MON"):
        # Keep the initial partial week with the first month of data.
        month = max(start, first_day).to_period("M")
        weeks_by_month[month].append(start)

    for month, weeks in weeks_by_month.items():
        figure = Figure(figsize=(15, 2.5 * len(weeks) + 1), layout="constrained")
        figure.suptitle(f"{target} · {month.start_time:%B %Y}")
        figure.supylabel("Power (kW)")
        axes = figure.subplots(nrows=len(weeks), sharey=True, squeeze=False)

        for axis, start in zip(axes.flat, weeks):
            end = start + pd.Timedelta(days=7)
            sunday = end - pd.Timedelta(days=1)
            predicted_week = predictions.loc[(predictions.index >= start) & (predictions.index < end)]
            measured_week = measured.loc[(measured.index >= start) & (measured.index < end)]

            axis.plot(predicted_week.index, predicted_week, color="tab:blue",
                      linewidth=1, label="Predicted (30 min)")
            axis.scatter(measured_week.index, measured_week, s=8,
                         color="tab:orange", label="Measured (hourly)")
            if not predicted_week.notna().any():
                message = "No data for this week" if measured_week.empty else "No predictions for this week"
                axis.text(0.02, 0.95, message, va="top", transform=axis.transAxes)

            axis.set_title(f"{start:%d %b %Y} – {sunday:%d %b %Y}")
            axis.set_xlim(start, end)
            axis.set_xticks(pd.date_range(start, periods=7, freq="D"))
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
            axis.grid(alpha=0.3)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=2)
        path = output_dir / f"{series}-predictions-{month}.svg"
        figure.savefig(path)
        print(f"Saved: {path}")


def main():
    project_dir = Path(__file__).resolve().parents[2]
    predictions_dir = project_dir / "output"
    parser = argparse.ArgumentParser(description="Save monthly load and PV figures with weekly subplots.")
    parser.add_argument("--output-dir", type=Path, default=predictions_dir / "detail")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    actual = pd.read_csv(
        project_dir / "data" / FORECAST_FILE,
        usecols=["UnixTime", LOAD_TARGET, PANEL_TARGET], thousands=",",
    )
    actual.index = pd.to_datetime(actual.pop("UnixTime"), unit="s")
    actual = actual.sort_index()

    for series, target in (("load", LOAD_TARGET), ("panel", PANEL_TARGET)):
        column = f"Predicted {target}"
        predictions = pd.read_csv(
            predictions_dir / f"{series}-predictions.csv",
            usecols=["Timestamp", column], parse_dates=["Timestamp"], index_col="Timestamp",
        )[column].sort_index()
        plot_detail(predictions, actual[target].dropna(), series, target, args.output_dir)


if __name__ == "__main__":
    main()
