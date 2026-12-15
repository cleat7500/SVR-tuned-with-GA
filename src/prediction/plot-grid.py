import argparse
from pathlib import Path

import matplotlib.dates as mdates
from matplotlib.figure import Figure
import pandas as pd

from load import FORECAST_FILE, PREDICTION_START, TARGET as LOAD_TARGET
from panel import TARGET as PANEL_TARGET


def plot_grid(predictions, measured, target, path):
    months = pd.period_range(start=PREDICTION_START, periods=12, freq="M")
    figure = Figure(figsize=(17, 11), layout="constrained")
    axes = figure.subplots(nrows=4, ncols=3, sharey=True)
    figure.suptitle(f"{target} · First Monday-starting week of each month")
    figure.supylabel("Power (kW)")

    for axis, month in zip(axes.flat, months):
        first_day = month.start_time
        start = first_day + pd.Timedelta(days=(-first_day.weekday()) % 7)
        end = start + pd.Timedelta(days=7)
        predicted_week = predictions.loc[(predictions.index >= start) & (predictions.index < end)]
        measured_week = measured.loc[(measured.index >= start) & (measured.index < end)]

        axis.plot(predicted_week.index, predicted_week, color="tab:blue",
                  linewidth=1, label="Predicted (30 min)")
        axis.scatter(x=measured_week.index, y=measured_week, s=8,
                     color="tab:orange", label="Measured (hourly)")
        if not predicted_week.notna().any():
            message = "No data for this week" if measured_week.empty else "No predictions for this week"
            axis.text(x=0.02, y=0.95, s=message, va="top", transform=axis.transAxes)

        axis.set_title(label=f"{first_day:%B %Y}")
        axis.set_xlim(left=start, right=end)
        axis.set_xticks(ticks=pd.date_range(start=start, periods=7, freq="D"))
        axis.xaxis.set_major_formatter(formatter=mdates.DateFormatter(fmt="%a\n%d"))
        axis.grid(alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles=handles, labels=labels, loc="outside lower center", ncols=2)
    figure.savefig(fname=path)
    print(f"Saved: {path}")


def main():
    project_dir = Path(__file__).resolve().parents[2]
    predictions_dir = project_dir / "output"
    parser = argparse.ArgumentParser(description="Save separate 12-month load and PV grids.")
    parser.add_argument("--output-dir", type=Path, default=predictions_dir)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    actual = pd.read_csv(
        filepath_or_buffer=project_dir / "data" / FORECAST_FILE,
        usecols=["UnixTime", LOAD_TARGET, PANEL_TARGET], thousands=",",
    )
    actual.index = pd.to_datetime(arg=actual.pop(item="UnixTime"), unit="s")
    actual = actual.sort_index()

    for series, target in (("load", LOAD_TARGET), ("panel", PANEL_TARGET)):
        column = f"Predicted {target}"
        predictions = pd.read_csv(
            filepath_or_buffer=predictions_dir / f"{series}-predictions.csv",
            usecols=["Timestamp", column], parse_dates=["Timestamp"], index_col="Timestamp",
        )[column].sort_index()
        plot_grid(
            predictions=predictions, measured=actual[target].dropna(), target=target,
            path=args.output_dir / f"{series}-predictions-grid.svg",
        )


if __name__ == "__main__":
    main()
