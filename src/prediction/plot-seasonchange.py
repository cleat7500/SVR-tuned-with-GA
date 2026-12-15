import argparse
from pathlib import Path

import matplotlib.dates as mdates
from matplotlib.figure import Figure
import pandas as pd

from load import FORECAST_FILE
from panel import PREDICTED, TARGET, season_starts


def plot_season_change(boundary, predictions, measured, output_dir):
    start = boundary - pd.Timedelta(days=3)
    end = boundary + pd.Timedelta(days=4)
    predicted_week = predictions.loc[(predictions.index >= start) & (predictions.index < end)]
    measured_week = measured.loc[(measured.index >= start) & (measured.index < end)]
    if not predicted_week.notna().any() and measured_week.empty:
        return False

    figure = Figure(figsize=(14, 4), layout="constrained")
    axis = figure.subplots()
    axis.axvline(x=boundary, color="0.35", linestyle="--", label="Model reset")
    has_prediction = False
    for rows in (predicted_week.loc[predicted_week.index < boundary],
                 predicted_week.loc[predicted_week.index >= boundary]):
        if rows.notna().any():
            axis.plot(
                rows.index, rows, color="tab:blue", marker=".", markersize=2,
                linewidth=1, label=None if has_prediction else "Predicted (30 min)",
            )
            has_prediction = True
    if not measured_week.empty:
        axis.scatter(x=measured_week.index, y=measured_week, s=12,
                     color="tab:orange", label="Measured (hourly)")

    transition = "Dry to rainy" if boundary.month == 5 else "Rainy to dry"
    axis.set_title(label=f"Panel power · {transition} · {boundary:%d %b %Y}")
    axis.set_ylabel(ylabel="kW")
    axis.set_xlim(left=start, right=end)
    axis.set_xticks(ticks=pd.date_range(start=start, periods=7, freq="D"))
    axis.xaxis.set_major_formatter(formatter=mdates.DateFormatter(fmt="%a %d %b"))
    axis.grid(alpha=0.3)
    axis.legend()
    path = output_dir / f"panel-season-change-{boundary:%Y-%m-%d}.svg"
    figure.savefig(fname=path)
    print(f"Saved: {path}")
    return True


def main():
    project_dir = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Plot panel power around season changes.")
    parser.add_argument("--output-dir", type=Path, default=project_dir / "output")
    args = parser.parse_args()

    predictions = pd.read_csv(
        filepath_or_buffer=project_dir / "output" / "panel-predictions.csv",
        usecols=["Timestamp", PREDICTED], parse_dates=["Timestamp"], index_col="Timestamp",
    )[PREDICTED].sort_index()
    actual = pd.read_csv(
        filepath_or_buffer=project_dir / "data" / FORECAST_FILE,
        usecols=["UnixTime", TARGET],
        thousands=",",
    )
    actual.index = pd.to_datetime(arg=actual.pop(item="UnixTime"), unit="s")
    measured = actual[TARGET].dropna().sort_index()
    available = predictions.dropna().index.union(measured.index)
    if available.empty:
        parser.error(message="No measured or predicted panel power is available.")

    boundaries = pd.DatetimeIndex(season_starts(index=available)).unique().sort_values()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for boundary in boundaries[(boundaries >= available.min()) & (boundaries <= available.max())]:
        saved += plot_season_change(
            boundary=boundary, predictions=predictions, measured=measured, output_dir=args.output_dir,
        )
    if not saved:
        print("No season change has data within its seven-day window.")


if __name__ == "__main__":
    main()
