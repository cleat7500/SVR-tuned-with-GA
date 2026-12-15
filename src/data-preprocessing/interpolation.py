import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def plot_first_week(original, interpolated, panel_columns):
    import matplotlib.pyplot as plt

    week_hours = 7 * 24
    hours = (original["UnixTime"] - original["UnixTime"].min()) / 3600
    window = hours[hours < week_hours].sort_values()
    time_columns = {"UnixTime", "YEAR", "MO", "DY", "HR", "MIN"}
    measurements = [column for column in original if column not in time_columns]
    figure, axes = plt.subplots(
        (len(measurements) + 1) // 2,
        2,
        sharex=True,
        figsize=(13, 8),
        layout="constrained",
        squeeze=False,
    )

    for axis, column in zip(axes.flat, measurements):
        values = interpolated.loc[window.index, column]
        axis.plot(window, values, label="Filled series" if column in panel_columns else "Weather series")
        readings = original.loc[window.index, column]
        observed = readings.notna()
        axis.scatter(
            window[observed], readings[observed], s=18, color="tab:orange",
            label="Observed", zorder=3,
        )
        if column in panel_columns:
            axis.legend()
        axis.set_title(column)
        axis.grid(alpha=0.3)
        axis.ticklabel_format(axis="y", useOffset=False)

    for axis in list(axes.flat)[len(measurements):]:
        axis.set_visible(False)

    axes[0, 0].set_xlim(0, week_hours)
    axes[0, 0].set_xticks(range(0, week_hours + 1, 24))
    figure.supxlabel("Hours since first timestamp")
    figure.suptitle("First week of weather and panel data")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Fill missing panel readings.")
    parser.add_argument("--no-plot", action="store_true", help="Skip the first-week figure.")
    args = parser.parse_args()

    data_dir = Path(__file__).resolve().parents[2] / "data" / "UnixTime"
    input_path = data_dir / "panel-joined.csv"
    output_path = data_dir / "panel-joined-inter.csv"
    data = pd.read_csv(input_path)
    if not args.no_plot:
        original = data.copy()

    unix_time = data["UnixTime"]
    panel_columns = data.columns[-3:]
    reactive_power_column = "Công suất vô công đầu ra(kvar)"

    for column in panel_columns:
        readings = data[column]
        if column == reactive_power_column:
            data[column] = readings.fillna(0)
            continue

        observed = readings.notna()
        if observed.sum() < 2:
            continue

        observed_times = unix_time[observed].sort_values()
        gaps = ~observed & unix_time.between(observed_times.iloc[0], observed_times.iloc[-1])
        data.loc[gaps, column] = np.interp(
            unix_time[gaps], observed_times, readings.loc[observed_times.index]
        )

    data.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")
    if not args.no_plot:
        plot_first_week(original, data, panel_columns)


if __name__ == "__main__":
    main()
