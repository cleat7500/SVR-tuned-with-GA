import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Configuration
input_file = "data/data-weather.csv"
output_file = "data/data-weather-30min.csv"

plot_hours = 48

# Load datasets
df_raw = pd.read_csv(input_file)
df_pred = pd.read_csv(output_file)

df_raw.columns = df_raw.columns.str.strip()
df_pred.columns = df_pred.columns.str.strip()

# Identify measurement columns
time_cols = ["YEAR", "MO", "DY", "HR", "MIN", "t", "timestamp"]
data_cols = [
    col for col in df_raw.columns
    if col not in time_cols and col in df_pred.columns
]

# Create datetime columns
def create_timestamp(df):
    return pd.to_datetime({
        "year": df["YEAR"],
        "month": df["MO"],
        "day": df["DY"],
        "hour": df["HR"],
        "minute": df["MIN"] if "MIN" in df.columns else 0
    }, utc=True)

df_raw["timestamp"] = create_timestamp(df_raw)
df_pred["timestamp"] = create_timestamp(df_pred)

# Sort chronologically
df_raw = df_raw.sort_values("timestamp")
df_pred = df_pred.sort_values("timestamp")

# Select plotting range
plot_start = df_raw["timestamp"].iloc[0]
plot_end = plot_start + pd.Timedelta(hours=plot_hours)

raw = df_raw[
    df_raw["timestamp"].between(plot_start, plot_end)
]

pred = df_pred[
    df_pred["timestamp"].between(plot_start, plot_end)
]

# Create subplots
fig, axes = plt.subplots(
    nrows=len(data_cols),
    ncols=1,
    figsize=(14, 3.5 * len(data_cols)),
    sharex=True,
    squeeze=False
)

for ax, col in zip(axes.flat, data_cols):

    # Interpolated values: line
    ax.plot(
        pred["timestamp"],
        pd.to_numeric(pred[col], errors="coerce"),
        linewidth=1.5,
        label="RBF Interpolated"
    )

    # Original values: dots
    ax.scatter(
        raw["timestamp"],
        pd.to_numeric(raw[col], errors="coerce"),
        color="red",
        s=20,
        zorder=3,
        label="Original Data"
    )

    ax.set_title(col)
    ax.set_ylabel(col)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")

# Shared X-axis
axes[-1, 0].set_xlabel("Time")
axes[-1, 0].tick_params(axis="x", labelrotation=45)

fig.suptitle(
    f"RBF Interpolation Comparison - First {plot_hours} Hours",
    fontsize=15
)

plt.tight_layout()
plt.show()