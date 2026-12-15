import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from load import FORECAST_FILE, is_training_month


IRRADIANCE = "ALLSKY (W/m²)"
PRECIPITATION = "PRECTOTCORR_Clean"
WEATHER = [IRRADIANCE, "T2M (°C)", PRECIPITATION]
TARGET = "P_PV (kW)"
PREDICTED = f"Predicted {TARGET}"


def season_starts(index):
    # December starts the dry season that runs through April of the next year.
    rainy = (index.month >= 5) & (index.month <= 11)
    return pd.to_datetime({
        "year": index.year - (index.month < 5),
        "month": np.where(rainy, 5, 12),
        "day": 1,
    }).to_numpy()


def interpolate_weather(weather):
    half_hour_weather = weather.resample(rule="30min").asfreq()
    inserted = ~half_hour_weather.index.isin(weather.index)
    midpoints = half_hour_weather.index[inserted & (half_hour_weather.index.minute == 30)]
    hour = pd.Timedelta(hours=1)

    for column in weather:
        readings = weather[column].dropna()
        # Split at missing hours so the RBF does not interpolate across a weather gap.
        runs = readings.index.to_series().diff().gt(hour).cumsum()
        for _, observed in readings.groupby(by=runs):
            start, end = observed.index[0], observed.index[-1]
            targets = midpoints[(midpoints > start) & (midpoints < end)]
            if targets.empty:
                continue

            times = ((observed.index - start) / hour).to_numpy()[:, None]
            target_times = ((targets - start) / hour).to_numpy()[:, None]
            rbf = RBFInterpolator(
                y=times, d=observed.to_numpy(), neighbors=min(4, len(observed)),
                kernel="gaussian", epsilon=1.0, degree=0,
            )
            values = rbf(target_times)
            if column in (IRRADIANCE, PRECIPITATION):
                values = np.maximum(values, 0)
                half_hour = hour / 2
                dry_or_dark = (
                    observed.reindex(targets - half_hour).to_numpy() == 0
                ) & (observed.reindex(targets + half_hour).to_numpy() == 0)
                values[dry_or_dark] = 0
            half_hour_weather.loc[targets, column] = values
    return half_hour_weather


def main():
    parser = argparse.ArgumentParser(description="Predict net PV power every 30 minutes.")
    parser.add_argument("--output", type=Path, help="Override the default prediction CSV path.")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parents[2]
    data = pd.read_csv(
        filepath_or_buffer=project_dir / "data" / FORECAST_FILE,
        usecols=["UnixTime", *WEATHER, TARGET],
        thousands=",",
    ).sort_values("UnixTime")
    data.index = pd.DatetimeIndex(pd.to_datetime(data.pop("UnixTime"), unit="s"), name="Timestamp")
    weather = data[WEATHER].replace(-999, np.nan)
    has_weather = weather.notna().all(axis=1)
    training_month = is_training_month(data.index.month)
    eligible_training = training_month & has_weather & data[TARGET].notna()
    half_hour_weather = interpolate_weather(weather=weather)
    complete_weather = half_hour_weather.notna().all(axis=1)
    predictions = pd.DataFrame(index=half_hour_weather.index, columns=[PREDICTED], dtype=float)
    training_starts = season_starts(index=data.index)
    prediction_starts = season_starts(index=predictions.index)

    for start in sorted(pd.unique(prediction_starts)):
        train = (training_starts == start) & eligible_training
        predict = (prediction_starts == start) & complete_weather
        start = pd.Timestamp(start)
        season_name = "rainy" if start.month == 5 else "dry"
        label = f"{season_name.capitalize()} season starting {start:%Y-%m}"
        if train.sum() < 2:
            print(f"{label}: skipped because fewer than two training readings were available.")
            continue

        model = TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.05)),
            transformer=StandardScaler(),
        )
        model.fit(X=weather.loc[train], y=data.loc[train, TARGET])
        predictions.loc[predict, PREDICTED] = model.predict(X=half_hour_weather.loc[predict])
        print(f"{label}: trained on {train.sum()} readings and predicted {predict.sum()} half-hour intervals.")

    if predictions[PREDICTED].isna().all():
        raise ValueError("No season had enough training rows with both weather and measured net power.")

    comparison = data[[TARGET]].join(predictions).dropna(subset=[TARGET, PREDICTED])
    test = comparison.loc[~is_training_month(comparison.index.month)]
    for month, rows in test.groupby(test.index.to_period("M")):
        actual, predicted = rows[TARGET], rows[PREDICTED]
        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        print(f"{month} test ({len(actual)} rows): MAE={mae:.3f}, RMSE={rmse:.3f}")

    output_path = args.output or project_dir / "output" / "panel-predictions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
