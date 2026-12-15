import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pygad
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


FORECAST_FILE = "Data_forecast_v2.csv"
TARGET = "P_giao (kW)"
HOLIDAY = "Holiday Type"
PREDICTION_START = "2025-11-01"
PREDICTION_END = "2026-11-01"


def is_training_month(month):
    # Each three-month block starts in November, February, May, or August.
    return month % 3 != 1


def calendar_features(index, holidays):
    holiday_weight = holidays.map({0: 0.0, 1: 0.5, 2: 1.0})
    if holiday_weight.isna().any():
        raise ValueError(f"{HOLIDAY} must be 0, 1, or 2 for every model timestamp.")
    month = 2 * np.pi * (index.month - 1) / 12
    hour = 2 * np.pi * (index.hour + index.minute / 60) / 24
    weekday = 2 * np.pi * index.day_of_week / 7
    return pd.DataFrame(data={
        "MonthCos": np.cos(month),
        "MonthSin": np.sin(month),
        "HourCos": np.cos(hour),
        "HourSin": np.sin(hour),
        "HalfDayCos": 0.5 * np.cos(2 * hour),
        "HalfDaySin": 0.5 * np.sin(2 * hour),
        "WeekdayCos": 0.5 * np.cos(weekday),
        "WeekdaySin": 0.5 * np.sin(weekday),
        HOLIDAY: holiday_weight.to_numpy(),
    }, index=index)


def make_model(genes):
    c, gamma, epsilon = np.power(10.0, genes)
    return TransformedTargetRegressor(
        regressor=SVR(kernel="rbf", C=c, gamma=gamma, epsilon=epsilon),
        transformer=StandardScaler(),
    )


def tune_model(features, target, generations):
    timestamps = target.index.to_series()
    last_reading = timestamps.groupby(by=target.index.to_period(freq="M")).transform(func="max")
    # Validate across seasons using a contiguous block from each observed month.
    validation = timestamps > last_reading - pd.Timedelta(days=7)
    if validation.all():
        validation.iloc[:len(target) * 4 // 5] = False
    x_train, y_train = features.loc[~validation], target.loc[~validation]
    x_validation, y_validation = features.loc[validation], target.loc[validation]

    def fitness(ga_instance, solution, solution_idx):
        model = make_model(genes=solution)
        model.fit(X=x_train, y=y_train)
        return -mean_squared_error(
            y_true=y_validation,
            y_pred=model.predict(X=x_validation),
        )

    ga = pygad.GA(
        num_generations=generations,
        sol_per_pop=8,
        num_parents_mating=4,
        num_genes=3,
        fitness_func=fitness,
        gene_space=[
            {"low": 0.0, "high": 1.5},  # log10(C)
            {"low": -1.3, "high": 0.0},  # log10(gamma)
            {"low": -3.0, "high": -0.5},  # log10(epsilon)
        ],
        mutation_num_genes=1,
        random_seed=42,
    )
    print(f"Tuning on {len(x_train)} training and {len(x_validation)} validation rows...", flush=True)
    ga.run()
    genes, validation_fitness, _ = ga.best_solution(pop_fitness=ga.last_generation_fitness)
    c, gamma, epsilon = np.power(10.0, genes)
    print(f"Best parameters: C={c:.6g}, gamma={gamma:.6g}, epsilon={epsilon:.6g}")
    print(f"Validation RMSE: {np.sqrt(-validation_fitness):.3f} kW")

    model = make_model(genes=genes)
    return model.fit(X=features, y=target)


def main():
    parser = argparse.ArgumentParser(description="Tune load RBF SVR for 30-minute predictions.")
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--output", type=Path, help="Override the default prediction CSV path.")
    args = parser.parse_args()
    if args.generations < 1:
        parser.error(message="--generations must be at least 1")

    project_dir = Path(__file__).resolve().parents[2]
    data_dir = project_dir / "data"
    data = pd.read_csv(
        filepath_or_buffer=data_dir / FORECAST_FILE,
        usecols=["UnixTime", HOLIDAY, TARGET],
        thousands=",",
    )
    # UnixTime encodes the calendar fields used by the load export.
    data.index = pd.DatetimeIndex(
        data=pd.to_datetime(arg=data.pop(item="UnixTime"), unit="s"), name="Timestamp",
    )
    data = data.sort_index()
    training = data.loc[is_training_month(month=data.index.month)]
    timestamps = pd.date_range(
        start=PREDICTION_START, end=PREDICTION_END, freq="30min", inclusive="left", name="Timestamp",
    )
    daily_types = data[HOLIDAY].groupby(by=data.index.normalize())
    if daily_types.nunique().gt(1).any():
        raise ValueError(f"{HOLIDAY} must be consistent within each date.")
    daily_holidays = daily_types.first()
    features = calendar_features(
        index=timestamps, holidays=daily_holidays.reindex(timestamps.normalize()),
    )
    predictions = pd.DataFrame(index=timestamps)

    observed = training.dropna(subset=[TARGET])
    if len(observed) < 3:
        raise ValueError(f"Too few training readings for {TARGET}.")
    print(f"Training {TARGET} on {len(observed)} readings", flush=True)
    model = tune_model(
        features=calendar_features(index=observed.index, holidays=observed[HOLIDAY]),
        target=observed[TARGET],
        generations=args.generations,
    )
    predictions[f"Predicted {TARGET}"] = model.predict(X=features)

    print(f"Predicted {len(predictions)} half-hour rows from {PREDICTION_START} through October 2026.")
    output_dir = project_dir / "output"
    output_dir.mkdir(exist_ok=True)
    csv_path = args.output or output_dir / "load-predictions.csv"
    predictions.to_csv(path_or_buf=csv_path)
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
