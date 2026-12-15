import csv
from pathlib import Path


def main():
    data_dir = Path(__file__).resolve().parents[2] / "data" / "UnixTime"
    panel_path = data_dir / "panel-ouput.csv"
    weather_path = data_dir / "data-weather.csv"
    output_path = data_dir / "panel-joined.csv"

    with panel_path.open(encoding="utf-8-sig", newline="") as panel_file:
        panel_rows = csv.DictReader(panel_file)
        panel_columns = panel_rows.fieldnames[-3:]
        panel_by_time = {}
        for row in panel_rows:
            timestamp = int(row["UnixTime"])
            if timestamp in panel_by_time:
                raise ValueError(f"Duplicate panel UnixTime: {timestamp}")
            panel_by_time[timestamp] = [row[column] for column in panel_columns]

    missing_values = [""] * len(panel_columns)
    with (
        weather_path.open(encoding="utf-8-sig", newline="") as weather_file,
        output_path.open("w", encoding="utf-8", newline="") as output_file,
    ):
        weather_rows = csv.reader(weather_file)
        weather_columns = next(weather_rows)
        timestamp_column = weather_columns.index("UnixTime")
        writer = csv.writer(output_file)
        writer.writerow(weather_columns + panel_columns)
        for row in weather_rows:
            timestamp = int(row[timestamp_column])
            writer.writerow(row + panel_by_time.get(timestamp, missing_values))


if __name__ == "__main__":
    main()
