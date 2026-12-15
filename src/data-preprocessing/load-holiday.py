import csv
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory


def add_holidays(load_path, calendar_path):
    holiday_column = "IsHoliday"
    holidays = {}
    with calendar_path.open(encoding="utf-8-sig", newline="") as calendar_file:
        for row in csv.DictReader(calendar_file):
            day = date.fromisoformat(row["Date"])
            if day in holidays:
                raise ValueError(f"Duplicate holiday calendar date: {day}")
            holidays[day] = row[holiday_column]

    with TemporaryDirectory(dir=load_path.parent) as temp_dir:
        output_path = Path(temp_dir) / load_path.name
        with (
            load_path.open(encoding="utf-8-sig", newline="") as load_file,
            output_path.open("w", encoding="utf-8", newline="") as output_file,
        ):
            reader = csv.DictReader(load_file)
            columns = [column for column in reader.fieldnames if column != holiday_column]
            columns.insert(columns.index("MIN") + 1, holiday_column)
            writer = csv.DictWriter(output_file, fieldnames=columns)
            writer.writeheader()
            for row in reader:
                day = date(int(row["YEAR"]), int(row["MO"]), int(row["DY"]))
                if day not in holidays:
                    raise ValueError(f"No holiday calendar entry for load date {day}")
                row[holiday_column] = holidays[day]
                writer.writerow(row)
        output_path.replace(load_path)


def main():
    data_dir = Path(__file__).resolve().parents[2] / "data"
    load_path = data_dir / "UnixTime" / "load-time-columns.csv"
    calendar_path = data_dir / "vietnam_holiday_calendar_2025-11-01_to_2026-10-31.csv"
    add_holidays(load_path, calendar_path)
    print(f"Saved: {load_path}")


if __name__ == "__main__":
    main()
