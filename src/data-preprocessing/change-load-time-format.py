import csv
from datetime import datetime
from pathlib import Path


def main():
    data_dir = Path(__file__).resolve().parents[2] / "data" / "UnixTime"
    input_path = data_dir / "load.csv"
    output_path = data_dir / "load-time-columns.csv"
    time_columns = ["YEAR", "MO", "DY", "HR", "MIN"]

    with input_path.open(encoding="utf-8-sig", newline="") as input_file:
        reader = csv.reader(input_file)
        header = next(reader)
        rows = []
        load_column = header.index("Giao(kW)")
        for row in reader:
            unix_time, start_time = row[:2]
            time = datetime.strptime(start_time, "%d/%m/%Y %H:%M")
            if time.minute != 0:
                continue
            rows.append([
                unix_time, time.year, time.month, time.day, time.hour, time.minute,
                row[load_column],
            ])

    with output_path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(header[:1] + time_columns + [header[load_column]])
        writer.writerows(rows)

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
