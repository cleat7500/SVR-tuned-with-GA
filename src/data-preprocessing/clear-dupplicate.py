import argparse
import csv
from pathlib import Path
from shutil import copymode
from tempfile import NamedTemporaryFile


TIMESTAMP_COLUMN = "Thời gian bắt đầu"
DEFAULT_INPUT = Path(__file__).resolve().parents[2] / "data" / "panel-ouput.csv"


def clear_duplicates(path):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        header = next(reader, [])
        columns = [column.removeprefix("\ufeff") for column in header]
        if TIMESTAMP_COLUMN not in columns:
            raise ValueError(f"Missing timestamp column: {TIMESTAMP_COLUMN}")
        timestamp_column = columns.index(TIMESTAMP_COLUMN)
        first_rows = {}
        retained_rows = []
        removed = 0
        for row in reader:
            if not row:
                retained_rows.append(row)
                continue
            if len(row) != len(header) or not row[timestamp_column].strip():
                raise ValueError(f"Invalid panel row on line {reader.line_num}")

            timestamp = row[timestamp_column]
            previous = first_rows.get(timestamp)
            if previous is None:
                first_rows[timestamp] = (reader.line_num, row)
                retained_rows.append(row)
                continue

            first_line, first_row = previous
            if row != first_row:
                raise ValueError(
                    f"Conflicting readings for {timestamp} on lines "
                    f"{first_line} and {reader.line_num}"
                )
            removed += 1

    if removed:
        temporary_path = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                writer = csv.writer(temporary)
                writer.writerow(header)
                writer.writerows(retained_rows)
            copymode(src=path, dst=temporary_path)
            temporary_path.replace(target=path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    return removed


def main():
    parser = argparse.ArgumentParser(
        description="Remove identical duplicate panel readings from a CSV in place.",
    )
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    path = args.path.resolve()
    try:
        removed = clear_duplicates(path=path)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(status=1, message=f"{path}: {error}\n")
    print(f"Removed {removed} duplicate rows from {path}")


if __name__ == "__main__":
    main()
