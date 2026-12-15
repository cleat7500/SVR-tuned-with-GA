import pandas as pd
from pathlib import Path

# Configuration
input_files = [
    "data/load.csv",
    "data/panel-ouput.csv",
    "data/data-weather.csv"
]

output_dir = Path("data/UnixTime")
output_dir.mkdir(parents=True, exist_ok=True)

# Unix epoch
epoch = pd.Timestamp("1970-01-01", tz="UTC")

for input_file in input_files:
    input_path = Path(input_file)

    # Load CSV
    df = pd.read_csv(input_path)
    df.columns = df.columns.str.strip()

    # Create timestamps based on file format
    if input_path.name == "load.csv":
        timestamps = pd.to_datetime(
            df["Thời gian bắt đầu"],
            format="%d/%m/%Y %H:%M",
            utc=True
        )

    elif input_path.name == "panel-ouput.csv":
        timestamps = pd.to_datetime(
            df["Thời gian bắt đầu"],
            format="%Y-%m-%d %H:%M:%S",
            utc=True
        )

    elif input_path.name == "data-weather.csv":
        timestamps = pd.to_datetime({
            "year": df["YEAR"],
            "month": df["MO"],
            "day": df["DY"],
            "hour": df["HR"]
        }, utc=True)

    # Convert to Unix seconds
    df["UnixTime"] = (
        (timestamps - epoch)
        .dt.total_seconds()
        .astype("int64")
    )

    # Move UnixTime to the first column
    cols = ["UnixTime"] + [
        col for col in df.columns if col != "UnixTime"
    ]
    df = df[cols]

    # Export CSV
    output_file = output_dir / input_path.name
    df.to_csv(output_file, index=False)

    print(f"Saved: {output_file}")
    print(df.head(3))
    print()
