from pathlib import Path
import pandas as pd
def prepare_dataset(
    df,
    source,
    latitude,
    longitude,
    timezone_name,
):
    """Validate a dataset and attach collection metadata."""
    if df.empty:
        raise ValueError(f"{source}: API returned an empty dataset.")
    if "time" not in df.columns:
        raise ValueError(f"{source}: Missing required 'time' column.")
    df = df.copy()
    # Parse timestamps and require timezone-aware values.
    timestamps = pd.to_datetime(df["time"], errors="raise")
    if timestamps.dt.tz is None:
        raise ValueError(
            f"{source}: Timestamps must include timezone information."
        )
    if timestamps.isna().any():
        raise ValueError(f"{source}: Missing timestamps detected.")
    # Convert timestamps to UTC for consistent validation.
    timestamps_utc = timestamps.dt.tz_convert("UTC")
    if timestamps_utc.duplicated().any():
        raise ValueError(f"{source}: Duplicate timestamps detected.")
    # Sort records chronologically.
    df["time"] = timestamps
    df = df.sort_values("time").reset_index(drop=True)
    # Capture collection time once for this dataset.
    retrieved_at = pd.Timestamp.now(tz="UTC")
    # Classify timestamps relative to the current collection hour.
    reference_hour = retrieved_at.floor("h")
    timestamps_utc = df["time"].dt.tz_convert("UTC")
    df["time_relation"] = "forecast"
    df.loc[
        timestamps_utc < reference_hour,
        "time_relation"
    ] = "past"
    df.loc[
        timestamps_utc == reference_hour,
        "time_relation"
    ] = "current"
    # Attach collection metadata.
    df["retrieved_at_utc"] = retrieved_at.isoformat()
    df["source"] = source
    df["latitude"] = latitude
    df["longitude"] = longitude
    df["timezone"] = timezone_name
    print(f"\n--- {source.upper()} VALIDATION ---")
    print("Rows:", len(df))
    print("Start:", df["time"].min())
    print("End:", df["time"].max())
    print("Duplicate timestamps:", df["time"].duplicated().sum())
    print("\nTime classification:")
    print(df["time_relation"].value_counts())
    print("\nMissing values:")
    print(df.isnull().sum())
    return df, retrieved_at
def _atomic_save(df, output_file):
    """Write a CSV to a temporary file before replacing the target."""
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = output_file.with_name(
        output_file.name + ".tmp"
    )
    try:
        df.to_csv(temporary_file, index=False)
        temporary_file.replace(output_file)
    finally:
        if temporary_file.exists():
            temporary_file.unlink()
def save_dataset(
    df,
    project_root,
    source,
    latest_filename,
    retrieved_at,
):
    """Save a latest CSV and a permanent timestamped snapshot."""
    raw_folder = Path(project_root) / "data" / "raw"
    snapshot_folder = raw_folder / "snapshots" / source
    raw_folder.mkdir(parents=True, exist_ok=True)
    snapshot_folder.mkdir(parents=True, exist_ok=True)
    timestamp = retrieved_at.strftime("%Y%m%dT%H%M%S%fZ")
    snapshot_file = snapshot_folder / f"{source}_{timestamp}.csv"
    latest_file = raw_folder / latest_filename
    # Preserve the snapshot first.
    _atomic_save(df, snapshot_file)
    # Update the latest dataset only after snapshot creation succeeds.
    _atomic_save(df, latest_file)
    print("\nSnapshot saved:", snapshot_file)
    print("Latest dataset saved:", latest_file)
    return snapshot_file, latest_file
