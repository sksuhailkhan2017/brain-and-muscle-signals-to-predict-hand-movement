"""Build the feature table (one row per 0.25 s window) for all 12 participants."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from graspdecode.io import load_lift_table, load_series, load_channel_names
from graspdecode.labels import stage_at, crop_limits
from graspdecode.windows import window_end_times
from graspdecode.features import lift_features, feature_names

PARTICIPANTS = range(1, 13)
LEADS_MS = [100, 250, 500]


def build_one_series(table, participant, series, lifts, columns):
    """Feature rows for every window of every lift in one series."""
    series_table = table[table["series"] == series]
    if len(series_table) != len(lifts):
        raise RuntimeError(f"P{participant} S{series}: {len(series_table)} rows in table but {len(lifts)} lifts in file")

    parts = []
    for lift in lifts:
        event_row = series_table[series_table["lift"] == lift["lift"]].iloc[0]
        start, end = crop_limits(event_row, lift["eeg_t"][-1])
        end_times = window_end_times(start, end)
        if len(end_times) == 0:
            continue

        info = pd.DataFrame({
            "person": participant,
            "series": series,
            "trial": lift["lift"],
            "t_end": end_times,
            "label": stage_at(end_times, event_row),
        })
        for lead in LEADS_MS:
            info[f"label_lead{lead}"] = stage_at(end_times + lead / 1000, event_row)

        features = pd.DataFrame(lift_features(lift, end_times).astype(np.float32), columns=columns)
        parts.append(pd.concat([info, features], axis=1))
    return pd.concat(parts, ignore_index=True)


def main():
    raw_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("data/features.parquet")

    eeg_names, _ = load_channel_names(raw_dir)
    columns = feature_names(eeg_names)

    all_parts = []
    for participant in PARTICIPANTS:
        start_time = time.time()
        table = load_lift_table(raw_dir, participant)
        for series in sorted(table["series"].unique()):
            lifts = load_series(raw_dir, participant, series)
            all_parts.append(build_one_series(table, participant, series, lifts, columns))
        print(f"P{participant} done in {time.time() - start_time:.0f} s")

    data = pd.concat(all_parts, ignore_index=True)

    # simple checks before saving
    if data[columns].isna().any().any():
        raise RuntimeError("some features are NaN")
    print("rows:", len(data), " columns:", data.shape[1])
    print("windows per stage:", data["label"].value_counts().sort_index().to_dict())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out_path, index=False)
    print("saved", out_path, f"({out_path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()