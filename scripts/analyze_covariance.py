"""Compare class covariance matrices using training data only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from graspdecode.splits import make_splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()

    filename = "synthetic_features.parquet" if args.synthetic else "features.parquet"
    df = pd.read_parquet(Path(args.data_root) / filename)

    output = Path("results/synthetic" if args.synthetic else "results")
    (output / "tables").mkdir(parents=True, exist_ok=True)

    rows = []

    for signals in ("eeg", "emg", "both"):
        prefixes = ("eeg_", "emg_") if signals == "both" else (signals + "_",)
        columns = [c for c in df.columns if c.startswith(prefixes)]

        for person, train, test in make_splits(df, "loso"):
            training = df.iloc[train]
            X = StandardScaler().fit_transform(training[columns])
            y = training["label"].to_numpy()

            covariances = {}
            counts = {}

            for label in range(6):
                values = X[y == label]

                if len(values) < 2:
                    continue

                covariances[label] = np.cov(values, rowvar=False)
                counts[label] = len(values)

            if not covariances:
                continue

            pooled = sum(
                (counts[k] - 1) * covariances[k]
                for k in covariances
            ) / sum(counts[k] - 1 for k in covariances)

            denominator = max(np.linalg.norm(pooled, "fro"), 1e-12)

            for label, covariance in covariances.items():
                distance = np.linalg.norm(covariance - pooled, "fro")
                rows.append({
                    "test_person": person,
                    "signals": signals,
                    "label": label,
                    "training_samples": counts[label],
                    "relative_covariance_distance": distance / denominator,
                })

    results = pd.DataFrame(rows)
    results.to_csv(output / "tables/covariance_analysis.csv", index=False)

    print(results.groupby("signals")["relative_covariance_distance"].mean())
    print("Covariance analysis saved successfully.")


if __name__ == "__main__":
    main()
