import time

import joblib
import numpy as np
import pandas as pd

from serving.app import score


def main():
    bundle = joblib.load("artifacts/model.joblib")
    sample = pd.read_csv("sample.csv")
    batch = pd.concat([sample] * 20, ignore_index=True)
    batch["record_id"] = np.arange(len(batch))

    score(batch, bundle)
    times = []
    for _ in range(10):
        started = time.perf_counter()
        score(batch, bundle)
        times.append(time.perf_counter() - started)

    median_seconds = float(np.median(times))
    print(f"batch_records: {len(batch)}")
    print(f"median_seconds: {median_seconds:.6f}")
    print(f"median_records_per_second: {len(batch) / median_seconds:.2f}")

    check = batch.head(2).copy()
    check.loc[0, bundle["columns"][0]] = np.nan
    assert len(score(check, bundle)) == 2
    print("single_missing_value: accepted_and_imputed")

    check.loc[0, bundle["columns"][0]] = 1e9
    probability = score(check, bundle).iloc[0]["malignant_probability"]
    print(f"extreme_value_probability: {probability:.4f}")

    try:
        score(check.drop(columns=bundle["columns"][0]), bundle)
    except ValueError:
        print("missing_column: rejected")
    else:
        raise AssertionError("Missing feature column was not rejected")


if __name__ == "__main__":
    main()
