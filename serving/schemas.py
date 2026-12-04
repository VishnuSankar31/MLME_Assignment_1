import numpy as np
import pandas as pd


OUTPUT_COLUMNS = [
    "record_id",
    "malignant_probability",
    "prediction",
    "prediction_source",
]


def validate_input(frame, feature_columns):
    if frame.empty:
        raise ValueError("input CSV must contain at least one record")
    if "record_id" not in frame.columns:
        raise ValueError("record_id column is required")
    if frame["record_id"].isna().any() or frame["record_id"].duplicated().any():
        raise ValueError("record_id must be present and unique")

    missing = sorted(set(feature_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing feature columns: {', '.join(missing)}")

    features = frame[feature_columns].apply(pd.to_numeric, errors="raise")
    values = features.to_numpy()
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError("Feature values must be finite and non-negative")
    if features.isna().all(axis=1).any():
        raise ValueError("A row cannot have all features missing")
    return features