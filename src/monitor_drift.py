"""I use PSI to compare new feature data with my training data"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


STABLE_LIMIT = 0.10
ALERT_LIMIT = 0.25
EPSILON = 1e-6


def build_drift_reference(frame, number_of_bins=10):
    reference = {}
    for column in frame.columns:
        values = pd.to_numeric(frame[column], errors="raise").dropna().to_numpy()
        internal_edges = np.unique(
            np.quantile(values, np.linspace(0, 1, number_of_bins + 1)[1:-1])
        )
        edges = np.concatenate(([-np.inf], internal_edges, [np.inf]))
        counts, _ = np.histogram(values, bins=edges)
        proportions = counts / counts.sum()
        reference[column] = {
            "bin_edges": edges.tolist(),
            "expected_proportions": proportions.tolist(),
            "missing_rate": float(frame[column].isna().mean()),
        }
    return reference


def calculate_psi(expected, actual):
    expected = np.clip(np.asarray(expected, dtype=float), EPSILON, None)
    actual = np.clip(np.asarray(actual, dtype=float), EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_status(value):
    if value < STABLE_LIMIT:
        return "stable"
    if value < ALERT_LIMIT:
        return "warning"
    return "alert"


def create_drift_report(frame, bundle):
    missing_columns = sorted(set(bundle["columns"]) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing feature columns: {', '.join(missing_columns)}")

    feature_results = []
    for column in bundle["columns"]:
        current = pd.to_numeric(frame[column], errors="raise")
        values = current.dropna().to_numpy()
        reference = bundle["drift_reference"][column]
        edges = np.asarray(reference["bin_edges"], dtype=float)
        counts, _ = np.histogram(values, bins=edges)
        actual = counts / counts.sum() if counts.sum() else np.zeros(len(counts))
        psi = calculate_psi(reference["expected_proportions"], actual)
        feature_results.append(
            {
                "feature": column,
                "psi": round(psi, 6),
                "status": psi_status(psi),
                "training_missing_rate": round(reference["missing_rate"], 6),
                "current_missing_rate": round(float(current.isna().mean()), 6),
            }
        )

    order = {"stable": 0, "warning": 1, "alert": 2}
    overall_status = max(feature_results, key=lambda item: order[item["status"]])["status"]
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "records_checked": len(frame),
        "thresholds": {
            "stable": "PSI < 0.10",
            "warning": "0.10 <= PSI < 0.25",
            "alert": "PSI >= 0.25",
        },
        "overall_status": overall_status,
        "features": feature_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Create a PSI drift report for a CSV file")
    parser.add_argument("input", help="CSV file containing new feature data")
    parser.add_argument(
        "--model", default="artifacts/model.joblib", help="saved model bundle path"
    )
    parser.add_argument(
        "--output", default="artifacts/drift_report.json", help="JSON report path"
    )
    args = parser.parse_args()

    report = create_drift_report(pd.read_csv(args.input), joblib.load(args.model))
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"overall_status: {report['overall_status']}")
    print(f"drift_report: {output_path}")


if __name__ == "__main__":
    main()
