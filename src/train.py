from pathlib import Path
import json

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from src.data_pipeline import load_and_split
from src.evaluate import calculate_metrics, save_evaluation_plots
from src.monitor_drift import build_drift_reference


def main():
    X_train, X_valid, X_test, y_train, y_valid, y_test = load_and_split()
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=150, class_weight="balanced", random_state=42, n_jobs=1
        ),
    )
    model.fit(X_train, y_train)

    baseline = DummyClassifier(strategy="prior").fit(X_train, y_train)
    valid_probability = model.predict_proba(X_valid)[:, 1]
    candidates = np.arange(0.10, 0.91, 0.05)
    threshold = float(
        max(candidates, key=lambda x: f1_score(y_valid, valid_probability >= x, average="macro"))
    )

    test_probability = model.predict_proba(X_test)[:, 1]
    test_prediction = test_probability >= threshold
    baseline_probability = baseline.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(
        y_test, test_probability, test_prediction, baseline_probability, threshold
    )

    fallback_probability = float(y_train.mean())
    fallback_threshold = 0.50
    drift_reference = build_drift_reference(X_train)
    bundle = {
        "model": model,
        "columns": list(X_train.columns),
        "threshold": threshold,
        "fallback_probability": fallback_probability,
        "fallback_threshold": fallback_threshold,
        "drift_reference": drift_reference,
        "metrics": metrics,
    }

    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(bundle, "artifacts/model.joblib")
    fallback_config = {
        "columns": list(X_train.columns),
        "threshold": threshold,
        "fallback_probability": fallback_probability,
        "fallback_threshold": fallback_threshold,
    }
    Path("artifacts/fallback.json").write_text(
        json.dumps(fallback_config, indent=2), encoding="utf-8"
    )
    save_evaluation_plots(
        y_test, test_probability, test_prediction, "artifacts/evaluation.png"
    )
    X_test.assign(record_id=np.arange(len(X_test))).to_csv("sample.csv", index=False)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
