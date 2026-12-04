import argparse
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd

from serving.schemas import OUTPUT_COLUMNS, validate_input


def score(frame, bundle):
    columns = bundle["columns"]
    features = validate_input(frame, columns)
    try:
        probability = bundle["model"].predict_proba(features)[:, 1]
        prediction_source = "model"
        prediction_threshold = bundle["threshold"]
    except Exception as error:
        if "fallback_probability" not in bundle:
            raise
        logging.warning("Model scoring failed; using training-prior fallback: %s", error)
        probability = np.full(len(frame), bundle["fallback_probability"], dtype=float)
        prediction_source = "fallback_prior"
        prediction_threshold = bundle["fallback_threshold"]
    prediction = (probability >= prediction_threshold).astype(int)
    result = pd.DataFrame(
        {
            "record_id": frame["record_id"],
            "malignant_probability": probability,
            "prediction": prediction,
            "prediction_source": prediction_source,
        }
    )
    return result[OUTPUT_COLUMNS]


def fallback_score(frame, fallback_config):
    validate_input(frame, fallback_config["columns"])
    probability = np.full(len(frame), fallback_config["fallback_probability"], dtype=float)
    prediction = (probability >= fallback_config["fallback_threshold"]).astype(int)
    return pd.DataFrame(
        {
            "record_id": frame["record_id"],
            "malignant_probability": probability,
            "prediction": prediction,
            "prediction_source": "fallback_prior",
        }
    )[OUTPUT_COLUMNS]


def load_and_score(frame, model_path, fallback_path):
    try:
        bundle = joblib.load(model_path)
    except Exception as error:
        logging.warning("Model could not be loaded; using training-prior fallback: %s", error)
        with open(fallback_path, encoding="utf-8") as fallback_file:
            return fallback_score(frame, json.load(fallback_file))
    return score(frame, bundle)


def main():
    parser = argparse.ArgumentParser(description="Batch score a CSV file")
    parser.add_argument("input", help="input CSV path")
    parser.add_argument("output", help="output CSV path")
    parser.add_argument("--model", default="artifacts/model.joblib", help="model bundle path")
    parser.add_argument(
        "--fallback", default="artifacts/fallback.json", help="fallback config path"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        started = time.perf_counter()
        frame = pd.read_csv(args.input)
        result = load_and_score(frame, args.model, args.fallback)
        result.to_csv(args.output, index=False)
        logging.info("Scored %d records in %.3f seconds", len(result), time.perf_counter() - started)
    except Exception:
        logging.exception("Scoring failed; no output should be used")
        raise SystemExit(1)


if __name__ == "__main__":
    main()