import unittest

import joblib
import numpy as np
import pandas as pd

from serving.app import load_and_score, score


class BrokenModel:
    def predict_proba(self, features):
        raise RuntimeError("test model failure")


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load("artifacts/model.joblib")
        cls.sample = pd.read_csv("sample.csv").head(3)

    def test_output_keeps_record_ids(self):
        result = score(self.sample, self.bundle)
        self.assertListEqual(result["record_id"].tolist(), self.sample["record_id"].tolist())
        self.assertTrue(result["malignant_probability"].between(0, 1).all())

    def test_one_missing_value_is_imputed(self):
        frame = self.sample.copy()
        frame.loc[0, self.bundle["columns"][0]] = np.nan
        self.assertEqual(len(score(frame, self.bundle)), len(frame))

    def test_duplicate_id_is_rejected(self):
        frame = self.sample.copy()
        frame.loc[1, "record_id"] = frame.loc[0, "record_id"]
        with self.assertRaises(ValueError):
            score(frame, self.bundle)

    def test_missing_column_is_rejected(self):
        frame = self.sample.drop(columns=self.bundle["columns"][0])
        with self.assertRaises(ValueError):
            score(frame, self.bundle)

    def test_model_failure_uses_training_prior(self):
        bundle = dict(self.bundle)
        bundle["model"] = BrokenModel()
        result = score(self.sample, bundle)
        self.assertTrue((result["prediction_source"] == "fallback_prior").all())
        self.assertTrue(
            np.allclose(
                result["malignant_probability"], bundle["fallback_probability"]
            )
        )
        self.assertTrue((result["prediction"] == 0).all())
        self.assertEqual(bundle["fallback_threshold"], 0.50)

    def test_missing_model_file_uses_fallback_config(self):
        result = load_and_score(
            self.sample,
            "artifacts/model-that-does-not-exist.joblib",
            "artifacts/fallback.json",
        )
        self.assertTrue((result["prediction_source"] == "fallback_prior").all())
        self.assertTrue(
            np.allclose(
                result["malignant_probability"], self.bundle["fallback_probability"]
            )
        )
        self.assertTrue((result["prediction"] == 0).all())

    def test_empty_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one record"):
            score(self.sample.iloc[0:0], self.bundle)


if __name__ == "__main__":
    unittest.main()

