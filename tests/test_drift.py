import unittest

import joblib
import pandas as pd

from src.monitor_drift import calculate_psi, create_drift_report


class DriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load("artifacts/model.joblib")
        cls.sample = pd.read_csv("sample.csv")

    def test_equal_distributions_have_zero_psi(self):
        self.assertAlmostEqual(calculate_psi([0.2, 0.8], [0.2, 0.8]), 0.0)

    def test_report_covers_every_feature(self):
        report = create_drift_report(self.sample, self.bundle)
        self.assertEqual(len(report["features"]), len(self.bundle["columns"]))
        self.assertIn(report["overall_status"], {"stable", "warning", "alert"})

    def test_strong_feature_shift_produces_alert(self):
        shifted = self.sample.copy()
        feature = self.bundle["columns"][0]
        shifted[feature] = shifted[feature].max() * 100
        report = create_drift_report(shifted, self.bundle)
        feature_result = next(
            item for item in report["features"] if item["feature"] == feature
        )
        self.assertEqual(feature_result["status"], "alert")
        self.assertEqual(report["overall_status"], "alert")


if __name__ == "__main__":
    unittest.main()