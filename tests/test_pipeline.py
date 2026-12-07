import unittest

import pandas as pd

from analysis.pipeline import calibration_table, load_dataset


class CalibrationPipelineTests(unittest.TestCase):
    def test_dataset_has_expected_event_definition_and_features(self):
        source, features, labels = load_dataset()
        self.assertEqual(len(source), 569)
        self.assertEqual(features.shape[1], 30)
        self.assertNotIn("id", features.columns)
        self.assertEqual(int(labels.sum()), 212)
        self.assertEqual(set(labels.unique()), {0, 1})

    def test_equal_width_bins_keep_counts_and_observed_rates(self):
        predictions = pd.DataFrame(
            {
                "sample_id": [10, 11, 12, 13],
                "model": ["Model A"] * 4,
                "fold": [1, 1, 2, 2],
                "p_malignant": [0.05, 0.15, 0.85, 0.95],
                "y_malignant": [0, 0, 1, 1],
            }
        )
        bins = calibration_table(predictions, bin_count=2)
        self.assertEqual(bins["count"].tolist(), [2, 2])
        self.assertEqual(bins["observed_malignant_rate"].tolist(), [0.0, 1.0])
        self.assertAlmostEqual(bins["mean_predicted_probability"].iloc[0], 0.1)
        self.assertAlmostEqual(bins["mean_predicted_probability"].iloc[1], 0.9)
        self.assertEqual(int(bins["count"].sum()), len(predictions))


if __name__ == "__main__":
    unittest.main()
