import unittest

import pandas as pd

from timeseries_data import generate_data, prepare_uploaded_data, resample_series


class TimeSeriesDataTests(unittest.TestCase):
    def test_generated_series_is_reproducible(self):
        first = generate_data(30, seed=11)
        second = generate_data(30, seed=11)

        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(list(first.columns), ["ds", "y"])

    def test_uploaded_data_drops_invalid_rows_and_averages_duplicate_dates(self):
        raw_data = pd.DataFrame(
            {
                "date": [
                    "2026-01-01",
                    "2026-01-01",
                    "bad date",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-05",
                    "2026-01-06",
                    "2026-01-07",
                    "2026-01-08",
                ],
                "value": [10, 20, 40, 30, 40, 50, 60, 70, 80, 90],
            }
        )

        cleaned, invalid_rows, duplicate_count = prepare_uploaded_data(
            raw_data,
            "date",
            "value",
        )

        self.assertEqual(invalid_rows, 1)
        self.assertEqual(duplicate_count, 1)
        self.assertEqual(len(cleaned), 8)
        self.assertEqual(cleaned.loc[0, "y"], 15)

    def test_uploaded_data_requires_seven_valid_observations(self):
        raw_data = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=6),
                "value": range(6),
            }
        )

        with self.assertRaisesRegex(ValueError, "au moins 7"):
            prepare_uploaded_data(raw_data, "date", "value")

    def test_resampling_produces_a_regular_series_and_checks_length(self):
        daily_data = generate_data(400)

        weekly_data = resample_series(daily_data, "W")

        self.assertGreaterEqual(len(weekly_data), 7)
        self.assertEqual(weekly_data["ds"].diff().dropna().dt.days.unique().tolist(), [7])
        with self.assertRaisesRegex(ValueError, "moins de 7 périodes"):
            resample_series(daily_data.head(30), "MS")


if __name__ == "__main__":
    unittest.main()
