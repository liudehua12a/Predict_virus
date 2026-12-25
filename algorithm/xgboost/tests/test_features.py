import unittest

import numpy as np
import pandas as pd

from maize import features as data


class GradeTests(unittest.TestCase):
    def test_di_thresholds(self):
        from maize.training import di_levels
        levels = di_levels([0, 1, 10, 20, 40, 60, np.nan])
        self.assertEqual(list(levels[:-1]), [f"{n}级" for n in range(6)])
        self.assertTrue(pd.isna(levels[-1]))


class WeatherTests(unittest.TestCase):
    def test_extremes(self):
        hourly = pd.DataFrame({k: np.arange(24) for k in data.EXTREME_SOURCE})
        hourly["relative_humidity"] = 90
        hourly["site_id"] = "s"
        hourly["date"] = pd.Timestamp("2026-07-01")
        result = data.add_daily_ranges(hourly[["site_id", "date"]].iloc[:1], hourly)
        self.assertEqual(result.temperature_min.iloc[0], 0)
        self.assertEqual(result.temperature_max.iloc[0], 23)
        self.assertEqual(result.wind_speed_max.iloc[0], 23)
        self.assertEqual(result.precipitation_max.iloc[0], 23)

    def test_windows_and_stage(self):
        dates = pd.date_range("2026-06-20", periods=30)
        daily = pd.DataFrame(1.0, index=dates, columns=data.WEATHER + data.EXTREMES)
        daily["date"] = dates
        daily["site_id"] = "s"
        daily["relative_humidity"] = 90.0
        daily["temperature"] = [18.0] * 26 + [28.0, 17.0, 29.0, 70.0]
        daily["temperature_max"] = np.arange(30)
        daily["temperature_range"] = daily["humidity_range"] = 0.0
        disease = pd.DataFrame(
            dict(site_id="s", date=dates[[0, 26, 27, 28]], 生育期=["V10-12", None, "VT", "R2"])
        )
        disease[data.TARGETS] = 0.0
        result, cols = data.training_table(daily, disease)
        self.assertEqual(list(result.date), list(dates[[27, 28]]))
        row = result.iloc[0]
        self.assertEqual(row.previous_stage, 11)
        self.assertEqual(result.iloc[1].previous_stage, 21)
        self.assertEqual(row.high_humidity_28d_count, 28)
        self.assertEqual(row.rainy_streak_days, 28)
        self.assertEqual(row.temperature_max, 27)
        self.assertEqual(result.iloc[1].hot_streak_days, 1)
        for n in (7, 14, 21, 28):
            self.assertEqual(row[f"rain_sum_{n}d"], n)
        self.assertNotIn("rain_sum_3d", cols)
        self.assertEqual(len(cols), 67)
        self.assertEqual(len(set(data.FEATURES)), 68)
        self.assertNotIn("previous_incidence", data.FEATURES)
        self.assertEqual(set(data.TARGETS), {"gray_index", "white_index", "blight_index"})
        self.assertNotIn("stage", cols)
        self.assertTrue(np.isnan(data.stage_code("VR")))
        self.assertEqual(data.stage_code("R1~R2"), 22.5)


if __name__ == "__main__":
    unittest.main()
