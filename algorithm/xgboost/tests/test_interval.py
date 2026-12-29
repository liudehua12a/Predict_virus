"""Reproduce all held-site predictions through the application, without DB writes."""
from pathlib import Path
import sys
from unittest.mock import patch, Mock
import pandas as pd
import numpy as np
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent)]
from maize.training import load_sources
from maize import features, interval
import x_xgboost_prediction as online


class IntervalTests(unittest.TestCase):
    def test_full_columns(self):
        self.assertEqual(len(interval.FULL_COLUMNS), 84)
        self.assertNotIn("elevation", interval.FULL_COLUMNS)
        self.assertEqual(interval.FULL_COLUMNS[:68], features.FEATURES)
        for key in online.cfg.DISEASE_CONFIGS:
            bundle = online.load_full_bundle_for_disease(key)
            self.assertEqual(bundle["feature_columns"]["index"], interval.FULL_COLUMNS)
            self.assertEqual(bundle["models"]["index"].get_booster().feature_names, interval.FULL_COLUMNS)

    def test_window(self):
        dates = pd.date_range("2026-04-01", periods=80)
        w = interval.weather_frame(pd.DataFrame(dict(date=dates, temperature=20.,
                                relative_humidity=80., precipitation=1.)))
        history = [(dates[50], 1., 1.), (dates[60], 4., 2.)]
        x = interval.build(w, history, dates[67], interval.cumulative_gdd(w.temperature.iloc[:68]))
        self.assertEqual((x["gap_days"],x["interval_rain"],x["gdd_cum"]), (7,7,680))
        self.assertEqual(x["previous_growth_rate"], .3)

    def test_lstm_gdd(self):
        daily = [dict(dict.fromkeys(online.cfg.SEQ_FEATURES, 2.),
                      date=str(day.date()), temp_avg_c=8. if j%4==0 else 23.7)
                 for j,day in enumerate(pd.date_range("2025-12-01",periods=35))]
        dates = [r["date"] for r in daily[28:]]
        expected = online.opp.build_future_prediction_rows(daily[:28],daily[28:],1,dates,0.)
        with patch.object(online,"storage",Mock()) as store:
            store.get_observation_rows_between_dates.return_value = []
            rows = online._interval_rows(1,1,daily[:28],daily[28:],dates,daily[27]["date"],{})
        self.assertEqual(len(rows),7)
        self.assertEqual([r["interval_inputs"]["gray_index"]["gdd_cum"] for r in rows],
                         [r["gdd_cum"] for r in expected])

    def test_negative(self):
        model = Mock()
        model.predict.return_value = np.array([-5.])
        bundle = dict(prediction_type="interval_delta", models={"index":model},
                      feature_columns={"index":["previous_index"]})
        rows = [dict(date=f"2026-07-0{day}", site_id=1, temp_avg_c=temp,
                     interval_inputs={"gray_index":{"gap_days":day-1}})
                for day,temp in [(2,20),(3,8),(4,22)]]
        out = online._rolling_forecast_next_n_days(bundle,"gray",rows,
            last_observed_values=dict(gray_index=15,survey_date="2026-07-01"),
            observed_by_date={"2026-07-04":{"gray_index":9}})
        self.assertEqual([r["pred_target_2_value"] for r in out],[15,0,9])

    def test_cold_day_overrides_output_but_keeps_observation(self):
        for key in online.cfg.DISEASE_CONFIGS:
            target = key + "_index"
            model = Mock()
            model.predict.return_value = np.array([2.])
            bundle = dict(prediction_type="interval_delta", models={"index": model},
                          feature_columns={"index": ["previous_index"]})
            rows = [dict(date=f"2026-07-0{day}", site_id=1, temp_avg_c=temp,
                         interval_inputs={target: {"gap_days": gap}})
                    for day, temp, gap in [(2, 9.99, 1), (3, 10, 2), (4, -1, 3), (5, 12, 1)]]
            rows[2][target] = 25
            out = online._rolling_forecast_next_n_days(
                bundle, key, rows, last_observed_values={target: 15, "survey_date": "2026-07-01"})
            self.assertEqual([r["pred_target_2_value"] for r in out], [0, 17, 0, 27])
            self.assertEqual([out[i]["pred_overall_risk"] for i in (0, 2)], ["0级", "0级"])
            self.assertEqual(rows[2][target], 25)
            self.assertEqual(model.predict.call_count, 2)

    def test_online(self):
        w,d = load_sources(True)[1]
        pred = pd.read_csv(ROOT/"outputs_84"/"predictions.csv",parse_dates=["date"])
        pred = pred[pred.split=="site"]
        n = 0
        with patch.object(online,"storage",Mock()) as store:
            for r in pred.itertuples():
                site,day = r.site_id,r.date
                cutoff = day-pd.Timedelta(days=min(7,int(r.gap)))
                surveys = d[(d.site_id==site)&(d.date<=cutoff)]
                anchors = {}
                for target in ["gray_index","white_index","blight_index"]:
                    prior = interval.records(surveys,target)
                    if prior:
                        anchor, value, _ = prior[-1]
                        anchors[target.split("_")[0]] = {target:value,"survey_date":str(anchor.date())}
                store.get_observation_rows_between_dates.return_value = surveys.rename(
                    columns={"date":"survey_date","生育期":"growth_stage"}).to_dict("records")
                daily = w[w.site_id==site].sort_values("date").reindex(
                    columns=["date"] + features.BASE).rename(
                    columns=dict(zip(features.BASE,online.cfg.SEQ_FEATURES)))
                for name in ("pressure_kpa", "pressure_min_kpa", "pressure_max_kpa"):
                    daily[name] /= 10
                history = daily[daily.date<=cutoff].to_dict("records")
                store.get_weather_daily_rows_by_date_range.return_value = history
                forecast = daily[(daily.date>cutoff)&(daily.date<=day)].to_dict("records")
                dates = [str(f["date"].date()) for f in forecast]
                result = online.run_all_diseases_prediction_and_save(
                    site,1,"XGBoost",history[-28:],forecast,dates,
                    str(cutoff.date()),anchors)["results_by_disease"]
                out = result[r.target.split("_")[0]]
                self.assertEqual(len(out),len(dates))
                self.assertAlmostEqual(out[-1]["pred_target_2_value"],r.new,delta=.0001)
                n += 1
        self.assertEqual(n,len(pred))
        self.assertGreater(n,0)

