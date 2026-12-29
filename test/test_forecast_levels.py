from datetime import date, timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from contextlib import closing
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithm"))
import a_config as cfg
import f_fusion_predict as fusion
import j_online_rolling_forecast as lstm
import x_xgboost_prediction as xgb
import k_weather_data_storage as storage


def test_forecast():
    levels = [cfg.combine_risk(99, v) for v in (0, .99, 1, 9.99, 10, 20, 40, 60)]
    assert levels == ["0级", "0级", "1级", "1级", "2级", "3级", "4级", "5级"]
    daily = [
        dict(dict.fromkeys(cfg.SEQ_FEATURES, 2.), date=str(date(2026, 7, 1) + timedelta(days=i)),
             temp_avg_c=t)
        for i, t in enumerate([25] * 28 + [9, 9, 9, 10, 25])
    ]
    days = [r["date"] for r in daily[28:]]
    partial = dict(survey_date=days[1])
    full = dict(survey_date=days[2])
    for k in cfg.DISEASE_CONFIGS:
        partial[k + "_index"] = 40.123456
        full[k + "_incidence"] = 85
        full[k + "_index"] = 60
    with TemporaryDirectory() as tmp, patch.multiple(storage,
                        get_db_path=Mock(return_value=Path(tmp) / "test.db"),
                        get_latest_stage_code_on_or_before_date=Mock(return_value=10),
                        get_latest_observation_on_or_before_date=Mock(return_value=None),
                        get_observation_rows_between_dates=Mock(return_value=[partial, full]),
                        ):
        storage.create_weather_daily_table()
        storage.create_disease_prediction_table()
        for module, params in [(fusion, dict(model_type="LSTM+XGBoost")),
                               (xgb, dict(model_type="XGBoost")), (lstm, dict(stage_code=10))]:
            result = module.run_all_diseases_prediction_and_save(
                site_id=1, batch_id=1, history_daily_rows=daily[:28],
                forecast_daily_rows=daily[28:], predict_dates=days,
                history_end_date_str=daily[27]["date"],
                last_observed_by_disease={k: {k+"_index": 15, k+"_incidence": 20}
                                          for k in cfg.DISEASE_CONFIGS}, **params)
            for k in cfg.DISEASE_CONFIGS:
                rows = result["results_by_disease"][k]
                if module is xgb:
                    assert all(not any("target_1" in key for key in row) for row in rows)
                    assert [r["pred_target_2_value"] for r in rows[:3]] == [0, 0, 0]
                    assert rows[3]["pred_target_2_value"] > 0
                    with closing(storage.get_connection()) as conn:
                        saved = conn.execute(
                            "SELECT * FROM disease_prediction WHERE prediction_run_id=? ORDER BY predict_date",
                            (result["prediction_run_id"],)).fetchall()
                    assert len(saved) == len(days)
                    assert all(r[k+"_incidence"] is None for r in saved)
                    assert all(r[k+"_risk_level"] == "0级" for r in saved[:3])
                    assert [r[k+"_index"] for r in saved] == [r["pred_target_2_value"] for r in rows]
                    continue
                values = [(r["pred_target_1_value"], r["pred_target_2_value"],
                           r["pred_overall_risk"]) for r in rows]
                assert values[:3] == [(0, 0, "0级"), (0, 40.123456, "4级"), (85, 60, "5级")]
                assert values[3][0] > 0


def test_fusion_nonnegative_change():
    import numpy as np

    previous = np.array([0.5, 0.2], dtype=np.float32)
    # 先融合再限制增量，两个子模型的正负变化可以相互抵消。
    weighted = {"fusion": {"alpha": 0.5,
                           "lstm": {"predict_row": lambda row, prev: [0.1, 0.1]},
                           "xgb": {"predict_row": lambda row, prev: [0.7, 0.5]}}}
    np.testing.assert_allclose(fusion.call_predict_row(weighted, {}, previous), [0.5, 0.3])
    np.testing.assert_array_equal(
        fusion.call_predict_row(weighted, {"temp_avg_c": 9}, previous), [0, 0])

    predict = Mock(side_effect=[[0.6, 0.1], [0.4, 0.1], [0.05, 0.3]])
    daily = [dict(date=f"2026-07-0{i}", site_id=1, temp_avg_c=temp)
             for i, temp in enumerate([10, 20, 20, 9], 1)]
    daily[1]["gray_incidence"] = 10
    daily[3]["gray_index"] = 5
    rows = fusion._rolling_forecast_next_n_days(
        {"predict_row": predict}, "gray", daily,
        last_observed_values={"gray_incidence": 50, "gray_index": 20})
    assert [(r["pred_target_1_value"], r["pred_target_2_value"]) for r in rows] == [
        (60, 20), (10, 20), (10, 30), (0, 5)]
    assert predict.call_count == 3
    np.testing.assert_allclose(predict.call_args_list[1].args[1], [0.6, 0.2])
    np.testing.assert_allclose(predict.call_args_list[2].args[1], [0.1, 0.2])


def test_xgb_endpoint():
    import numpy as np
    import n_online_prediction_service as service

    with TemporaryDirectory() as tmp, patch.object(storage, "get_db_path", return_value=Path(tmp)/"anchors.db"):
        with closing(storage.get_connection()) as db:
            db.executescript("""
                CREATE TABLE disease_observation (site_id, batch_id, survey_date, observation_id,
                    gray_index, white_index, blight_index, growth_stage);
                INSERT INTO disease_observation VALUES (1,1,'2026-07-01',1,10,NULL,2,'V10');
                INSERT INTO disease_observation VALUES (1,1,'2026-07-03',2,NULL,NULL,0,'V12');
            """)
        anchors, source, _ = service.build_last_observed_for_prediction_start(
            1, 1, date(2026, 7, 3), model_type="XGBoost")
        assert source == "observation" and anchors["white"] is None
        assert anchors["blight"]["blight_index"] == 0
        assert anchors["gray"]["survey_date"] == "2026-07-01"

    model = Mock()
    model.predict.side_effect = lambda x: np.array([x[0, 1]], dtype=np.float32)
    bundle = dict(prediction_type="daily_change", models={"index": model},
                  feature_columns={"index": ["previous_index", "rate"]})
    rows = [dict(date=date(2026, 7, d), site_id=1, temp_avg_c=temp, xgb_weather={"rate":rate})
            for d, temp, rate in [(4, 20, 1), (5, 8, 3), (7, 10, 2), (8, 8, 4), (10, 20, -1)]]
    values = xgb._rolling_forecast_next_n_days(
        bundle, "gray", rows, last_observed_values=anchors["gray"],
        observed_by_date={"2026-07-08": {"gray_index": 25}})
    assert [r["pred_target_2_value"] for r in values] == [13, 0, 22, 0, 23]
    assert [r["gap_days"] for r in values] == [3, 4, 6, 7, 2]
    assert [c.args[0][0, 0] for c in model.predict.call_args_list] == [10, 10, 25]


if __name__ == "__main__":
    test_fusion_nonnegative_change()
    test_xgb_endpoint()
    test_forecast()
