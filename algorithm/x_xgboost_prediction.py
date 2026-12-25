from __future__ import annotations

from typing import Any
from datetime import date, timedelta

import joblib
import numpy as np

import a_config as cfg
import d_model_training_testing as mt
import i_online_prediction_preparation as opp
import k_weather_data_storage as storage


def _parse_date_str(value: Any) -> str:
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d")
    return str(value).strip()[:10]


def load_full_bundle_for_disease(disease_key: str, model_type: str = "XGBoost"):
    if not cfg.is_index_only(model_type):
        raise ValueError(
            f"prediction.py 仅支持 XGBoost 在线滚动预测，当前 model_type={model_type!r}"
        )

    bundle_path = cfg.MODEL_DIR_XGBOOST / f"xg_full_bundle_{disease_key}.pt"
    print(f"[ModelSelect] model_type={model_type!r} -> 使用XGBoost模型: {bundle_path}")

    if not bundle_path.exists():
        raise FileNotFoundError(f"未找到模型文件: {bundle_path}")

    bundle = joblib.load(str(bundle_path))
    if (bundle["targets"] != [f"{disease_key}_index"]
            or set(bundle["models"]) != {"index"}
            or "previous_incidence" in bundle["feature_columns"]["index"]):
        raise ValueError(f"需要单目标病情指数模型: {bundle_path}")
    return bundle


def _build_prediction_result_row(disease_key, row, prev_targets, pred_targets, model_type):
    # 保留原有病情指数的槽位，兼容图表及数据库。
    target = f"{disease_key}_index"
    value = opp.output_percent(row, target, pred_targets[0])
    grade = cfg.classify_risk(value)
    return {
        "date": _parse_date_str(row["date"]),
        "site_id": row["site_id"],
        "disease_key": disease_key,
        "disease_cn": cfg.DISEASE_CONFIGS[disease_key]["cn_name"],
        "model_type": model_type,
        "prev_target_2_name": target,
        "prev_target_2_value": round(float(prev_targets[0]) * 100, 4),
        "pred_target_2_name": target,
        "pred_target_2_value": value,
        "pred_target_2_risk": grade,
        "pred_overall_risk": grade,
    }


def _rolling_forecast_next_n_days(
    bundle: dict,
    disease_key: str,
    future_rows: list[dict],
    observed_by_date: dict[str, dict[str, Any]] | None = None,
    last_observed_values: dict | None = None,
    init_alpha: float = 1.0,
    init_cap: float = 1.0,
    model_type: str = "XGBoost",
    history_end_date_str: str | None = None,
):
    """各目标日从最近一次实测独立外推，预测结果不参与下一日计算。"""
    if not future_rows:
        return []

    target = f"{disease_key}_index"
    start = float((last_observed_values or {}).get(target) or 0.0) / 100
    initial = np.clip(start, 0, np.clip(init_cap, 0, 1)) * np.clip(init_alpha, 0, 1)
    anchor = np.asarray([initial], dtype=np.float64)
    rows = sorted(future_rows, key=lambda r: _parse_date_str(r["date"]))
    baseline = (last_observed_values or {}).get("survey_date") or history_end_date_str
    anchor_date = (date.fromisoformat(_parse_date_str(baseline)) if baseline else
                   date.fromisoformat(_parse_date_str(rows[0]["date"])) - timedelta(days=1))

    prediction_results = []
    for row in rows:
        day = date.fromisoformat(_parse_date_str(row["date"]))
        if observed_by_date:
            row = {**row, **observed_by_date.get(day.isoformat(), {})}
        gap = (day - anchor_date).days
        if gap <= 0:
            raise ValueError("预测日期必须晚于基准日期")
        endpoint = dict(row, gap_days=gap)
        predicted = opp.resolve_predictions(
            row, disease_key, anchor,
            lambda prev: mt.predict_row(bundle, endpoint, prev), targets=[target],
        )
        result = _build_prediction_result_row(disease_key, row, anchor, predicted, model_type)
        result.update(base_observation_date=anchor_date.isoformat(), gap_days=gap)
        prediction_results.append(result)

        # 低温置零和模型输出都不改变实测基准。
        if row.get(target) is not None and np.isfinite(float(row[target])):
            anchor_date = day
            anchor = np.asarray([float(row[target]) / 100], dtype=np.float64)

    return prediction_results


def _build_future_rows_daily(
    history_daily_rows: list[dict],
    forecast_daily_rows: list[dict],
    site_id: int,
    batch_id: int,
    predict_dates: list[str],
) -> list[dict]:
    """
    按预测日期逐日构造 future_row。
    每一天使用该日最新生育期编码，避免整段复用同一个 stage_code。
    """
    from pathlib import Path
    import sys
    import pandas as pd

    # 与独立训练脚本共享气象窗口和生育期编码。
    package_root = str(Path(__file__).resolve().parent / "xgboost")
    if package_root not in sys.path:
        sys.path.append(package_root)
    from maize.features import BASE, model_weather, stage_code

    rows = opp.build_future_prediction_rows(
        history_daily_rows, forecast_daily_rows, site_id, predict_dates, 0.0)
    daily = opp.build_continuous_daily_weather_rows(history_daily_rows, forecast_daily_rows)
    frame = pd.DataFrame(daily)
    frame["date"] = pd.to_datetime(frame["date"])
    frame["site_id"] = site_id
    weather = frame[cfg.SEQ_FEATURES].copy()
    weather.columns = BASE
    for key in ("pressure", "pressure_min", "pressure_max"):
        weather[key] *= 10  # kPa -> hPa
    weather = model_weather(weather.assign(date=frame.date, site_id=site_id)).set_index("date")
    for row in rows:
        prior = storage.get_latest_observation_on_or_before_date(
            site_id, batch_id, (row["date"] - timedelta(days=1)).isoformat())
        row["previous_stage"] = stage_code((prior or {}).get("growth_stage"))
        row["xgb_weather"] = weather.loc[pd.Timestamp(row["date"])].to_dict()
    return rows




def run_all_diseases_prediction_and_save(
    site_id: int,
    batch_id: int,
    model_type: str,
    history_daily_rows: list[dict],
    forecast_daily_rows: list[dict],
    predict_dates: list[str],
    history_end_date_str: str,
    last_observed_by_disease: dict | None = None,
    init_alpha: float = 1.0,
    init_cap: float = 1.0,
):
    if last_observed_by_disease is None:
        last_observed_by_disease = {}

    prediction_run_id = storage.build_prediction_run_id()

    storage.disable_current_prediction_rows(
        site_id=site_id,
        batch_id=batch_id,
        model_type=model_type,
        predict_dates=predict_dates,
    )

    all_results = {}
    disease_order = ["gray", "blight", "white"]

    future_rows = _build_future_rows_daily(
        history_daily_rows, forecast_daily_rows, site_id, batch_id, predict_dates)
    opp.attach_observations(future_rows, site_id, batch_id)
    # 宽表只记录本轮共同起点，各病害的实际基准日期随结果返回。
    dates = {(last_observed_by_disease.get(k) or {}).get("survey_date") or history_end_date_str
             for k in disease_order}
    common_date = next(iter(dates)) if len(dates) == 1 else None
    base_source_type = "observation" if any(last_observed_by_disease.values()) else "zero_init"
    for idx, disease_key in enumerate(disease_order):
        bundle = load_full_bundle_for_disease(disease_key, model_type=model_type)
        disease_last_observed = last_observed_by_disease.get(disease_key)

        disease_results = _rolling_forecast_next_n_days(
            bundle=bundle,
            disease_key=disease_key,
            future_rows=future_rows,
            history_end_date_str=history_end_date_str,
            last_observed_values=disease_last_observed,
            init_alpha=init_alpha,
            init_cap=init_cap,
            model_type=model_type,
        )

        for row in disease_results:
            if isinstance(row, dict) and "model_type" not in row:
                row["model_type"] = model_type

        allow_insert = (idx == 0)

        storage.insert_or_update_prediction_rows_for_one_disease(
            prediction_run_id=prediction_run_id,
            site_id=site_id,
            batch_id=batch_id,
            model_type=model_type,
            disease_key=disease_key,
            prediction_results=disease_results,
            base_observation_date=common_date,
            base_source_type=base_source_type,
            base_source_id=None,
            allow_insert=allow_insert,
        )

        all_results[disease_key] = disease_results

    storage.validate_prediction_run_completeness(
        prediction_run_id=prediction_run_id,
        site_id=site_id,
        batch_id=batch_id,
    )

    return {
        "prediction_run_id": prediction_run_id,
        "results_by_disease": all_results,
        "params": {
            "init_alpha": init_alpha,
            "init_cap": init_cap,
            "monotonic_output": False,
        },
    }