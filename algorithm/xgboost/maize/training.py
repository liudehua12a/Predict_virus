"""训练入口共用的数据加载、样本构造与模型保存。"""

import argparse
import json
from pathlib import Path

import joblib
from sklearn.preprocessing import FunctionTransformer
import pandas as pd
import xgboost as xgb
from maize import features as data

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "processed"
PARAMS = dict(
    n_jobs=4,
    max_depth=2,
    learning_rate=0.03,
    min_child_weight=5,
    subsample=0.9,
    colsample_bytree=0.8,
    reg_lambda=10,
    objective="reg:squarederror",
    random_state=42,
)


def di_levels(values):
    return pd.cut(values, [-float("inf"), 1, 10, 20, 40, 60, float("inf")],
                  labels=[f"{n}级" for n in range(6)], right=False)


def samples(table, target, columns):
    start, gap = "start_" + target, "gap_" + target
    rows = table.dropna(subset=[target, start, gap]).copy()
    rows = rows.loc[rows[gap] > 0].copy()
    return (
        data.model_inputs(rows, target, columns),
        (rows[target] - rows[start]) / rows[gap],
        rows[start].to_numpy(),
        rows[gap].to_numpy(),
        rows[target].to_numpy(),
    )


def save_model(output, model, year, target):
    path = output / year / (target + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(path)
    booster = xgb.Booster()
    booster.load_model(path)
    path.with_suffix(".config.json").write_text(model.get_booster().save_config(), encoding="utf8")
    return booster


TEST_SITES = ["定2026-021", "定2026-022", "定2026-023"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached-2026", action="store_true")
    parser.add_argument("--max-rounds", type=int, default=300)
    parser.add_argument("--trials", type=int, default=40)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.max_rounds < 1:
        parser.error("--max-rounds must be positive")
    return args


def load_sources(cached_2026):
    history = data.disease_2025(SOURCE / "survey_2025.xlsx")
    daily_old = data.weather_2025(SOURCE / "weather_daily_2025.xlsx")
    CACHE.mkdir(parents=True, exist_ok=True)
    if cached_2026:
        daily = data.cached_daily(CACHE)
        disease = pd.read_csv(CACHE / "disease_clean.csv", parse_dates=["date"])
    else:
        daily = data.clean_weather(SOURCE / "weather_hourly_2026.xlsx", CACHE)
        disease = data.clean_disease(SOURCE / "survey_2026.xlsx", CACHE)
    for year, frame in [(2025, history), (2026, disease)]:
        if not frame.date.dt.year.eq(year).all():
            raise ValueError(f"{year} date mismatch")
    return (daily_old, history), (daily, disease)


def load_tables(cached_2026):
    (daily_old, history), (daily, disease) = load_sources(cached_2026)
    old, _ = data.training_table(daily_old, history)
    new, _ = data.training_table(daily, disease)
    return pd.concat([old, new], ignore_index=True)


def export_bundles(folder):
    """Package native XGBoost models without changing their daily-rate outputs."""
    report = json.loads((folder.parent / "reports" / "metrics.json").read_text(encoding="utf8"))
    for disease in ("blight", "gray", "white"):
        targets = [f"{disease}_index"]
        models = {}
        features = {}
        for key, target in zip(("index",), targets):
            columns = report["targets"][target].get("features", report.get("features"))
            features[key] = columns
            model = xgb.XGBRegressor()
            model.load_model(folder / f"{target}.json")
            if model.n_features_in_ != len(columns) or model.get_booster().feature_names not in (
                None,
                columns,
            ):
                raise ValueError(f"Feature mismatch: {target}")
            models[key] = model
        # XGBoost handles NaNs directly. Both preprocessing steps are identities.
        bundle = {
            "models": models,
            "targets": targets,
            "feature_columns": features,
            "imputers": {k: FunctionTransformer() for k in models},
            "scalers": {k: FunctionTransformer() for k in models},
            "prediction_type": "daily_change",
            "endpoint_formula": "clip(start_value + prediction * gap_days, 0, 100)",
        }
        joblib.dump(bundle, folder / f"xg_full_bundle_{disease}.pt")
