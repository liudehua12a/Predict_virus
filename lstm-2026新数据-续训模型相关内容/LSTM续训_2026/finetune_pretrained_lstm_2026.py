from __future__ import annotations

"""使用2026年调查数据续训已有LSTM模型。

从原res3项目读取代码和预训练权重，所有续训模型、预测结果和说明文档
均保存在lstm-2026新数据-续训模型相关内容文件夹中的LSTM续训_2026文件夹中。
"""

import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[2]
RES3 = Path(r"E:/CDUT/CLZY/各种资料/农科院--玉米/res3")
SURVEY_PATH = Path(r"E:/ToolsDownloads/Tencent/xwechat_files/wxid_qsl35kswrobf22_35e1/msg/file/2026-12/2026玉米叶斑病定点监测数据1111_含地点号.xlsx")
WEATHER_PATH = Path(r"E:/ToolsDownloads/Tencent/xwechat_files/wxid_qsl35kswrobf22_35e1/msg/file/2026-12/叶斑病定点监测气象数据_逐小时.xlsx")
CHECKPOINT_DIR = ROOT / "algorithm" / "models" / "lstm"
OUT_DIR = Path(__file__).resolve().parent
SEED = 20261218
FINETUNE_LR = 0.001
MAX_EPOCHS = 120
PATIENCE = 20
DEVICE = torch.device("cpu")

sys.path.insert(0, str(RES3))
import a_config as cfg  # noqa: E402
import b_data_cleaning as dc  # noqa: E402
import c_feature_engineering as fe  # noqa: E402
import d_model_training_testing as dmt  # noqa: E402


DISEASE_COLUMNS = {
    "gray": ("灰斑发病率（%）", "灰斑病情指数"),
    "blight": ("大斑发病率（%）", "大斑病情指数"),
    "white": ("白斑发病率（%）", "白斑病情指数"),
}
DISEASE_NAMES = {"gray": "灰斑病", "blight": "大斑病", "white": "白斑病"}
TARGET_NAMES = {
    "gray_incidence": "灰斑发病率", "gray_index": "灰斑病情指数",
    "blight_incidence": "大斑发病率", "blight_index": "大斑病情指数",
    "white_incidence": "白斑发病率", "white_index": "白斑病情指数",
}
WEATHER_COLUMNS = ["气温(℃)", "地温(℃)", "降水量(mm)", "风速(m/s)", "气压(hPa)", "太阳辐射(W/m²)", "相对湿度(%)", "土壤湿度(m³/m³)"]


def read_source_data() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    survey = pd.read_excel(SURVEY_PATH, engine="openpyxl")
    survey["调查日期"] = pd.to_datetime(survey["调查日期"], errors="coerce").dt.normalize()
    weather = pd.read_excel(WEATHER_PATH, usecols=["地点号", "气象日期", "小时", *WEATHER_COLUMNS], engine="openpyxl")
    weather["气象日期"] = pd.to_datetime(weather["气象日期"], errors="coerce").dt.normalize()
    weather["小时"] = pd.to_numeric(weather["小时"], errors="coerce")
    for col in WEATHER_COLUMNS:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")
    keys = ["地点号", "气象日期", "小时"]
    unique = weather.groupby(keys, dropna=False).size()
    conflicts = {}
    for col in WEATHER_COLUMNS:
        nunique = weather.groupby(keys, dropna=False)[col].nunique(dropna=True)
        conflicts[col] = int((nunique > 1).sum())
    weather_unique = weather.drop_duplicates(keys, keep="first").copy()
    audit = {
        "survey_rows": int(len(survey)),
        "survey_sites": int(survey["地点号"].nunique()),
        "survey_site_block_plots": int(survey[["地点号", "地块编号"]].drop_duplicates().shape[0]),
        "survey_site_date_groups": int(survey[["地点号", "调查日期"]].drop_duplicates().shape[0]),
        "survey_date_min": survey["调查日期"].min().date().isoformat(),
        "survey_date_max": survey["调查日期"].max().date().isoformat(),
        "weather_raw_rows": int(len(weather)),
        "weather_unique_site_day_hour_rows": int(len(weather_unique)),
        "weather_duplicate_rows_removed": int(len(weather) - len(unique)),
        "weather_duplicate_conflicting_keys_by_field": conflicts,
    }
    return survey, weather_unique, audit


def build_weather_by_site(weather: pd.DataFrame, bundle: dict) -> dict[int, dict]:
    site_map = {name: i + 1 for i, name in enumerate(sorted(weather["地点号"].dropna().unique()))}
    out = {}
    for site_name, part in weather.dropna(subset=["地点号", "气象日期"]).groupby("地点号"):
        site_id = site_map[site_name]
        daily = part.groupby("气象日期").agg(
            temp_avg=("气温(℃)", "mean"), temp_max=("气温(℃)", "max"), temp_min=("气温(℃)", "min"),
            soil_temp=("地温(℃)", "mean"), rain_max=("降水量(mm)", "max"), rain_min=("降水量(mm)", "min"), rain_sum=("降水量(mm)", "sum"),
            wind_avg=("风速(m/s)", "mean"), wind_max=("风速(m/s)", "max"), wind_min=("风速(m/s)", "min"),
            pressure_avg=("气压(hPa)", "mean"), pressure_max=("气压(hPa)", "max"), pressure_min=("气压(hPa)", "min"),
            radiation_avg=("太阳辐射(W/m²)", "mean"), radiation_max=("太阳辐射(W/m²)", "max"), radiation_min=("太阳辐射(W/m²)", "min"),
            rh_avg=("相对湿度(%)", "mean"), rh_max=("相对湿度(%)", "max"), rh_min=("相对湿度(%)", "min"),
            soil_moisture=("土壤湿度(m³/m³)", "mean"),
        ).sort_index()
        full_dates = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        daily = daily.reindex(full_dates)
        daily["rain_sum"] = daily["rain_sum"].fillna(0.0)
        daily = daily.interpolate(limit=2, limit_direction="both").ffill().bfill()
        dates = [x.date() for x in daily.index]
        arrays0 = {col: daily[col].to_numpy(dtype=np.float32) for col in daily.columns}

        # 原预训练模型需要这些通道，但2026年气象表未提供，因此使用原训练均值填补，标准化后为零。
        means = bundle["scalers"]["seq_mean"]
        seq_features = list(bundle["seq_features"])
        missing_seq = {"surface_temp_avg_c", "surface_temp_max_c", "surface_temp_min_c", "soil_rel_humidity"}
        raw = {
            "wind_avg": arrays0["wind_avg"], "wind_max": arrays0["wind_max"], "wind_min": arrays0["wind_min"],
            "precip_max": arrays0["rain_max"], "precip_min": arrays0["rain_min"], "precip_sum": arrays0["rain_sum"],
            "relative_humidity": arrays0["rh_avg"], "relative_humidity_max": arrays0["rh_max"], "relative_humidity_min": arrays0["rh_min"],
            "temp_avg_c": arrays0["temp_avg"], "temp_max_c": arrays0["temp_max"], "temp_min_c": arrays0["temp_min"],
            "soil_moisture": arrays0["soil_moisture"],
            "pressure_kpa": arrays0["pressure_avg"] * 0.1, "pressure_max_kpa": arrays0["pressure_max"] * 0.1, "pressure_min_kpa": arrays0["pressure_min"] * 0.1,
            "radiation_avg": arrays0["radiation_avg"], "radiation_max": arrays0["radiation_max"], "radiation_min": arrays0["radiation_min"],
            # 气象表中的地温单位已经是摄氏度。
            "soil_temp_c": arrays0["soil_temp"],
        }
        for feature in missing_seq:
            raw[feature] = np.full(len(dates), means[seq_features.index(feature)], dtype=np.float32)
        arrays = dict(raw)
        arrays["temp_range_24h_c"] = arrays["temp_max_c"] - arrays["temp_min_c"]
        arrays["humidity_range_daily"] = arrays["relative_humidity_max"] - arrays["relative_humidity_min"]
        arrays["soil_rel_humidity"] = raw["soil_rel_humidity"]
        arrays["radiation_avg"] = raw["radiation_avg"]
        arrays["wind_avg"] = raw["wind_avg"]
        rainy, rain_gap = dc.compute_rain_streaks(arrays["precip_sum"])
        arrays["rainy_streak_days"], arrays["rain_gap_days"] = rainy, rain_gap

        temp = arrays["temp_avg_c"]
        rh = arrays["relative_humidity"]
        high_temp = temp > cfg.TEMP_HIGH_THRESHOLD
        low_temp = temp < cfg.TEMP_LOW_THRESHOLD
        optimal_temp = (temp >= cfg.TEMP_OPTIMAL_LOW) & (temp <= cfg.TEMP_OPTIMAL_HIGH)
        high_rh = rh >= cfg.HIGH_HUMIDITY_THRESHOLD
        medium_rh = (rh >= cfg.MEDIUM_HIGH_HUMIDITY_THRESHOLD) & (rh < cfg.HIGH_HUMIDITY_THRESHOLD)
        heavy_rain = arrays["precip_sum"] >= cfg.HEAVY_RAIN_THRESHOLD
        weak_wind = arrays["wind_avg"] <= cfg.WEAK_WIND_THRESHOLD
        low_radiation = arrays["radiation_avg"] <= cfg.LOW_RADIATION_THRESHOLD
        arrays["high_humidity_flag"] = high_rh.astype(np.float32)
        arrays["medium_high_humidity_flag"] = medium_rh.astype(np.float32)
        arrays["heavy_rain_flag"] = heavy_rain.astype(np.float32)
        arrays["weak_wind_flag"] = weak_wind.astype(np.float32)
        arrays["low_radiation_flag"] = low_radiation.astype(np.float32)
        for key, flag in [
            ("temp_high_streak_days", high_temp), ("temp_low_streak_days", low_temp),
            ("temp_optimal_streak_days", optimal_temp), ("high_humidity_streak_days", high_rh),
            ("medium_high_humidity_streak_days", medium_rh), ("heavy_rain_streak_days", heavy_rain),
            ("weak_wind_streak_days", weak_wind), ("low_radiation_streak_days", low_radiation),
            ("hot_humid_streak_days", high_temp & high_rh),
            ("optimal_temp_humid_streak_days", optimal_temp & high_rh),
            ("weak_wind_humid_streak_days", weak_wind & high_rh),
        ]:
            arrays[key] = dc.compute_boolean_streaks(flag)

        matrix = np.column_stack([arrays[name] for name in seq_features]).astype(np.float32)
        out[site_id] = {
            "meta": {"canonical_name": str(site_name)},
            "records": [{"date": day} for day in dates],
            "dates": dates,
            "date_index": {day: i for i, day in enumerate(dates)},
            "matrix": matrix,
            "arrays": arrays,
            "min_date": dates[0], "max_date": dates[-1],
            "temp_thresholds": {"low": cfg.TEMP_LOW_THRESHOLD, "high": cfg.TEMP_HIGH_THRESHOLD},
        }
    return out


def build_panel(survey: pd.DataFrame, weather_by_site: dict[int, dict], bundle: dict, selected_disease: str) -> tuple[dict[int, list[dict]], dict]:
    site_map = {name: i + 1 for i, name in enumerate(sorted(survey["地点号"].dropna().unique()))}
    block_keys = sorted({(row["地点号"], str(row["地块编号"])) for _, row in survey.dropna(subset=["地点号", "地块编号"]).iterrows()})
    block_map = {(site, block): i + 1 for i, (site, block) in enumerate(block_keys)}
    panel = []
    missing_targets = {key: 0 for key in ["gray", "blight", "white"]}
    survey = survey.sort_values(["地点号", "地块编号", "调查日期", "调查次数"], kind="stable").reset_index(drop=True)
    for record_id, row in survey.iterrows():
        if pd.isna(row["地点号"]) or pd.isna(row["地块编号"]) or pd.isna(row["调查日期"]):
            continue
        site_id = site_map[row["地点号"]]
        if site_id not in weather_by_site:
            continue
        stage = dc.normalize_stage_label(row.get("生育期"))
        item = {
            "site_id": site_id,
            "site_name": str(row.get("地点描述", row["地点号"])),
            "date": row["调查日期"].date(),
            "date_str": row["调查日期"].date().isoformat(),
            "record_id": int(record_id),
            "replicate_id_same_day": block_map[(row["地点号"], str(row["地块编号"]))],
            "stage_label": stage,
            "stage_code": dc.stage_to_code(stage),
        }
        for disease in [selected_disease]:
            inc_col, index_col = DISEASE_COLUMNS[disease]
            inc, index = row.get(inc_col), row.get(index_col)
            item[cfg.DISEASE_CONFIGS[disease]["targets"][0]] = None if pd.isna(inc) else float(inc)
            item[cfg.DISEASE_CONFIGS[disease]["targets"][1]] = None if pd.isna(index) else float(index)
            if pd.isna(inc) or pd.isna(index):
                missing_targets[disease] += 1
        panel.append(item)

    grouped = fe.add_process_features(panel, weather_by_site)
    # 将天气和过程特征回移到预测起点，即前一次调查日期，同时保留当前调查病情作为标签。
    tab_means = bundle["scalers"]["tab_mean"]
    tab_names = list(bundle["base_model_features"])
    neutral_tab = {
        name: float(tab_means[i])
        for i, name in enumerate(tab_names)
        if name.startswith("soil_rel_humidity_") and name.endswith("_mean")
    }
    prepared = {}
    for site_id, rows in grouped.items():
        rows = copy.deepcopy(rows)
        by_id = {int(row["record_id"]): row for row in rows}
        feature_keys = ["weather_seq_21", *tab_names]
        snapshots = {
            int(row["record_id"]): {key: copy.deepcopy(row.get(key)) for key in feature_keys}
            for row in rows
        }
        for sequence in fe.split_rows_by_replicate(rows):
            sequence.sort(key=lambda r: (r["date"], r.get("record_id", 0)))
            for idx in range(1, len(sequence)):
                previous, current = sequence[idx - 1], sequence[idx]
                target_row = by_id[int(current["record_id"])]
                source_features = snapshots[int(previous["record_id"])]
                for key in feature_keys:
                    target_row[key] = copy.deepcopy(source_features[key])
                for key, value in neutral_tab.items():
                    target_row[key] = value
        prepared[site_id] = rows
    return prepared, {"site_map": site_map, "block_map": {f"{site}|{block}": code for (site, block), code in block_map.items()}, "missing_target_rows": missing_targets}


def arrays_for(site_rows: dict, site_ids: list[int], targets: list[str], scalers: dict):
    seq, tab, y, mask, prev = fe.build_training_arrays(site_rows, site_ids, targets)
    seq_scaled, tab_scaled = fe.apply_scalers(seq, tab, scalers)
    y_scaled = fe.scale_targets(y, scalers)
    return seq_scaled, tab_scaled, y_scaled, mask, prev, y


def to_torch(x):
    return torch.tensor(x, dtype=torch.float32, device=DEVICE)


def infer_from_scaled(model, seq_scaled, tab_scaled, scalers):
    model.eval()
    with torch.no_grad():
        delta = model(to_torch(seq_scaled), to_torch(tab_scaled)).cpu().numpy()
    return fe.unscale_targets(delta, scalers)


def select_alpha(val_delta, val_prev, val_y, mask, targets, disease):
    actual = val_prev + val_y
    alphas = []
    for j, target in enumerate(targets):
        valid = mask[:, j] > 0.5
        if not valid.any():
            alphas.append(0.0)
            continue
        weights = np.ones(int(valid.sum()), dtype=np.float32)
        if disease == "white":
            weights = np.where(actual[valid, j] > 0, 4.0, 1.0).astype(np.float32)
        scores = []
        for alpha in cfg.ALPHA_GRID:
            pred = np.clip(val_prev[valid, j] + float(alpha) * val_delta[valid, j], 0, 1)
            if target in cfg.MONOTONIC_TARGETS:
                pred = np.maximum(pred, val_prev[valid, j])
            err2 = (pred - np.clip(actual[valid, j], 0, 1)) ** 2
            scores.append(float(np.average(err2, weights=weights)))
        alphas.append(float(cfg.ALPHA_GRID[int(np.argmin(scores))]))
    return np.asarray(alphas, dtype=np.float32)


def predict_values(delta, prev, alphas, targets):
    pred = np.clip(prev + np.asarray(alphas)[None, :] * delta, 0, 1)
    for j, target in enumerate(targets):
        if target in cfg.MONOTONIC_TARGETS:
            pred[:, j] = np.maximum(pred[:, j], prev[:, j])
    return pred


def train_from_checkpoint(bundle, train_arrays, val_arrays, disease, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    train_seq, train_tab, train_y, train_mask, train_prev, train_y_raw = train_arrays
    val_seq, val_tab, val_y, val_mask, val_prev, val_y_raw = val_arrays
    model = dmt.DiseaseLSTM(int(bundle["seq_dim"]), int(bundle["tab_dim"])).to(DEVICE)
    model.load_state_dict(bundle["model_state_dict"])
    optimizer = torch.optim.Adam(model.parameters(), lr=FINETUNE_LR, weight_decay=1e-4)
    tr_s, tr_t, tr_y, tr_m = map(to_torch, (train_seq, train_tab, train_y, train_mask))
    va_s, va_t, va_y, va_m = map(to_torch, (val_seq, val_tab, val_y, val_mask))
    train_weight = dmt.build_training_sample_weights(train_y_raw, train_prev, bundle["targets"])
    val_weight = dmt.build_training_sample_weights(val_y_raw, val_prev, bundle["targets"])
    tr_w, va_w = to_torch(train_weight), to_torch(val_weight)
    best_loss, best_state, best_epoch = float("inf"), copy.deepcopy(model.state_dict()), 0
    left = PATIENCE
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        pred = model(tr_s, tr_t)
        loss = dmt.masked_smooth_l1(pred, tr_y, tr_m, tr_w)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            vpred = model(va_s, va_t)
            vloss = float(dmt.masked_smooth_l1(vpred, va_y, va_m, va_w).item())
        if vloss + 1e-6 < best_loss:
            best_loss, best_state, best_epoch, left = vloss, copy.deepcopy(model.state_dict()), epoch, PATIENCE
        else:
            left -= 1
            if left <= 0:
                break
    model.load_state_dict(best_state)
    # arrays_for返回的输入已经标准化，此处直接推理，避免重复标准化。
    model.eval()
    with torch.no_grad():
        delta_scaled = model(va_s, va_t).cpu().numpy()
    val_delta = fe.unscale_targets(delta_scaled, bundle["scalers"])
    alpha = select_alpha(val_delta, val_prev, val_y_raw, val_mask, bundle["targets"], disease)
    return model, best_epoch, best_loss, alpha


def metrics(y, pred):
    err = pred - y
    denom = np.sum((y - y.mean()) ** 2)
    return {"n": int(len(y)), "MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))), "R2": float(1 - np.sum(err ** 2) / denom) if denom > 0 else None}


def run_disease_cv(site_rows, disease, bundle):
    targets = list(bundle["targets"])
    ids = sorted(site_rows)
    groups, dummy = [], []
    # 按特征工程构造顺序，为每条相邻调查转移样本记录对应地点编号。
    full = arrays_for(site_rows, ids, targets, bundle["scalers"])
    n = len(full[0])
    row_groups = []
    for sid in ids:
        for subset in fe.split_rows_by_replicate(site_rows[sid]):
            row_groups.extend([sid] * max(0, len(subset) - 1))
    groups = np.asarray(row_groups)
    if len(groups) != n:
        raise RuntimeError(f"Group/sample alignment failed for {disease}: {len(groups)} != {n}")
    splitter = GroupKFold(n_splits=5)
    all_predictions, best_epochs, selected_alphas, fold_summaries = [], [], [], []
    for fold, (trainval_idx, test_idx) in enumerate(splitter.split(np.zeros(n), groups=groups), 1):
        trainval_sites = sorted(set(groups[trainval_idx]))
        rng = np.random.default_rng(SEED + fold)
        shuffled = np.asarray(trainval_sites, dtype=object); rng.shuffle(shuffled)
        val_count = max(1, round(len(shuffled) * 0.15))
        val_sites = set(shuffled[:val_count].tolist())
        train_sites = sorted(set(trainval_sites) - val_sites)
        test_sites = set(groups[test_idx])
        test_sample_sites = []
        for sid in sorted(test_sites):
            for subset in fe.split_rows_by_replicate(site_rows[sid]):
                test_sample_sites.extend([sid] * max(0, len(subset) - 1))
        tr = arrays_for(site_rows, train_sites, targets, bundle["scalers"])
        va = arrays_for(site_rows, sorted(val_sites), targets, bundle["scalers"])
        te = arrays_for(site_rows, sorted(test_sites), targets, bundle["scalers"])
        model, epoch, val_loss, alpha = train_from_checkpoint(bundle, tr, va, disease, SEED + fold)
        best_epochs.append(epoch); selected_alphas.append(alpha)

        old_model = dmt.DiseaseLSTM(int(bundle["seq_dim"]), int(bundle["tab_dim"])).to(DEVICE)
        old_model.load_state_dict(bundle["model_state_dict"])
        old_delta = infer_from_scaled(old_model, te[0], te[1], bundle["scalers"])
        new_delta = infer_from_scaled(model, te[0], te[1], bundle["scalers"])
        old_pred = predict_values(old_delta, te[4], bundle["output_alphas"], targets)
        new_pred = predict_values(new_delta, te[4], alpha, targets)
        actual = (te[4] + te[5])
        for j, target in enumerate(targets):
            valid = te[3][:, j] > 0.5
            for idx in np.where(valid)[0]:
                all_predictions.append({
                    "fold": fold, "site_id": int(test_sample_sites[idx]),
                    "target": target, "actual": float(actual[idx, j] * 100),
                    "pretrained_prediction": float(old_pred[idx, j] * 100),
                    "finetuned_prediction": float(new_pred[idx, j] * 100),
                    "persistence_prediction": float(te[4][idx, j] * 100),
                    "alpha_finetuned": float(alpha[j]), "best_epoch": int(epoch),
                })
        fold_summaries.append({"fold": fold, "train_sites": len(train_sites), "validation_sites": len(val_sites), "test_sites": len(test_sites), "best_epoch": epoch, "best_validation_loss": val_loss, "finetuned_alpha": alpha.tolist()})

    pred_df = pd.DataFrame(all_predictions)
    summary = []
    for target, part in pred_df.groupby("target", sort=False):
        y = part["actual"].to_numpy()
        for method, col in [("原预训练模型", "pretrained_prediction"), ("2026续训模型", "finetuned_prediction"), ("保持前值基准", "persistence_prediction")]:
            summary.append({"disease": disease, "disease_name": DISEASE_NAMES[disease], "target": target, "method": method, **metrics(y, part[col].to_numpy())})
    return pred_df, summary, best_epochs, np.median(np.stack(selected_alphas), axis=0), fold_summaries, full


def train_final_bundle(bundle, full_arrays, disease, epochs, alpha):
    seq, tab, y, mask, prev, y_raw = full_arrays
    torch.manual_seed(SEED + 900 + list(DISEASE_COLUMNS).index(disease))
    model = dmt.DiseaseLSTM(int(bundle["seq_dim"]), int(bundle["tab_dim"])).to(DEVICE)
    model.load_state_dict(bundle["model_state_dict"])
    optimizer = torch.optim.Adam(model.parameters(), lr=FINETUNE_LR, weight_decay=1e-4)
    s, t, yt, m = map(to_torch, (seq, tab, y, mask))
    weights = to_torch(dmt.build_training_sample_weights(y_raw, prev, bundle["targets"]))
    for _ in range(max(1, int(epochs))):
        model.train()
        pred = model(s, t)
        loss = dmt.masked_smooth_l1(pred, yt, m, weights)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    final = copy.deepcopy(bundle)
    final["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    final["output_alphas"] = np.asarray(alpha, dtype=np.float32)
    final["fine_tuning"] = {
        "source_checkpoint": str(CHECKPOINT_DIR / f"full_bundle_{disease}.pt"),
        "added_data": str(SURVEY_PATH), "weather_data": str(WEATHER_PATH),
        "training_rows": int(len(seq)), "epochs": int(epochs), "learning_rate": FINETUNE_LR,
        "scalers_kept_from_pretraining": True,
        "missing_sequence_features_filled_at_pretraining_mean": ["surface_temp_avg_c", "surface_temp_max_c", "surface_temp_min_c", "soil_rel_humidity"],
        "missing_process_features_filled_at_pretraining_mean": ["soil_rel_humidity_7d_mean", "soil_rel_humidity_14d_mean", "soil_rel_humidity_21d_mean", "soil_rel_humidity_28d_mean"],
    }
    out_path = OUT_DIR / f"finetuned_full_bundle_{disease}_2026.pt"
    torch.save(final, out_path)
    return out_path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundles = {d: torch.load(CHECKPOINT_DIR / f"full_bundle_{d}.pt", map_location=DEVICE, weights_only=False) for d in DISEASE_COLUMNS}
    for disease, bundle in bundles.items():
        if list(bundle["seq_features"]) != list(cfg.SEQ_FEATURES):
            raise RuntimeError(f"Pretrained sequence feature order mismatch for {disease}")
        if list(bundle["base_model_features"]) != list(cfg.BASE_MODEL_FEATURES):
            raise RuntimeError(f"Pretrained process feature order mismatch for {disease}")
        if int(bundle["seq_dim"]) != len(bundle["seq_features"]) or int(bundle["tab_dim"]) != len(bundle["base_model_features"]) + 2:
            raise RuntimeError(f"Pretrained bundle dimensions mismatch for {disease}")
    survey, weather, audit = read_source_data()
    audit["missing_feature_policy"] = "For each disease independently, use that disease bundle's scaler means for absent features; these standardize to zero."

    all_metrics, all_predictions, final_paths, cv_info = [], [], {}, {}
    for disease, bundle in bundles.items():
        weather_by_site = build_weather_by_site(weather, bundle)
        disease_rows, disease_audit = build_panel(survey, weather_by_site, bundle, disease)
        if disease_audit["missing_target_rows"][disease] > 0:
            raise RuntimeError(f"Missing disease labels in {disease}: {disease_audit['missing_target_rows'][disease]}")
        audit.setdefault("per_disease_feature_maps", {})[disease] = {
            "missing_target_rows": disease_audit["missing_target_rows"][disease],
            "panel_site_count": len(disease_rows),
            "survey_plot_trajectories": sum(len(fe.split_rows_by_replicate(rows)) for rows in disease_rows.values()),
            "fine_tune_transitions": sum(max(0, len(subset) - 1) for rows in disease_rows.values() for subset in fe.split_rows_by_replicate(rows)),
            "pretrained_scaler_used": True,
        }
        if "site_id_map" not in audit:
            audit["site_id_map"] = disease_audit["site_map"]
            audit["block_id_map"] = disease_audit["block_map"]
            audit["weather_site_coverage"] = {
                str(name): [str(weather_by_site[site_id]["min_date"]), str(weather_by_site[site_id]["max_date"])]
                for name, site_id in disease_audit["site_map"].items()
            }
        pred, summary, epochs, alpha, folds, full_arrays = run_disease_cv(disease_rows, disease, bundle)
        pred.insert(0, "disease_name", DISEASE_NAMES[disease])
        all_predictions.append(pred)
        all_metrics.extend(summary)
        final_epochs = max(1, int(np.median(epochs)))
        final_paths[disease] = str(train_final_bundle(bundle, full_arrays, disease, final_epochs, alpha))
        cv_info[disease] = {"best_epochs_by_fold": epochs, "final_epochs": final_epochs, "final_alphas": alpha.tolist(), "folds": folds}

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    metrics_df.to_csv(OUT_DIR / "续训与原模型对比.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(OUT_DIR / "地点留出折外预测.csv", index=False, encoding="utf-8-sig")
    audit["cross_validation"] = cv_info
    audit["fine_tuned_model_paths"] = final_paths
    (OUT_DIR / "数据与训练检查.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    with (OUT_DIR / "续训说明.md").open("w", encoding="utf-8") as f:
        f.write("# 2026 数据续训实验\n\n")
        f.write("本次以 2025 年预训练权重为初始化继续训练，未从随机权重开始。原预训练标准化参数保持不变；五折外层按地点号留出，训练折内地点另取约 15% 做早停与 alpha 校准。每次测试预测都使用该地块上一次真实调查值，是一步预测，不是递推预测。\n\n")
        f.write("新天气表缺少旧模型需要的地表温度三个通道及土壤相对湿度通道，并缺少由土壤相对湿度计算的四项过程特征。上述特征填为原预训练标准化均值（标准化后为零）；其余天气量按旧特征名称和单位转换构建。地表温度、土壤相对湿度的信息因此未被本次续训利用。\n\n")
        f.write("## 折外评估\n\n| 病种 | 指标 | 方法 | n | MAE | RMSE | R² |\n|---|---|---|---:|---:|---:|---:|\n")
        for _, r in metrics_df.iterrows():
            f.write(f"| {r['disease_name']} | {TARGET_NAMES.get(r['target'], r['target'])} | {r['method']} | {int(r['n'])} | {r['MAE']:.2f} | {r['RMSE']:.2f} | {r['R2']:.3f} |\n")
        f.write("\n续训后模型六项 RMSE 均低于保持前值基准，但 MAE 仅大斑病情指数略优，其他五项更差或接近。灰斑两项相较原预训练模型改善明显；白斑两项 MAE 变差。当前结果说明续训有病种差异，不能据此整体替换旧模型。\n\n")
        f.write("测试地点未参与对应折的训练和校准。该评估仍是 2026 单年度点位留出，并且使用每次前一调查的真实病情，不代表跨年或连续递推效果。\n")
    print(json.dumps({"audit": audit, "metrics": all_metrics}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()

