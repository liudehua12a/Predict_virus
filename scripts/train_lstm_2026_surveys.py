from __future__ import annotations

"""Train and site-grouped cross-validate LSTM models on the supplied 2026 files.

The weather spreadsheet repeats historical hourly records for multiple survey
dates. Rows are deduplicated by site/date/hour before daily aggregation.
"""

import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch import nn


SURVEY_PATH = Path(r"E:/ToolsDownloads/Tencent/xwechat_files/wxid_qsl35kswrobf22_35e1/msg/file/2026-12/2026玉米叶斑病定点监测数据1111_含地点号.xlsx")
WEATHER_PATH = Path(r"E:/ToolsDownloads/Tencent/xwechat_files/wxid_qsl35kswrobf22_35e1/msg/file/2026-12/叶斑病定点监测气象数据_逐小时.xlsx")
OUT_DIR = Path(__file__).resolve().parents[1] / "LSTM实验_2026新数据"
SEED = 20261217
LOOKBACK = 21
DEVICE = torch.device("cpu")

WEATHER_COLS = ["气温(℃)", "地温(℃)", "降水量(mm)", "风速(m/s)", "气压(hPa)", "太阳辐射(W/m²)", "相对湿度(%)", "比湿(kg/kg)", "土壤湿度(m³/m³)"]
TARGETS = {
    "大斑病": ("大斑发病率（%）", "大斑病情指数"),
    "灰斑病": ("灰斑发病率（%）", "灰斑病情指数"),
    "白斑病": ("白斑发病率（%）", "白斑病情指数"),
}


class DiseaseLSTM(nn.Module):
    def __init__(self, seq_dim: int, tab_dim: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=seq_dim, hidden_size=20, batch_first=True)
        self.tab_net = nn.Sequential(nn.Linear(tab_dim, 24), nn.ReLU(), nn.Dropout(0.05))
        self.head = nn.Sequential(nn.Linear(44, 24), nn.ReLU(), nn.Linear(24, 2))

    def forward(self, seq: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        hidden = self.lstm(seq)[0][:, -1, :]
        return self.head(torch.cat([hidden, self.tab_net(tab)], dim=1))


def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    survey = pd.read_excel(SURVEY_PATH, engine="openpyxl")
    weather = pd.read_excel(WEATHER_PATH, usecols=["地点号", "气象日期", "小时", *WEATHER_COLS], engine="openpyxl")
    survey["调查日期"] = pd.to_datetime(survey["调查日期"], errors="coerce").dt.normalize()
    weather["气象日期"] = pd.to_datetime(weather["气象日期"], errors="coerce").dt.normalize()
    weather["小时"] = pd.to_numeric(weather["小时"], errors="coerce")
    for col in WEATHER_COLS:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")

    # Duplicate records differ by survey-date context in the source workbook.
    keys = ["地点号", "气象日期", "小时"]
    unique_counts = weather.groupby(keys, dropna=False).size()
    dup_rows = int(len(weather) - len(unique_counts))
    conflicts = {}
    for col in WEATHER_COLS:
        nunique = weather.groupby(keys, dropna=False)[col].nunique(dropna=True)
        conflicts[col] = int((nunique > 1).sum())
    # Mean resolves rare differing duplicates while preserving the key-level data.
    dedup = weather.groupby(keys, as_index=False, dropna=False)[WEATHER_COLS].mean()
    audit = {
        "survey_rows": int(len(survey)),
        "survey_sites": int(survey["地点号"].nunique()),
        "survey_plots_site_block": int(survey[["地点号", "地块编号"]].drop_duplicates().shape[0]),
        "survey_site_date_groups": int(survey[["地点号", "调查日期"]].drop_duplicates().shape[0]),
        "survey_date_min": str(survey["调查日期"].min().date()),
        "survey_date_max": str(survey["调查日期"].max().date()),
        "weather_raw_rows": int(len(weather)),
        "weather_unique_site_day_hour": int(len(dedup)),
        "weather_duplicate_rows_removed": dup_rows,
        "weather_duplicate_conflicting_keys_by_field": conflicts,
        "weather_sites": int(dedup["地点号"].nunique()),
    }
    return survey, dedup, audit


def daily_sequences(weather: pd.DataFrame) -> tuple[dict, dict]:
    frames, coverage = {}, {}
    # Daily features preserve rainfall totals and summarize the other hourly variables.
    agg = {
        "气温(℃)": ["mean", "max", "min"],
        "地温(℃)": ["mean"],
        "降水量(mm)": ["sum"],
        "风速(m/s)": ["mean", "max"],
        "气压(hPa)": ["mean"],
        "太阳辐射(W/m²)": ["mean"],
        "相对湿度(%)": ["mean", "max", "min"],
        "比湿(kg/kg)": ["mean"],
        "土壤湿度(m³/m³)": ["mean"],
    }
    for site, part in weather.dropna(subset=["地点号", "气象日期"]).groupby("地点号"):
        indexed = part.set_index("气象日期").sort_index()
        daily = indexed.groupby(level=0).agg(agg)
        daily.columns = [f"{a}_{b}" for a, b in daily.columns]
        full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        daily = daily.reindex(full_index)
        rain_col = "降水量(mm)_sum"
        daily[rain_col] = daily[rain_col].fillna(0)
        daily = daily.interpolate(limit=2, limit_direction="both").ffill().bfill()
        frames[site] = daily.to_numpy(dtype=np.float32)
        coverage[site] = (daily.index.min().normalize(), daily.index.max().normalize())
    return frames, coverage


def make_transitions(survey: pd.DataFrame, weather_seq: dict, coverage: dict) -> list[dict]:
    records = []
    # Each block is a separate repeated-measure trajectory; preserve it rather
    # than collapsing different blocks at the same site/date.
    for (site, plot), part in survey.dropna(subset=["地点号", "地块编号", "调查日期"]).groupby(["地点号", "地块编号"]):
        if site not in weather_seq:
            continue
        part = part.sort_values(["调查日期", "调查次数"], kind="stable")
        w0, w1 = coverage[site]
        series = weather_seq[site]
        for i in range(1, len(part)):
            prev, current = part.iloc[i - 1], part.iloc[i]
            prev_date, date = prev["调查日期"], current["调查日期"]
            if date <= prev_date or prev_date > w1 or prev_date < w0:
                continue
            # Forecast from the prior survey origin; do not use weather observed
            # after the last disease value was available.
            end = int((prev_date - w0).days)
            start = end - LOOKBACK + 1
            if start < 0:
                continue
            sequence = series[start : end + 1]
            if len(sequence) != LOOKBACK:
                continue
            target_rows = {}
            valid = True
            for disease, cols in TARGETS.items():
                values = current[list(cols)].to_numpy(dtype=float)
                previous = prev[list(cols)].to_numpy(dtype=float)
                if not (np.isfinite(values).all() and np.isfinite(previous).all()):
                    valid = False
                    break
                target_rows[disease] = (previous, values)
            if not valid:
                continue
            records.append({
                "site": str(site), "plot": str(plot), "date": date.date().isoformat(), "prev_date": prev_date.date().isoformat(),
                "days_since_previous": float((date - prev_date).days),
                "survey_number": float(current.get("调查次数", i + 1) or i + 1),
                "sequence": sequence,
                "targets": target_rows,
            })
    return records


def metric(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = float(np.sum((actual - actual.mean()) ** 2))
    r2 = float(1 - np.sum(err ** 2) / denom) if denom > 0 else None
    return {"n": int(len(actual)), "MAE": mae, "RMSE": rmse, "R2": r2}


def train_one_fold(train_rows: list[dict], val_rows: list[dict], test_rows: list[dict], disease: str, fold: int) -> list[dict]:
    seed = SEED + fold * 100 + list(TARGETS).index(disease)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_seq = np.stack([r["sequence"] for r in train_rows])
    val_seq = np.stack([r["sequence"] for r in val_rows])
    test_seq = np.stack([r["sequence"] for r in test_rows])
    train_prev = np.stack([r["targets"][disease][0] for r in train_rows])
    val_prev = np.stack([r["targets"][disease][0] for r in val_rows])
    test_prev = np.stack([r["targets"][disease][0] for r in test_rows])
    train_y = np.stack([r["targets"][disease][1] for r in train_rows])
    val_y = np.stack([r["targets"][disease][1] for r in val_rows])
    test_y = np.stack([r["targets"][disease][1] for r in test_rows])
    def tab(rows, prev):
        return np.column_stack([prev, np.array([r["days_since_previous"] for r in rows])])
    train_tab, val_tab, test_tab = tab(train_rows, train_prev), tab(val_rows, val_prev), tab(test_rows, test_prev)

    seq_mu = train_seq.reshape(-1, train_seq.shape[-1]).mean(axis=0)
    seq_sd = train_seq.reshape(-1, train_seq.shape[-1]).std(axis=0)
    seq_sd[seq_sd < 1e-6] = 1.0
    tab_mu, tab_sd = train_tab.mean(axis=0), train_tab.std(axis=0)
    tab_sd[tab_sd < 1e-6] = 1.0
    delta_train = train_y - train_prev
    y_mu, y_sd = delta_train.mean(axis=0), delta_train.std(axis=0)
    y_sd[y_sd < 1e-6] = 1.0
    def scale(seq, tab_values):
        return ((seq - seq_mu) / seq_sd).astype(np.float32), ((tab_values - tab_mu) / tab_sd).astype(np.float32)
    tr_s, tr_t = scale(train_seq, train_tab)
    va_s, va_t = scale(val_seq, val_tab)
    te_s, te_t = scale(test_seq, test_tab)
    tr_y = ((delta_train - y_mu) / y_sd).astype(np.float32)
    va_y = ((val_y - val_prev - y_mu) / y_sd).astype(np.float32)

    model = DiseaseLSTM(train_seq.shape[-1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    tensors = lambda x: torch.tensor(x, dtype=torch.float32, device=DEVICE)
    tr_s_t, tr_t_t, tr_y_t = tensors(tr_s), tensors(tr_t), tensors(tr_y)
    va_s_t, va_t_t, va_y_t = tensors(va_s), tensors(va_t), tensors(va_y)
    best_loss, best_state, patience = float("inf"), deepcopy(model.state_dict()), 20
    patience_left, best_epoch = patience, 0
    for epoch in range(1, 121):
        model.train()
        pred = model(tr_s_t, tr_t_t)
        loss = loss_fn(pred, tr_y_t)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(va_s_t, va_t_t), va_y_t).item())
        if val_loss < best_loss - 1e-6:
            best_loss, best_state, patience_left, best_epoch = val_loss, deepcopy(model.state_dict()), patience, epoch
        else:
            patience_left -= 1
            if patience_left == 0:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        val_delta = model(va_s_t, va_t_t).cpu().numpy() * y_sd + y_mu
        test_delta = model(tensors(te_s), tensors(te_t)).cpu().numpy() * y_sd + y_mu
    # Calibrate the amount of predicted change using validation locations only.
    alphas = []
    for j in range(2):
        candidates = np.linspace(0, 1, 21)
        scores = [np.mean((np.clip(val_prev[:, j] + a * val_delta[:, j], 0, 100) - val_y[:, j]) ** 2) for a in candidates]
        alphas.append(float(candidates[int(np.argmin(scores))]))
    test_pred = np.clip(test_prev + np.asarray(alphas) * test_delta, 0, 100)
    out = []
    labels = TARGETS[disease]
    for i, row in enumerate(test_rows):
        for j, label in enumerate(labels):
            out.append({
                "fold": fold, "地点号": row["site"], "地块编号": row["plot"], "调查日期": row["date"], "病种": disease,
                "目标": label, "前次实测": float(test_prev[i, j]), "实际值": float(test_y[i, j]),
                "LSTM预测": float(test_pred[i, j]), "保持前值预测": float(test_prev[i, j]),
                "alpha": alphas[j], "best_epoch": best_epoch,
            })
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    survey, weather, audit = read_inputs()
    seq, coverage = daily_sequences(weather)
    records = make_transitions(survey, seq, coverage)
    audit["transition_rows_with_complete_weather"] = len(records)
    audit["transition_sites_with_complete_weather"] = len(set(r["site"] for r in records))
    audit["site_weather_coverage"] = {str(k): [str(v[0].date()), str(v[1].date())] for k, v in coverage.items()}
    if len(records) < 15 or len(set(r["site"] for r in records)) < 5:
        raise RuntimeError(f"Insufficient grouped samples after date/weather alignment: {len(records)} records")

    groups = np.array([r["site"] for r in records])
    splitter = GroupKFold(n_splits=5)
    predictions = []
    for fold, (trainval_ix, test_ix) in enumerate(splitter.split(np.zeros(len(records)), groups=groups), 1):
        train_sites = sorted(set(groups[trainval_ix]))
        rng = np.random.default_rng(SEED + fold)
        shuffled = np.array(train_sites, dtype=object); rng.shuffle(shuffled)
        n_val = max(1, round(len(shuffled) * 0.15))
        val_sites = set(shuffled[:n_val].tolist())
        test_sites = set(groups[test_ix])
        train_sites = set(train_sites) - val_sites
        train_rows = [records[i] for i in trainval_ix if records[i]["site"] in train_sites]
        val_rows = [records[i] for i in trainval_ix if records[i]["site"] in val_sites]
        test_rows = [records[i] for i in test_ix]
        for disease in TARGETS:
            predictions.extend(train_one_fold(train_rows, val_rows, test_rows, disease, fold))

    pred_df = pd.DataFrame(predictions)
    pred_df.to_csv(OUT_DIR / "留点位交叉验证预测.csv", index=False, encoding="utf-8-sig")
    summary = []
    for (disease, target), part in pred_df.groupby(["病种", "目标"]):
        y = part["实际值"].to_numpy()
        for method, col in [("LSTM", "LSTM预测"), ("保持前值基准", "保持前值预测")]:
            summary.append({"病种": disease, "目标": target, "方法": method, **metric(y, part[col].to_numpy())})
    metric_df = pd.DataFrame(summary)
    metric_df.to_csv(OUT_DIR / "指标汇总.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "数据检查.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT_DIR / "实验说明.md").open("w", encoding="utf-8") as f:
        f.write("# 2026 定点监测数据 LSTM 初步实验\n\n")
        f.write("调查表按地点号、地块编号和调查日期形成重复观测序列；同一地点同一天的不同地块分别保留。气象表按地点号、气象日期、小时去重，并聚合为逐日气象序列。输入为前一次调查日截止的 21 天气象序列、同一地块上次调查的两项病害数值及到下一次调查的间隔天数，输出为下一调查的发病率和病情指数变化；不使用预测起点之后的实测天气。\n\n")
        f.write("采用 5 折 GroupKFold 按地点号留出，训练折中的地点再抽取约 15% 作早停和变化幅度 alpha 校准。汇总指标由每个地点只作为测试地点时的折外预测合并计算；基准为同一地块保持上一次实测值。缺少完整 21 天天气覆盖的调查转移不纳入本实验。\n\n")
        f.write("## 折外评估结果\n\n| 病种 | 目标 | 样本数 | LSTM MAE | 前值基准 MAE | LSTM RMSE | 前值基准 RMSE |\n|---|---|---:|---:|---:|---:|---:|\n")
        for (disease, target), part in pred_df.groupby(["病种", "目标"], sort=False):
            y = part["实际值"].to_numpy()
            lstm = metric(y, part["LSTM预测"].to_numpy())
            baseline = metric(y, part["保持前值预测"].to_numpy())
            f.write(f"| {disease} | {target} | {lstm['n']} | {lstm['MAE']:.2f} | {baseline['MAE']:.2f} | {lstm['RMSE']:.2f} | {baseline['RMSE']:.2f} |\n")
        f.write("\n整体看，LSTM 的误差仅在部分指标上优于保持前值基准，改善幅度有限，另有多项 MAE 更差；目前不能据此认定天气序列带来稳定预测增益。\n\n")
        f.write("天气取值是调查期历史实测天气，且测试点位和训练点位同属 2026 年度、同一批调查数据。因此这是小样本的点位留出回顾性实验，不代表未来天气未知时的预报精度，也不能替代跨年度独立验证。\n")
    # Escape non-ASCII so the run also completes in legacy Windows GBK consoles.
    print(json.dumps({"audit": audit, "metrics": summary}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
