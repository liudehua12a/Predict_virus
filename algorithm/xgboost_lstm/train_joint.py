"""Train annual control and pooled models, keeping six 2026 sites out of fitting."""
from pathlib import Path
from importlib import import_module
import numpy as np
import pandas as pd

dc = import_module("02_data_cleaning")
mt = import_module("04_model_training_testing")
cfg, fe = mt.cfg, mt.fe
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results_joint_2026"
TARGETS = [t for spec in cfg.DISEASE_CONFIGS.values() for t in spec["targets"]]
SEQ = [n for n in cfg.SEQ_FEATURES if not n.startswith(("surface_", "radiation_", "soil_rel", "soil_temp"))]
TAB = [n for n in cfg.BASE_MODEL_FEATURES if "radiation" not in n and "soil_rel" not in n]
VAL = [2013, 2014, 2015]
TEST = [2021, 2022, 2023]


def site_key(label):
    if not label.startswith("定2026-"):
        raise ValueError(label)
    return 2000 + int(label.split("-")[-1])


def weather_2026():
    hourly = pd.read_csv(DATA / "weather_hourly_clean.csv", parse_dates=["date"])
    keys = ["site_id", "date"]
    if hourly.duplicated(keys + ["hour"]).any():
        raise ValueError("Duplicate hourly observation")
    groups = hourly.groupby(keys)
    daily = pd.DataFrame()
    for raw, prefix, suffix in [
        ("temperature", "temp", "_c"), ("pressure", "pressure", "_kpa"),
        ("relative_humidity", "relative_humidity", ""), ("wind_speed", "wind", ""),
        ("precipitation", "precip", "")
    ]:
        stats = groups[raw].agg(["mean", "max", "min"])
        if raw == "pressure":
            stats /= 10  # hPa to kPa
        for op in ["max", "min"]:
            daily[prefix + "_" + op + suffix] = stats[op]
        if raw != "precipitation":
            name = prefix if raw in ("pressure", "relative_humidity") else prefix + "_avg"
            daily[name + suffix] = stats["mean"]
    daily["precip_sum"] = groups.precipitation.sum(min_count=1)
    daily["soil_moisture"] = groups.soil_moisture.mean()
    # Unused auxiliary columns are excluded from both input branches.
    daily["radiation_avg"] = daily["soil_rel_humidity"] = np.nan
    sites = {}
    for label, frame in daily.groupby(level=0):
        frame = frame.droplevel(0).sort_index().asfreq("D")
        frame["date"] = frame.index.date
        sites[site_key(label)] = dc.build_daily_site(frame.to_dict("records"), {}, SEQ)
    print("hourly/daily", len(hourly), len(daily))
    return sites


def prepare():
    survey, climate = dc.unzip_inputs()
    meta, _ = dc.read_station_metadata(climate)
    weather = dc.read_weather_series(climate, meta)
    old, _ = dc.read_and_aggregate_survey(survey, weather)
    for site in weather.values():
        site["matrix"] = np.column_stack([site["arrays"][n] for n in SEQ])
    weather.update(weather_2026())
    new = pd.read_csv(DATA / "disease_clean.csv", parse_dates=["date"])
    new["site_id"] = new.site_id.map(site_key)
    new["stage_code"] = new["生育期"].map(lambda s: dc.stage_to_code(dc.normalize_stage_label(s)))
    print("raw", len(old), len(new))
    frame = pd.concat([pd.DataFrame(old), new], ignore_index=True)
    frame["date"] = pd.to_datetime(frame.date).dt.date
    panel = frame.groupby(["site_id", "date"], as_index=False)[TARGETS + ["stage_code"]].mean()
    print("days", panel.groupby(panel.site_id >= 2000).size())
    clean = []
    for row in panel.dropna(subset=TARGETS).to_dict("records"):
        w = weather[row["site_id"]]
        i = w["date_index"].get(row["date"])
        if i is None or i < 27 or (w["dates"][i] - w["dates"][i-27]).days != 27:
            continue
        if not np.isfinite(w["matrix"][i-27:i+1]).all():
            continue
        if pd.isna(row["stage_code"]):
            row["stage_code"] = None
        clean.append(row)
    rows = fe.add_process_features(clean, weather)
    for site, subset in rows.items():
        for row in subset:
            # Missing days outside the input window do not contribute degree days.
            w = weather[site]
            temps = w["arrays"]["temp_avg_c"][:w["date_index"][row["date"]]+1]
            row["gdd_cum"] = float(np.nansum(np.maximum(temps - 10, 0)))
            if not np.isfinite([fe.fill_none(row[k]) for k in TAB]).all():
                raise ValueError((site, row["date"]))
    return {k: v for k, v in rows.items() if len(v) >= 2}


def main():
    for config in (cfg, fe.cfg):
        config.SEQ_FEATURES = SEQ
        config.BASE_MODEL_FEATURES = TAB
    OUT.mkdir(exist_ok=True)
    rows = prepare()
    old = sorted(s for s in rows if s < 2000)
    new = sorted(set(rows) - set(old + VAL + TEST))
    assert set(VAL + TEST) <= rows.keys() and old and new
    print("features", len(SEQ), len(TAB))
    for ids in [old, new, VAL, TEST]:
        print(ids, sum(len(rows[s])-1 for s in ids))
    audit = []
    for site, subset in sorted(rows.items()):
        split = "test" if site in TEST else "validation" if site in VAL else "train"
        for i, row in enumerate(subset):
            audit.append(dict(year=row["date"].year, site=site % 2000, split=split,
                              date=row["date"], previous_date=subset[i-1]["date"] if i else None,
                              stage_code=row["stage_code"]))
    pd.DataFrame(audit).to_csv(OUT / "split.csv", index=False)
    details = []
    for tag, ids in [("2025", old), ("joint", old + new)]:
        validation = VAL
        for disease, spec in cfg.DISEASE_CONFIGS.items():
            targets = spec["targets"]
            cfg.set_global_seed(cfg.RANDOM_SEED)
            bundle = mt.train_model(rows, ids, validation, targets, cfg.RANDOM_SEED)
            path = OUT / f"{tag}_{disease}.pt"
            mt.save_bundle(bundle, path)
            loaded = mt.load_bundle(path)
            assert loaded["seq_features"] == SEQ and loaded["base_model_features"] == TAB
            assert len(loaded["xgb_models"]) == 2 and all(m is not None for m in loaded["xgb_models"])
            print(tag, disease, bundle["output_alphas"])
            for site in TEST:
                for prev, cur in zip(rows[site], rows[site][1:]):
                    start = np.array([prev[t] for t in targets], dtype=np.float32) / 100
                    pred = mt.predict_row(loaded, cur, start)
                    np.testing.assert_allclose(pred, mt.predict_row(bundle, cur, start))
                    for j, t in enumerate(targets):
                        details.append(dict(model=tag, site=site-2000, date=cur["date"],
                                            target=t, actual=cur[t], predicted=float(pred[j])*100,
                                            previous=prev[t]))
    df = pd.DataFrame(details)
    df.to_csv(OUT / "predictions.csv", index=False)
    scores = []
    for tag in ["2025", "joint", "previous"]:
        for t, group in df[df.model == ("joint" if tag == "previous" else tag)].groupby("target"):
            err = group["previous" if tag == "previous" else "predicted"] - group.actual
            var = group.actual.var(ddof=0)
            scores.append(dict(model=tag, target=t, n=len(err), MAE=err.abs().mean(),
                               RMSE=np.sqrt((err**2).mean()), R2=1-(err**2).mean()/var if var else None))
    result = pd.DataFrame(scores)
    print(result.round(4))
    result.to_csv(OUT / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
