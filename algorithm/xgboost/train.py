"""Train 84-column interval XGBoost without elevation. Run python train.py."""
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold
from maize import features as f, interval
from maize.training import ROOT, TEST_SITES, load_sources, samples, PARAMS

OUT = ROOT / "outputs_84"
CONFIGS = [(d, n, loss) for d,n in [(1,40), (2,60), (3,100)]
           for loss in ("reg:squarederror", "reg:absoluteerror")]


def fit(x, y, config):
    depth, rounds, loss = config
    params = dict(PARAMS, max_depth=depth, n_estimators=rounds, base_score=0.0, objective=loss)
    return xgb.XGBRegressor(**params).fit(x, y)


def choose(x, y, groups, start, truth):
    scores = []
    folds = list(GroupKFold(min(5, groups.nunique())).split(x, groups=groups))
    for cfg in CONFIGS:
        p = np.empty(len(x))
        for i, j in folds:
            model = fit(x.iloc[i], y[i], cfg)
            p[j] = model.predict(x.iloc[j])
        scores.append((float(np.abs(np.clip(start+np.maximum(p,0), 0, 100)-truth).mean()), cfg))
    return min(scores, key=lambda item: item[0])


def main():
    OUT.mkdir(exist_ok=True)
    sources = load_sources(True)
    table = pd.concat([f.training_table(w,d)[0] for w,d in sources], ignore_index=True)
    results, choices = [], {}
    for target in f.TARGETS:
        old, rate, start, gap, truth = samples(table, target, f.FEATURES)
        rows = table.loc[old.index]
        x = interval.full_design(sources, rows, target)
        np.testing.assert_allclose(x.previous_index, start)
        np.testing.assert_allclose(x.gap_days, gap)
        year = rows.date.dt.year.to_numpy()
        held = rows.site_id.isin(TEST_SITES).to_numpy()
        name = "xg_full_bundle_" + target.split("_")[0] + ".pt"
        for split, train, test in [
            ("year", year==2025, year==2026), ("site", ~held, held)]:
            delta = np.maximum(truth-start, 0)
            score, cfg = choose(x[train], delta[train], rows.site_id[train],
                                start[train], truth[train])
            model = fit(x[train], delta[train], cfg)
            if split == "site":
                legacy = joblib.load(ROOT/"legacy_backup"/name)["models"]["index"]
                model.save_model(OUT/(target+".json"))
                joblib.dump(dict(prediction_type="interval_delta", targets=[target],
                                 feature_columns={"index": interval.FULL_COLUMNS}, models={"index": model}),
                            OUT/name)
            else:
                # No 2026 labels used for selecting the old model's settings.
                legacy = xgb.XGBRegressor(**PARAMS, n_estimators=100).fit(old[train],rate[train])
            direct = xgb.XGBRegressor(**PARAMS, n_estimators=100).fit(x[train],truth[train])
            a, g = start[test], gap[test]
            pred = dict(persist=a, linear=a+g*x.previous_growth_rate[test].fillna(0).to_numpy(),
                        old=a+g*legacy.predict(old[test]), direct=direct.predict(x[test]),
                        new=a+np.maximum(model.predict(x[test]), 0))
            pred["new"][x.temperature[test].to_numpy() < 10] = 0.0
            part = rows.loc[test, ["date","site_id"]].copy()
            part = part.assign(target=target, split=split, gap=g, truth=truth[test])
            for key, p in pred.items():
                part[key] = np.clip(p,0,100)
            results.append(part)
            choices[target+"_"+split] = dict(cv_mae=score, columns=interval.FULL_COLUMNS, config=cfg,
                                               train_n=int(train.sum()), test_n=int(test.sum()),
                                               missing_gdd=int(x.gdd_cum[test].isna().sum()))
    df = pd.concat(results, ignore_index=True)
    df.to_csv(OUT/"predictions.csv", index=False, encoding="utf-8-sig")
    metrics = []
    for (split,target), part in df.groupby(["split","target"]):
        for key in pred:
            err = part[key]-part.truth
            metrics.append(dict(split=split,target=target,model=key,n=len(err),
                                mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),bias=err.mean()))
    report = pd.DataFrame(metrics)
    report.to_csv(OUT/"metrics.csv", index=False)
    print(report.pivot(index=["split","target"],columns="model",values="mae"))
    (OUT/"selection.json").write_text(json.dumps(choices,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
