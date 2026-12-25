"""Site-grouped full-feature validation for the joint disease models."""

import json
import optuna
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import GroupKFold
from maize import features as data
from maize.training import (
    ROOT,
    TEST_SITES,
    PARAMS,
    samples,
    save_model,
    export_bundles,
    di_levels,
    load_tables,
    parse_args,
)

DEST = ROOT / "outputs_index"


def grade_rows(held, target, X, truth, pred):
    rows = held.loc[X.index, ["site_id", "date"]].copy()
    rows.columns = ["站点", "调查日期"]
    rows["病害"] = data.TARGET_NAMES[target].removesuffix("病情指数")
    rows["实测DI"], rows["预测DI"] = truth, pred
    rows["实测等级"], rows["预测等级"] = di_levels(truth), di_levels(pred)
    return rows


def save_grades(parts):
    result = pd.concat(parts, ignore_index=True)
    result.to_csv(DEST / "reports" / "di_predictions.csv", index=False, encoding="utf-8-sig")
    counts = pd.crosstab([result["病害"], result["实测等级"]], result["预测等级"], dropna=False)
    counts.to_csv(DEST / "reports" / "di_confusion_matrix.csv", encoding="utf-8-sig")
    return counts


def main():
    args = parse_args()
    combined = load_tables(args.cached_2026)
    held = combined[combined.site_id.isin(TEST_SITES)]
    dev = combined[~combined.site_id.isin(TEST_SITES)]
    columns = data.FEATURES
    folds = []
    for i, j in GroupKFold(5).split(dev, groups=dev.site_id):
        a, b = dev.iloc[i], dev.iloc[j]
        assert set(a.site_id).isdisjoint(b.site_id)
        folds.append(sorted(b.site_id.unique()))
    assert set(held.site_id) == set(TEST_SITES)
    rounds = sorted(
        {1, 5, args.max_rounds, *range(10, args.max_rounds + 1, 10)}
        & set(range(1, args.max_rounds + 1))
    )
    (DEST / "reports").mkdir(parents=True, exist_ok=True)
    (DEST / "trials").mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    report = dict(folds=folds, test_sites=TEST_SITES, round_grid=rounds,
                  trials=args.trials, seed=42, optuna=optuna.__version__, targets={})
    for target in data.TARGETS:
        X, y, start, gap, truth = samples(dev, target, columns)
        groups = dev.loc[X.index, "site_id"]
        masks = [groups.isin(sites).to_numpy() for sites in folds]
        assert np.all(np.sum(masks, axis=0) == 1) and all(v.any() for v in masks)
        baseline = [float(np.mean(abs(start[v]-truth[v]))) for v in masks]
        splits = [(X.loc[~v], y[~v], X.loc[v].to_numpy(), v) for v in masks]

        def objective(trial):
            params = dict(PARAMS,
                max_depth=trial.suggest_int("max_depth", 1, 5),
                learning_rate=trial.suggest_float("learning_rate", .01, .2, log=True),
                min_child_weight=trial.suggest_int("min_child_weight", 1, 30),
                subsample=trial.suggest_float("subsample", .6, 1.),
                colsample_bytree=trial.suggest_float("colsample_bytree", .4, 1.),
                reg_lambda=trial.suggest_float("reg_lambda", .1, 100., log=True),
                reg_alpha=trial.suggest_float("reg_alpha", 0., 5.),
            )
            scores = []
            for A, label, V, v in splits:
                booster = xgb.XGBRegressor(**params, n_estimators=rounds[-1]).fit(A,label).get_booster()
                curve = []
                for k in rounds:
                    rate = booster.inplace_predict(V, iteration_range=(0,k))
                    pred = np.clip(start[v] + gap[v]*rate, 0, 100)
                    curve.append(float(np.mean(abs(pred-truth[v]))))
                scores.append(curve)
            mean = np.mean(scores, axis=0)
            best = int(mean.argmin())
            trial.set_user_attr("rounds", rounds[best])
            trial.set_user_attr("scores", scores)
            return float(mean[best])

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.enqueue_trial({k:v for k,v in PARAMS.items() if k not in ("objective","random_state","n_jobs")} | {"reg_alpha":0.})
        study.optimize(objective, n_trials=args.trials)
        best = study.best_trial
        report["targets"][target] = dict(
            features=columns, parameters=PARAMS | best.params, rounds=best.user_attrs["rounds"],
            fold_mae=best.user_attrs["scores"], baseline=baseline, cv_mae=best.value,
            original_cv=study.trials[0].value, best_trial=best.number)
        pd.DataFrame([dict(trial=t.number, cv_mae=t.value, rounds=t.user_attrs["rounds"], **t.params)
                      for t in study.trials]).to_csv(DEST/"trials"/(target+"_trials.csv"), index=False)
        print(target, best.number, best.value, flush=True)

    # Freeze all six choices before evaluating any held-out observations.
    (DEST / "reports" / "best_parameters.json").write_text(json.dumps(report, indent=2, allow_nan=False),encoding="utf8")
    lines = ["# Optuna 分组五折验证", "",
             "按年度站点分组。原配置与调参后的验证 MAE 均用于选参，可能偏乐观。基线为沿用上次调查值。", "",
             "|指标|原配置验证 MAE|优化验证 MAE|验证基线|轮数|测试数|测试 MAE|测试基线|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    grades = []
    for target, info in report["targets"].items():
        X,y,*_ = samples(dev,target,columns)
        model = xgb.XGBRegressor(**info["parameters"], n_estimators=info["rounds"]).fit(X,y)
        booster = save_model(DEST, model, "models", target)
        V, _, a, g, b = samples(held, target, columns)
        pred = np.clip(a + g * booster.predict(xgb.DMatrix(V)), 0, 100)
        if target.endswith("_index"):
            grades.append(grade_rows(held, target, V, b, pred))
        info.update(test_mae=float(np.mean(abs(pred-b))), test_baseline=float(np.mean(abs(a-b))), test_n=len(b))
        lines.append(f"|{data.TARGET_NAMES[target]}|{info['original_cv']:.4f}|{info['cv_mae']:.4f}|"
                     f"{np.mean(info['baseline']):.4f}|{info['rounds']}|{len(b)}|"
                     f"{info['test_mae']:.4f}|{info['test_baseline']:.4f}|")
    save_grades(grades)
    (DEST / "reports" / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    (DEST / "reports" / "cross_validation.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    export_bundles(DEST / "models")


if __name__ == "__main__":
    main()
