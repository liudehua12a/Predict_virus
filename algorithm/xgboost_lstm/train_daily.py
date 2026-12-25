"""Train daily fusion models and select damping on out-of-location rollouts."""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
import train_joint as t

OUT = t.ROOT / "results_daily"
GRID = [(0., False)] + [(weight, mono) for weight in (.025, .05, .075, .1, .125, .15, .2, .25, .5, 1.) for mono in (False, True)]


def intervals(rows, weather, sites):
    result = []
    for site in sites:
        w = weather[site]
        for start, end in zip(rows[site], rows[site][1:]):
            dates = pd.date_range(start["date"], end["date"])[1:]
            panel = [dict(date=d.date(), site_id=site, stage_code=start["stage_code"]) for d in dates]
            days = t.fe.add_process_features(panel, weather)[site]
            for day in days:
                idx = w["date_index"][day["date"]]
                temps = w["arrays"]["temp_avg_c"][:idx+1]
                day["gdd_cum"] = float(np.nansum(np.maximum(temps-10, 0)))
            if all(np.isfinite(d["weather_seq_28"]).all() and
                   all(np.isfinite(t.fe.fill_none(d[k])) for k in t.TAB) for d in days):
                result.append((site, start, end, days))
    return result


@torch.no_grad()
def evaluate(bundle, samples, grid):
    """Batch independent paths, updating each path with its own daily prediction."""
    targets = bundle["targets"]
    model = bundle["model"]
    paths = [(s, a, b, days, scale, mono)
             for s, a, b, days in samples for scale, mono in grid]
    prev = np.array([[a[k] for k in targets] for _, a, *_ in paths], np.float32) / 100
    for step in range(max(len(p[3]) for p in paths)):
        ids = [i for i, p in enumerate(paths) if step < len(p[3])]
        today = [paths[i][3][step] for i in ids]
        seq = np.stack([d["weather_seq_28"] for d in today])
        tab = np.array([[t.fe.fill_none(d[k]) for k in t.TAB] for d in today], np.float32)
        seq, tab = t.fe.apply_scalers(seq, np.c_[tab, prev[ids]], bundle["scalers"])
        hidden = model.extract_penultimate(torch.from_numpy(seq), torch.from_numpy(tab))
        change = t.fe.unscale_targets(model.head(hidden).numpy(), bundle["scalers"])
        change *= bundle["output_alphas"]
        x = np.c_[hidden.numpy(), tab]
        for j, reg in enumerate(bundle["xgb_models"]):
            change[:, j] += reg.predict(x)
        for n, i in enumerate(ids):
            scale, mono = paths[i][-2:]
            delta = np.maximum(change[n], 0) if mono else change[n]
            prev[i] = 0 if today[n]["temp_avg_c"] < 10 else np.clip(prev[i]+scale*delta, 0, 1)
    return pd.DataFrame([
        dict(site=s, date=b["date"], gap=len(days), scale=scale, monotonic=mono,
             target=k, actual=b[k], prediction=float(prev[i, j])*100,
             error=abs(float(prev[i, j])*100-b[k]))
        for i, (s, a, b, days, scale, mono) in enumerate(paths)
        for j, k in enumerate(targets)])


def fit(rows, sites, targets):
    t.cfg.set_global_seed(t.cfg.RANDOM_SEED)
    return t.mt.train_model(rows, sites, t.VAL, targets, t.cfg.RANDOM_SEED, daily=True)


def main():
    OUT.mkdir(exist_ok=True)
    for cfg in (t.cfg, t.fe.cfg):
        cfg.SEQ_FEATURES, cfg.BASE_MODEL_FEATURES = t.SEQ, t.TAB
    rows = t.prepare()
    old = sorted(s for s in rows if s < 2000)
    dev = sorted(set(rows)-set(old+t.VAL+t.TEST))
    data = pd.read_csv(t.DATA / "disease_clean.csv")
    groups = {t.site_key(k): str(v).strip() if pd.notna(v) else k
              for k, v in data.groupby("site_id")["地点描述"].first().items()}
    assert not ({groups[s] for s in dev+t.VAL} & {groups[s] for s in t.TEST})
    weather = t.weather_2026()
    cv = intervals(rows, weather, dev)
    test = intervals(rows, weather, t.TEST)
    print("valid intervals", len(cv), len(test))
    scores = []
    for disease, spec in t.cfg.DISEASE_CONFIGS.items():
        folds = []
        for fold, (_, held) in enumerate(GroupKFold(5).split(dev, groups=[groups[s] for s in dev])):
            hold = {dev[i] for i in held}
            model = fit(rows, old + sorted(set(dev)-hold), spec["targets"])
            folds.append(evaluate(model, [p for p in cv if p[0] in hold], GRID).assign(fold=fold))
        results = pd.concat(folds)
        results.to_csv(OUT / f"cv_{disease}.csv", index=False)
        # Equal weight for each site and each target relative to persistence.
        mae = results.groupby(["scale", "monotonic", "target", "site"]).error.mean()
        table = mae.groupby(level=[0, 1, 2]).mean().unstack()
        objective = table.div(table.loc[(0., False)].clip(lower=.01)).mean(axis=1)
        scale, mono = objective.idxmin()
        print(disease, table.assign(score=objective), "chosen", scale, mono)
        bundle = fit(rows, old+dev, spec["targets"])
        bundle.update(change_scale=float(scale), monotonic_flags=[bool(mono)]*2)
        path = OUT / f"fus_full_bundle_{disease}.pt"
        t.mt.save_bundle(bundle, path)
        loaded = t.mt.load_bundle(path)
        comparisons = [
            ("previous", loaded, (0., False)), ("daily", loaded, (1., False)),
            ("selected", loaded, (scale, mono))]
        prior = t.OUT / f"joint_{disease}.pt"
        if prior.exists():
            comparisons.append(("old", t.mt.load_bundle(prior), (1., True)))
        for label, model, setting in comparisons:
            scores.append(evaluate(model, test, [setting]).assign(method=label))
    report = pd.concat(scores)
    report.to_csv(OUT / "test.csv", index=False)
    print(report.groupby(["target", "method"]).error.mean().unstack())


if __name__ == "__main__":
    main()
