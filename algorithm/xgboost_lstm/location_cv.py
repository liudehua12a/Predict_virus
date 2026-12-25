import train_joint as t
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

out = t.ROOT / "results_location_cv"
out.mkdir(exist_ok=True)
for c in (t.cfg, t.fe.cfg):
    c.SEQ_FEATURES, c.BASE_MODEL_FEATURES = t.SEQ, t.TAB
rows = t.prepare()
old = sorted(s for s in rows if s < 2000)
sites = np.array(sorted(set(rows)-set(old)))
data = pd.read_csv(t.DATA / "disease_clean.csv")
locations = data.groupby("site_id")["地点描述"].first()
groups = {t.site_key(k): str(v).strip() if pd.notna(v) else k for k,v in locations.items()}
folds = [sites[i].tolist() for _,i in GroupKFold(5).split(sites, groups=[groups[s] for s in sites])]
splits, results, weights = [], [], []

def predict(bundle, ids, targets):
    records = []
    for s in ids:
        for a,b in zip(rows[s], rows[s][1:]):
            prev = np.array([a[k] for k in targets], dtype=np.float32)/100
            pred = t.mt.predict_row(bundle,b,prev)*100
            for j,k in enumerate(targets):
                records.append(dict(fold=f,site=s,date=b["date"],target=k,actual=b[k],previous=a[k],pred=float(pred[j])))
    return pd.DataFrame(records)

for f,test in enumerate(folds):
    val = folds[(f+1)%5]
    train = sorted(set(sites.tolist())-set(test+val))
    for role,ids in [('train',old+train),('validation',val),('test',test)]:
        for s in ids:
            splits.append(dict(fold=f,site=s,location=groups.get(s),role=role,n=len(rows[s])-1))
    for disease,spec in t.cfg.DISEASE_CONFIGS.items():
        targets = spec["targets"]
        for name,ids in [('annual',old),('joint',old+train)]:
            seed = t.cfg.RANDOM_SEED
            t.cfg.set_global_seed(seed)
            bundle = t.mt.train_model(rows,ids,val,targets,seed)
            if name == 'annual':
                annual = predict(bundle,test,targets).pred
                continue
            validation = predict(bundle,val,targets)
            coef = {}
            for k,g in validation.groupby('target'):
                grid = np.arange(21)/20
                errors = [(g.previous+w*(g.pred-g.previous)-g.actual).abs().mean() for w in grid]
                coef[k] = grid[np.argmin(errors)]
                weights.append(dict(fold=f,target=k,weight=coef[k]))
            t.mt.save_bundle(bundle,out/f"joint_{f}_{disease}.pt")
            frame = predict(bundle,test,targets).rename(columns={'pred':'joint'})
            frame['annual'] = annual
            frame['adjusted'] = frame.previous+frame.target.map(coef)*(frame.joint-frame.previous)
            results.append(frame)
    print(f,test,val)
pd.DataFrame(splits).to_csv(out/'split.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(weights).to_csv(out/'weights.csv',index=False)
df = pd.concat(results,ignore_index=True)
assert not df.duplicated(['site','date','target']).any()
df.to_csv(out/'predictions.csv',index=False)
scores = []
for k,g in df.groupby('target'):
    for m in ['annual','joint','adjusted','previous']:
        e = g[m]-g.actual
        scores.append(dict(target=k,model=m,n=len(g),positive=(g.actual>0).sum(),MAE=e.abs().mean(),RMSE=np.sqrt((e**2).mean()),R2=1-e.pow(2).mean()/g.actual.var(ddof=0)))
metrics = pd.DataFrame(scores)
metrics.to_csv(out/'metrics.csv',index=False)
print(metrics.pivot(index='target',columns='model',values='MAE'))
