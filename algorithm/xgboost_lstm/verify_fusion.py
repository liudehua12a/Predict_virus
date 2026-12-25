import train_joint as t
import pandas as pd
import numpy as np
import hashlib
root=t.ROOT/'results_location_cv'
out=root/'verified'
out.mkdir(exist_ok=True)
d=pd.read_csv(root/'predictions.csv')
split=pd.read_csv(root/'split.csv')
weights=pd.read_csv(root/'weights.csv').set_index(['fold','target']).weight
metrics=pd.read_csv(root/'metrics.csv').set_index(['target','model'])
for c in (t.cfg,t.fe.cfg):
    c.SEQ_FEATURES,c.BASE_MODEL_FEATURES=t.SEQ,t.TAB
rows=t.prepare()
records=[]
files=[]
for f in range(5):
    for disease,spec in t.cfg.DISEASE_CONFIGS.items():
        path=root/f'joint_{f}_{disease}.pt'
        bundle=t.mt.load_bundle(path)
        files.append([path.name,hashlib.sha256(path.read_bytes()).hexdigest()])
        targets=spec['targets']
        assert list(bundle['targets'])==list(targets)
        for role in ('validation','test'):
            rec=[]
            for s in split.loc[(split.fold==f)&(split.role==role),'site']:
                for a,b in zip(rows[s],rows[s][1:]):
                    prev=np.array([a[k] for k in targets],dtype=np.float32)/100
                    pred=t.mt.predict_row(bundle,b,prev)*100
                    for j,k in enumerate(targets):
                        rec.append(dict(fold=f,site=s,date=str(b['date']),target=k,actual=b[k],previous=a[k],joint=float(pred[j])))
            frame=pd.DataFrame(rec)
            if role=='validation':
                for k,g in frame.groupby('target'):
                    grid=np.arange(21)/20
                    best=grid[np.argmin([(g.previous+w*(g.joint-g.previous)-g.actual).abs().mean() for w in grid])]
                    assert best==weights[f,k],(f,k,best,weights[f,k])
            else:
                frame['adjusted']=frame.previous+frame.target.map(weights.loc[f])*(frame.joint-frame.previous)
                records.append(frame)
ix=['fold','site','date','target']
pred=pd.concat(records).set_index(ix).sort_index()
orig=d.set_index(ix).sort_index()
assert pred.index.equals(orig.index) and pred.index.is_unique and len(pred)==1548
delta=(pred-orig[pred.columns]).abs().max()
print(delta)
assert delta.max()<1e-6
for k,g in orig.groupby(level='target'):
    for col in ['annual','joint','previous','adjusted']:
        assert abs(metrics.loc[(k,col),'MAE']-(g.actual-g[col]).abs().mean())<1e-9
pred.to_csv(out/'replay.csv')
pd.DataFrame(files,columns=['checkpoint','sha256']).to_csv(out/'checkpoints.csv',index=False)
print('verified')
