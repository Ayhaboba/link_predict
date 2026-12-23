"""Optional comparison of the ten old inputs against archived W1 forecasts."""
import os
for t in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[t]='1'
from prepare import P,W1
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
import zipfile,tempfile,io,sys
import pandas as pd
import numpy as np
from pathlib import Path
src,prior=map(zipfile.ZipFile,sys.argv[1:])
old=pd.read_csv(io.BytesIO(prior.read('panel.csv')),float_precision='round_trip')[['asset','date','cat','xgb']]
current=pd.read_csv(P/'panel.csv',float_precision='round_trip').dropna(subset=['fit_end']).merge(old,on=['date','asset'],validate='one_to_one')
assert len(current)==2890
diffs=[]
with tempfile.TemporaryDirectory() as tmp:
    for (coin,cut),g in current.groupby(['asset','fit_end']):
        for m,suffix,model in [('cat','cbm',CatBoostRegressor(thread_count=1)),('xgb','json',XGBRegressor(n_jobs=1))]:
            f=Path(tmp)/('model.'+suffix)
            f.write_bytes(src.read(f'weights/full-{cut}-{coin}-W1-{m}.{suffix}'))
            model.load_model(str(f))
            a=g[W1].to_numpy(float)
            pred=model.predict(a) if m=='xgb' else model.predict(a,thread_count=1)
            err=np.abs(pred-g[m].values)
            diffs.append(dict(asset=coin,fit_end=cut,model=m,n=len(g),max_abs_error=err.max(),mismatches=(err>1.e-7).sum()))
d=pd.DataFrame(diffs)
print(d.groupby('model').agg(dict(n='sum',max_abs_error='max',mismatches='sum')))
print(d[d.mismatches>0].head(10))
d.to_csv(P/'old_w1_checks.csv',index=False)

