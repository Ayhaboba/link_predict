"""Fifteen expanding-window fits, trained separately for each asset and endpoint."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import P, TASKS,SHORT,W1,FULL
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier,CatBoostRegressor
from xgboost import XGBClassifier,XGBRegressor
O=P/'out';O.mkdir(exist_ok=True)
MODELS=['history','rolling20','stat','linear','cat','xgb','cat10','xgb10']
def lin(a,b,y,reg,log):
    transform=lambda x:np.log1p(x) if log else x
    ss=StandardScaler().fit(transform(a))
    model=Ridge(alpha=10.,solver='svd') if reg else LogisticRegression(C=.1,max_iter=2000,tol=1.e-9,solver='lbfgs')
    model.fit(ss.transform(transform(a)),y)
    vx=ss.transform(transform(b))
    if reg:out=np.maximum(0,model.predict(vx))
    else:out=model.predict_proba(vx)[:,1]
    return out,dict(coef=model.coef_.ravel().tolist(),bias=float(np.ravel(model.intercept_)[0]),
            center=ss.mean_.tolist(),scale=ss.scale_.tolist(),log1p=log)
def booster(k,reg):
    if k.startswith('cat'):
        args=dict(iterations=100,depth=2,learning_rate=.03,l2_leaf_reg=10,loss_function='RMSE' if reg else 'Logloss',
             thread_count=1,random_seed=0,random_strength=0.,bootstrap_type='No',boosting_type='Plain',
             verbose=False,allow_writing_files=False,task_type='CPU',boost_from_average=True)
        return CatBoostRegressor(**args) if reg else CatBoostClassifier(**args)
    args=dict(n_estimators=100,max_depth=2,learning_rate=.03,min_child_weight=40 if reg else 3,reg_lambda=10,
        subsample=1.,colsample_bytree=1.,n_jobs=1,random_state=0,objective='reg:squarederror' if reg else 'binary:logistic',
        tree_method='hist')
    return XGBRegressor(**args) if reg else XGBClassifier(**args)
def model_prediction(model,x,reg):
    return np.maximum(0,model.predict(x).astype(float)) if reg else model.predict_proba(x)[:,1].astype(float)
def run():
    assert hashlib.sha256((P/'panel.csv').read_bytes()).hexdigest()==json.loads((P/'source_check.json').read_text())['panel_sha256']
    data=pd.read_csv(P/'panel.csv',float_precision='round_trip')
    used=data[data.fit_end.notna()]
    assert not used.duplicated(['asset','date']).any() and len(used)==2890 and used.date.nunique()==1445
    assert (used.fit_end<=used.features_through).all()
    assert (pd.to_datetime(data.date)-pd.to_datetime(data.features_through)).dt.days.eq(2).all()
    assert np.isfinite(data[TASKS+FULL]).all().all()
    assert (data.move3>=data.move5).all() and (data.down5+data.up5==data.move5).all()
    for c in ['BNB','DOGE']:
        rows=data.query("asset==@c").sort_values('date')
        assert pd.to_datetime(rows.date).diff().dropna().dt.days.eq(1).all()
        for k in TASKS:
            v='abs20' if k=='size' else 'hist_'+k
            np.testing.assert_allclose(rows[k].shift(2).rolling(20).mean().iloc[21:],rows[v].iloc[21:],atol=1.e-11,rtol=0.)
    out=[];log=[];params={};imp=[]
    M=P/'models';M.mkdir(exist_ok=True)
    t0=time.monotonic()
    for cut,part in used.groupby('fit_end',sort=True):
        for coin,test in part.groupby('asset',sort=True):
            train=data[(data.asset==coin)&(data.date<=cut)]
            assert set(train.date).isdisjoint(test.date) and train.date.max()==cut and test.features_through.min()>=cut
            assert len(train)>=500 and len(test)>0
            for k in TASKS:
                reg=k=='size'
                y=train[k].to_numpy()
                if not reg:assert len(np.unique(y))==2
                outrow=test[['date','asset','fit_end','features_through','return_pct']].copy()
                outrow['task']=k;outrow['actual']=test[k]
                outrow['history']=y.mean()
                outrow['rolling20']=test['abs20' if reg else 'hist_'+k]
                rec=dict(asset=coin,task=k,train_start=train.date.min(),fit_end=cut,n_train=len(train),test_start=test.date.min(),
                    test_end=test.date.max(),n_test=len(test),n_train_event=int(y.sum()) if not reg else None,
                    n_test_event=int(test[k].sum()) if not reg else None)
                for name,features in [('stat',SHORT),('linear',FULL)]:
                    a=train[features].to_numpy(float);b=test[features].to_numpy(float)
                    output,param=lin(a,b,y,reg,name=='stat' and not reg)
                    outrow[name]=output
                    params['-'.join((cut,coin,k,name))]=param
                for name in ['cat','xgb','cat10','xgb10']:
                    features=W1 if name.endswith('10') else FULL
                    a=train[features].to_numpy(float)
                    b=test[features].to_numpy(float)
                    model=booster(name,reg)
                    model.fit(a,y)
                    pred=model_prediction(model,b,reg)
                    if cut=='2026-05-31':
                        suffix='.cbm' if name.startswith('cat') else '.ubj'
                        fn=M/('-'.join([cut,coin,k,name])+suffix)
                        model.save_model(str(fn))
                        reloaded=booster(name,reg)
                        reloaded.load_model(str(fn))
                        np.testing.assert_allclose(pred,model_prediction(reloaded,b,reg),atol=1e-10,rtol=0.)
                    outrow[name]=pred
                    rec[name+'_unique']=len(np.unique(pred))
                assert np.isfinite(outrow[MODELS]).all().all() and outrow[MODELS].min().min()>=0
                if not reg:assert outrow[MODELS].max().max()<=1
                log.append(rec);out.append(outrow)
        print(cut,len(log)*4,'tree ensembles',round(time.monotonic()-t0,1),'sec',flush=True)
    pred=pd.concat(out).sort_values(['date','asset','task'])
    assert len(pred)==14450 and not pred.duplicated(['date','asset','task']).any()
    assert len(log)==150
    pd.DataFrame(log).to_csv(O/'folds.csv',index=False)
    pred.to_csv(O/'predictions.csv',index=False,float_format='%.17g')
    (O/'linear_parameters.json').write_text(json.dumps(params,sort_keys=True,indent=1))
if __name__=='__main__':run()
