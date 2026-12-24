"""Fifteen expanding-window fits, trained separately for each asset and endpoint."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from prepare import P, SHORT, FULL
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier,CatBoostRegressor
from xgboost import XGBClassifier,XGBRegressor
O=P/'out';O.mkdir(exist_ok=True)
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
