"""Paired scoring on common dates and feature diagnostics."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from prepare import P,FULL
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.special import expit
from train import GROUPS
O=P/'out'
MODELS=['logit','cat','xgb']
PRIMARY=['DOGE','BNB']
def weights(days, length=14, count=8000):
    rng=np.random.default_rng(20261223)
    n=len(days)
    w=np.zeros((count+1,n),np.int16)
    w[0]=1
    split=np.r_[0,np.flatnonzero(np.diff(days.values.astype('datetime64[D]').astype(int))>1)+1,n]
    for left,right in zip(split,split[1:]):
        span=right-left
        starts=rng.integers(span,size=(count,(span+length-1)//length,1))
        cols=((starts+np.arange(length))%span).reshape(count,-1)[:,:span]
        np.add.at(w,(np.arange(1,count+1)[:,None],cols+left),1)
    assert np.all(w.sum(1)==n)
    return w.astype(float)

def summarize(panel):
    records=[]
    for (task,coin),g in panel.groupby(['task','asset']):
        for window,sub in [('all',g),*list(g.groupby(g.date.str[:4]))]:
            h=sub.dropna(subset=['y'])
            y=h.y.to_numpy()
            for model in ['base','history',*MODELS]:
                p=h[model].to_numpy()
                hit=(np.sign(p-.5)*np.sign(y-.5)+1)/2.
                auc=roc_auc_score(y,p) if np.ptp(y)>0 else np.nan
                loss=((p-y)**2).mean()
                base=((h.base-y)**2).mean()
                prior=((h.history-y)**2).mean()
                records.append(dict(window=window,task=task,asset=coin,model=model,n=len(y),events=y.sum(),prob=p.mean(),rate=y.mean(),
                    auc=auc,brier=loss,hit=hit.mean(),balanced=(hit[y==0].mean()+hit[y==1].mean())/2 if np.ptp(y)>0 else np.nan,
                    skill=100*(1-loss/base),vs_history=100*(1-loss/prior)))
    tab=pd.DataFrame(records)
    tab.to_csv(O/'scores.csv',index=False,float_format='%.10g')
    for task in ('up','move5'):
        show=tab[(tab.task==task)&(tab.window=='all')]
        print(task, 'skill, AUC')
        print(show.pivot(index='asset',columns='model',values=['skill','auc']).round(4).to_string())
        print(show.groupby('model')[['skill','vs_history','brier','balanced','hit','auc']].mean().round(5))

def paired(panel):
    dates=pd.DatetimeIndex(sorted(panel.date.unique()))
    assert dates.equals(pd.date_range('2023-01-01','2026-12-20').difference(pd.date_range('2026-06-01','2026-06-05')))
    w=weights(dates)
    rows=[]
    for task,part in panel.groupby('task'):
        table=part.pivot(index='date',columns='asset',values='y')
        names=table.columns.to_numpy()
        primary=np.isin(names,PRIMARY)
        y=table.to_numpy()
        valid=w@np.isfinite(y).astype(float)
        assert np.all(valid>0)
        def loss(name):
            p=part.pivot(index='date',columns='asset',values=name).to_numpy()
            return (w@np.nan_to_num((p-y)**2,nan=0.))/valid
        base=loss('base')
        hist=loss('history')
        for model in MODELS+['base']:
            err=loss(model)
            for ref,den in [('base',base),('history',hist)]:
                if model==ref:continue
                skill=100*(1-err/den)
                scores={'ten':skill.mean(axis=1),'original':skill[:,primary].mean(axis=1),
                        'others':skill[:,~primary].mean(axis=1)}
                scores['gap']=scores['original']-scores['others']
                for which,values in scores.items():
                    lo,hi=np.quantile(values[1:],[.025,.975])
                    rows.append(dict(task=task,model=model,reference=ref,scope=which,
                                     skill=values[0],lo=lo,hi=hi,values=values))
    for which in ('ten','gap'):
        sub=[r for r in rows if r['scope']==which and r['reference']=='base']
        assert len(sub)==6
        sims=np.stack([r['values'] for r in sub],axis=1)
        se=sims[1:].std(axis=0,ddof=1)
        q=np.quantile((abs(sims[1:]-sims[0])/se).max(axis=1),.95)
        for i,r in enumerate(sub):
            r.update(joint_low=r['skill']-q*se[i],joint_high=r['skill']+q*se[i])
    ci=pd.DataFrame(rows).drop(columns=['values'])
    ci.to_csv(O/'paired.csv',index=False,float_format='%.10g')
    print(ci.query("reference=='base'")[['task','model','scope','skill','joint_low','joint_high']].round(4).to_string(index=False))

def attribution(panel):
    x=pd.read_csv(O/'explanations.csv.gz')
    np.testing.assert_allclose(expit(x[FULL+['intercept']].sum(axis=1)),x.probability,atol=2.1e-6,rtol=0.)
    tables=[]
    for (k,c,m),sub in x.groupby(['task','asset','model']):
        current=panel[(panel.task==k)&(panel.asset==c)].dropna(subset=['y'])
        expl=sub.set_index('date').loc[current.date]
        np.testing.assert_allclose(expl.probability,current[m],atol=1.e-10)
        for group,columns in GROUPS.items():
            contribution=expl[columns].sum(axis=1)
            assert current[m+'_without_'+group].notna().all()
            loss=(current[m]-current.y)**2
            removed=(current[m+'_without_'+group]-current.y)**2
            record=dict(task=k,asset=c,model=m,group=group,mean_abs_logit=contribution.abs().mean(),
                  drop_loss_pct=100*(removed.mean()/loss.mean()-1),pct_days_changed=100*(abs(current[m+'_without_'+group]-current[m])>1.e-6).mean())
            for yr in ['2023','2024','2025','2026']:
                yr_mask=current.date.str.startswith(yr)
                record['drop_'+yr]=100*(removed[yr_mask].mean()/loss[yr_mask].mean()-1)
            tables.append(record)
    bygroup=pd.DataFrame(tables)
    bygroup.to_csv(O/'groups.csv',index=False,float_format='%.10g')
    feat=x.groupby(['task','asset','model'])[FULL].agg(lambda s:s.abs().mean())
    feat.to_csv(O/'drivers.csv',float_format='%.10g')
    print(bygroup.query("task=='move5'").sort_values(['asset','model','mean_abs_logit'],ascending=[True,True,False]).round(4).to_string(index=False))

if __name__=='__main__':
    data=pd.read_csv(O/'predictions.csv.gz')
    assert len(data)==28900 and data.date.nunique()==1445
    summarize(data)
    paired(data)
    attribution(data)
