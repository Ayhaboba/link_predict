"""Paired out-of-period scoring, across assets and dates. No trading logic."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from prepare import P,TASKS
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score,average_precision_score
import pandas as pd
import numpy as np
O=P/'out'
MODELS=['history','rolling20','stat','linear','cat','xgb','cat10','xgb10']
WINDOWS=['all','2023','2024','2025','2026','early','late']
ASSETS=['BNB','DOGE']
def date_mask(d,period):
    if period=='all':return np.ones(len(d),dtype=bool)
    if period=='early':return (d>='2026-01-01')&(d<='2026-05-31')
    if period=='late':return d>='2026-06-06'
    return d.year==int(period)
def get_panel():
    p=pd.read_csv(O/'predictions.csv',float_precision='round_trip')
    dates=pd.DatetimeIndex(sorted(p.date.unique()))
    ref=pd.date_range('2023-01-01','2026-12-20').difference(pd.date_range('2026-06-01','2026-06-05'))
    assert dates.equals(ref)
    assert (p.fit_end<=p.features_through).all()
    assert len(p)==len(dates)*2*len(TASKS) and not p.duplicated(['date','asset','task']).any()
    assert np.isfinite(p[MODELS+['actual']]).all().all()
    a=p.set_index(['date','asset','task']).sort_index()
    def cube(name):
        return np.stack([a[name].xs(k,level='task').unstack('asset')[ASSETS].to_numpy() for k in TASKS],axis=-1)
    y=cube('actual')
    assert np.all(y[:,:,1]==y[:,:,3]+y[:,:,4]) and np.all(y[:,:,0]>=y[:,:,1])
    return dates,y,{m:cube(m) for m in MODELS}
def rho(x,y):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:return np.nan
    return np.corrcoef(rankdata(x),rankdata(y))[0,1]
def rankstats(x,y,k):
    if k=='size':return [rho(x,y),np.nan]
    if np.ptp(y)==0:return [np.nan,np.nan]
    return [roc_auc_score(y,x),average_precision_score(y,x)]
def describe(dates,y,f):
    rows=[];cal=[];groups=[]
    for period in WINDOWS:
        flag=date_mask(dates,period)
        for t,k in enumerate(TASKS):
            for m in MODELS:
                ranks=[]
                for name,j in [('BNB',[0]),('DOGE',[1]),('both',[0,1])]:
                    p=f[m][flag,:,t][:,j].reshape(-1);z=y[flag,:,t][:,j].reshape(-1)
                    if len(j)==1:
                        roc,ap=rankstats(p,z,k);ranks.append((roc,ap))
                    else:
                        roc,ap=np.mean(ranks,axis=0)
                    e=p-z;v=(z-z.mean())**2; mse=np.mean(e**2)
                    row=dict(period=period,asset=name,task=k,model=m,n=len(z),n_days=int(flag.sum()),events=z.sum() if k!='size' else np.nan,
                       actual=z.mean(),forecast=p.mean(),bias=e.mean(),mse=mse,rmse=np.sqrt(mse),mae=abs(e).mean(),
                       auc=roc if k!='size' else np.nan,average_precision=ap,rho=roc if k=='size' else np.nan)
                    if k!='size':
                        clipped=p.clip(1e-6,1-1e-6)
                        row['logloss']=-(z*np.log(clipped)+(1-z)*np.log(1-clipped)).mean()
                    rows.append(row)
                    if period=='all' and name!='both':
                        if k!='size':
                            bins=[0,.025,.05,.1,.15,.2,.3,.4,.5,.75,1.00001]
                            for lo,hi in zip(bins,bins[1:]):
                                mask=(p>=lo)&(p<hi)
                                if mask.any():
                                    cal.append(dict(asset=name,task=k,model=m,lo=lo,hi=min(hi,1),n=mask.sum(),
                                        expected=p[mask].mean(),observed=z[mask].mean(),events=z[mask].sum()))
                        group=np.floor((rankdata(p)-.5)*5/len(p)).astype(int)
                        for g in range(5):
                            mask=group==g
                            if mask.any():
                                groups.append(dict(asset=name,task=k,model=m,group=g+1,n=mask.sum(),forecast=p[mask].mean(),
                                    actual=z[mask].mean(),events=z[mask].sum() if k!='size' else np.nan))
    tab=pd.DataFrame(rows)
    for base in ['stat','linear','history','rolling20']:
        col=tab[tab.model==base].set_index(['period','asset','task']).mse
        den=col.reindex(pd.MultiIndex.from_frame(tab[['period','asset','task']])).to_numpy()
        tab['skill_vs_'+base]=100*(1-tab.mse/den)
    for name,obj in [('metrics',tab),('quintiles',pd.DataFrame(groups)),('calibration',pd.DataFrame(cal))]:
        obj.to_csv(O/(name+'.csv'),index=False,float_format='%.12g')
    print(tab.query("period=='all' and asset=='both'").pivot(index='task',columns='model',values='mse').round(6).to_string())
    return tab
def bootstrap(dates,block,nboot,seed):
    # Circular blocks within each continuous time segment, with the same indices for both coins.
    rng=np.random.default_rng(seed)
    n=len(dates)
    w=np.zeros((nboot,n),np.int16)
    bounds=np.r_[0,np.flatnonzero(np.diff(dates.values.astype('datetime64[D]').astype(int))>1)+1,n]
    for lo,hi in zip(bounds,bounds[1:]):
        span=hi-lo
        draws=rng.integers(span,size=(nboot,(span+block-1)//block,1))
        sampled=((draws+np.arange(block))%span).reshape(nboot,-1)[:,:span]
        np.add.at(w,(np.arange(nboot)[:,None],sampled+lo),1)
    assert np.all(w.sum(1)==n)
    return w.astype(float)/n
def intervals(dates,y,f):
    # Compute mean loss per day before sampling. The target vector is ordered as in TASKS.
    errors=np.stack([((f[m]-y)**2).mean(axis=1) for m in MODELS],axis=1)
    rows=[]
    for window,block,B in [('all',14,8000),('all',7,3000),('all',28,3000),('early',14,3000),('late',14,3000),('2026',14,3000)]:
        pick=date_mask(dates,window);e=errors[pick]
        w=bootstrap(dates[pick],block,B,233211+block)
        means=(w@e.reshape(len(e),-1)).reshape(B,len(MODELS),len(TASKS))
        del w
        obs=e.mean(axis=0)
        def score(m,base):
            a=MODELS.index(m);b=MODELS.index(base)
            ratio=np.divide(means[:,a,:],means[:,b,:],out=np.full_like(means[:,a,:],np.nan),where=means[:,b,:]>0)
            return 100*(1-obs[a]/obs[b]),100*(1-ratio)
        both=['cat','xgb']
        main=[score(m,'stat') for m in both]
        obs10=np.concatenate([a for a,_ in main]);boot10=np.hstack([b for _,b in main])
        assert np.isfinite(boot10).all()
        dev=boot10.std(axis=0,ddof=1)
        maxdist=np.max(np.abs(boot10-obs10)/dev,axis=1)
        crit=np.quantile(maxdist,.95)
        for m,base in [(m,b) for m in ('cat','xgb','cat10','xgb10') for b in ('stat','history','rolling20','linear')]+[
                    ('cat','xgb'),('cat','cat10'),('xgb','xgb10'),('stat','history'),('stat','rolling20'),('linear','stat')]:
            point,sim=score(m,base)
            for i,k in enumerate(TASKS):
                samples=sim[np.isfinite(sim[:,i]),i];se=samples.std(ddof=1)
                assert len(samples)>.95*B
                lo,hi=np.quantile(samples,[.025,.975])
                r=dict(period=window,block=block,draws=B,valid=len(samples),model=m,base=base,task=k,skill_pct=point[i],lo=lo,hi=hi)
                if base=='stat' and m in both and window=='all':
                    r.update(joint_low=point[i]-se*crit,joint_high=point[i]+se*crit,
                          p_joint=(1+(maxdist>=abs(point[i])/se).sum())/(1+B))
                rows.append(r)
    table=pd.DataFrame(rows)
    table.to_csv(O/'intervals.csv',index=False,float_format='%.12g')
    print(table.query("period=='all' and block==14 and base=='stat' and model in ['cat','xgb']")[['model','task','skill_pct','lo','hi','joint_low','joint_high','p_joint']].round(4).to_string(index=False))
def conditional(dates,y,f):
    rows=[];checks=[]
    for name,j in [('BNB',[0]),('DOGE',[1]),('both',[0,1])]:
        mask=y[:,j,1].astype(bool)
        z=y[:,j,4][mask]
        for m in MODELS:
            down=f[m][:,j,3];up=f[m][:,j,4];tot=down+up
            p=np.divide(up,tot,out=np.full_like(tot,.5),where=tot>0)[mask]
            rows.append(dict(asset=name,model=m,n=len(z),up_count=z.sum(),actual=z.mean(),forecast=p.mean(),
                accuracy=np.mean(((p-.5)*(z-.5)>0)+.5*(p==.5)),brier=np.mean((p-z)**2),
                brier_half=.25,always_up_accuracy=z.mean(),ties=(p==.5).sum()))
            checks.append(dict(asset=name,model=m,n=mask.size,overlap_5_gt_3=(f[m][:,j,1]>f[m][:,j,0]+1e-12).sum(),
                mismatch_mean_abs=np.abs(tot-f[m][:,j,1]).mean(),total_over_one=(tot>1).sum()))
    pd.DataFrame(rows).to_csv(O/'side_given_large.csv',index=False,float_format='%.12g')
    pd.DataFrame(checks).to_csv(O/'coherence.csv',index=False,float_format='%.12g')
if __name__=='__main__':
    d,y,f=get_panel()
    describe(d,y,f);conditional(d,y,f);intervals(d,y,f)
