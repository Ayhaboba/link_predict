"""Paired daily signal audit. Run in the directory containing panel.csv."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

P=Path(__file__).resolve().parent
O=P/'out'
O.mkdir(exist_ok=True)
data=pd.read_csv(P/'panel.csv',float_precision='round_trip')
dates=pd.DatetimeIndex(sorted(data.date.unique()))
assert len(dates)==1445 and len(data)==2890 and not data.duplicated(['asset','date']).any()
assert (pd.to_datetime(data.date)-pd.to_datetime(data.fit_end)).dt.days.min()>=2
assert (pd.to_datetime(data.date)-pd.to_datetime(data.features_through)).dt.days.min()>=2
def col(k):
    return data.pivot(index='date',columns='asset',values=k).sort_index()[['BNB','DOGE']].values
coins=['BNB','DOGE']
models=['cat','xgb']
Y=col('r')
V=col('abs20')
assert np.isfinite(Y).all() and np.isfinite(V).all()
def corr(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0:return np.nan
    return np.corrcoef(a,b)[0,1]
def rho(a,b):return corr(rankdata(a),rankdata(b))
def credit(a,y):
    return ((a*y)>0).astype(float)+.5*(a==0)
def bac(a,y):
    h=credit(a,y)
    return .5*(np.mean(h[y>0])+np.mean(h[y<0]))
def stats(x,y):
    ok=y!=0
    return dict(n=len(x),n_sign=int(ok.sum()),n_up=int((y>0).sum()),pred_up=np.mean(x>0),actual_up=np.mean(y[ok]>0),
      ties=int((x[ok]==0).sum()),hit=np.mean(credit(x[ok],y[ok])),balanced=bac(x,y),rho=rho(x,y),pearson=corr(x,y),
      mae_bp=np.abs(x-y).mean()*10000,zero_mae_bp=np.abs(y).mean()*10000,
      rmse_bp=np.mean((x-y)**2)**.5*10000,zero_rmse_bp=np.mean(y**2)**.5*10000,
      size_rho=rho(abs(x),abs(y)),avg_abs_pred_bp=np.mean(abs(x))*10000)
def subset(label):
    if label=='all':return np.ones(len(dates),bool)
    if label=='early':return (dates.year==2026)&(dates.month<6)
    if label=='late':return dates>='2026-06-06'
    if label=='older':return dates.year<2026
    if len(label)==4:return dates.year==int(label)
    return dates.strftime('%Y-%m')==label
spans=['all','older','2023','2024','2025','2026','early','late']
def summarize():
    res=[];qres=[];sizes=[];monthly=[]
    for family,key in [('W1',''),('W1_dec','dec_'),('FR','fr_'),('dispatcher','dispatch_'),
                       ('long','long_'),('unit','UNIT_'),('H18','h18_g_')]:
        for m in models:
            x=col(key+m)
            spans_here=spans+(list(dates.strftime('%Y-%m').unique()) if family=='W1' else [])
            for window in spans_here:
                ix=subset(window)&np.isfinite(x).all(axis=1)
                if not ix.any():continue
                meta=dict(series=family,model=m,window=window,first=str(dates[ix].min().date()),last=str(dates[ix].max().date()))
                y=Y[ix];a=x[ix]
                for j,coin in enumerate(coins+['DOGE-BNB']):
                    s=a[:,j] if j<2 else a[:,1]-a[:,0]
                    t=y[:,j] if j<2 else y[:,1]-y[:,0]
                    row=dict(**meta,asset=coin,**stats(s,t))
                    if window not in spans:
                        monthly.append(row)
                        continue
                    res.append(row)
                    if family=='W1' and window in ['all','older','2026'] and j<2:
                        for k,fx in [('level',s),('magnitude',abs(s)),('abs20',V[ix,j])]:
                            if k=='abs20' and m=='xgb':continue
                            bin_id=np.minimum(4,np.floor((rankdata(fx)-.5)*5/len(fx))).astype(int)
                            for group in range(5):
                                mask=bin_id==group
                                if not mask.any():continue
                                qres.append(dict(window=window,model=m if k!='abs20' else 'abs20',asset=coin,sort=k,
                                  group=group+1,n=mask.sum(),forecast_bp=fx[mask].mean()*10000,actual_bp=t[mask].mean()*10000,
                                  actual_abs_bp=abs(t[mask]).mean()*10000,median_abs_bp=np.median(abs(t[mask]))*10000,
                                  fraction_up=(t[mask]>0).mean(),
                                  n_sign=int((t[mask]!=0).sum()),
                                  correct_sign=(int((s[mask]*t[mask]>0).sum()) if k!='abs20' else np.nan),
                                  hit=(credit(s[mask],t[mask])[t[mask]!=0].mean() if k!='abs20' else np.nan)))
    for window in spans:
        ix=subset(window)
        for key in ['abs20','cat','xgb','h18_abs_cat','h18_abs_xgb']:
            x=abs(col(key))
            if not np.isfinite(x[ix]).all():continue
            for j,coin in enumerate(coins):
                fx=x[ix,j]; fy=abs(Y[ix,j]); rec=dict(window=window,model=key,asset=coin,n=len(fx),rho=rho(fx,fy),
                   actual_bp=fy.mean()*10000,forecast_bp=fx.mean()*10000,mae_bp=abs(fx-fy).mean()*10000,
                   rmse_bp=np.sqrt(np.mean((fx-fy)**2))*10000)
                if key.startswith('h18'):
                    pr=col(key.replace('abs','p'))[ix,j]
                    t=(Y[ix,j]>0).astype(float)
                    rec.update(brier=np.mean((pr-t)**2),brier_half=.25,brier_previous20=np.mean((col('prev20')[ix,j]-t)**2),
                               prob_direction_accuracy=np.mean((pr>.5)==(t>0)))
                sizes.append(rec)
    for name,obj in [('metrics',res),('monthly',monthly),('quintiles',qres),('magnitude',sizes)]:
        pd.DataFrame(obj).to_csv(O/(name+'.csv'),index=False,float_format='%.10g')

# Each bootstrap draw uses one vector of integer weights on dates, reused across both assets.
def weights(days,block,nboot,seed):
    rng=np.random.default_rng(seed)
    n=len(days)
    starts=np.r_[0,np.flatnonzero(np.diff(days.values.astype('datetime64[D]').astype(int))>1)+1,n]
    w=np.zeros((nboot+1,n),np.int16)
    w[0]=1
    for start,end in zip(starts[:-1],starts[1:]):
        length=end-start
        u=rng.integers(length,size=(nboot,(length+block-1)//block,1))
        sampled=((u+np.arange(block))%length).reshape(nboot,-1)[:,:length]
        np.add.at(w,(np.arange(1,nboot+1)[:,None],sampled+start),1)
    assert np.all(w.sum(1)==n)
    return w

class Rank:
    """Midranks of the actual resample, including any repeated scores and dates."""
    def __init__(self,x):
        self.code=np.unique(x,return_inverse=True)[1]
        self.k=self.code.max()+1
    def __call__(self,w):
        t=len(w)
        j=self.code+np.arange(t)[:,None]*self.k
        f=np.bincount(j.ravel(),weights=w.ravel(),minlength=t*self.k).reshape(t,self.k)
        mid=f.cumsum(1)-.5*f-.5*w.shape[1]
        return mid[:,self.code]
def dot(w,a,b):
    return np.einsum('ij,ij,ij->i',w,a,b)
def rc(w,a,b):
    den=np.sqrt(dot(w,a,a)*dot(w,b,b))
    return np.divide(dot(w,a,b),den,out=np.full(len(w),np.nan),where=den>0)
def mean_by(w,x):
    return (w@np.asarray(x,float))/w.shape[1]
def summarize_dist(records,meta,dist,main_keys=()):
    if main_keys:
        z=np.stack([dist[k] for k in main_keys],axis=1)
        scale=z[1:].std(axis=0,ddof=1)
        mx=np.max(abs((z[1:]-z[0])/scale),axis=1)
        critical=np.quantile(mx,.95)
    for name,a in dist.items():
        value=a[0];sim=a[1:]
        lo,hi=np.nanquantile(sim,[.025,.975])
        row=dict(**meta,metric=name,estimate=value,lo=lo,hi=hi,valid=int(np.isfinite(sim).sum()))
        if name in main_keys:
            null=.5 if name.endswith('_balanced') else 0
            se=sim.std(ddof=1)
            row.update(joint_low=value-critical*se,joint_high=value+critical*se,
              p_joint=(1+(mx>=abs((value-null)/se)).sum())/len(a))
        records.append(row)

def boot(mask,block,nboot,series,window,seed,records):
    d=dates[mask];w0=weights(d,block,nboot,seed)
    y=Y[mask];v=V[mask]
    mat=dict(y=y,v=v,**{m:col(series+m)[mask] for m in models})
    ranks={}
    for name,a in mat.items():
        for i in [0,1]:
            ranks[name,i]=Rank(a[:,i])
            ranks[name+'abs',i]=Rank(abs(a[:,i]))
        ranks[name,2]=Rank(a[:,1]-a[:,0])
    out={}
    def add(key,vals):
        out.setdefault(key,[]).append(vals)
    for start in range(0,nboot+1,160):
        w=w0[start:start+160].astype(float)
        rr={k:v(w) for k,v in ranks.items() if k[0] not in ('vabs',)}
        vr=np.mean([rc(w,rr['v',i],rr['yabs',i]) for i in [0,1]],axis=0)
        add('abs20_rho',vr)
        for m in models:
            x=mat[m]
            rr_return=[];rr_size=[];acc=[];ba=[]
            for j,c in enumerate(coins):
                a=x[:,j];t=y[:,j]
                rr_return.append(rc(w,rr[m,j],rr['y',j]))
                rr_size.append(rc(w,rr[m+'abs',j],rr['yabs',j]))
                hits=credit(a,t)
                acc.append((w@(hits*(t!=0)))/(w@(t!=0)))
                ba.append(.5*((w@(hits*(t>0)))/(w@(t>0))+(w@(hits*(t<0)))/(w@(t<0))))
                add(m+'_'+c+'_rho',rr_return[-1]);add(m+'_'+c+'_size',rr_size[-1])
            add(m+'_rho',np.mean(rr_return,axis=0))
            add(m+'_size',np.mean(rr_size,axis=0))
            add(m+'_size_minus_abs20',np.mean(rr_size,axis=0)-vr)
            add(m+'_hit',np.mean(acc,axis=0))
            add(m+'_balanced',np.mean(ba,axis=0))
            add(m+'_relative',rc(w,rr[m,2],rr['y',2]))
            diff=y[:,1]-y[:,0];gap=x[:,1]-x[:,0]
            add(m+'_relative_hit',(w@(credit(gap,diff)*(diff!=0)))/(w@(diff!=0)))
            add(m+'_relative_hit_minus_BNB',mean_by(w,credit(gap,diff)-(diff<0)))
            add(m+'_relative_balance',.5*((w@(credit(gap,diff)*(diff>0)))/(w@(diff>0))+(w@(credit(gap,diff)*(diff<0)))/(w@(diff<0))))
            add(m+'_mae_diff_bp',mean_by(w,(abs(y-x)-abs(y)).mean(1)*10000))
    dist={k:np.concatenate(s) for k,s in out.items()}
    for m in models:
        x=mat[m]
        assert abs(dist[m+'_rho'][0]-np.mean([rho(y[:,i],x[:,i]) for i in [0,1]]))<1e-10
        idx=np.repeat(np.arange(len(y)),w0[1])
        assert abs(rho(x[idx,0],y[idx,0])-dist[m+'_BNB_rho'][1])<1e-10
    for metric in ['rho','balanced','size','relative','mae_diff_bp']:
        dist['Cat_minus_XGB_'+metric]=dist['cat_'+metric]-dist['xgb_'+metric]
    keys=[m+'_'+k for m in models for k in ['rho','balanced','size','relative']] if (window=='all' and series=='') else []
    summarize_dist(records,dict(series=series or 'W1',window=window,n=len(d),block=block,draws=nboot),dist,keys)
    print(window,series or 'W1',block,nboot,flush=True)


def boot_all():
    out=[]
    for b,n in [(14,8000),(7,3000),(28,3000)]:
        boot(subset('all'),b,n,'','all',20261223+b,out)
    for window in ('early','late','2026','older'):
        boot(subset(window),14,3000,'',window,20261223,out)
    for family in ['dispatch_','dec_','UNIT_']:
        for window in ['2026','early','late']:
            boot(subset(window),14,3000,family,window,20261223,out)
    boot(np.isfinite(col('dispatch_cat')).all(1),14,3000,'dispatch_','available',20261223,out)
    pd.DataFrame(out).to_csv(O/'intervals.csv',index=False,float_format='%.10g')

if __name__=='__main__':
    summarize()
    boot_all()

