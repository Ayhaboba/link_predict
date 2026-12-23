"""Additional descriptive controls, separate from the eight primary tests."""
from analyze import *
def fold_checks():
    rows=[]
    for (coin,cut),g in data.groupby(['asset','fit_end']):
        for m in models:
            x=g[m].values; y=g.r.values
            counts=g[m].value_counts()
            rows.append(dict(asset=coin,model=m,fit_end=cut,start=g.date.min(),end=g.date.max(),n=len(x),
              unique=len(counts),most_common_pct=100*counts.iloc[0]/len(x),most_common_count=counts.iloc[0],
              mode_bp=counts.index[0]*10000,actual_min_bp=g[g[m]==counts.index[0]].r.min()*10000,
              actual_max_bp=g[g[m]==counts.index[0]].r.max()*10000,
              rho=rho(x,y),size_rho=rho(abs(x),abs(y)),size20_rho=rho(g.abs20.values,abs(y))))
    pd.DataFrame(rows).to_csv(O/'folds.csv',index=False)
    print('Within fold averages (number of days as weights):')
    for k,g in pd.DataFrame(rows).groupby(['asset','model']):
        print(k,np.average(g[['rho','size_rho','size20_rho']],axis=0,weights=g.n))
def estimate(variables,target,train,test):
    mat=np.column_stack([np.ones(len(target))]+variables)
    coeff=np.linalg.lstsq(mat[train],target[train],rcond=None)[0]
    return np.maximum(0,mat[test]@coeff)
def cv():
    # Exploratory. Same set of held-out observations and same last day for both regressions.
    meta=[]
    for coin,g in data.groupby('asset'):
        g=g.sort_values('date').copy()
        target=abs(g.r.values)
        for k in ['baseline','cat','xgb']:g['pred_'+k]=np.nan
        for cut,h in g[g.date>='2024'].groupby('fit_end'):
            train=(g.date<=cut).values
            test=(g.fit_end==cut).values
            assert train.sum()>=360 and (train&test).sum()==0
            assert (pd.Timestamp(g.date[test].min())-pd.Timestamp(cut)).days>=2
            for k in ['baseline','cat','xgb']:
                covariates=[g.abs20.values]+([] if k=='baseline' else [abs(g[k].values)])
                g.loc[test,'pred_'+k]=estimate(covariates,target,train,test)
        meta.append(g[g.date>='2024'][['date','asset','fit_end','r','abs20','pred_baseline','pred_cat','pred_xgb']])
    panel=pd.concat(meta).sort_values(['date','asset'])
    panel.to_csv(O/'magnitude_holdout.csv',index=False)
    def as_grid(col_name):
        return panel.pivot(index='date',columns='asset',values=col_name).values
    fy=abs(as_grid('r'));base=as_grid('pred_baseline')
    days=pd.DatetimeIndex(panel.date.unique())
    assert len(days)==1080 and np.isfinite(base).all()
    scores=[]
    for period,mask in [('2024-2026',days.year>=2024),('2024',days.year==2024),('2025',days.year==2025),('2026',days.year==2026)]:
        w=weights(days[mask],14,5000,224466).astype(float)
        for m in ('baseline',*models):
            f=as_grid('pred_'+m)[mask];tt=fy[mask]
            delta=mean_by(w,(abs(f-tt)-abs(base[mask]-tt)).mean(axis=1))*10000
            delta2=mean_by(w,((f-tt)**2-(base[mask]-tt)**2).mean(axis=1))*1e8
            ci=np.quantile(delta[1:],[.025,.975])
            ci2=np.quantile(delta2[1:],[.025,.975])
            scores.append(dict(window=period,model=m,n=mask.sum(),mae_bp=abs(f-tt).mean()*10000,
              rmse_bp=np.mean((f-tt)**2)**.5*10000,mae_diff_bp=delta[0],lo=ci[0],hi=ci[1],
              mse_diff_bp2=delta2[0],mse_lo=ci2[0],mse_hi=ci2[1]))
    pd.DataFrame(scores).to_csv(O/'magnitude_added_value.csv',index=False,float_format='%.10g')
    print(pd.DataFrame(scores).iloc[:3].to_string(index=False))
def controls():
    W=weights(dates,14,5000,123).astype(float)
    obs=[]
    for name in ['always_up','always_down','lag2','mean20','cat','xgb']:
        pred=np.ones_like(Y) if name=='always_up' else -np.ones_like(Y) if name=='always_down' else col(name)
        signacc=np.mean([(W@(credit(pred[:,i],Y[:,i])*(Y[:,i]!=0)))/(W@(Y[:,i]!=0)) for i in [0,1]],axis=0)
        obs.append(dict(series=name,hit=signacc[0],hit_lo=np.quantile(signacc[1:],.025),hit_hi=np.quantile(signacc[1:],.975),
            BNB_correct=int((pred[:,0]*Y[:,0]>0).sum()),DOGE_correct=int((pred[:,1]*Y[:,1]>0).sum()),
            pair_accuracy=(np.mean(credit(pred[:,1]-pred[:,0],Y[:,1]-Y[:,0])) if name not in ('always_up','always_down') else np.nan)))
    pd.DataFrame(obs).to_csv(O/'direction_baselines.csv',index=False)
    gap=Y[:,1]-Y[:,0]
    wins=(gap<0)
    print('Stronger coin, BNB:',wins.sum(), '/',len(gap))
    # H18 directly predicts p(up) and conditional sizes. Duplicated markets remain together.
    take=subset('2026');ys=Y[take]
    W=weights(dates[take],14,5000,312).astype(float)
    s={}
    for m in models:
        b=col('h18_p_'+m)[take]
        mag=col('h18_abs_'+m)[take]
        s[m+'_brier_diff']=mean_by(W,((b-(ys>0))**2-.25).mean(axis=1))
        s[m+'_size_mae_diff_bp']=mean_by(W,(abs(mag-abs(ys))-abs(V[take]-abs(ys))).mean(axis=1))*10000
    r=[]
    summarize_dist(r,dict(window='2026',n=len(ys),block=14,draws=5000),s)
    print(pd.DataFrame(r).to_string(index=False))
    pd.DataFrame(r).to_csv(O/'h18_check.csv',index=False)
if __name__=='__main__':
    fold_checks()
    cv()
    controls()

