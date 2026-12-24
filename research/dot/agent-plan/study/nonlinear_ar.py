"""Finite changes of a fitted, direct two-day forecast. Values in percentage points."""
from fit import booster, P, O
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import NearestNeighbors

def model(kind):
    if kind=='ridge':
        return make_pipeline(StandardScaler(),Ridge(alpha=10,solver='svd'))
    return booster(kind,True)

def run():
    data=pd.read_csv(P/'panel.csv.gz',float_precision='round_trip')
    all_rows=[]
    for coin in ['BNB','DOGE']:
        g=data[data.asset==coin].sort_values('date').copy()
        assert pd.to_datetime(g.date).diff().dropna().dt.days.eq(1).all()
        features=[]
        for lag in range(2,9):
            name='lag_'+str(lag)
            g[name]=g.return_pct.shift(lag)
            features.append(name)
        g=g.dropna(subset=features)
        np.testing.assert_allclose(g.lag_2,g.ret1*100,atol=1.e-10)
        for cut,h in g.dropna(subset=['fit_end']).groupby('fit_end'):
            train=g[g.date<=cut]
            assert train.date.max()==cut and min(h.features_through)>=cut
            a=train[features].to_numpy()
            y=train.return_pct.to_numpy()
            b=h[features].to_numpy()
            # Conditional support proxy, fitted only on past six-dimensional histories.
            scale=StandardScaler().fit(a[:,1:])
            neighbors=NearestNeighbors(n_neighbors=80).fit(scale.transform(a[:,1:]))
            ix=neighbors.kneighbors(scale.transform(b[:,1:]),return_distance=False)
            low,high=np.quantile(a[ix,0],[.05,.95],axis=1)
            use=(b[:,0]-1>=low)&(b[:,0]+1<=high)
            use_fixed=(low<=0)&(high>=1)
            for name in ('ridge','cat','xgb'):
                full=model(name).fit(a,y)
                reduced=model(name).fit(a[:,1:],y)
                def at(x):
                    grid=b.copy()
                    grid[:,0]=x
                    return full.predict(grid).astype(float)
                rows=h[['date','asset','fit_end','return_pct']+features].copy()
                rows['model']=name
                rows['support']=use
                rows['fixed_support']=use_fixed
                rows['low']=low
                rows['high']=high
                rows['pred']=at(b[:,0])
                rows['pred_without']=reduced.predict(b[:,1:]).astype(float)
                rows['plus']=at(b[:,0]+1)-rows.pred
                rows['minus']=at(b[:,0]-1)-rows.pred
                rows['fixed']=at(1)-at(0)
                if name=='ridge':
                    slope=full[-1].coef_[0]/full[0].scale_[0]
                    np.testing.assert_allclose(rows.plus,slope,atol=1.e-10)
                    np.testing.assert_allclose(rows.minus,-slope,atol=1.e-10)
                    np.testing.assert_allclose(rows.fixed,slope,atol=1.e-10)
                all_rows.append(rows)
    df=pd.concat(all_rows,ignore_index=True)
    assert len(df)==8670
    df.to_csv(O/'ar_days.csv.gz',float_format='%.13g',index=False,compression={'method':'gzip','mtime':0})
    result=[]
    for (coin,kind),g in df.groupby(['asset','model']):
        for cut,h in [('all',g),*list(g.groupby('fit_end'))]:
            loss=((h.pred-h.return_pct)**2).mean()
            loss_reduced=((h.pred_without-h.return_pct)**2).mean()
            z=(h.return_pct**2).mean()
            d=h[h.support]
            fixed=h[h.fixed_support].fixed
            rec=dict(asset=coin,model=kind,cut=cut,n=len(h),kept=len(d),n_fixed=len(fixed),
                     loss=loss,reduced=loss_reduced,vs_without=100*(1-loss/loss_reduced),vs_zero=100*(1-loss/z),
                     mean_plus=d.plus.mean(),mean_abs_plus=d.plus.abs().mean(),
                     median_plus=d.plus.median(),mean_minus=d.minus.mean(),
                     asymmetry=(d.plus+d.minus).abs().mean(),low_delta=d.plus.min(),high_delta=d.plus.max())
            for key,vals in [('plus',d.plus),('minus',d.minus),('fixed',fixed)]:
                rec[key+'_up']=int((vals>1e-8).sum())
                rec[key+'_flat']=int((abs(vals)<=1e-8).sum())
                rec[key+'_down']=int((vals< -1e-8).sum())
            result.append(rec)
    out=pd.DataFrame(result)
    out.to_csv(O/'ar_effects.csv',index=False,float_format='%.12g')
    print(out[out.cut.isin(['all','2026-05-31'])].round(5).to_string(index=False))
if __name__=='__main__':run()
