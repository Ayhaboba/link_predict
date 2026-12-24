"""Controlled comparison. Reuses functions from the five-target experiment."""
from fit import lin, booster, P, O, FULL, SHORT
import numpy as np
import pandas as pd
from catboost import Pool
from xgboost import DMatrix
from scipy.special import expit
import hashlib, json
from time import monotonic

GROUPS = {
    'activity':['sd7','sd30','abs1','abs7','abs20','hist_move3','hist_move5','hist_down5','hist_up5'],
    'direction':['sign1','sign30','ret1','trend3','trend7'],
    'turnover':['turn_ratio'],
    'bitcoin':['vs_btc7'],
    'weekday':['weekday']
}
assert sorted(sum(GROUPS.values(),[]))==sorted(FULL)

def predict(name, a, b, y, explain):
    if name=='logit':
        pred, coef = lin(a,b,y,False,False)
        if not explain:
            return pred,None
        arr = (b-np.array(coef['center']))/np.array(coef['scale'])*np.array(coef['coef'])
        values = np.column_stack((arr,np.full(len(b),coef['bias'])))
    else:
        fitted = booster(name,False).fit(a,y)
        pred = fitted.predict_proba(b)[:,1].astype(float)
        if not explain:
            return pred,None
        if name=='cat':
            values = fitted.get_feature_importance(Pool(b),type='ShapValues',thread_count=1)
        else:
            values = fitted.get_booster().predict(DMatrix(b,nthread=1),pred_contribs=True)
    np.testing.assert_allclose(expit(values.sum(axis=1)),pred,atol=2e-6,rtol=0.)
    return pred,values

def run():
    panel = P/'panel.csv.gz'
    assert hashlib.sha256(panel.read_bytes()).hexdigest()==json.loads((P/'sources.json').read_text())['sha256']
    data = pd.read_csv(panel,float_precision='round_trip')
    assert not data.duplicated(['date','asset']).any()
    assert np.isfinite(data[FULL]).all().all()
    assert (pd.to_datetime(data.date)-pd.to_datetime(data.features_through)).dt.days.eq(2).all()
    data['up'] = np.where(data.return_pct.eq(0),np.nan,(data.return_pct>0).astype(float))
    data['move5'] = data.move5.astype(float)
    frames, explanations = [],[]
    start = monotonic()
    for coin,g in data.groupby('asset'):
        detail = coin in ('DOGE','BNB')
        for cut,h in g.dropna(subset=['fit_end']).groupby('fit_end'):
            train = g[g.date<=cut]
            assert min(h.features_through)>=cut and train.date.min()=='2021-12-01'
            for task in ('up','move5'):
                t = train.dropna(subset=[task])
                y = t[task].to_numpy()
                assert np.unique(y).size==2
                rec = h[['date','asset','fit_end','return_pct']].reset_index(drop=True)
                rec['task'] = task
                rec['y'] = h[task].to_numpy()
                rec['history'] = y.mean()
                rec['n_fit'] = len(y)
                rec['n_events_fit'] = int(y.sum())
                rec['base'] = .5 if task=='up' else lin(t[SHORT].to_numpy(float),h[SHORT].to_numpy(float),y,False,True)[0]
                groups = {'all':[]} | (GROUPS if detail else {})
                for group,drop in groups.items():
                    use = [c for c in FULL if c not in drop]
                    a,b = t[use].to_numpy(float),h[use].to_numpy(float)
                    for model in ('logit','cat','xgb'):
                        explain = detail and group=='all'
                        prob,values = predict(model,a,b,y,explain)
                        rec[model if group=='all' else model+'_without_'+group] = prob
                        if explain:
                            frame = rec[['asset','date','task','fit_end']].copy()
                            frame['model'] = model
                            frame['probability'] = prob
                            frame[FULL+['intercept']] = values
                            explanations.append(frame)
                frames.append(rec)
        print(coin,round(monotonic()-start,1),flush=True)
    out = pd.concat(frames,ignore_index=True).sort_values(['date','asset','task'])
    assert len(out)==28900 and not out.duplicated(['date','asset','task']).any()
    assert np.isfinite(out[['history','base','logit','cat','xgb']]).all().all()
    out.to_csv(O/'predictions.csv.gz',index=False,float_format='%.15g',compression={'method':'gzip','mtime':0})
    contrib = pd.concat(explanations,ignore_index=True)
    assert len(contrib)==2*1445*2*3
    contrib.to_csv(O/'explanations.csv.gz',index=False,float_format='%.13g',compression={'method':'gzip','mtime':0})

if __name__=='__main__':
    run()
