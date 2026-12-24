"""Audit forecast rows and reproduce the main reported contrasts independently."""
from prepare import P,FULL
import pandas as pd
import numpy as np
from scipy.special import expit
from hashlib import sha256
import json

O=P/'out'
def run():
    assert sha256((P/'panel.csv.gz').read_bytes()).hexdigest()==json.loads((P/'sources.json').read_text())['sha256']
    panel=pd.read_csv(P/'panel.csv.gz')
    refs=panel.dropna(subset=['fit_end']).set_index(['date','asset'])
    assert len(refs)==14450 and refs.index.is_unique
    pred=pd.read_csv(O/'predictions.csv.gz')
    assert (pred.fit_end<=pred.date).all() and len(pred)==28900
    assert (pd.to_datetime(pred.date)-pd.to_datetime(pred.fit_end)).dt.days.min()>=2
    for task,frame in pred.groupby('task'):
        g=frame.set_index(['date','asset']).sort_index()
        assert g.index.equals(refs.sort_index().index)
        r=refs.loc[g.index,'return_pct']
        np.testing.assert_allclose(r,g.return_pct)
        target=(r>0).astype(float).where(r!=0) if task=='up' else (r.abs().round(10)>5).astype(float)
        np.testing.assert_allclose(g.y,target,equal_nan=True)
    # Two exactly 5% candles were checked from the source decimal strings.
    at_limit=panel.loc[panel.return_pct.abs().round(10)==5]
    assert set(zip(at_limit.asset,at_limit.date))=={('ADA','2026-01-15'),('XLM','2022-09-16')}
    assert at_limit.move5.eq(0).all()
    scores=pd.read_csv(O/'scores.csv').query("window=='all'")
    paired=pd.read_csv(O/'paired.csv')
    for row in paired.query("scope=='ten' and reference=='base'").itertuples():
        s=scores[(scores.model==row.model)&(scores.task==row.task)]
        assert len(s)==10
        assert abs(s.skill.mean()-row.skill)<1e-7
    rows=[]
    for asset,frame in pred.query("task=='up'").dropna(subset=['y']).groupby('asset'):
        for name in ['logit','cat','xgb']:
            z=frame[name]-.5
            agreement=400*(z*(2*frame.y-1)).mean()
            penalty=400*(z*z).mean()
            direct=100*(1-((frame[name]-frame.y)**2).mean()/.25)
            assert abs(agreement-penalty-direct)<1e-9
            rows.append(dict(asset=asset,model=name,n=len(z),mean_abs_shift_pp=100*z.abs().mean(),
                agreement=agreement,penalty=penalty,skill=direct))
    pd.DataFrame(rows).to_csv(O/'direction_components.csv',index=False,float_format='%.10g')
    e=pd.read_csv(O/'explanations.csv.gz')
    assert len(e)==17340 and not e.duplicated(['asset','date','task','model']).any()
    np.testing.assert_allclose(e.probability, expit(e[FULL+['intercept']].sum(axis=1)),atol=2.1e-6,rtol=0.)
    ar=pd.read_csv(O/'ar_days.csv.gz')
    assert len(ar)==8670
    x=ar[(ar.asset=='BNB')&(ar.fit_end=='2023-12-30')&ar.fixed_support]
    assert len(x)==273 and x[x.model=='ridge'].fixed.std()<1e-8
    assert (x[x.model=='cat'].fixed.abs()<=1.e-8).all()
    assert (x[x.model=='xgb'].fixed>1.e-8).sum()==70 and (x[x.model=='xgb'].fixed< -1.e-8).sum()==21
    print('Verified calendar, targets, probability contributions, Brier decomposition and lag example.')
if __name__=='__main__':
    run()
