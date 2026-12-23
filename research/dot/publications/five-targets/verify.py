"""Cross-check data, loss scores, attribution to model versions and model files."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from prepare import P,TASKS,SHORT,FULL
O=P/'out'
def read(p):return pd.read_csv(p,float_precision='round_trip')
def verify():
    d=read(P/'panel.csv');q=read(O/'predictions.csv');t=read(O/'metrics.csv');f=read(O/'folds.csv')
    ci=read(O/'intervals.csv')
    assert len(f)==2*5*15 and f.groupby(['asset','task']).n_test.sum().eq(1445).all()
    assert len(q)==14450 and not q.duplicated(['date','asset','task']).any()
    assert (q.features_through<=q.date).all() and (pd.to_datetime(q.date)-pd.to_datetime(q.fit_end)).dt.days.min()>=2
    r=q.return_pct
    labels={'size':r.abs(),'move3':r.abs()>3,'move5':r.abs()>5,'down5':r< -5,'up5':r>5}
    assert (r.abs().sub(3).abs()>1e-10).all() and (r.abs().sub(5).abs()>1e-10).all()
    for task,values in labels.items():
        ind=q.task==task
        np.testing.assert_array_equal(q.actual[ind],values[ind].astype(float))
    coeff=json.loads((O/'linear_parameters.json').read_text())
    for (a,cut,k),h in q.groupby(['asset','fit_end','task']):
        g=d[d.asset==a].set_index('date').sort_index()
        assert g.loc[:cut].shape[0]==f[(f.asset==a)&(f.fit_end==cut)&(f.task==k)].n_train.item()
        np.testing.assert_allclose(h.history,g.loc[:cut,k].mean(),atol=1.e-12)
        np.testing.assert_allclose(h.rolling20,g[k].rolling(20).mean().shift(2).loc[h.date],atol=1.e-12)
        for name,features in [('stat',SHORT),('linear',FULL)]:
            p=coeff['-'.join((cut,a,k,name))]
            inputs=g.loc[h.date,features].to_numpy(float)
            x=np.log1p(inputs) if p['log1p'] else inputs
            values=(x-np.array(p['center']))/np.array(p['scale'])@np.array(p['coef'])+p['bias']
            preds=np.maximum(values,0) if k=='size' else 1/(1+np.exp(-values))
            np.testing.assert_allclose(preds,h[name],atol=1.e-11,rtol=0.)
    for row in t.itertuples():
        r=q[q.task==row.task]
        if row.asset!='both':r=r[r.asset==row.asset]
        if row.period=='early':r=r[r.date.between('2026-01-01','2026-05-31')]
        elif row.period=='late':r=r[r.date>='2026-06-06']
        elif row.period!='all':r=r[r.date.str.startswith(row.period)]
        assert len(r)==row.n
        loss=(r[row.model]-r.actual)**2
        mse=loss.mean()
        np.testing.assert_allclose(mse,row.mse,rtol=1.e-10)
        np.testing.assert_allclose((abs(r[row.model]-r.actual)).mean(),row.mae,rtol=1.e-10)
        s=100*(1-mse/((r.stat-r.actual)**2).mean())
        assert abs(s-row.skill_vs_stat)<1.e-8
    for row in ci.itertuples():
        sub=t[(t.period==row.period)&(t.task==row.task)&(t.asset=='both')].set_index('model')
        assert abs(row.skill_pct-100*(1-sub.loc[row.model,'mse']/sub.loc[row.base,'mse']))<1e-7
    main=ci[ci.joint_low.notna()]
    assert len(main)==30 and main.draws.eq(main.valid).all() and main.groupby('block').size().eq(10).all()
    assert np.isfinite(ci[['lo','hi','skill_pct']]).all().all()
    old=read(P/'old_w1_checks.csv')
    assert old.mismatches.sum()==0 and old.n.sum()==5780
    assert len(list((P/'models').glob('*.cbm')))==20 and len(list((P/'models').glob('*.ubj')))==20
    print('PASS. Verified 14,450 rows, targets, timing, training history, controls,',len(t),'metrics rows,',len(ci),'comparisons and W1 reference.')
if __name__=='__main__':verify()
