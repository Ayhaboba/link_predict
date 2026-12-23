"""Build the derived paired panel from the original three local research archives. No price levels are exported."""
from pathlib import Path
import io, gzip, json, zipfile, hashlib, sys
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
def read(z,n):
    return pd.read_csv(io.BytesIO(z.read(n)),compression="gzip" if n.endswith(".gz") else None)
def dates(a,b):
    return list(pd.date_range(a,b).strftime('%Y-%m-%d'))
def guard(ok,detail):
    if not ok: raise ValueError(detail)
def aligned(t):
    return t.sort_values(['date','asset']).set_index(['date','asset'])
def check_clock(x,cols):
    for k in cols:
        guard((pd.to_datetime(x.date)-pd.to_datetime(x[k])).dt.days.min()>=2 and not x[k].isna().any(),k)
def run(paths):
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    prices,boost,router=[zipfile.ZipFile(p) for p in paths]
    raw=zipfile.ZipFile(io.BytesIO(prices.read("input/ALT-HardTanh-10.zip")))
    b=read(raw,'public/BNB-xreg.csv.gz').assign(asset='BNB')
    bars=[]
    for i in range(3):
        q=json.loads(gzip.decompress(raw.read(f"raw/DOGE/bars-{i}.json.gz")))['response']
        guard(q['retCode']==0 and q['result']['symbol']=='DOGEUSDT','DOGE provenance')
        bars.extend((int(row[0]),float(row[1]),float(row[4])) for row in q['result']['list'])
    d=pd.DataFrame(bars,columns=['ms','open','close']).assign(asset='DOGE')
    candles=pd.concat([d,b],ignore_index=True)
    guard((candles.ms%86400000==0).all() and (candles[['open','close']]>0).all().all(),'positive UTC prices')
    candles['date']=pd.to_datetime(candles.ms,unit='ms',utc=True).dt.strftime('%Y-%m-%d')
    candles=candles.sort_values(['asset','date'])
    guard((candles.groupby('asset').ms.diff().dropna()==86400000).all(),'nonconsecutive candles')
    candles['r']=candles.close/candles.open-1
    candles['abs20']=candles.groupby('asset').r.transform(lambda a:a.abs().shift(2).rolling(20).mean())
    candles['mean20']=candles.groupby('asset').r.transform(lambda a:a.shift(2).rolling(20).mean())
    candles['lag2']=candles.groupby('asset').r.shift(2)
    candles['prev20']=candles.groupby('asset').r.transform(lambda a:(a>0).astype(float).shift(2).rolling(20).mean())
    fact=aligned(candles)[['r','abs20','mean20','lag2','prev20']]
    # Cross-check DOGE bars against another run.
    cross=read(prices,'nested/inputs/preMay_execution.csv').query("asset=='DOGE'")
    a=aligned(cross)
    guard(np.allclose(fact.loc[a.index,'r'],a.close/a.open-1,rtol=0,atol=1e-12),'Early market mismatch')
    scores=read(boost,'out/paired_predictions.csv.gz')
    check_clock(scores,['features_through','fit_end'])
    full=dates('2023-01-01','2026-05-31')+dates('2026-06-06','2026-12-20')
    current=aligned(scores[scores.phase.isin(['oof','frozen_may'])])
    frozen=aligned(scores[scores.phase=='frozen_dec'])
    expected=pd.MultiIndex.from_product([full,['BNB','DOGE']],names=['date','asset'])
    guard(current.index.equals(expected) and current.index.is_unique,'calendar')
    exp26=expected[expected.get_level_values('date')>='2026']
    guard(frozen.index.equals(exp26),'Dec counterfactual')
    out=fact.loc[current.index].copy()
    out[['phase','features_through','fit_end','cat','xgb','fr_cat','fr_xgb','fr_ridge']]=current[['phase','features_through','fit_end','cat_pred','xgb_pred','fr_cat','fr_xgb','fr_ridge']]
    guard(not out.isna().any().any(),'Missing data')
    for m in ['cat','xgb']:
        out['dec_'+m]=frozen[m+'_pred']
    h=read(boost,'out/H18_decomposition.csv.gz')
    for m in ['cat','xgb']:
        z=aligned(h[h.arch==m])
        guard(z.index.equals(exp26) and z.p_up.between(0,1).all(),'H18')
        guard(np.allclose(z.p_up*z.m_up-(1-z.p_up)*z.m_down,z.expected_gross),'H18 sign')
        out['h18_p_'+m]=z.p_up
        out['h18_abs_'+m]=z.p_up*z.m_up+(1-z.p_up)*z.m_down
        out['h18_g_'+m]=z.expected_gross
    sig=read(router,'out/public-signals.csv.gz')
    check_clock(sig,['features_through','fit_end'])
    for style in ['dispatch','UNIT']:
        for m in ['cat','xgb']:
            q=sig[(sig.method.str.lower()==style.lower()+'_'+m)&sig.phase.isin(['oof','frozen_may'])]
            q=aligned(q)
            guard(q.index.equals(expected[expected.get_level_values('date')>='2023-07-01']),'dispatch dates')
            guard((q.fit_end==out.loc[q.index,'fit_end']).all(),'training schedule')
            out[style+'_'+m]=(q.muL-q.muS)*0.5
            if style=='dispatch':
                out['long_'+m]=q.muL
    # Compare against published statistics of every W1 coin and window, including WAIT.
    reports=read(boost,'out/forecast_quality.csv')
    errors=[]
    for m in ['cat','xgb']:
        for coin in ['BNB','DOGE']:
            ss=out.xs(coin,level='asset').loc['2026-01-01':]
            for t,ix in [('hard',ss.index<'2026-06-01'),('late',ss.index>'2026-06-01')]:
                c=ss.loc[ix]
                y=c.r
                pred=c['dec_'+m]
                row=reports[(reports.arm=='W1_'+m)&(reports.scope==coin)&(reports.period==t)].iloc[0]
                errors.extend([abs(row.hit_forecast_direction-(np.sign(pred)==np.sign(y)).mean()),
                               abs(row.gross_forecast_MAE-(pred-y).abs().mean()),
                               abs(row.gross_forecast_IC-pred.corr(y))])
    # Independent gross dollar checks for all archived filled tickets across all previous strategies.
    led=read(boost,'out/ledger.csv.gz').query('fills==1').copy()
    ratio=np.where(led.frame.eq('stress'),.00035,.0001)
    signed=led.gross*led.side
    ent=(led.spread/ratio-signed)/2
    ledger_y=signed/ent
    truth=fact.loc[pd.MultiIndex.from_frame(led[['date','asset']]),'r'].values
    largest=float(abs(truth-ledger_y).max())
    print('returns',out.shape,'prior metrics worst absolute error',max(errors),'ledger worst',largest,flush=True)
    print(out.groupby('asset').r.agg(['size',lambda x:(x==0).sum()]))
    guard(max(errors)<1e-8 and largest<1e-8,'Return validation')
    hs=pd.DataFrame(index=out.index)
    for h in [3,5,7,20]:
        candles['forward']=candles.groupby('asset').close.shift(1-h)/candles.open-1
        hs['r'+str(h)]=aligned(candles).loc[hs.index,'forward']
    hs.to_csv(HERE/'horizons.csv',float_format='%.15g')
    out.to_csv(HERE/'panel.csv',float_format='%.15g')
    meta={'archives_sha256':hashes,'dates':len(full),'rows':len(out),'doge_crosscheck':len(a),'replicated_metrics':len(errors),'max_metric_error':float(max(errors)),'fills_checked':len(led),'max_fills_error':largest,'n_filled_asset_days':len(led[['asset','date']].drop_duplicates())}
    print(meta)
    (HERE/'validation.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
    run([Path(x) for x in sys.argv[1:]])
