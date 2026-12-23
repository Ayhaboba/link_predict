"""Recreate feature data from three research archives plus the previous signal audit."""
from pathlib import Path
import io, json, zipfile, gzip, hashlib, sys
import pandas as pd
import numpy as np
from decimal import Decimal
P=Path(__file__).resolve().parent
TASKS=['move3','move5','size','down5','up5']
W1=['weekday','sign1','sign30','ret1','trend3','trend7','sd7','sd30','turn_ratio','vs_btc7']
SHORT=['abs1','abs7','abs20']
FULL=W1+SHORT+['hist_'+k for k in TASKS if k!='size']
assert len(FULL)==17
def read(z,n):
    return pd.read_csv(io.BytesIO(z.read(n)),compression="gzip" if n.endswith(".gz") else None,float_precision='round_trip')
def align(g,start):
    assert (g.ms%86400000==0).all()
    g=g.copy()
    g.index=pd.to_datetime(g.ms,unit='ms')
    g=g.sort_index().loc[start:'2026-12-20'].copy()
    assert g.index.equals(pd.date_range(start,'2026-12-20'))
    assert (g[['open','close','turnover']]>0).all().all()
    return g
def compute(a,b,coin):
    # All market-dependent inputs are shifted as a block after rolling calculations.
    c=a.close; to=a.turnover; r=c/a.open-1
    btc=b.close.reindex(a.index)
    assert not btc.isna().any()
    # Decimal comparison prevents floating-point rounding turning equality into a strict event.
    v=np.array([int((Decimal(str(z))-Decimal(str(o)))*100 > Decimal(str(o))*5) for o,z in zip(a.open,c)])
    u=np.array([int((Decimal(str(o))-Decimal(str(z)))*100 > Decimal(str(o))*5) for o,z in zip(a.open,c)])
    w=np.array([int(abs(Decimal(str(z))-Decimal(str(o)))*100 > Decimal(str(o))*3) for o,z in zip(a.open,c)])
    t=pd.DataFrame(dict(move3=w,move5=u+v,size=r.abs()*100,down5=u,up5=v),index=a.index)
    x=pd.DataFrame(index=a.index)
    x['sign1']=np.sign(r);x['sign30']=np.sign(r.rolling(30).mean());x['ret1']=r
    for j in (3,7):x['trend'+str(j)]=c/c.shift(j)-1
    for j in (7,30):x['sd'+str(j)]=r.rolling(j).std(ddof=1)
    x['turn_ratio']=np.log(to/to.shift(1).rolling(30).median())
    x['vs_btc7']=x.trend7-(btc/btc.shift(7)-1)
    for j in (1,7,20):x['abs'+str(j)]=t['size'].rolling(j).mean()
    for k in TASKS:
        if k!='size':x['hist_'+k]=t[k].rolling(20).mean()
    x=x.shift(2)
    x['weekday']=x.index.dayofweek
    x=x[FULL]
    assert x.iloc[:32].isna().any(axis=1).all() and not x.iloc[32:].isna().any().any()
    x=x.iloc[32:].copy()
    result=pd.concat([x,t.loc[x.index]],axis=1)
    result.insert(0,'asset',coin)
    result.insert(1,'features_through',result.index-pd.Timedelta('2D'))
    result.insert(2,'return_pct',r.loc[x.index]*100)
    return result
def run(paths):
    prices,borrow,legacy,previous=map(zipfile.ZipFile,paths)
    raw=zipfile.ZipFile(io.BytesIO(prices.read('input/ALT-HardTanh-10.zip')))
    origin=json.loads(raw.read('public/regressors.json'))
    n='BTC-transfer/weekly/data/BNBUSDT.csv'
    assert hashlib.sha256(borrow.read(n)).hexdigest()==origin['regressors']['BNB']['raw_csv_sha256']
    bnb=align(read(borrow,n),'2021-06-30')
    bnbold=read(raw,'public/BNB-xreg.csv.gz').set_index('ms')
    assert np.allclose(bnbold.loc[bnb.ms,['open','close']],bnb[['open','close']],atol=1.e-12,rtol=0.)
    bars=[]
    for j in range(3):
        q=json.loads(gzip.decompress(raw.read('raw/DOGE/bars-%d.json.gz'%j)))['response']
        assert q['retCode']==0 and q['result']['symbol']=='DOGEUSDT'
        bars+=q['result']['list']
    a=pd.DataFrame(bars,columns=['ms','open','high','low','close','volume','turnover'])
    doge=align(a.astype({k:'int64' if k=='ms' else float for k in a}),'2021-06-03')
    btc=read(prices,'nested/inputs/btc-daily.csv')
    btc.index=pd.to_datetime(btc.date)
    btc=btc.loc[:'2026-12-20']
    assert btc.index.is_unique and btc.close.gt(0).all()
    signals=read(previous,'panel.csv')
    training=read(legacy,'out/fits.csv').query("head=='W1' and window=='full' and arch=='cat'")
    all_data=[]
    for coin,bars in [('BNB',bnb),('DOGE',doge)]:
        df=compute(bars,btc,coin)
        # Rebuild features from truncated tape. Alter D-1 and later and ensure D does not change.
        for date in ['2023-01-01','2024-06-02','2025-03-05','2026-06-06','2026-12-20']:
            tmp=bars.loc[:date].copy(); tmp.loc[tmp.index[-2:],['open','close','turnover']]*=[1.11,1.20,1.05]
            btmp=btc.loc[:date].copy(); btmp.loc[btmp.index[-2:],'close']*=1.5
            z=compute(tmp,btmp,coin)
            np.testing.assert_allclose(df.loc[date,FULL].values.astype(float),z.loc[date,FULL].values.astype(float),rtol=1e-12,atol=1e-14)
        old=signals.loc[signals.asset==coin].copy()
        old.index=pd.to_datetime(old.date)
        assert old.index.is_unique and len(old)==1445
        df['fit_end']=pd.to_datetime(old.fit_end)
        s=df.dropna(subset=['fit_end'])
        assert s.index.equals(old.index)
        np.testing.assert_allclose(s.return_pct,old.r*100,atol=1e-11,rtol=0)
        np.testing.assert_allclose(s.abs20,old.abs20*100,atol=1e-11,rtol=0)
        assert np.array_equal(s.features_through,pd.to_datetime(old.features_through))
        assert (s.fit_end<=s.features_through).all()
        assert len(s.fit_end.unique())==15
        for cut,h in s.groupby('fit_end'):
            row=training[(training.asset==coin)&(training.fit_end==str(cut.date()))].iloc[0]
            assert len(df.loc[:cut])==row.n and str(df.index.min().date())==row.first_label
        all_data.append(df)
    panel=pd.concat(all_data).rename_axis('date').reset_index().sort_values(['date','asset'])
    panel.to_csv(P/'panel.csv',index=False,float_format='%.17g')
    valid=panel[panel.fit_end.notna()]
    (P/'source_check.json').write_text(json.dumps(dict(archives={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        verified_coin_days=len(valid),verified_fit_schedules=len(training),future_perturbation_tests=10,
        test_dates=valid.date.nunique(),predictors=FULL,versions={'W1':W1,'short':SHORT},
        panel_sha256=hashlib.sha256((P/'panel.csv').read_bytes()).hexdigest()),indent=2))
    print('Calendar, returns, feature dates and training sizes match the previous audit.')
    print(valid.groupby('asset')[TASKS].mean().round(5));print(valid.groupby('asset')[['move3','move5','down5','up5']].sum())
if __name__=='__main__':run([Path(p) for p in sys.argv[1:]])
