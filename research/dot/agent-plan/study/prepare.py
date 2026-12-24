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
