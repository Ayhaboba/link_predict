"""Build the portable, offline Russian report from the scored forecasts."""
import json
from prepare import P
import pandas as pd
def load(file):
    return pd.read_csv(P/'out'/(file+'.csv'),float_precision='round_trip')
def table(df,keys,fields):
    data={}
    for _,row in df.iterrows():
        data['/'.join(str(row[k]) for k in keys)]=[None if pd.isnull(row[k]) else round(float(row[k]),10) for k in fields]
    return data
scores=load('metrics')
summary=table(scores,['period','asset','task','model'],['actual','forecast','mse','n','events','auc','rho','mae','average_precision','logloss'])
ci=load('intervals')
ci=ci[(ci.period=='all')&(ci.block==14)&ci.joint_low.notna()]
ints=table(ci,['task','model'],['skill_pct','joint_low','joint_high'])
quints=table(load('quintiles'),['asset','task','model','group'],['actual','forecast','n','events'])
side=table(load('side_given_large'),['asset','model'],['accuracy','n','up_count','brier'])
payload=json.dumps(dict(results=summary,intervals=ints,groups=quints,side=side),allow_nan=False,separators=(',',':'),ensure_ascii=False)
src=(P/'template.html').read_text()
assert src.count('__DATA__')==1
(P/'DOGE-BNB-five-targets.html').write_text(src.replace('__DATA__',payload))
