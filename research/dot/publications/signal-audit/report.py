from pathlib import Path
import pandas as pd
import json
p=Path(__file__).resolve().parent
def read(n):
    return pd.read_csv(p/'out'/(n+'.csv'))
t=read('metrics')
vol=read('magnitude')
ci=read('intervals')
ci=ci[(ci.series=='W1')&(ci.window=='all')&(ci.block==14)].set_index('metric')
h=read('horizon_sensitivity').set_index('metric')
d=pd.read_csv(p/'panel.csv')
m=d[(d.asset=='DOGE')&(d.date>='2026-06-06')]
payload={'s':{},'d':m[['date','r','cat']].values.tolist()}
for k in ['all','2023','2024','2025','2026','early','late']:
    obj={}
    for c in ('both','BNB','DOGE'):
        aa=['DOGE','BNB'] if c=='both' else [c]
        g=t[(t.series=='W1')&(t.window==k)&t.asset.isin(aa)]
        a=g.groupby('model')[['hit','balanced','actual_up','mae_bp','zero_mae_bp','rho','size_rho']].mean().to_dict(orient='index')
        a['n']=int(g.n.iloc[0])
        a['abs20']=float(vol[(vol.model=='abs20')&(vol.window==k)&vol.asset.isin(aa)].rho.mean())
        obj[c]=a
    payload['s'][k]=obj
def interval(tb,k):
    return tb.loc[k,['estimate','joint_low','joint_high']].astype(float).tolist()
payload['h']=[[label]+[interval(h,f'{m}_{n}d') for m in ['cat','xgb']] for n,label in [(1,'1 день'),(3,'3 дня'),(5,'5 дней'),(7,'7 дней'),(20,'20 дней')]]
payload['c']=[[label]+[interval(ci,f'{m}_{k}') for m in ['cat','xgb']] for k,label in [('rho','Доходность'),('size','Размер движения'),('relative','Разница DOGE и BNB'),('balanced','Направление')]]
html=(p/'report-template.html').read_text().replace('__DATA__',json.dumps(payload,ensure_ascii=False,allow_nan=False))
(p/'DOGE-BNB-signals.html').write_text(html)

