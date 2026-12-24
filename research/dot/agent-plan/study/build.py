"""Recreate the comparable feature panel using published research bundles."""
from pathlib import Path
import io, json, zipfile, gzip, hashlib, sys
import pandas as pd
import numpy as np
from prepare import P, FULL, read, align, compute

def run(paths):
    prices, extra, previous = map(zipfile.ZipFile, paths)
    raw = zipfile.ZipFile(io.BytesIO(prices.read('input/ALT-HardTanh-10.zip')))
    btc = read(prices, 'nested/inputs/btc-daily.csv')
    btc.index = pd.to_datetime(btc.date)
    original = read(previous,'panel.csv')
    reference = original[original.asset=='BNB'].set_index('date').fit_end.dropna()
    assert len(reference)==1445 and reference.nunique()==15
    source = {'archives':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'features':FULL}
    tables=[]
    for asset in 'ADA AVAX BNB DOGE DOT ETH SOL TRX XLM XRP'.split():
        if asset=='BNB':
            frame = read(extra, 'BTC-transfer/weekly/data/BNBUSDT.csv')
        else:
            rows = []
            for n in raw.namelist():
                if n.startswith('raw/'+asset+'/bars-') and n.endswith('.json.gz'):
                    resp = json.loads(gzip.decompress(raw.read(n)))['response']
                    assert resp['retCode']==0 and resp['result']['symbol']==asset+'USDT'
                    assert resp['result'].get('category','linear')=='linear'
                    rows.extend(resp['result']['list'])
            frame = pd.DataFrame(rows,columns='ms open high low close volume turnover'.split())
            frame = frame.astype({col:('int64' if col=='ms' else float) for col in frame})
        bars = align(frame, '2021-10-30')
        values = compute(bars,btc,asset)
        assert values.index.min()==pd.Timestamp('2021-12-01')
        values.index = values.index.strftime('%Y-%m-%d')
        values['fit_end'] = reference
        assert values.fit_end.count()==1445
        if asset in ['DOGE','BNB']:
            old = original[original.asset==asset].set_index('date').loc[values.index]
            np.testing.assert_allclose(values[FULL+['return_pct','move5']], old[FULL+['return_pct','move5']],atol=1.e-10,rtol=0.)
        tables.append(values)
    all_data = pd.concat(tables).rename_axis('date').reset_index().sort_values(['date','asset'])
    all_data.to_csv(P/'panel.csv.gz',index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
    source['counts'] = all_data.groupby('asset').size().to_dict()
    source['sha256'] = hashlib.sha256((P/'panel.csv.gz').read_bytes()).hexdigest()
    (P/'sources.json').write_text(json.dumps(source,indent=2))
    print(all_data.dropna(subset=['fit_end']).groupby('asset').agg(days=('date','size'),events=('move5','sum')))

if __name__=='__main__':
    run([Path(x) for x in sys.argv[1:]])
