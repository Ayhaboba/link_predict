"""Additional descriptive checks, one-day scores left unchanged for all windows."""
from analyze import *
def main():
    frame=data[['asset','date','r']].merge(pd.read_csv(P/'horizons.csv'),how='left',on=['asset','date'],validate='one_to_one')
    frame=frame.rename(columns={'r':'r1'})
    mask=(dates<=pd.Timestamp('2026-12-01'))
    assert mask.sum()==1426
    w=weights(dates[mask],42,3000,313)
    outcomes={}
    for h in (1,3,5,7,20):
        y=frame.pivot(index='date',columns='asset',values='r'+str(h)).sort_index()[coins].values[mask]
        assert np.isfinite(y).all()
        outcomes[h]=y
    assert np.allclose(outcomes[1],Y[mask])
    scores={}
    for m in models:
        x=col(m)[mask]
        for j in [0,1]:
            scores[m,j]=Rank(x[:,j])
    outcomes_rank={(h,j):Rank(a[:,j]) for h,a in outcomes.items() for j in (0,1)}
    draw={}
    for i in range(0,len(w),160):
        wb=w[i:i+160].astype(float)
        forecast={k:s(wb) for k,s in scores.items()}
        for h,a in outcomes.items():
            reality=[outcomes_rank[h,j](wb) for j in (0,1)]
            for m in models:
                rho_h=np.mean([rc(wb,forecast[m,j],reality[j]) for j in [0,1]],axis=0)
                draw.setdefault(f'{m}_{h}d',[]).append(rho_h)
    dist={k:np.concatenate(v) for k,v in draw.items()}
    tab=[]
    summarize_dist(tab,dict(window='through 2026-12-01',n=int(mask.sum()),block=42,draws=3000),dist,list(dist))
    out=pd.DataFrame(tab)
    out.to_csv(O/'horizon_sensitivity.csv',index=False)
    print(out[['metric','estimate','joint_low','joint_high']].round(4))
if __name__=='__main__':main()

