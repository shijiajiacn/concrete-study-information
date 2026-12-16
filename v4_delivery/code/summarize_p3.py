from study_models import *
import json
def main():
    outputs=[];study_rows=[]
    for name in ['BCCD','AAC','RAC']:
        paths=list((ROOT/'results/P3_cells').glob(name+'_r*_f*.npz'))
        if len(paths)!=100:continue
        x,y,g=load(name);records=[]
        for rep in range(20):
            seen=[]
            for fold in range(5):
                p=ROOT/'results/P3_cells'/f'{name}_r{rep:02d}_f{fold}.npz'
                with np.load(p,allow_pickle=True) as z:
                    te=z['row'];seen.extend(te.tolist())
                    assert np.array_equal(z['y'],y[te]) and np.array_equal(z['group'],g[te])
                    for m,lo,hi in zip(z['methods'],z['lower'],z['upper']):
                        inside=(y[te]>=lo)&(y[te]<=hi);width=hi-lo
                        records.append(pd.DataFrame(dict(dataset=name,repeat=rep,row=te,source=g[te],method=str(m),inside=inside.astype(float),width=width)))
            assert sorted(seen)==list(range(len(y)))
        d=pd.concat(records,ignore_index=True)
        d.to_csv(ROOT/'results'/f'P3_{name}_record_results.csv',index=False)
        s=d.groupby(['dataset','source','method'])[['inside','width']].mean().reset_index()
        study_rows.append(s)
        for method,part in d.groupby('method'):
            st=s[s.method==method];cov=st.inside.to_numpy();n=len(cov)
            rng=np.random.default_rng(SEED);draw=rng.integers(0,n,(2000,n))
            ci=np.quantile(cov[draw].mean(1),[.025,.975])
            outputs.append(dict(dataset=name,method=method,repeats=20,sources=n,
                                study_coverage=cov.mean(),record_coverage=part.inside.mean(),
                                coverage_ci_low=ci[0],coverage_ci_high=ci[1],
                                mean_width=part.width.mean(),study_mean_width=st.width.mean(),
                                infinite_fraction=float(np.isinf(part.width).mean())))
    if not outputs:return
    s=pd.DataFrame(outputs)
    ref=s[s.method=='original_LGBM_record_weighted_group_CVplus'].set_index('dataset').mean_width
    s['width_ratio_CVplus']=s.mean_width/s.dataset.map(ref)
    s['meets_numeric_threshold']=s.study_coverage.between(.93,.97)&(s.width_ratio_CVplus<=.85)&(s.infinite_fraction==0)
    s['provenance']='BCCD primary; external exploratory until independently admitted'
    s.to_csv(ROOT/'results/P3_summary.csv',index=False)
    pd.concat(study_rows).to_csv(ROOT/'results/P3_study_results.csv',index=False)
    print(s.to_string(index=False))
if __name__=='__main__':main()
