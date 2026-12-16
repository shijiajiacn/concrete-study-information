"""Independent summary checks from prediction records and interval cells."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'task_brief_v2_validation/.analysis_env'))
import numpy as np
import pandas as pd
def main():
    checks=[]
    for family in ['knn','RF','HGB']:
        path=ROOT/'results'/f'P2_{family}_predictions.csv'
        if not path.exists():continue
        d=pd.read_csv(path)
        d['relative_error']=abs(d.predicted-d.observed)/np.maximum(d.observed,1e-6)
        d['naive_relative_error']=abs(d.naive-d.observed)/np.maximum(d.observed,1e-6)
        keys=['mode','target','meta_model'];cols=['relative_error','naive_relative_error']
        expected=d.groupby(keys)[cols].mean()
        actual=pd.read_csv(ROOT/'results'/f'P2_{family}_summary.csv').set_index(keys)
        diff=float(np.max(abs(expected.to_numpy()-actual.loc[expected.index,cols].to_numpy())))
        flags=(expected.relative_error<=.2)&(expected.relative_error<=.5*expected.naive_relative_error)
        assert np.array_equal(flags.to_numpy(),actual.loc[expected.index,'meets_numeric_threshold'].to_numpy())
        checks.append(dict(table=f'P2_{family}',difference=diff))
    path=ROOT/'results/P3_summary.csv'
    if path.exists():
        summary=pd.read_csv(path)
        for _,row in summary.iterrows():
            values=[]
            for rep in range(20):
                for fold in range(5):
                    with np.load(ROOT/'results/P3_cells'/f'{row.dataset}_r{rep:02d}_f{fold}.npz',allow_pickle=True) as z:
                        i=list(z['methods']).index(row.method)
                        lo,hi=z['lower'][i],z['upper'][i]
                        values.append(pd.DataFrame(dict(source=z['group'],covered=((z['y']>=lo)&(z['y']<=hi)).astype(float),width=hi-lo)))
            data=pd.concat(values);groups=data.groupby('source')[['covered','width']].mean()
            coverage=groups.covered.to_numpy();n=len(coverage)
            draws=np.random.default_rng(20261009).integers(0,n,(2000,n))
            ci=np.quantile(coverage[draws].mean(1),[.025,.975])
            expected=dict(study_coverage=groups.covered.mean(),record_coverage=data.covered.mean(),
                          coverage_ci_low=ci[0],coverage_ci_high=ci[1],mean_width=data.width.mean(),
                          study_mean_width=groups.width.mean(),infinite_fraction=np.isinf(data.width).mean(),
                          repeats=20,sources=n)
            reference_widths=[]
            for p in (ROOT/'results/P3_cells').glob(f'{row.dataset}_r*_f*.npz'):
                with np.load(p,allow_pickle=True) as z:
                    idx=list(z['methods']).index('original_LGBM_record_weighted_group_CVplus')
                    reference_widths.extend((z['upper'][idx]-z['lower'][idx]).tolist())
            expected['width_ratio_CVplus']=data.width.mean()/np.mean(reference_widths)
            flag=.93<=expected['study_coverage']<=.97 and expected['width_ratio_CVplus']<=.85 and expected['infinite_fraction']==0
            assert bool(row.meets_numeric_threshold)==flag
            diffs=[0 if np.isinf(v) and np.isinf(row[k]) else abs(v-row[k]) for k,v in expected.items()]
            checks.append(dict(table='P3',dataset=row.dataset,method=row.method,difference=float(max(diffs))))
    result=dict(checks=checks,passed=all(r['difference']<1e-9 for r in checks),
                scope='P2 prediction files and complete P3 interval cells; no production imports.')
    (ROOT/'results/P2_P3_independent_verification.json').write_text(json.dumps(result,indent=2))
    assert result['passed'];print(json.dumps(result,indent=2))
if __name__=='__main__':main()
