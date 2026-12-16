"""Independent arithmetic audit: no production modules or summaries as inputs."""
from pathlib import Path
import sys,json,collections
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'task_brief_v2_validation/.analysis_env'))
import numpy as np
import pandas as pd

def main():
    reported=pd.read_csv(ROOT/'results/P1_summary.csv');checks=[];absolute=[];mechanism=[];controls=[]
    for _,r in reported.iterrows():
        arrays=[];geos=[];choices=[]
        for rep in range(int(r.repeats)):
            parts=[]
            for f in range(5):
                p=ROOT/'results/P1_cells'/f'{r.dataset}_{r.protocol}_{r.family}_r{rep:02d}_f{f}.npz'
                with np.load(p,allow_pickle=True) as a:
                    parts.append({k:a[k].copy() for k in a.files})
                    choices.append(str(a['selected']))
            idx=np.concatenate([a['row'] for a in parts]);order=np.argsort(idx)
            assert np.array_equal(idx[order],np.arange(len(idx)))
            joint={k:np.concatenate([a[k] for a in parts])[order] for k in ['y','group','baseline','prediction','geometry','baseline_geometry']}
            if r.family=='QP':joint['control_prediction']=np.concatenate([a['control_prediction'] for a in parts])[order]
            arrays.append(joint);geos.append(joint['geometry']-joint['baseline_geometry'])
        y=arrays[0]['y'];g=arrays[0]['group']
        b=np.array([a['baseline'] for a in arrays]);s=np.array([a['prediction'] for a in arrays])
        l0=(b-y)**2;l1=(s-y)**2;delta=(l0-l1).mean(0)
        ug,ix=np.unique(g,return_inverse=True);counts=np.bincount(ix)
        sums=np.bincount(ix,weights=delta)
        mult=np.random.default_rng(20261009).multinomial(len(ug),np.full(len(ug),1/len(ug)),size=2000)
        ci=np.quantile((mult@sums)/(mult@counts),[.025,.975,.005,.995])
        if r.family=='QP':
            c=np.array([a['control_prediction'] for a in arrays]);lc=(c-y)**2
            delta_control=(lc-l1).mean(0)
            ci_control=np.quantile((mult@np.bincount(ix,weights=delta_control))/(mult@counts),[.025,.975])
            controls.append(dict(dataset=r.dataset,protocol=r.protocol,repeats=20,
                                 lambda2_zero_RMSE=np.sqrt(lc.mean(1)).mean(),
                                 selected_RMSE=np.sqrt(l1.mean(1)).mean(),
                                 mse_gain_over_lambda2_zero=delta_control.mean(),
                                 ci_low=ci_control[0],ci_high=ci_control[1],
                                 positive_repeats=int(np.sum(lc.mean(1)>l1.mean(1)))))
        expected=dict(repeats=len(arrays),studies=len(ug),records=len(y),mse_gain=delta.mean(),
                      ci_low=ci[0],ci_high=ci[1],simultaneous_low=ci[2],simultaneous_high=ci[3],
                      positive_repeats=int(np.sum(l0.mean(1)>l1.mean(1))))
        for prefix,loss in [('baseline',l0),('selected',l1)]:
            expected[prefix+'_RMSE']=np.sqrt(loss.mean(1)).mean()
            expected[prefix+'_study_RMSE']=np.mean([np.sqrt(np.mean(np.bincount(ix,weights=v)/counts)) for v in loss])
            expected[prefix+'_R2']=np.mean(1-loss.sum(1)/np.sum((y-y.mean())**2))
            absolute.append(dict(dataset=r.dataset,protocol=r.protocol,family=r.family,method='ordinary' if prefix=='baseline' else 'study-aware',
                                 RMSE=expected[prefix+'_RMSE'],study_RMSE=expected[prefix+'_study_RMSE'],R2=expected[prefix+'_R2']))
        diffs={k:abs(float(r[k])-float(v)) for k,v in expected.items()}
        assert dict(collections.Counter(choices))==json.loads(r.selection_counts)
        if r.family in ['kNN','QP']:
            a=np.array(geos)
            mechanism.append(dict(dataset=r.dataset,protocol=r.protocol,family=r.family,
                                  delta_q=a[:,:,0].mean(),delta_r=a[:,:,1].mean(),
                                  delta_distance=a[:,:,2].mean(),mse_gain=delta.mean()))
        checks.append(dict(dataset=r.dataset,protocol=r.protocol,family=r.family,max_difference=max(diffs.values()),differences=diffs))
    for fn,computed,keys in [('P1_absolute_performance.csv',absolute,['dataset','protocol','family','method']),
                             ('P1_mechanism.csv',mechanism,['dataset','protocol','family']),
                             ('P1_QP_control.csv',controls,['dataset','protocol'])]:
        if not computed:continue
        a=pd.read_csv(ROOT/'results'/fn).set_index(keys)
        b=pd.DataFrame(computed).set_index(keys)
        assert len(a)==len(b)
        diff=float(np.max(np.abs(a.loc[b.index,b.columns].to_numpy()-b.to_numpy())))
        checks.append(dict(table=fn,max_difference=diff))
    result=dict(scope='All complete P1 summary rows, absolute table and mechanism table; cached predictions only.',
                checks=checks,passed=all(c['max_difference']<1e-9 for c in checks))
    (ROOT/'results/P1_independent_verification.json').write_text(json.dumps(result,indent=2))
    assert result['passed'];print('All P1 table differences < 1e-9')
if __name__=='__main__':main()
