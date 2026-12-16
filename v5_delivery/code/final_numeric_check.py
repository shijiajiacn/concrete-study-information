"""Independent scalar reaggregation of every completed summary branch."""
from pathlib import Path
import sys,json,datetime
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parent/'task_brief_v2_validation/.analysis_env'))
import numpy as np,pandas as pd
D=pd.read_csv(R/'results/summary_v5.csv');checks=[];allbad=[]
for _,r in D.iterrows():
    totals={};N=0
    for rep in range(20):
        seen=[]
        for f in range(5):
            p=R/f'results/cells/{r.dataset}_{r.protocol}_{r.family}_r{rep:02d}_f{f}.npz'
            with np.load(p,allow_pickle=False) as z:
                y=z['y'];ids=z['row'];seen.extend(ids.tolist());N+=len(y)
                for k in ['prediction','baseline','random_prediction','reml_prediction']:
                    if k in z:totals[k]=totals.get(k,0.)+float(np.sum((z[k]-y)**2))
                for k in ['q','baseline_q']:
                    if k in z:totals[k]=totals.get(k,0.)+float(np.sum(z[k]))
                if 'q' in z:totals['effective']=totals.get('effective',0.)+float(np.sum(1/z['q']))
        assert len(seen)==r['rows'] and len(set(seen))==len(seen)
    values=dict(MSE=totals['prediction']/N,RMSE=np.sqrt(totals['prediction']/N))
    if 'baseline' in totals:values.update(baseline_RMSE=np.sqrt(totals['baseline']/N),H1_gain=(totals['baseline']-totals['prediction'])/N)
    if 'random_prediction' in totals:values['H2_gain']=(totals['random_prediction']-totals['prediction'])/N
    if 'reml_prediction' in totals:values['H4_gain']=(totals['baseline']-totals['reml_prediction'])/N
    if 'q' in totals:values.update(q=totals['q']/N,baseline_q=totals['baseline_q']/N,mean_effective_studies=totals['effective']/N)
    diff={k:float(abs(v-r[k])) for k,v in values.items()};bad={k:v for k,v in diff.items() if v>1e-9}
    if bad:allbad.append(dict(dataset=r.dataset,protocol=r.protocol,family=r.family,differences=bad))
    checks.append(dict(dataset=r.dataset,protocol=r.protocol,family=r.family,metrics=len(diff),max_difference=max(diff.values())))
out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),summary_branches=len(checks),numeric_metrics=sum(c['metrics'] for c in checks),maximum_difference=max(c['max_difference'] for c in checks),bad=allbad,passed=not allbad,scope='All scalar point estimates independently reaggregated from complete protocols. Bootstrap intervals come from the separate independent aggregator; not a second bootstrap implementation.')
(R/'results/final_numeric_verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2));assert not allbad
