"""Second arithmetic implementation, independent of all production model code."""
from pathlib import Path
import sys,json,collections,math,hashlib
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parent/'task_brief_v2_validation/.analysis_env'))
import pandas as pd
import numpy as np
checks=[]
def same(a,b,label):
    if math.isinf(a) and math.isinf(b):err=0.
    else:err=abs(a-b)
    assert err<1e-8,(label,a,b)
    checks.append(err)
def mean(v):return sum(v)/len(v)
group=collections.defaultdict(lambda:collections.defaultdict(list))
for p in (R/'results/cells').glob('*.json'):
    v=json.loads(p.read_text(encoding='utf-8'));n,f,rep,fold=v['job']
    for a in v['rows']:
        if a['valid_draws']:
            for key in ['base','blup','unshrunk','theory']:group[(n,f,a['k'],a['dedup'],key)][a['group']].append(a[key])
d=pd.read_csv(R/'results/C1_C2_summary.csv')
for _,r in d.iterrows():
    for col,key in [('base_MSE','base'),('BLUP_MSE','blup'),('unshrunk_MSE','unshrunk'),('theory_MSE','theory')]:same(mean([mean(v) for v in group[(r.dataset,r.family,r.k,r.dedup,key)].values()]),r[col],(r.dataset,col))
    same(1-r.BLUP_MSE/r.base_MSE,r.gain,'gain')
    same(math.sqrt(r.BLUP_MSE),r.BLUP_RMSE,'RMSE')
group=collections.defaultdict(lambda:collections.defaultdict(list))
for p in (R/'results/secondary').glob('*.json'):
    v=json.loads(p.read_text(encoding='utf-8'));n,f,_,_=v['job']
    for a in v['rows']:
        for key in ['cv_MSE','ridge_MSE']:group[(n,f,a['k'],a['dedup'],key)][a['group']].append(a[key])
for _,r in pd.read_csv(R/'results/secondary_summary.csv').iterrows():
    for key in ['cv_MSE','ridge_MSE']:same(mean([mean(v) for v in group[(r.dataset,r.family,r.k,r.dedup,key)].values()]),r[key],key)
byrep=collections.defaultdict(list)
for p in (R/'results/intervals').glob('*.json'):
    v=json.loads(p.read_text(encoding='utf-8'));n,rep,_=v['job']
    for a in v.get('rows',[]):
        for key in ['coverage','base_coverage','width','base_width','finite']:byrep[(n,a['k'],a['dedup'],key,a['group'],rep)].append(float(a[key]))
bystudy=collections.defaultdict(list)
for key,vals in byrep.items():bystudy[key[:-1]].append(mean(vals))
groups=collections.defaultdict(list)
for key,vals in bystudy.items():groups[key[:-1]].append(mean(vals))
for _,r in pd.read_csv(R/'results/C3_summary.csv').iterrows():
    for key in ['coverage','base_coverage','width','base_width','finite']:same(mean(groups[(r.dataset,r.k,r.dedup,key)]),r[key],key)
g=collections.defaultdict(lambda:collections.defaultdict(list))
for p in (R/'results/learning').glob('*.json'):
    v=json.loads(p.read_text(encoding='utf-8'));n=v['job'][0]
    for a in v['rows']:
        for key in ['mse','studies']:g[(n,a['fraction'],key)][a['group']].append(a[key])
for _,r in pd.read_csv(R/'results/C4_summary.csv').iterrows():
    for key in ['mse','studies']:same(mean([mean(v) for v in g[(r.dataset,r.fraction,key)].values()]),r[key],key)
g=collections.defaultdict(list)
for p in (R/'results/leaves').glob('*.json'):
    v=json.loads(p.read_text(encoding='utf-8'))
    for a in v['rows']:g[(v['job'][0],a['family'])].append(a)
for _,r in pd.read_csv(R/'results/leaf_summary.csv').iterrows():
    a=g[(r.dataset,r.family)];same(float(len(a)),r.leaves,'leaves')
    same(mean([float(z['studies']<=2) for z in a]),r.one_or_two_fraction,'one_or_two')
    same(mean([z['studies'] for z in a]),r.mean_distinct,'distinct')
    same(mean([z['effective'] for z in a]),r.mean_effective,'effective')
out=dict(passed=True,scalar_values=len(checks),max_difference=max(checks),scope='Independent scalar reaggregation of C1/C2, secondary, C3, C4 and leaf point estimates; not an independent refit or bootstrap implementation.')
(R/'results/review_table_audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
