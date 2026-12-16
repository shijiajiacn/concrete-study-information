"""Reconstruct matched squared errors directly from immutable inputs; no production imports."""
from pathlib import Path
import sys,json,hashlib
R=Path(__file__).resolve().parents[1];B=R.parent;sys.dont_write_bytecode=True
sys.path.insert(0,str(B/'task_brief_v2_validation/.analysis_env'))
import numpy as np
import pandas as pd

def data(name):
 if name=='BCCD':
  d=pd.read_csv(B/'v4_delivery/inputs/v3/source_package/reproducibility/data/D28.csv');d=d[d.dataset=='BCCD'].reset_index(drop=True);cols=['cement','slag','fly_ash','silica_fume','calcined_clay','limestone_powder','water','superplasticizer','coarse_aggregate','fine_aggregate']
 elif name.startswith('AAC'):
  d=pd.read_csv(B/'v4_delivery/data/AAC_fixed.csv');cols=list(d.columns[:13])
 elif name.startswith('RAC'):
  d=pd.read_csv(B/'v4_delivery/data/RAC.csv');cols=['Cement (kg/m3)','FA (kg/m3)','GGBS (kg/m3)','Water (kg/m3)','Sand (kg/m3)','CA (kg/m3)','SP (kg/m3)']
  if name=='RACdedup':d=d.drop_duplicates([c for c in d if c not in ['source_study_id','strength_cube_eq','original_row']]).reset_index(drop=True)
 else:
  d=pd.read_csv(B/'v5_delivery/data/SCM.csv');cols=list(d.columns[:8])
 if name.endswith('clean'):d=d.iloc[json.loads((B/f'v5_delivery/data/{name}_rows.json').read_text())].reset_index(drop=True)
 return d[cols].to_numpy(float),d.strength_cube_eq.to_numpy(float),d.source_study_id.astype(str).to_numpy()

def main():
 lock=(R/'PREREG_v7.sha256').read_text().split()[0];assert hashlib.sha256((R/'PREREG_v7.md').read_bytes()).hexdigest()==lock
 total=0;maxerr=0.;files=0;row_counts={}
 for path in sorted((R/'results/matched').glob('*.npz')):
  name,fam,repeat=path.stem.rsplit('_',2);rep=int(repeat[1:]);mass,y,g=data(name);n=len(y);pg=np.empty(n);pc=np.empty(n);gf=np.empty(n,int);rf=np.empty(n,int);trs=[];paras=[];field='baseline' if fam=='RF' else 'prediction'
  for fold in range(5):
   with np.load(B/f'v5_delivery/results/cells/{name}_study_{fam}_r{rep:02d}_f{fold}.npz') as z:
    te=z['row'];tr=z['train_indices'];assert not set(g[tr])&set(g[te]);assert np.array_equal(y[te],z['y']);pg[te]=z[field];gf[te]=fold
   if fam in ['HGB','RF']:p=json.loads((B/f'v6_delivery/results/cells/{name}_{fam}_r{rep:02d}_f{fold}.json').read_text())['parameters']
   else:
    with np.load(R/f'results/variance/{name}_{fam}_r{rep:02d}_f{fold}.npz') as z:p=json.loads(str(z['parameters']));assert np.array_equal(z['train'],tr)
   paras.append(p)
   with np.load(B/f'v5_delivery/results/cells/{name}_record_{fam}_r{rep:02d}_f{fold}.npz') as z:
    te=z['row'];assert np.array_equal(y[te],z['y']);pc[te]=z[field];rf[te]=fold;trs.append(z['train_indices'].copy())
  error=y-pg
  with np.load(path,allow_pickle=True) as z:
   assert str(z['prereg_hash'])==lock
   arrays={k:z[k].copy() for k in z.files if k in ['A','C'] or k.endswith(('_valid','_m','_B','_B1','_theory'))}
   assert np.max(np.abs(arrays['A']-error**2))<1e-10;assert np.max(np.abs(arrays['C']-(y-pc)**2))<1e-10
   for i in range(n):
    tr=trs[rf[i]];mates=tr[g[tr]==g[i]];p=paras[gf[i]];assert i not in mates
    if len(mates):same=np.all((mass[mates]==mass[i])|(np.isnan(mass[mates])&np.isnan(mass[i])),axis=1)
    else:same=np.zeros(0,bool)
    for variant in ['all_mates','excluded_mates','strict_common_cohort']:
     ix=mates[~same] if variant=='excluded_mates' else mates;valid=len(ix)>0 and not(variant=='strict_common_cohort' and same.any())
     assert valid==arrays[variant+'_valid'][i]
     if not valid:continue
     m=len(ix);lam=m*p['tau2']/(p['sigma2']+m*p['tau2']);mean=float(np.sum(error[ix])/m)
     expected={'B':(error[i]-lam*mean)**2,'B1':(error[i]-mean)**2,'theory':p['sigma2']+p['tau2']/(1+m*p['kappa'])}
     assert arrays[variant+'_m'][i]==m
     for c,value in expected.items():
      diff=abs(value-arrays[variant+'_'+c][i]);assert diff<1e-8,(path,i,variant,c,diff);maxerr=max(maxerr,diff);total+=1
  files+=1;row_counts[f'{name}_{fam}']=row_counts.get(f'{name}_{fam}',0)+n
  if files%20==0:print('verified',files,flush=True)
 result=dict(passed=True,files=files,scalar_checks=total,max_difference=maxerr,rows_by_branch=row_counts,scope='Direct independent reconstruction of A/B/B1/C errors, mate membership, exact mass exclusions and risk formula. Bootstrap and fitting are separate checks.')
 (R/'results/independent_matched_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
