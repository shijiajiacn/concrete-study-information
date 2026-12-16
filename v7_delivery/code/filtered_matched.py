from common_v7 import *
from run_retraining import filtered_data
from summarize_matched import summary

def main():
 x,y,g,original,screen=filtered_data();mix=mixtures(x,'BCCD');N=len(y);frames=[];completed={}
 for fam in ['HGB','RF']:
  for rep in range(20):
   paths=[R/'results/filtered_fits'/f'BCCD_{mode}_{fam}_r{rep:02d}_f{f}.npz' for mode in ['study','record'] for f in range(5)]
   if not all(p.exists() for p in paths):continue
   predA=np.full(N,np.nan);predC=np.full(N,np.nan);gf=np.full(N,-1,int);rf=gf.copy();trC=[];pars=[]
   for f in range(5):
    with np.load(paths[f]) as z:
     assert np.array_equal(z['original_rows'],original);te=z['row'];assert not set(g[z['train']])&set(g[te]);assert np.array_equal(y[te],z['y']);predA[te]=z['prediction'];gf[te]=f;pars.append(json.loads(str(z['parameters'])))
    with np.load(paths[5+f]) as z:
     te=z['row'];assert np.array_equal(y[te],z['y']);predC[te]=z['prediction'];rf[te]=f;trC.append(z['train'].copy())
   assert np.isfinite(predA).all() and np.isfinite(predC).all();e=y-predA;rows=[]
   for group in np.unique(g):
    ids=np.flatnonzero(g==group);par=pars[gf[ids[0]]]
    for i in ids:
     mates=trC[rf[i]][g[trC[rf[i]]]==group];clean=mates[mix[mates]!=mix[i]]
     for v in VARIANTS:
      mm=clean if v=='excluded_mates' else mates
      if not len(mm) or(v=='strict_common_cohort' and len(clean)!=len(mates)):continue
      assert i not in mm and np.all(gf[mm]==gf[i]);m=len(mm);mean=e[mm].mean();lam=m*par['tau2']/(par['sigma2']+m*par['tau2']);rows.append(dict(row=int(i),original_row=int(original[i]),group=str(group),rep=rep,family=fam,variant=v,m=m,A=float(e[i]**2),B=float((e[i]-lam*mean)**2),B1=float((e[i]-mean)**2),C=float((y[i]-predC[i])**2),theory=float(par['sigma2']+par['tau2']/(1+m*par['kappa'])),size_theory=np.nan,composition_theory=np.nan,local=np.nan))
   frames.append(pd.DataFrame(rows));completed[fam]=completed.get(fam,0)+1
 if not frames:return
 d=pd.concat(frames,ignore_index=True);d.to_csv(R/'results/N4_matched_rows.csv',index=False);results=[]
 for key,a in d.groupby(['family','variant']):results.append(dict(family=key[0],variant=key[1],**summary(a,'N4|'+'|'.join(key))))
 dump(R/'results/N4_matched_summary.json',results)
 # Retain only the same source labels in the original predictions, without pretending to refit them.
 retained=set(g);rows=[]
 for p in (R/'results/matched').glob('BCCD_HGB_r*.npz'):
  rep=int(p.stem.rsplit('_',1)[1][1:])
  with np.load(p,allow_pickle=True) as z:
   for v in VARIANTS:
    valid=z[v+'_valid']&np.isin(z['group'],list(retained));a=pd.DataFrame({c:z[c][valid] for c in ['row','group','A','C']})
    for c in ['B','B1','theory','size_theory','composition_theory','local']:a[c]=z[v+'_'+c][valid]
    a['rep']=rep;a['variant']=v;rows.append(a)
 a=pd.concat(rows,ignore_index=True);restricted=[]
 for v,z in a.groupby('variant'):restricted.append(dict(variant=v,**summary(z,'N4-original-restricted|'+v)))
 dump(R/'results/N4_original_fits_restricted_studies.json',restricted)
 original_s=read(R/'results/N1_N2_N6_summary.json');old=next(r for r in original_s if r['dataset']=='BCCD' and r['family']=='HGB' and r['variant']=='excluded_mates');new=next(r for r in results if r['family']=='HGB' and r['variant']=='excluded_mates');delta=new['rho']-old['rho']
 dump(R/'results/N4_decision.json',dict(completed_repeats=completed,flagged_sources=int(screen.flagged.sum()),unknown_title_sources=int((~screen.title_available).sum()),retained_sources=len(retained),delta_rho=delta,prominent_change=abs(delta)>.15,full_refit=True,all_planned_primary_repeats_complete=all(completed.get(f,0)==20 for f in ['HGB','RF'])))
 print(json.dumps(dict(completed=completed,delta_rho=delta)),flush=True)
if __name__=='__main__':main()
