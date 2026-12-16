"""Independent aggregation; deliberately imports no fitting or production code."""
from pathlib import Path
import sys,json,hashlib,warnings
warnings.filterwarnings('ignore',message='Mean of empty slice')
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True
sys.path.insert(0,str(R.parent/'task_brief_v2_validation/.analysis_env'))
import numpy as np
import pandas as pd
def seed(s):return int(hashlib.sha256(('20261023|summary|'+s).encode()).hexdigest()[:16],16)
def summary(data,key):
 cols=['A','B','B1','C','theory','size_theory','composition_theory','local']
 z=data.groupby(['group','rep'])[cols].mean().groupby('group').mean();a=z.to_numpy();mean=np.nanmean(a,axis=0)
 boot=np.random.default_rng(seed(key)).integers(len(a),size=(2000,len(a)));bm=np.nanmean(a[boot],axis=1)
 den=mean[0]-mean[3];rho=(mean[0]-mean[1])/den if den>0 else np.nan;d=mean[1]-mean[3]
 bd=bm[:,0]-bm[:,3];br=np.divide(bm[:,0]-bm[:,1],bd,out=np.full(len(bd),np.nan),where=bd!=0)
 q=lambda v:[float(x) for x in np.nanquantile(v,[.025,.975])]
 out=dict(studies=len(a),unique_rows=data.row.nunique(),row_repeats=len(data),repeats=data.rep.nunique(),rho=float(rho),rho_CI=q(br),D=float(d),D_CI=q(bm[:,1]-bm[:,3]),denominator=float(den),denominator_CI=q(bd),nonpositive_denominator_bootstraps=int((bd<=0).sum()))
 for c,v in zip(cols,mean):out[c]=float(v)
 out['record_weighted']={c:float(data[c].mean()) for c in cols};rr=out['record_weighted'];rr['rho']=(rr['A']-rr['B'])/(rr['A']-rr['C']) if rr['A']>rr['C'] else None;rr['D']=rr['B']-rr['C']
 totals=data.groupby('group')[cols].sum().reindex(z.index).to_numpy();counts=data.groupby('group').size().reindex(z.index).to_numpy();wb=totals[boot].sum(axis=1)/counts[boot].sum(axis=1)[:,None];wd=wb[:,0]-wb[:,3]
 rr['rho_CI']=q(np.divide(wb[:,0]-wb[:,1],wd,out=np.full(len(wd),np.nan),where=wd!=0));rr['D_CI']=q(wb[:,1]-wb[:,3])
 for c in ['theory','size_theory','composition_theory']:out[c+'_relative_error']=abs(out[c]-out['C'])/out['C']
 out['local_minus_B']=out['local']-out['B'];out['local_minus_B_CI']=q(bm[:,7]-bm[:,1]) if np.isfinite(mean[7]) else [None,None]
 out['local_minus_C']=out['local']-out['C']
 return out
def main():
 raw=[];sizes=[];hashes=set()
 for p in sorted((R/'results/matched').glob('*.npz')):
  name,fam,rep=p.stem.rsplit('_',2);rep=int(rep[1:])
  # Early v7 files used an object-string group array; these are our own trusted local results.
  with np.load(p,allow_pickle=True) as z:
   hashes.add(str(z['prereg_hash']))
   for v in ['all_mates','excluded_mates','strict_common_cohort']:
    valid=z[v+'_valid'];d=pd.DataFrame({c:z[c][valid] for c in ['row','group','A','C']})
    for c in ['B','B1','theory','size_theory','composition_theory','local','m']:d[c]=z[v+'_'+c][valid]
    d['dataset']=name;d['family']=fam;d['rep']=rep;d['variant']=v;raw.append(d)
   counts=pd.DataFrame({c:z[c] for c in ['study_fold','record_fold','train_A','train_C','studies_A','studies_C']}).drop_duplicates()
   sizes.extend([[name,fam,rep,*[int(x) for x in row]] for row in counts.itertuples(index=False,name=None)])
 assert hashes=={(R/'PREREG_v7.sha256').read_text().split()[0]}
 d=pd.concat(raw,ignore_index=True);rows=[];strata=[]
 for key,a in d.groupby(['dataset','family','variant']):
  result=summary(a,'|'.join(key));rows.append(dict(zip(['dataset','family','variant'],key),**result))
  bins=pd.cut(a.m,[0,1,2,3,5,10,np.inf],labels=['1','2','3','4-5','6-10','>10'])
  for b,z in a.groupby(bins,observed=True):
   s=z.groupby(['group','rep'])[['A','B','B1','C']].mean().groupby('group').mean().mean()
   strata.append(dict(zip(['dataset','family','variant'],key),bin=str(b),studies=z.group.nunique(),unique_rows=z.row.nunique(),**s.to_dict()))
 (R/'results/N1_N2_N6_summary.json').write_text(json.dumps(rows,indent=2,allow_nan=True),encoding='utf-8')
 flat=[]
 for r in rows:flat.append({k:v for k,v in r.items() if not isinstance(v,dict)})
 pd.DataFrame(flat).to_csv(R/'results/N1_N2_N6_summary.csv',index=False)
 pd.DataFrame(strata).to_csv(R/'results/N1_m_strata.csv',index=False)
 pd.DataFrame(sizes,columns=['dataset','family','rep','study_fold','record_fold','train_A','train_C','studies_A','studies_C']).drop_duplicates().to_csv(R/'results/training_sizes.csv',index=False)
 pure=pd.read_csv(R/'results/N2_size_only_forecast.csv').set_index('dataset') if (R/'results/N2_size_only_forecast.csv').exists() else None
 n2=[]
 for r in rows:
  if r['family']!='HGB':continue
  entry={k:r[k] for k in ['dataset','variant','C','theory','theory_relative_error']}
  entry['size_only_forecast']=float(pure.loc[r['dataset'],'size_only']) if pure is not None else None
  entry['size_only_relative_error']=abs(entry['size_only_forecast']-r['C'])/r['C'] if pure is not None else None
  entry['composition_aware_forecast']=float(pure.loc[r['dataset'],'composition_aware']) if pure is not None else None;n2.append(entry)
 (R/'results/N2_forecast_comparison.json').write_text(json.dumps(n2,indent=2),encoding='utf-8')
 prim={r['dataset']:r for r in rows if r['family']=='HGB' and r['variant']=='excluded_mates'}
 required=['BCCD','AACclean','RACclean','SCM'];complete=all(n in prim and prim[n]['repeats']==20 for n in required)
 dec=dict(complete=complete,N1=None,N1_ni=None,N2=None)
 if complete:
  b=prim['BCCD'];dec['N1']=bool(b['rho']>=.7 and b['rho_CI'][0]>=.5 and b['denominator_CI'][0]>0 and sum(prim[n]['rho']>=.6 for n in required[1:])>=2);dec['N1_ni']=bool(b['D_CI'][1]<=.1*b['C']);dec['N2']=bool(all(r['theory_relative_error']<=.2 and r['size_only_relative_error']<=.2 for r in n2 if r['dataset'] in ['BCCD','SCM'] and r['variant']=='excluded_mates')) if pure is not None else None
 (R/'results/decisions_N1_N2.json').write_text(json.dumps(dec,indent=2),encoding='utf-8');print(json.dumps(dec),flush=True)
 print(pd.DataFrame([{k:r[k] for k in ['dataset','family','variant','A','B','C','rho','D','repeats']} for r in rows if r['family']=='HGB']).to_string(index=False),flush=True)
if __name__=='__main__':main()
