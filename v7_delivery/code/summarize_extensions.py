"""Independent saved-output aggregation; imports no fitting implementation."""
from pathlib import Path
import sys,json,hashlib,math
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True
sys.path.insert(0,str(R.parent/'task_brief_v2_validation/.analysis_env'))
import numpy as np
import pandas as pd
from summarize_matched import summary
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,v):p.write_text(json.dumps(v,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf-8')
def boot(a,key):return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16],16)).integers(len(a),size=(2000,len(a)))
def intervals():
 rows=[];unavailable=[];files=list((R/'results/intervals').glob('*.json'))
 for p in files:
  v=read(p);n,r,f,k=v['job']
  if 'unavailable' in v:unavailable.append(dict(dataset=n,rep=r,fold=f,k=k,reason=v['unavailable']));continue
  rows.extend([dict(dataset=n,rep=r,fold=f,**row) for row in v['rows']])
 pd.DataFrame(unavailable).to_csv(R/'results/N5_unavailable.csv',index=False)
 if not rows:return
 d=pd.DataFrame(rows);out=[]
 for key,a in d.groupby(['dataset','k','dedup']):
  cols=['coverage','base_coverage','width','base_width','finite'];s=a.groupby(['group','rep'])[cols].mean().groupby('group').mean();means=s.mean()
  # Pandas may discard inf during group arithmetic on some versions; infinity is substantive.
  for c in ['width','base_width']:
   if np.isinf(a[c]).any():means[c]=np.inf
  idx=boot(s,str(key));c=s.coverage.to_numpy();ci=np.quantile(c[idx].mean(axis=1),[.025,.975]);out.append(dict(zip(['dataset','k','dedup'],key),**means.to_dict(),coverage_CI=ci.tolist(),studies=len(s),repeats=a.rep.nunique(),minimum_scores=int(a.cal_studies.min()),maximum_scores=int(a.cal_studies.max()),processed_cells=len(files)))
 pd.DataFrame(out).to_csv(R/'results/N5_summary.csv',index=False);dump(R/'results/N5_summary.json',out)

def metadata():
 out=[]
 for name in ['BCCD','AACclean','RACclean','SCM']:
  observed=R/'results/metadata_permutations'/f'{name}_observed.json'
  if not observed.exists():continue
  obs=read(observed);perm=[read(p) for p in (R/'results/metadata_permutations').glob(name+'_*.json') if 'observed' not in p.name];perm=[p for p in perm if p['index']>=0]
  for family,result in obs['results'].items():
   extreme=sum(p['results'][family]['mean_R2']>=result['mean_R2'] for p in perm);pval=(1+extreme)/1001 if len(perm)==1000 else None
   out.append(dict(dataset=name,family=family,**result,permutations=len(perm),permutation_p=pval,mean_response_control_R2=obs['mechanical_response_mean_control'][family]['mean_R2']))
 dump(R/'results/N3_metadata_summary.json',out);pd.DataFrame(out).drop(columns=['repeat_R2'],errors='ignore').to_csv(R/'results/N3_metadata_summary.csv',index=False)

def conversion():
 frames=[]
 for p in (R/'results/conversion').glob('*.npz'):
  with np.load(p) as z:
   rep=int(p.stem.split('_')[1][1:]);frames.append(pd.DataFrame(dict(group=z['group'],row=z['row'],error=z['y']-z['prediction'],cylinder=z['cylinder'],rep=rep,coef=float(z['coefficient']))))
 if not frames:return
 d=pd.concat(frames,ignore_index=True);d['mse']=d.error**2;rows=[]
 for coef,a in d.groupby('coef'):
  s=a.groupby(['group','rep'])[['error','mse','cylinder']].mean().groupby('group').mean();cyl=s.cylinder>.5;delta=float(s.error[cyl].mean()-s.error[~cyl].mean());idx=boot(s,'conversion'+str(coef));v=s[['error','cylinder']].to_numpy();samples=v[idx];is_cyl=samples[:,:,1]>.5;dc=np.sum(samples[:,:,0]*is_cyl,axis=1)/is_cyl.sum(axis=1)-np.sum(samples[:,:,0]*(~is_cyl),axis=1)/(~is_cyl).sum(axis=1)
  rows.append(dict(coefficient=coef,study_equal_MSE=float(s.mse.mean()),record_weighted_MSE=float(a.mse.mean()),offset_gap=delta,gap_CI=np.quantile(dc,[.025,.975]).tolist(),studies=len(s),repeats=a.rep.nunique()))
 dump(R/'results/N3_conversion_summary.json',rows);pd.DataFrame(rows).to_csv(R/'results/N3_conversion_summary.csv',index=False)

def size_match():
 frames=[];missing=[]
 for p in (R/'results/size_matched').glob('*.npz'):
  with np.load(p) as z:
   if 'unavailable' in z:missing.append(dict(file=p.name,reason=str(z['unavailable'])));continue
   if not len(z['row']):continue
   assert len(z['train_A'])==len(z['train_C'])==int(z['matched_count'])
   name,rep,sf,rf,sub=p.stem.split('_');rep=int(rep[1:]);a=pd.DataFrame({c:z[c] for c in ['row','group','variant','m','A','B','B1','C']});a['dataset']=name;a['rep']=rep;a['subsample']=int(sub[1:]);frames.append(a)
 if not frames:return
 d=pd.concat(frames,ignore_index=True)
 for c in ['theory','size_theory','composition_theory','local']:d[c]=np.nan
 out=[]
 for key,a in d.groupby(['dataset','variant']):out.append(dict(zip(['dataset','variant'],key),**summary(a,'size|'+'|'.join(key))))
 dump(R/'results/N1_size_matched_summary.json',out);dump(R/'results/N1_size_matched_unavailable.json',missing);pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in out]).to_csv(R/'results/N1_size_matched_summary.csv',index=False)

def filtered_validation():
 frames=[];cal=[]
 for p in (R/'results/filtered_fits').glob('*.npz'):
  _,protocol,family,rep,fold=p.stem.split('_')
  with np.load(p) as z:
   frames.append(pd.DataFrame(dict(group=z['group'],row=z['row'],mse=(z['y']-z['prediction'])**2,rep=int(rep[1:]),protocol=protocol,family=family)))
 if frames:
  d=pd.concat(frames,ignore_index=True);out=[]
  for key,a in d.groupby(['family','protocol']):
   s=a.groupby(['group','rep']).mse.mean().groupby('group').mean();idx=boot(s,str(key));ci=np.quantile(s.to_numpy()[idx].mean(axis=1),[.025,.975]);out.append(dict(family=key[0],protocol=key[1],study_equal_MSE=float(s.mean()),record_weighted_MSE=float(a.mse.mean()),study_MSE_CI=ci.tolist(),studies=len(s),repeats=a.rep.nunique()))
  dump(R/'results/N4_repeated_validation.json',out)
 for p in (R/'results/filtered_calibration').glob('*.json'):
  v=read(p);family,rep,protocol,fold=v['job'];cal.extend([dict(family=family,rep=rep,**r) for r in v['rows'] if r['valid_draws']])
 if cal:
  d=pd.DataFrame(cal);out=[]
  for key,a in d.groupby(['family','k','dedup']):
   cols=['base','blup','unshrunk','theory'];s=a.groupby(['group','rep'])[cols].mean().groupby('group').mean();idx=boot(s,str(key));x=s.to_numpy();m=x.mean(axis=0);b=x[idx].mean(axis=1);gain=1-m[1]/m[0];ci=np.quantile(1-b[:,1]/b[:,0],[.025,.975]);out.append(dict(family=key[0],k=int(key[1]),dedup=bool(key[2]),studies=len(s),repeats=a.rep.nunique(),base_MSE=float(m[0]),BLUP_MSE=float(m[1]),gain=float(gain),gain_CI=ci.tolist(),theory_MSE=float(m[3]),relative_discrepancy=float(abs(m[3]-m[1])/m[1])))
  dump(R/'results/N4_calibration_summary.json',out);pd.DataFrame(out).to_csv(R/'results/N4_calibration_summary.csv',index=False)

if __name__=='__main__':
 for fn in [metadata,conversion,filtered_validation,intervals,size_match]:print(fn.__name__,flush=True);fn()
