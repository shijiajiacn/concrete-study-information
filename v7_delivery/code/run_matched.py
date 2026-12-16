from common_v7 import *
from functools import lru_cache
import argparse,concurrent.futures,traceback

def matched(job):
 name,fam,rep=job;key=f'{name}_{fam}_r{rep:02d}';out=R/'results/matched'/f'{key}.npz';ph=lock()
 if out.exists():
  with np.load(out) as z:assert str(z['prereg_hash'])==ph
  return key
 start=time.perf_counter();x,y,g=load(name);N=len(y);mix=mixtures(x,name)
 grouped=np.full(N,np.nan);random=np.full(N,np.nan);gf=np.full(N,-1,int);rf=np.full(N,-1,int)
 study_tr=[];record_tr=[];pars=[];configuration=[]
 for f in range(5):
  tr,te,p,c=cache(name,fam,rep,f,'study',x,y,g);grouped[te]=p;gf[te]=f;study_tr.append(tr);configuration.append(c)
  pars.append(variance(name,fam,rep,f,x,y,g))
  tr,te,p,c=cache(name,fam,rep,f,'record',x,y,g);random[te]=p;rf[te]=f;record_tr.append(tr)
 assert np.all(gf>=0) and np.all(rf>=0) and np.isfinite(grouped).all() and np.isfinite(random).all()
 error=y-grouped;result=dict(row=np.arange(N),group=g.astype(str),study_fold=gf,record_fold=rf,A=error**2,C=(y-random)**2,group_prediction=grouped,random_prediction=random)
 nA=np.array([len(t) for t in study_tr]);nC=np.array([len(t) for t in record_tr])
 result.update(train_A=nA[gf],train_C=nC[rf],studies_A=np.array([len(np.unique(g[t])) for t in study_tr])[gf],studies_C=np.array([len(np.unique(g[t])) for t in record_tr])[rf])
 for v in VARIANTS:
  for c in ['B','B1','theory','size_theory','composition_theory','local']:result[v+'_'+c]=np.full(N,np.nan)
  result[v+'_m']=np.zeros(N,int);result[v+'_valid']=np.zeros(N,bool)
 scaled={};risk_cache={}
 def expected(fold,nmates):
  key=(fold,nmates)
  if key not in risk_cache:risk_cache[key]=size_risk(N,nmates,pars[fold])
  return risk_cache[key]
 for group in np.unique(g):
  ids=np.flatnonzero(g==group);fold=int(gf[ids[0]]);assert np.all(gf[ids]==fold)
  par=pars[fold];n=len(ids);theory_size=expected(fold,n-1)
  assert not np.intersect1d(study_tr[fold],ids).size
  if fam=='HGB' and name in ['AACclean','RACclean'] and fold not in scaled:scaled[fold]=transform(x[study_tr[fold]],x)[1]
  for random_fold in np.unique(rf[ids]):
   targets=ids[rf[ids]==random_fold];mates=ids[np.isin(ids,record_tr[random_fold])]
   assert not np.intersect1d(targets,mates).size
   for i in targets:
    clean=mates[mix[mates]!=mix[i]];has_duplicate=len(clean)!=len(mates)
    composition=expected(fold,int(np.sum(mix[ids]!=mix[i])))
    for variant in VARIANTS:
     mm=clean if variant=='excluded_mates' else mates
     if not len(mm) or (variant=='strict_common_cohort' and has_duplicate):continue
     assert i not in mm and set(mm).issubset(set(record_tr[random_fold]))
     if variant!='all_mates':assert not np.any(mix[mm]==mix[i])
     m=len(mm);mean=float(error[mm].mean());lam=m*par['tau2']/(par['sigma2']+m*par['tau2']);pred_offset=lam*mean
     for col,value in [('B',(error[i]-pred_offset)**2),('B1',(error[i]-mean)**2),('theory',par['sigma2']+par['tau2']/(1+m*par['kappa'])),('size_theory',theory_size),('composition_theory',composition)]:result[variant+'_'+col][i]=value
     result[variant+'_valid'][i]=True;result[variant+'_m'][i]=m
     if fam=='HGB' and name in ['AACclean','RACclean']:
      z=scaled[fold];extra=0.
      if m>=2:
       from scipy.spatial.distance import pdist
       distances=pdist(z[mm]);positive=distances[distances>0]
       if len(positive):
        h=float(np.median(positive));d2=np.sum((z[mm]-z[i])**2,axis=1);logw=-.5*d2/h**2;w=np.exp(logw-logw.max());w/=w.sum();neff=1/np.sum(w*w);extra=lam*neff/(neff+5)*(float(w@error[mm])-mean)
      result[variant+'_local'][i]=(error[i]-pred_offset-extra)**2
 result.update(parameters=json.dumps(pars),configuration=json.dumps(configuration),prereg_hash=ph,code_hash=sha(__file__),common_code_hash=sha(Path(__file__).with_name('common_v7.py')),utc=utc(),seconds=time.perf_counter()-start)
 save_npz(out,**result);return key

def main():
 p=argparse.ArgumentParser();p.add_argument('--families',nargs='+',default=['HGB','RF']);p.add_argument('--datasets',nargs='+',default=DATASETS);p.add_argument('--workers',type=int,default=3);p.add_argument('--repeats',type=int,default=20);a=p.parse_args()
 jobs=[(n,f,r) for f in a.families for n in a.datasets for r in range(a.repeats)];tag='_'.join(a.families);state=dict(stage='N1_N2_N6',families=a.families,total=len(jobs),completed=0,errors={},started=utc())
 with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
  tasks={pool.submit(matched,j):j for j in jobs}
  for future in concurrent.futures.as_completed(tasks):
   j=tasks[future]
   try:print(matched_key:=future.result(),flush=True);state['completed']+=1
   except Exception:state['errors'][str(j)]=traceback.format_exc();print('ERROR',j,state['errors'][str(j)],flush=True)
   state['utc']=utc();dump(R/f'status_matched_{tag}.json',state)
 state['phase']='complete' if not state['errors'] else 'finished_with_errors';dump(R/f'status_matched_{tag}.json',state)
if __name__=='__main__':main()
