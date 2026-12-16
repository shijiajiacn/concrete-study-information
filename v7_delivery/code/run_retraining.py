from common_v7 import *
import argparse,math,traceback,concurrent.futures

def interval(job):
 name,rep,fold,k=job;key=f'{name}_r{rep:02d}_f{fold}_k{k}';out=R/'results/intervals'/f'{key}.json'
 if out.exists():return key
 tick=time.perf_counter();x,y,g=load(name);tr,te=splits(g,rep,'study')[fold];mix=mixtures(x,name)
 studies,counts=np.unique(g[tr],return_counts=True);eligible=studies[counts>=k+2];ncal=max(19,math.ceil(.25*len(studies)))
 payload=dict(job=job,prereg_hash=lock(),code_hash=sha(__file__),eligible_studies=len(eligible),requested_cal_studies=ncal)
 if len(eligible)<ncal or len(studies)-ncal<10:
  dump(out,dict(**payload,unavailable='Insufficient eligible calibration studies or fewer than ten proper-training studies',rows=[]));return key
 selected=rng('N5|'+key).permutation(eligible)[:ncal];cal=tr[np.isin(g[tr],selected)];proper=tr[~np.isin(g[tr],selected)]
 assert not set(g[proper])&set(g[cal]);assert not set(g[tr])&set(g[te])
 target=np.r_[cal,te];pars,oof=oof_variance(x,y,g,proper,'HGB');pred=fit_predict('HGB',x,y,g,proper,target);error=np.full(len(y),np.nan);error[target]=y[target]-pred
 save_npz(R/'results/interval_fits'/f'{key}.npz',proper=proper,cal=cal,test=te,target=target,prediction=pred,oof=oof,parameters=json.dumps(pars),prereg_hash=lock())
 lam=k*pars['tau2']/(pars['sigma2']+k*pars['tau2']);rows=[]
 for dedup in [True,False]:
  for draw in range(20):
   scores=[];scores0=[];observations=[]
   for mode,ii in [('cal',cal),('test',te)]:
    for group in np.unique(g[ii]):
     ids=ii[g[ii]==group]
     if len(ids)<k+2:continue
     perm=rng(f'N5draw|{key}|{group}|{draw}').permutation(ids);cc=perm[:k];ev=perm[k:]
     if dedup:ev=ev[~np.isin(mix[ev],mix[cc])]
     assert not np.intersect1d(cc,ev).size
     if dedup:assert not np.isin(mix[ev],mix[cc]).any()
     if not len(ev):continue
     offset=lam*error[cc].mean();e=error[ev]
     if mode=='cal':
      j=rng(f'N5score|{key}|{group}|{draw}').integers(len(e));scores.append(abs(e[j]-offset));scores0.append(abs(e[j]))
     else:observations.append((str(group),e,offset))
   rank=math.ceil((len(scores)+1)*.95);q=float(np.sort(scores)[rank-1]) if rank<=len(scores) else float('inf');q0=float(np.sort(scores0)[rank-1]) if rank<=len(scores0) else float('inf')
   for group,e,offset in observations:rows.append(dict(group=group,k=k,dedup=dedup,draw=draw,cal_studies=len(scores),finite=bool(np.isfinite(q)),coverage=float(np.mean(abs(e-offset)<=q)),base_coverage=float(np.mean(abs(e)<=q0)),width=2*q,base_width=2*q0,n=len(e)))
 dump(out,dict(**payload,proper=proper.tolist(),cal=cal.tolist(),test=te.tolist(),parameters=pars,rows=rows,seconds=time.perf_counter()-tick,utc=utc()));return key

def conversion(job):
 rep,fold,coef=job;key=f'BCCD_r{rep:02d}_f{fold}_c{coef:.2f}';out=R/'results/conversion'/f'{key}.npz'
 if out.exists():return key
 tick=time.perf_counter();x,oldy,g=load('BCCD');d=pd.read_csv(BASE/'v4_delivery/inputs/v3/source_package/reproducibility/data/D28.csv');d=d[d.dataset=='BCCD'].reset_index(drop=True)
 cyl=d.is_cylindrical.to_numpy(float)>.5;native=d.strength_MPa.to_numpy(float);y0=np.where(cyl,native/.82,native)
 assert np.allclose(y0,oldy,atol=1e-9,rtol=0),'Conversion reconstruction failed'
 y=np.where(cyl,native/coef,native);tr,te=splits(g,rep,'study')[fold]
 pred=cache('BCCD','HGB',rep,fold,'study',x,oldy,g)[2] if coef==.82 else fit_predict('HGB',x,y,g,tr,te)
 save_npz(out,row=te,train=tr,group=g[te].astype(str),y=y[te],prediction=pred,cylinder=cyl[te],coefficient=coef,prereg_hash=lock(),code_hash=sha(__file__),seconds=time.perf_counter()-tick,utc=utc());return key

def filtered_data():
 x,y,g=load('BCCD');screen=title_screen();bad=set(screen.loc[screen.flagged,'group']);keep=np.flatnonzero(~np.isin(g,list(bad)))
 return x[keep],y[keep],g[keep],keep,screen

def filtered_cell(job):
 fam,rep,protocol,fold=job;key=f'BCCD_{protocol}_{fam}_r{rep:02d}_f{fold}';out=R/'results/filtered_fits'/f'{key}.npz'
 if out.exists():return key
 tick=time.perf_counter();x,y,g,original,screen=filtered_data();tr,te=splits(g,rep,protocol)[fold]
 if protocol=='study':assert not set(g[tr])&set(g[te])
 config=None
 if fam=='kNN':
  from run_cells import quota
  config_list=[10,5,3,2,1];loss=np.zeros(5)
  for it,iv in GroupKFold(5).split(x[tr],y[tr],g[tr]):
   a,b=transform(x[tr[it]],x[tr[iv]]);pp=quota(a,b,y[tr[it]],g[tr[it]])
   loss+=np.array([np.sum((pp[c]-y[tr[iv]])**2) for c in config_list])
  config=config_list[int(np.argmin(loss))]
 pred=fit_predict(fam,x,y,g,tr,te,config);extra={}
 if protocol=='study' and fam in ['HGB','RF']:
  pars,oof=oof_variance(x,y,g,tr,fam);extra=dict(parameters=json.dumps(pars),oof=oof)
  sims=simulate(y[te]-pred,g[te],mixtures(x,'BCCD')[te],pars,f'BCCD_{fam}_r{rep:02d}_f{fold}')
  dump(R/'results/filtered_calibration'/f'BCCD_{fam}_r{rep:02d}_f{fold}.json',dict(job=job,parameters=pars,rows=sims,prereg_hash=lock()))
 save_npz(out,row=te,train=tr,original_rows=original,group=g[te].astype(str),y=y[te],prediction=pred,config=json.dumps(config),prereg_hash=lock(),code_hash=sha(__file__),seconds=time.perf_counter()-tick,utc=utc(),**extra);return key

def size_match(job):
 name,rep,sfold,rfold,sub=job;key=f'{name}_r{rep:02d}_s{sfold}_r{rfold}_u{sub}';out=R/'results/size_matched'/f'{key}.npz'
 if out.exists():return key
 tick=time.perf_counter();x,y,g=load(name);N=len(y);mix=mixtures(x,name);ta,ea,pa,_=cache(name,'HGB',rep,sfold,'study',x,y,g);tc,ec,pc,_=cache(name,'HGB',rep,rfold,'record',x,y,g);targets=np.intersect1d(ea,ec)
 if not len(targets):save_npz(out,row=targets,prereg_hash=lock());return key
 target_groups=np.unique(g[targets]);required=tc[np.isin(g[tc],target_groups)];n=min(len(ta),len(tc))
 if len(required)>n:
  save_npz(out,row=targets,unavailable='required C mates exceed common training count',prereg_hash=lock());return key
 # Reuse full A, otherwise preserve a deterministic reduced sample and its OOF residuals.
 ap=R/'results/size_fit_A'/f'{key}.npz'
 if len(ta)==n:
  atr=ta;allpred=np.full(N,np.nan);allpred[ea]=pa;par=variance(name,'HGB',rep,sfold,x,y,g)
 else:
  atr=np.sort(rng('sizeA|'+key).choice(ta,size=n,replace=False))
  if ap.exists():
   with np.load(ap) as z:assert np.array_equal(atr,z['train']);allpred=np.full(N,np.nan);allpred[ea]=z['prediction'];par=json.loads(str(z['parameters']))
  else:
   p=fit_predict('HGB',x,y,g,atr,ea);par,oof=oof_variance(x,y,g,atr,'HGB');save_npz(ap,train=atr,test=ea,prediction=p,oof=oof,parameters=json.dumps(par),prereg_hash=lock());allpred=np.full(N,np.nan);allpred[ea]=p
 if len(tc)==n:
  ctr=tc;cp=np.full(N,np.nan);cp[ec]=pc
 else:
  other=tc[~np.isin(tc,required)];ctr=np.sort(np.r_[required,rng('sizeC|'+key).choice(other,size=n-len(required),replace=False)]);cp=np.full(N,np.nan);cp[targets]=fit_predict('HGB',x,y,g,ctr,targets)
 assert len(atr)==len(ctr)==n and set(required).issubset(set(ctr));assert not set(g[atr])&set(g[targets])
 e=y-allpred;rows=[]
 for i in targets:
  mates=ctr[g[ctr]==g[i]];clean=mates[mix[mates]!=mix[i]]
  assert not np.isin(mates,atr).any() and np.isfinite(e[mates]).all()
  for v in VARIANTS:
   mm=clean if v=='excluded_mates' else mates
   if not len(mm) or (v=='strict_common_cohort' and len(clean)!=len(mates)):continue
   m=len(mm);lam=m*par['tau2']/(par['sigma2']+m*par['tau2']);mean=e[mm].mean();rows.append((int(i),str(g[i]),v,m,float(e[i]**2),float((e[i]-lam*mean)**2),float((e[i]-mean)**2),float((y[i]-cp[i])**2)))
 save_npz(out,row=np.array([r[0] for r in rows],int),group=np.array([r[1] for r in rows],str),variant=np.array([r[2] for r in rows],str),m=np.array([r[3] for r in rows],int),A=np.array([r[4] for r in rows]),B=np.array([r[5] for r in rows]),B1=np.array([r[6] for r in rows]),C=np.array([r[7] for r in rows]),train_A=atr,train_C=ctr,original_nA=len(ta),original_nC=len(tc),matched_count=n,parameters=json.dumps(par),prereg_hash=lock(),code_hash=sha(__file__),seconds=time.perf_counter()-tick,utc=utc());return key

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['N5','conversion','N4','size'],required=True);p.add_argument('--workers',type=int,default=2);p.add_argument('--limit',type=int);a=p.parse_args()
 if a.stage=='N5':fn=interval;jobs=[(n,r,f,k) for k in [3,1,2,5,10] for n in ['RACclean','SCM','RAC'] for r in range(20) for f in range(5)]
 elif a.stage=='conversion':fn=conversion;jobs=[(r,f,c) for c in [.82,.78,.80,.84,.86,.88] for r in range(20) for f in range(5)]
 elif a.stage=='N4':
  fn=filtered_cell;jobs=[(fam,r,p,f) for fam in ['HGB','RF','kNN'] for r in range(20) for p in ['study','record'] for f in range(5)];R.joinpath('results').mkdir(exist_ok=True);title_screen().to_csv(R/'results/BCCD_source_title_screen.csv',index=False)
 else:fn=size_match;jobs=[(n,r,s,f,u) for n in ['BCCD','SCM'] for r in range(20) for s in range(5) for f in range(5) for u in range(5)]
 if a.limit:jobs=jobs[:a.limit]
 state=dict(stage=a.stage,total=len(jobs),completed=0,errors={},started=utc())
 with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
  tasks={pool.submit(fn,j):j for j in jobs}
  for future in concurrent.futures.as_completed(tasks):
   try:print(future.result(),flush=True);state['completed']+=1
   except Exception:state['errors'][str(tasks[future])]=traceback.format_exc();print('ERROR',tasks[future],state['errors'][str(tasks[future])],flush=True)
   state['utc']=utc();dump(R/f'status_{a.stage}.json',state)
 state['phase']='complete' if not state['errors'] else 'finished_with_errors';dump(R/f'status_{a.stage}.json',state)
if __name__=='__main__':main()
