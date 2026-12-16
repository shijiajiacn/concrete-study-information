from pathlib import Path
import sys,os,json,hashlib,datetime,time,logging
sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
R=Path(__file__).resolve().parents[1];BASE=R.parent;V5=BASE/'v5_delivery';V6=BASE/'v6_delivery'
sys.path.insert(0,str(V6/'code'))
from run_primary import load,transform,splits,model,reml,mixtures,simulate
from common import SEED
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold,KFold
from scipy.stats import hypergeom
from threadpoolctl import threadpool_limits
threadpool_limits(1)
PRIMARY=['BCCD','AACclean','RACclean','SCM']
DATASETS=PRIMARY+['AAC','RAC','RACdedup']
VARIANTS=['all_mates','excluded_mates','strict_common_cohort']
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lock():
 h=sha(R/'PREREG_v7.md');assert h==(R/'PREREG_v7.sha256').read_text().split()[0];return h
def rng(key):return np.random.default_rng(int(hashlib.sha256(('20261023|'+str(key)).encode()).hexdigest()[:16],16))
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8')
 for attempt in range(20):
  try:tmp.replace(p);return
  except PermissionError:time.sleep(.1*(attempt+1))
 raise RuntimeError('Atomic replacement failed: '+str(p))
def save_npz(p,**x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**x)
 for attempt in range(20):
  try:tmp.replace(p);return
  except PermissionError:time.sleep(.1*(attempt+1))
 raise RuntimeError('Atomic replacement failed')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def predfield(family):return 'baseline' if family=='RF' else 'prediction'
def cache(name,family,rep,fold,protocol,x,y,g):
 p=V5/'results/cells'/f'{name}_{protocol}_{family}_r{rep:02d}_f{fold}.npz'
 tr,te=splits(g,rep,protocol)[fold]
 with np.load(p,allow_pickle=False) as z:
  assert np.array_equal(tr,z['train_indices']) and np.array_equal(te,z['row'])
  assert np.array_equal(y[te],z['y']) and np.array_equal(g[te],z['group'])
  assert str(z['protocol_hash'])==(V5/'PREREG_v5.sha256').read_text().split()[0]
  pred=z[predfield(family)].copy();selected=json.loads(str(z['selected'])) if 'selected' in z else None
 assert np.isfinite(pred).all()
 if protocol=='study':assert not set(g[tr])&set(g[te])
 return tr,te,pred,selected
def fit_predict(fam,x,y,g,tr,te,config=None):
 a,b=transform(x[tr],x[te])
 if fam in ['HGB','RF']:return model(fam).fit(a,y[tr]).predict(b)
 from run_cells import quota,merf_predict
 if fam=='kNN':return quota(a,b,y[tr],g[tr])[int(config)]
 if fam=='MERF':return merf_predict(a,b,y[tr],g[tr],g[te],config)
 raise ValueError(fam)
def oof_variance(x,y,g,tr,fam,config=None):
 oof=np.full(len(tr),np.nan)
 for it,iv in GroupKFold(5).split(x[tr],y[tr],g[tr]):
  assert not set(g[tr[it]])&set(g[tr[iv]])
  oof[iv]=fit_predict(fam,x,y,g,tr[it],tr[iv],config)
 assert np.isfinite(oof).all()
 return reml(y[tr]-oof,g[tr]),oof
def variance(name,fam,rep,fold,x,y,g):
 key=f'{name}_{fam}_r{rep:02d}_f{fold}'
 if fam in ['HGB','RF']:
  v=read(V6/'results/cells'/f'{key}.json')
  assert v['prereg_hash']==(V6/'PREREG_v6.sha256').read_text().split()[0]
  return v['parameters']
 p=R/'results/variance'/f'{key}.npz'
 if p.exists():
  with np.load(p) as z:
   assert str(z['prereg_hash'])==lock();return json.loads(str(z['parameters']))
 tr,te,_,selected=cache(name,fam,rep,fold,'study',x,y,g)
 config=selected['group'] if fam=='kNN' else selected
 pars,oof=oof_variance(x,y,g,tr,fam,config)
 save_npz(p,train=tr,oof=oof,parameters=json.dumps(pars),configuration=json.dumps(config),prereg_hash=lock(),code_hash=sha(__file__),utc=utc())
 return pars
def size_risk(N,eligible_mates,pars):
 # Conditional on a uniformly selected row being in its held-out random fold.
 sizes=[N//5+(j<N%5) for j in range(5)];ans=0.;prob=0.
 for t in sizes:
  m=np.arange(1,eligible_mates+1)
  p=hypergeom.pmf(m,N-1,eligible_mates,N-t);w=t/N
  ans+=w*np.sum(p*(pars['sigma2']+pars['tau2']/(1+m*pars['kappa'])))
  prob+=w*p.sum()
 return float(ans/prob) if prob>0 else float('nan')
def title_screen():
 d=pd.read_csv(BASE/'v4_delivery/inputs/v3/source_package/reproducibility/data/D28.csv');d=d[d.dataset=='BCCD'].reset_index(drop=True)
 meta={r['doi']:r for r in read(BASE/'v4_delivery/results/BCCD_bibliographic_metadata.json')}
 words=['neural','network','machine learning','predict','prediction','model','modelling','fuzzy','regression','artificial','genetic','data-driven','review'];rows=[]
 for group in sorted(d.source_study_id.astype(str).unique()):
  title=meta.get(group,{}).get('title','') or '';matches=[w for w in words if w in title.lower()]
  rows.append(dict(group=group,title=title,title_available=bool(title),matched_keywords='|'.join(matches),flagged=bool(matches),records=int((d.source_study_id.astype(str)==group).sum()),year=meta.get(group,{}).get('year')))
 return pd.DataFrame(rows)
