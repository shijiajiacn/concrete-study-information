from common_v7 import *
from functools import lru_cache
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
import argparse,concurrent.futures,traceback

def build_table(name):
 out=R/'results/metadata'/f'{name}_studies.csv'
 if out.exists():return out
 x,y,g=load(name);err=np.zeros(len(y))
 for rep in range(20):
  for fold in range(5):
   tr,te,p,_=cache(name,'HGB',rep,fold,'study',x,y,g);err[te]+=(y[te]-p)/20
 features={}
 if name=='BCCD':
  features={'cyl':x[:,15],'curing_temperature':x[:,11],'humidity':x[:,12],'log_volume':np.log(np.where(x[:,13]>0,x[:,13],np.nan)),'scm_ratio':x[:,18],'water_binder':x[:,16]}
  for j in range(10,16):features[f'missing_descriptor_{j}']=np.isnan(x[:,j]).astype(float)
  meta={r['doi']:r for r in read(BASE/'v4_delivery/results/BCCD_bibliographic_metadata.json')}
 elif name.startswith('AAC'):
  binder=x[:,:6].sum(axis=1);features={'scm_ratio':x[:,1:6].sum(axis=1)/binder,'water_binder':x[:,12]/binder}
  for j in range(13,16):features[f'curing_descriptor_{j}']=x[:,j];features[f'missing_descriptor_{j}']=np.isnan(x[:,j]).astype(float)
  p=pd.read_csv(V5/'results/provenance_v5.csv');p=p[p.dataset=='AAC'];meta={str(r.source):r._asdict() for r in p.itertuples(index=False)}
 elif name.startswith('RAC'):
  binder=x[:,[3,4,5]].sum(axis=1);features={'scm_ratio':x[:,[4,5]].sum(axis=1)/binder,'water_binder':x[:,6]/binder}
  for j in [0,1,2,9]:features[f'missing_descriptor_{j}']=np.isnan(x[:,j]).astype(float)
  p=pd.read_csv(V5/'results/provenance_v5.csv');p=p[p.dataset=='RAC'];meta={('RAC:'+str(r.source).removeprefix('RAC:')):r._asdict() for r in p.itertuples(index=False)}
 else:
  binder=x[:,[0,4,5,6]].sum(axis=1);features={'scm_ratio':x[:,[4,5,6]].sum(axis=1)/binder,'water_binder':x[:,1]/binder}
  meta={r['doi']:r for r in read(V5/'results/SCM_source_decisions.json')}
 raw=pd.DataFrame(features).replace([np.inf,-np.inf],np.nan);raw['group']=g;raw['offset']=err;raw['response_mean']=y
 s=raw.groupby('group').mean();s['records']=raw.groupby('group').size()
 words=['neural','network','machine learning','predict','prediction','model','modelling','fuzzy','regression','artificial','genetic','data-driven','review']
 s['year']=pd.to_numeric(pd.Series({j:meta.get(j,{}).get('year',np.nan) for j in s.index}),errors='coerce')
 titles={j:meta.get(j,{}).get('title','') for j in s.index}
 s['title_flag']=[float(any(w in str(titles[j]).lower() for w in words)) if isinstance(titles[j],str) and titles[j] else np.nan for j in s.index]
 s['title_unavailable']=s.title_flag.isna().astype(float)
 out.parent.mkdir(parents=True,exist_ok=True);s.to_csv(out)
 dump(out.with_suffix('.json'),dict(dataset=name,features=[c for c in s if c not in ['offset','records','response_mean']],studies=len(s),missing_by_feature=s.isna().sum().to_dict(),prereg_hash=lock(),created=utc(),source_note='Only corpus-recorded descriptors and frozen bibliographic metadata. Missing features are not imported across corpora.'))
 return out

@lru_cache(maxsize=8)
def prepared(name,control=False):
 s=pd.read_csv(build_table(name));cols=[c for c in s if c not in ['group','offset','records','response_mean']]
 if control:cols+=['response_mean']
 X=s[cols].to_numpy(float);Y=s.offset.to_numpy(float);folds=[]
 for rep in range(20):
  for tr,te in KFold(5,shuffle=True,random_state=20261023+rep).split(X):
   imp=SimpleImputer(strategy='median',keep_empty_features=True);sc=StandardScaler();a=sc.fit_transform(imp.fit_transform(X[tr]));b=sc.transform(imp.transform(X[te]))
   # Exact Ridge(alpha=5, fit_intercept=True), with a centered training design.
   K=b@np.linalg.solve(a.T@a+5*np.eye(a.shape[1]),a.T)
   folds.append((rep,tr,te,a,b,K))
 return Y,folds,cols

def evaluate(name,index,control=False):
 y,folds,cols=prepared(name,control);target=y.copy() if index<0 else rng(f'N3|{name}|{index}').permutation(y)
 n=len(y);preds={f:np.full((20,n),np.nan) for f in ['Ridge','HGB']};baseline=np.full((20,n),np.nan)
 for rep,tr,te,a,b,K in folds:
  yt=target[tr];mu=yt.mean();preds['Ridge'][rep,te]=mu+K@(yt-mu);baseline[rep,te]=mu
  cov=a.T@(yt-mu);sign=np.sign(cov).astype(int)
  m=HistGradientBoostingRegressor(max_iter=100,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=10,l2_regularization=1,early_stopping=False,monotonic_cst=sign,random_state=SEED)
  preds['HGB'][rep,te]=m.fit(a,yt).predict(b)
 denom=np.sum((target-target.mean())**2);result={}
 for family,p in preds.items():
  assert np.isfinite(p).all();r=1-np.sum((p-target)**2,axis=1)/denom
  result[family]=dict(mean_R2=float(r.mean()),repeat_R2=r.tolist(),averaged_prediction_R2=float(1-np.sum((p.mean(axis=0)-target)**2)/denom),training_mean_relative_skill=float(1-np.sum((p-target)**2)/np.sum((baseline-target)**2)))
 return result,preds

def permutation(job):
 name,index=job;key=f'{name}_{index:04d}' if index>=0 else f'{name}_observed';out=R/'results/metadata_permutations'/f'{key}.json'
 if out.exists():return key
 tick=time.perf_counter();results,preds=evaluate(name,index)
 payload=dict(dataset=name,index=index,results=results,prereg_hash=lock(),code_hash=sha(__file__),seconds=time.perf_counter()-tick)
 if index<0:
  control,cp=evaluate(name,-1,True);payload['mechanical_response_mean_control']=control
  save_npz(R/'results/metadata'/f'{name}_observed_predictions.npz',**preds,**{'control_'+k:v for k,v in cp.items()})
 dump(out,payload);return key

def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--permutations',type=int,default=1000);p.add_argument('--datasets',nargs='+',default=PRIMARY);a=p.parse_args()
 for n in a.datasets:build_table(n)
 screen=title_screen();screen.to_csv(R/'results/BCCD_source_title_screen.csv',index=False)
 jobs=[(n,-1) for n in a.datasets]+[(n,i) for i in range(a.permutations) for n in a.datasets]
 state=dict(stage='N3',total=len(jobs),completed=0,errors={},started=utc())
 with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
  tasks={pool.submit(permutation,j):j for j in jobs}
  for future in concurrent.futures.as_completed(tasks):
   try:print(future.result(),flush=True);state['completed']+=1
   except Exception:state['errors'][str(tasks[future])]=traceback.format_exc();print(state['errors'][str(tasks[future])],flush=True)
   state['utc']=utc();dump(R/'status_metadata.json',state)
 state['phase']='complete' if not state['errors'] else 'finished_with_errors';dump(R/'status_metadata.json',state)
if __name__=='__main__':main()
