from pathlib import Path
import os,sys,json,hashlib,datetime,argparse,traceback,concurrent.futures
sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
R=Path(__file__).resolve().parents[1]; V=R.parent/'v5_delivery'
sys.path.insert(0,str(V/'code'))
from common import load,transform,splits,SEED
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,RandomForestRegressor
from sklearn.model_selection import GroupKFold
from scipy.optimize import minimize_scalar

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8');t.replace(p)
def rng_for(s):return np.random.default_rng(int(hashlib.sha256(('20261022|'+s).encode()).hexdigest()[:16],16))
def model(f):
    return HistGradientBoostingRegressor(max_iter=200,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=SEED) if f=='HGB' else RandomForestRegressor(n_estimators=300,min_samples_leaf=3,random_state=SEED,n_jobs=1)
def reml(e,g):
    _,c=np.unique(g,return_inverse=True);n=np.bincount(c);s=np.bincount(c,weights=e);N=len(e)
    def parts(k):
        den=np.sum(n/(1+k*n));mu=np.sum(s/(1+k*n))/den;v=e-mu;sv=np.bincount(c,weights=v)
        sig=max(float(v@v-np.sum(k/(1+k*n)*sv*sv))/(N-1),1e-12)
        obj=(N-1)*np.log(sig)+np.log1p(k*n).sum()+np.log(den)
        return obj,mu,sig
    opt=minimize_scalar(lambda t:parts(np.expm1(t))[0],bounds=(0,np.log1p(1e6)),method='bounded')
    k=float(np.expm1(opt.x));k=0. if parts(0)[0]<=parts(k)[0] else k;_,mu,sig=parts(k)
    return dict(mu=float(mu),sigma2=float(sig),tau2=float(k*sig),kappa=k)
def mixtures(x,name):
    ix=list(range(10)) if name=='BCCD' else list(range(13)) if name.startswith('AAC') else [3,4,5,6,7,8,10] if name.startswith('RAC') else list(range(8))
    # Numeric strings normalize signed zero, retain missing pattern, preserve float equality.
    return np.array(['|'.join('NA' if np.isnan(v) else str(0. if v==0 else v) for v in row) for row in x[:,ix]])
def simulate(e,g,mix,pars,key):
    rows=[]
    for group in np.unique(g):
        ix=np.flatnonzero(g==group);n=len(ix)
        if n<6:continue
        for k in [1,2,3,5,10]:
            if n<max(6,k+1):continue
            lam=k*pars['tau2']/(pars['sigma2']+k*pars['tau2']);predrisk=pars['sigma2']+pars['tau2']/(1+k*pars['kappa'])
            for dedup in [True,False]:
                totals=[];empty=0
                for d in range(20):
                    perm=rng_for(key+'|'+group+'|'+str(d)).permutation(ix);cal=perm[:k];ev=perm[k:]
                    if dedup:ev=ev[~np.isin(mix[ev],mix[cal])]
                    assert not np.intersect1d(cal,ev).size
                    assert not dedup or not np.isin(mix[ev],mix[cal]).any()
                    if not len(ev):empty+=1;continue
                    b=float(e[cal].mean());err=e[ev]
                    totals.append([np.mean(err**2),np.mean((err-lam*b)**2),np.mean((err-b)**2),len(ev)])
                if totals:
                    z=np.mean(totals,axis=0)
                    rows.append(dict(group=str(group),k=k,dedup=dedup,n=n,base=float(z[0]),blup=float(z[1]),unshrunk=float(z[2]),eval_n=float(z[3]),valid_draws=len(totals),empty_draws=empty,theory=float(predrisk),lam=float(lam)))
                else:rows.append(dict(group=str(group),k=k,dedup=dedup,n=n,valid_draws=0,empty_draws=20))
    return rows
def cell(job):
    name,fam,rep,fold=job;key=f'{name}_{fam}_r{rep:02d}_f{fold}';out=R/'results/cells'/f'{key}.json'
    ph=sha(R/'PREREG_v6.md');assert ph==(R/'PREREG_v6.sha256').read_text().split()[0]
    if out.exists():
        old=json.loads(out.read_text());assert old['prereg_hash']==ph;return key
    x,y,g=load(name);tr,te=splits(g,rep,'study')[fold];mix=mixtures(x,name)
    assert not set(g[tr])&set(g[te])
    with np.load(V/'results/cells'/f'{name}_study_{fam}_r{rep:02d}_f{fold}.npz') as z:
        assert np.array_equal(tr,z['train_indices']) and np.array_equal(te,z['row']);assert np.array_equal(y[te],z['y'])
        pred=z['baseline' if fam=='RF' else 'prediction'].copy()
    vp=R/'results/variance'/f'{key}.npz'
    if vp.exists():
        with np.load(vp) as v:
            assert str(v['prereg_hash'])==ph and np.array_equal(v['train'],tr)
            oof=v['oof'].copy()
    else:
        oof=np.full(len(tr),np.nan)
        for it,iv in GroupKFold(5).split(x[tr],y[tr],g[tr]):
            assert not set(g[tr[it]])&set(g[tr[iv]])
            a,b=transform(x[tr[it]],x[tr[iv]]);oof[iv]=model(fam).fit(a,y[tr[it]]).predict(b)
        assert np.isfinite(oof).all();vp.parent.mkdir(parents=True,exist_ok=True);tmp=vp.with_suffix('.tmp.npz');np.savez_compressed(tmp,train=tr,oof=oof,prereg_hash=ph,code_hash=sha(__file__));tmp.replace(vp)
    pars=reml(y[tr]-oof,g[tr]);rows=simulate(y[te]-pred,g[te],mix[te],pars,key)
    dump(out,dict(job=job,prereg_hash=ph,code_hash=sha(__file__),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),parameters=pars,rows=rows,leakage_assertions_passed=True,test_rows=len(te),eligible_rows=int(sum(np.sum(g[te]==s) for s in np.unique(g[te]) if np.sum(g[te]==s)>=6))))
    return key
def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--repeats',type=int,default=20);a=p.parse_args()
    jobs=[(n,f,r,k) for f in ['HGB','RF'] for n in ['BCCD','AACclean','RACclean','SCM','AAC','RAC','RACdedup'] for r in range(a.repeats) for k in range(5)]
    state=dict(total=len(jobs),complete=0,errors={},phase='running_C1_C2_training_only')
    with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
        fs={pool.submit(cell,j):j for j in jobs}
        for future in concurrent.futures.as_completed(fs):
            job=fs[future]
            try:key=future.result();state['complete']+=1;print(key,flush=True)
            except Exception:state['errors'][str(job)]=traceback.format_exc()
            state['updated']=datetime.datetime.now(datetime.timezone.utc).isoformat();dump(R/'status_primary.json',state)
    state['phase']='C1_C2_completed' if not state['errors'] else 'C1_C2_finished_with_errors';dump(R/'status_primary.json',state)
if __name__=='__main__':main()
