from run_primary import *

def samples(e,g,mix,pred,key,k,dedup=True):
    for group in np.unique(g):
        ix=np.flatnonzero(g==group)
        if len(ix)<max(6,k+1):continue
        for draw in range(20):
            z=rng_for(key+'|'+group+'|'+str(draw)).permutation(ix);cal=z[:k];ev=z[k:]
            if dedup:ev=ev[~np.isin(mix[ev],mix[cal])]
            if not len(ev):continue
            assert not np.intersect1d(cal,ev).size
            yield group,cal,ev
def cell(job):
    name,fam,rep,fold=job;key=f'{name}_{fam}_r{rep:02d}_f{fold}';out=R/'results/secondary'/f'{key}.json'
    if out.exists():return key
    x,y,g=load(name);tr,te=splits(g,rep,'study')[fold];mix=mixtures(x,name)
    with np.load(R/'results/variance'/f'{key}.npz') as v:oof=v['oof'].copy();assert np.array_equal(v['train'],tr)
    with np.load(V/'results/cells'/f'{name}_study_{fam}_r{rep:02d}_f{fold}.npz') as v:pred=v['baseline' if fam=='RF' else 'prediction'].copy()
    e=y[tr]-oof;scale=max(float(np.std(oof)),1e-12);mu=float(np.mean(oof));a=np.c_[np.ones(len(oof)),(oof-mu)/scale];b=np.c_[np.ones(len(pred)),(pred-mu)/scale];rows=[];selected={}
    for k in [1,2,3,5,10]:
        costs={};ridgecosts={}
        for group,cal,ev in samples(e,g[tr],mix[tr],oof,'TUNE|'+key,k):
            avg=e[cal].mean();costs.setdefault(group,[]).append([float(np.mean((e[ev]-lam*avg)**2)) for lam in [0,.25,.5,.75,1]])
            vals=[]
            for penalty in [.1,1,10,100]:
                beta=np.linalg.solve(a[cal].T@a[cal]+penalty*np.eye(2),a[cal].T@e[cal]);vals.append(float(np.mean((e[ev]-a[ev]@beta)**2)))
            ridgecosts.setdefault(group,[]).append(vals)
        if not costs:continue
        lam=[0,.25,.5,.75,1][int(np.argmin(np.mean([np.mean(v,axis=0) for v in costs.values()],axis=0)))];penalty=[.1,1,10,100][int(np.argmin(np.mean([np.mean(v,axis=0) for v in ridgecosts.values()],axis=0)))];selected[k]=dict(lam=lam,penalty=penalty)
        err=y[te]-pred
        for dedup in [True,False]:
            vals={}
            for group,cal,ev in samples(err,g[te],mix[te],pred,key,k,dedup):
                beta=np.linalg.solve(b[cal].T@b[cal]+penalty*np.eye(2),b[cal].T@err[cal]);vals.setdefault(group,[]).append([float(np.mean((err[ev]-lam*err[cal].mean())**2)),float(np.mean((err[ev]-b[ev]@beta)**2))])
            for group,z in vals.items():v=np.mean(z,axis=0);rows.append(dict(group=str(group),k=k,dedup=dedup,cv_MSE=float(v[0]),ridge_MSE=float(v[1])))
    dump(out,dict(job=job,selected=selected,rows=rows,prereg_hash=sha(R/'PREREG_v6.md'),code_hash=sha(__file__)));return key
def main():
    import time
    # Wait for the independently running primary fits, without refitting or changing them.
    while True:
        if (R/'status_primary.json').exists():
            state=json.loads((R/'status_primary.json').read_text())
            if state['phase']!='running_C1_C2_training_only':break
        time.sleep(20)
    jobs=[]
    for p in (R/'results/cells').glob('*.json'):jobs.append(tuple(json.loads(p.read_text())['job']))
    state=dict(total=len(jobs),completed=0,errors={})
    with concurrent.futures.ProcessPoolExecutor(2) as pool:
        fs={pool.submit(cell,j):j for j in jobs}
        for f in concurrent.futures.as_completed(fs):
            try:print(f.result(),flush=True);state['completed']+=1
            except Exception:state['errors'][str(fs[f])]=traceback.format_exc()
            dump(R/'status_secondary.json',state)
if __name__=='__main__':main()
