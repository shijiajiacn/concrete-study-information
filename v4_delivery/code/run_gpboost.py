from study_models import *
import qp_solver  # Append solver/competitor environment after pinned dependencies.
import gpboost as gpb
from run_p1 import verify_lock
import concurrent.futures,json,time

def cell(job):
    name,rep,fold=job
    out=ROOT/'results/GPBoost_cells'/f'{name}_r{rep:02d}_f{fold}.npz'
    x,y,g=load(name);tr,te=list(study_splits(g,SEED+rep))[fold]
    if out.exists():
        with np.load(out,allow_pickle=True) as z:
            assert str(z['protocol_hash'])==verify_lock()
            assert np.array_equal(z['row'],te) and np.array_equal(z['y'],y[te])
        return out.name+' cached'
    a,z=transform(x[tr],x[te]);tick=time.perf_counter()
    random=gpb.GPModel(group_data=g[tr].reshape(-1,1),likelihood='gaussian',num_parallel_threads=1,seed=SEED)
    params=dict(objective='regression_l2',learning_rate=.06,num_leaves=15,min_data_in_leaf=20,
                lambda_l2=1,num_threads=1,verbose=-1,seed=SEED)
    fit=gpb.train(params,gpb.Dataset(a,label=y[tr]),num_boost_round=200,gp_model=random)
    result=fit.predict(z,group_data_pred=g[te].reshape(-1,1),predict_var=False)
    pred=np.asarray(result['response_mean'])
    assert pred.shape==y[te].shape and np.isfinite(pred).all()
    out.parent.mkdir(exist_ok=True)
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,row=te,y=y[te],group=g[te],prediction=pred,train_indices=tr,
                        protocol_hash=verify_lock(),version=gpb.__version__,params=json.dumps(params))
    tmp.replace(out);return f'{out.name} {time.perf_counter()-tick:.1f}s'
def main():
    pending=[(n,r,f) for n in ['BCCD','AAC','RAC'] for r in range(20) for f in range(5)]
    failures={}
    for attempt in range(2):
        retry=[]
        with concurrent.futures.ProcessPoolExecutor(2) as pool:
            jobs={pool.submit(cell,j):j for j in pending}
            for future in concurrent.futures.as_completed(jobs):
                job=jobs[future]
                try:print(future.result(),flush=True);failures.pop(str(job),None)
                except Exception as exc:failures[str(job)]=repr(exc);retry.append(job);print(job,repr(exc),flush=True)
        pending=retry
        if not pending:break
    (ROOT/'results/GPBoost_failures.json').write_text(json.dumps(failures,indent=2))
    if failures:raise SystemExit(1)
if __name__=='__main__':main()
