"""Resumable nested evaluation, one immutable result file per outer fold."""
from study_models import *
import argparse,hashlib,json,time,datetime,concurrent.futures
def verify_lock():
    h=hashlib.sha256((ROOT/'PREREG.md').read_bytes()).hexdigest()
    assert h==(ROOT/'PREREG.sha256').read_text().split()[0]
    return h
def evaluate(job):
    name,rep,protocol,family,fold=job
    out=ROOT/'results/P1_cells'/f'{name}_{protocol}_{family}_r{rep:02d}_f{fold}.npz'
    tick=time.perf_counter();x,y,g=load(name)
    splits=list(study_splits(g,SEED+rep)) if protocol=='study' else list(KFold(5,shuffle=True,random_state=SEED+rep).split(x))
    tr,te=splits[fold]
    if out.exists():
        with np.load(out,allow_pickle=True) as old:
            assert str(old['protocol_hash'])==verify_lock(),out
            for key,val in [('row',te),('train_indices',tr),('y',y[te]),('group',g[te])]:
                assert np.array_equal(old[key],val), (out,key)
            assert all(np.all(np.isfinite(old[k])) for k in ['prediction','baseline']),out
            if family=='QP':assert 'kkt_summary' in old, 'Legacy QP must be archived before resume'
        return f'cached {out.name}'
    if family=='QP':
        from qp_solver import reset_stats, STATS
        reset_stats()
    if protocol=='study':assert not set(g[tr])&set(g[te])
    inner=list(GroupKFold(5).split(x[tr],y[tr],g[tr]))
    if family=='kNN':configs=[10,5,3,2,1]
    elif family=='QP':configs=[(a,b) for a in [.1,1,10] for b in [0,.1,1,10]]
    else:configs=[0,.5,1]
    losses=np.zeros(len(configs))
    if family!='clusterRF':
        for it,iv in inner:
            tt,vv=tr[it],tr[iv];assert not set(g[tt])&set(g[vv])
            a,z=transform(x[tt],x[vv])
            if family=='kNN':p=quota_predictions(a,z,y[tt],g[tt])
            elif family=='QP':p=qp_predictions(a,z,y[tt],g[tt],configs)
            else:p={c:(weighted_predict(family,a,z,y[tt],g[tt],c),None) for c in configs}
            for j,c in enumerate(configs):losses[j]+=np.sum((p[c][0]-y[vv])**2)
    selected=configs[int(np.argmin(losses))]
    a,z=transform(x[tr],x[te]);geom_base=geom=np.full((len(te),4),np.nan)
    if family=='kNN':
        p=quota_predictions(a,z,y[tr],g[tr]);base,geom_base=p[10];pred,geom=p[selected]
    elif family=='QP':
        controls=[c for c in configs if c[1]==0]
        control=min(controls,key=lambda c:losses[configs.index(c)])
        p=qp_predictions(a,z,y[tr],g[tr],list(dict.fromkeys([selected,control])))
        pred,geom=p[selected];base,geom_base=quota_predictions(a,z,y[tr],g[tr])[10]
        control_pred=p[control][0]
    elif family=='clusterRF':
        base=weighted_predict('RF',a,z,y[tr],g[tr],0);pred=cluster_forest(a,z,y[tr],g[tr]);selected='study bootstrap'
    else:
        base=weighted_predict(family,a,z,y[tr],g[tr],0)
        pred=base.copy() if selected==0 else weighted_predict(family,a,z,y[tr],g[tr],selected)
    out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(row=te,group=g[te],y=y[te],baseline=base,prediction=pred,
                 geometry=geom,baseline_geometry=geom_base,selected=str(selected),
                 cv_losses=losses/len(tr),train_indices=tr,
                 protocol_hash=verify_lock(),elapsed=time.perf_counter()-tick,
                 utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if family=='QP':payload.update(control_prediction=control_pred,control=str(control),
                                  kkt_summary=json.dumps(STATS))
    tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,**payload);tmp.replace(out)
    return f'{out.name}: {time.perf_counter()-tick:.1f}s selected={selected}'
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',default=['BCCD','AAC'])
    p.add_argument('--families',nargs='+',default=['kNN','HGB','RF','clusterRF','QP'])
    p.add_argument('--protocols',nargs='+',default=['study','record'])
    p.add_argument('--repeats',type=int,default=20)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();verify_lock()
    jobs=[(d,r,pr,f,k) for d in args.datasets for r in range(args.repeats) for pr in args.protocols for f in args.families for k in range(5)]
    log=ROOT/'SESSION_LOG.md'
    with log.open('a',encoding='utf-8') as h:h.write(f'\n{datetime.datetime.now(datetime.timezone.utc).isoformat()} P1 start {vars(args)}; jobs={len(jobs)}\n')
    status_path=ROOT/('status_P1_'+'_'.join(args.families)+'.json')
    state=dict(arguments=vars(args),total=len(jobs),completed=[],failed={})
    pending=jobs
    for attempt in range(2):
        retry=[]
        with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
            futures={pool.submit(evaluate,j):j for j in pending}
            for future in concurrent.futures.as_completed(futures):
                job=futures[future];key='|'.join(map(str,job))
                try:
                    msg=future.result();state['completed'].append(key)
                    state['failed'].pop(key,None)
                except Exception as exc:
                    msg=f'FAILED attempt={attempt+1} {key}: {exc!r}'
                    state['failed'][key]=repr(exc);retry.append(job)
                print(msg,flush=True)
                with log.open('a',encoding='utf-8') as h:h.write(msg+'\n')
                temp=status_path.with_suffix('.tmp')
                temp.write_text(json.dumps(state,indent=2),encoding='utf-8')
                temp.replace(status_path)
        pending=retry
        if not pending:break
    if state['failed']:raise SystemExit(f'{len(state["failed"])} failed cells; see {status_path}')
if __name__=='__main__':main()
