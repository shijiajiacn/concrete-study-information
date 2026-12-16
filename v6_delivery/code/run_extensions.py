from run_primary import *
import math

def audit():
    assert sha(R/'PREREG_v6.md')==(R/'PREREG_v6.sha256').read_text().split()[0]
    assert json.loads((R/'results/preflight.json').read_text())['passed']
def conformal(job):
    name,rep,fold=job;key=f'{name}_r{rep:02d}_f{fold}';out=R/'results/intervals'/f'{key}.json'
    audit()
    if out.exists():return key
    x,y,g=load(name);tr,te=splits(g,rep,'study')[fold];mix=mixtures(x,name);studies=np.unique(g[tr]);ncal=max(19,math.ceil(.25*len(studies)))
    if len(studies)-ncal<10:
        dump(out,dict(job=job,unavailable='fewer than ten proper-training studies'));return key
    gs=rng_for('C3|'+key).permutation(studies);cal=tr[np.isin(g[tr],gs[:ncal])];proper=tr[~np.isin(g[tr],gs[:ncal])]
    assert not set(g[proper])&set(g[cal]);assert not set(g[tr])&set(g[te])
    oof=np.zeros(len(proper))
    for it,iv in GroupKFold(5).split(x[proper],y[proper],g[proper]):
        a,b=transform(x[proper[it]],x[proper[iv]]);oof[iv]=model('HGB').fit(a,y[proper[it]]).predict(b)
    pars=reml(y[proper]-oof,g[proper]);target=np.r_[cal,te];a,b=transform(x[proper],x[target]);pred=model('HGB').fit(a,y[proper]).predict(b);errors=dict(zip(target,y[target]-pred));rows=[]
    for k in [1,2,3,5,10]:
        lam=k*pars['tau2']/(pars['sigma2']+k*pars['tau2']);scale=np.sqrt(pars['sigma2']+pars['tau2']/(1+k*pars['kappa']));scale0=np.sqrt(pars['sigma2']+pars['tau2'])
        for dedup in [True,False]:
            for draw in range(20):
                scores=[];scores0=[];observations=[]
                for mode,ii in [('cal',cal),('test',te)]:
                    for group in np.unique(g[ii]):
                        ix=ii[g[ii]==group]
                        if len(ix)<max(6,k+1):continue
                        perm=rng_for('C3|'+key+'|'+str(group)+'|'+str(draw)).permutation(ix);cc=perm[:k];ev=perm[k:]
                        if dedup:ev=ev[~np.isin(mix[ev],mix[cc])]
                        assert not np.intersect1d(cc,ev).size
                        assert not dedup or not np.isin(mix[ev],mix[cc]).any()
                        if not len(ev):continue
                        e=np.array([errors[j] for j in ev]);offset=lam*np.mean([errors[j] for j in cc])
                        if mode=='cal':
                            j=rng_for('C3score|'+key+'|'+str(group)+'|'+str(draw)+'|'+str(k)).integers(len(e));scores.append(abs(e[j]-offset)/scale);scores0.append(abs(e[j])/scale0)
                        else:observations.append((str(group),e,offset))
                rank=math.ceil((len(scores)+1)*.95)
                q=float(np.sort(scores)[rank-1]) if rank<=len(scores) else float('inf');q0=float(np.sort(scores0)[rank-1]) if rank<=len(scores0) else float('inf')
                for group,e,offset in observations:
                    rows.append(dict(group=group,k=k,dedup=dedup,draw=draw,cal_studies=len(scores),finite=bool(np.isfinite(q)),coverage=float(np.mean(abs(e-offset)<=q*scale)),base_coverage=float(np.mean(abs(e)<=q0*scale0)),width=float(2*q*scale),base_width=float(2*q0*scale0),n=len(e)))
    dump(out,dict(job=job,prereg_hash=sha(R/'PREREG_v6.md'),code_hash=sha(__file__),parameters=pars,proper=proper.tolist(),calibration=cal.tolist(),test=te.tolist(),rows=rows,leakage_assertions_passed=True));return key

def learning(job):
    name,rep,fold=job;key=f'{name}_r{rep:02d}_f{fold}';out=R/'results/learning'/f'{key}.json';audit()
    if out.exists():return key
    x,y,g=load(name);tr,te=splits(g,rep,'study')[fold];mix=mixtures(x,name);studies=np.unique(g[tr]);rows=[]
    for sub in range(5):
        perm=rng_for('C4|'+key+'|'+str(sub)).permutation(studies)
        for fraction in [.25,.5,.75,1.]:
            n=max(1,math.ceil(len(studies)*fraction));train=tr[np.isin(g[tr],perm[:n])]
            if fraction==1:
                with np.load(V/'results/cells'/f'{name}_study_HGB_r{rep:02d}_f{fold}.npz') as z:pred=z['prediction'].copy()
            else:
                a,b=transform(x[train],x[te]);pred=model('HGB').fit(a,y[train]).predict(b)
            # Exactly C1's test draws at k3; only baseline loss used for learning curve.
            simulated=simulate(y[te]-pred,g[te],mix[te],dict(sigma2=1.,tau2=0.,kappa=0.),f'{name}_HGB_r{rep:02d}_f{fold}')
            for z in simulated:
                if z['k']==3 and z['dedup'] and z['valid_draws']:rows.append(dict(group=z['group'],fraction=fraction,studies=n,subsample=sub,mse=z['base']))
    dump(out,dict(job=job,prereg_hash=sha(R/'PREREG_v6.md'),code_hash=sha(__file__),rows=rows));return key

def leaves(job):
    name,fold=job;key=f'{name}_f{fold}';out=R/'results/leaves'/f'{key}.json';audit()
    if out.exists():return key
    from salp import SALPRF,SALPGBM
    x,y,g=load(name);tr,te=splits(g,0,'study')[fold];a,b=transform(x[tr],x[te]);rows=[]
    rf=SALPRF().fit(a,y[tr],g[tr])
    for stage,(nodes,codes,n,mean) in enumerate(rf.packed):
        for node in np.unique(nodes):
            counts=n[nodes==node];w=counts/counts.sum();rows.append(dict(family='RF',stage=stage,studies=len(counts),effective=float(1/np.sum(w*w)),occupancy=float(counts.sum())))
    gb=SALPGBM().fit(a,y[tr],g[tr],0)
    for stage,(tree,p,w) in enumerate(gb.stages):
        nodes=tree.apply(a)
        for node,(groups,weights) in w.items():rows.append(dict(family='GBM',stage=stage,studies=len(groups),effective=float(1/np.sum(weights*weights)),occupancy=int(np.sum(nodes==node))))
    dump(out,dict(job=job,rows=rows,prereg_hash=sha(R/'PREREG_v6.md'),code_hash=sha(__file__)));return key

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    for stage,fn,jobs in [('C3',conformal,[(n,r,f) for n in ['BCCD','AACclean','RACclean','SCM'] for r in range(20) for f in range(5)]),('C4',learning,[(n,r,f) for n in ['BCCD','SCM'] for r in range(20) for f in range(5)]),('leaves',leaves,[(n,f) for n in ['BCCD','AACclean','RACclean','SCM'] for f in range(5)])]:
        state=dict(stage=stage,total=len(jobs),complete=0,errors={})
        with concurrent.futures.ProcessPoolExecutor(a.workers) as pool:
            fs={pool.submit(fn,j):j for j in jobs}
            for future in concurrent.futures.as_completed(fs):
                try:print(stage,future.result(),flush=True);state['complete']+=1
                except Exception:state['errors'][str(fs[future])]=traceback.format_exc()
                state['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();dump(R/f'status_{stage}.json',state)
        if state['errors']:print('Retained errors:',state['errors'],flush=True)
if __name__=='__main__':main()
