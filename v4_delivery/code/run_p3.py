"""Whole-source split conformal with train-only family selection and matched CV+."""
from study_models import *
from run_p1 import verify_lock
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
import json,concurrent.futures,argparse,time

CONFIGS=([('kNN',m) for m in [10,5,3,2,1]]+
         [('QP',(a,b)) for a in [.1,1,10] for b in [0,.1,1,10]]+
         [(family,a) for family in ['RF','HGB'] for a in [0,.5,1]]+
         [('clusterRF',0)])
def one(x,y,g,tr,te,config):
    a,z=transform(x[tr],x[te]);family,c=config
    if family=='kNN':return quota_predictions(a,z,y[tr],g[tr])[c][0]
    if family=='QP':return qp_predictions(a,z,y[tr],g[tr],[c])[c][0]
    if family=='clusterRF':return cluster_forest(a,z,y[tr],g[tr])
    return weighted_predict(family,a,z,y[tr],g[tr],c)

def geometry(x,g,tr,te,pred,config):
    # Actual smoother weights; trees have an explicitly documented 10NN proxy.
    a,z=transform(x[tr],x[te]);ids,ds,gs=neighbors(a,z,g[tr])
    rows=[]
    for dd,gg,pp in zip(ds,gs,pred):
        if config[0]=='QP':
            dd=dd[:50];gg=gg[:50];w=qp_weights(dd,gg,*config[1])
        else:
            quota=config[1] if config[0]=='kNN' else 10
            counts={};chosen=[]
            for j,s in enumerate(gg):
                if counts.get(s,0)<quota:
                    chosen.append(j);counts[s]=counts.get(s,0)+1
                if len(chosen)==10:break
            dd=dd[chosen];gg=gg[chosen];w=np.full(len(chosen),1/len(chosen))
        _,inv=np.unique(gg,return_inverse=True)
        total=np.bincount(inv,weights=w)
        rows.append([total@total,w@dd,total.max(),pp])
    return np.array(rows)

def quantile(scores):
    s=np.sort(np.r_[scores,np.inf])
    return s[int(np.ceil((len(scores)+1)*.95))-1]

def choose(x,y,g,proper):
    oof=np.full((len(CONFIGS),len(proper)),np.nan)
    for tr,te in GroupKFold(5).split(x[proper],y[proper],g[proper]):
        a,z=transform(x[proper[tr]],x[proper[te]])
        knn=quota_predictions(a,z,y[proper[tr]],g[proper[tr]])
        qp=qp_predictions(a,z,y[proper[tr]],g[proper[tr]],[c for fam,c in CONFIGS if fam=='QP'])
        for j,(fam,c) in enumerate(CONFIGS):
            if fam=='kNN':p=knn[c][0]
            elif fam=='QP':p=qp[c][0]
            elif fam=='clusterRF':p=cluster_forest(a,z,y[proper[tr]],g[proper[tr]])
            else:p=weighted_predict(fam,a,z,y[proper[tr]],g[proper[tr]],c)
            oof[j,te]=p
    mse=((oof-y[proper])**2).mean(1);best=int(np.argmin(mse))
    return CONFIGS[best],oof[best],oof[CONFIGS.index(('HGB',0))],mse

def cvplus(x,y,g,tr,te,seed):
    # Original LGBM specification, ten source-fold allocation and record-weighted
    # order statistics from src/96_conformal_fix.py, current outer partitions.
    import qp_solver
    from lightgbm import LGBMRegressor
    rng=np.random.default_rng(seed);groups=list(rng.permutation(np.unique(g[tr])))
    groups.sort(key=lambda s:-np.sum(g[tr]==s));totals=np.zeros(10);assignment={}
    for s in groups:
        k=int(np.argmin(totals));assignment[s]=k;totals[k]+=np.sum(g[tr]==s)
    fold=np.array([assignment[s] for s in g[tr]])
    resid=np.full(len(tr),np.nan);p=np.zeros((len(te),10))
    for k in range(10):
        train=tr[fold!=k];valid=tr[fold==k]
        both=np.r_[valid,te];a,z=transform(x[train],x[both])
        model=LGBMRegressor(n_estimators=200,learning_rate=.08,num_leaves=15,
                            n_jobs=1,verbosity=-1,random_state=seed+1000+k)
        model.fit(a,y[train]);pred=model.predict(z)
        resid[fold==k]=abs(y[valid]-pred[:len(valid)]);p[:,k]=pred[len(valid):]
    center=p[:,fold];n=len(tr)
    low=max(int(np.floor(.05*(n+1))),1)-1
    high=min(int(np.ceil(.95*(n+1))),n)-1
    return np.sort(center-resid,axis=1)[:,low],np.sort(center+resid,axis=1)[:,high]

def cell(job):
    name,rep,fold=job;tick=time.perf_counter()
    out=ROOT/'results/P3_cells'/f'{name}_r{rep:02d}_f{fold}.npz'
    if out.exists():
        with np.load(out,allow_pickle=True) as z:assert str(z['protocol_hash'])==verify_lock()
        return out.name+' cached'
    x,y,g=load(name);tr,te=list(study_splits(g,SEED+rep))[fold]
    rng=np.random.default_rng(SEED+10000+rep*5+fold);groups=rng.permutation(np.unique(g[tr]))
    ncal=max(19,int(np.ceil(.25*len(groups))))
    if len(groups)-ncal<10:raise RuntimeError('Insufficient proper-training groups; requires explicit infinite interval output')
    calibration=tr[np.isin(g[tr],groups[:ncal])];proper=tr[~np.isin(g[tr],groups[:ncal])]
    assert not set(g[proper])&set(g[calibration]) and not set(g[tr])&set(g[te])
    config,sa_oof,hgb_oof,losses=choose(x,y,g,proper)
    both=np.r_[calibration,te];methods=[];lower=[];upper=[]
    sampled=np.array([rng.choice(np.flatnonzero(g[calibration]==s)) for s in groups[:ncal]])
    for label,selected,oof in [('SA',config,sa_oof),('HGB',('HGB',0),hgb_oof)]:
        pred=one(x,y,g,proper,both,selected)
        trainfeatures=np.full((len(proper),4),np.nan)
        for it,iv in GroupKFold(5).split(x[proper],y[proper],g[proper]):
            trainfeatures[iv]=geometry(x,g,proper[it],proper[iv],oof[iv],selected)
        difficulty=make_pipeline(StandardScaler(),Ridge(alpha=1))
        difficulty.fit(trainfeatures,np.log(abs(y[proper]-oof)+.001))
        features=geometry(x,g,proper,both,pred,selected)
        scale=np.exp(np.clip(difficulty.predict(features),-10,10))
        residual=abs(y[calibration]-pred[:len(calibration)])
        scores=residual/scale[:len(calibration)]
        maxscores=np.array([scores[g[calibration]==s].max() for s in groups[:ncal]])
        widths={
            'source_sample_scaled':quantile(scores[sampled])*scale[len(calibration):],
            'source_max_scaled':quantile(maxscores)*scale[len(calibration):],
            'record_calibrated_scaled':quantile(scores)*scale[len(calibration):],
            'source_sample_unscaled':np.full(len(te),quantile(residual[sampled]))}
        for method,width in widths.items():
            methods.append(label+'_'+method)
            lower.append(pred[len(calibration):]-width);upper.append(pred[len(calibration):]+width)
    lo,hi=cvplus(x,y,g,tr,te,SEED+77+rep*5+fold)
    methods.append('original_LGBM_record_weighted_group_CVplus');lower.append(lo);upper.append(hi)
    out.parent.mkdir(exist_ok=True)
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,row=te,y=y[te],group=g[te],methods=methods,lower=lower,upper=upper,
                        proper_indices=proper,calibration_indices=calibration,sampled_calibration_rows=calibration[sampled],
                        selected=str(config),inner_losses=losses,protocol_hash=verify_lock(),
                        geometry_note='actual kNN/QP weights; fixed 10NN covariate proxy for trees',
                        elapsed=time.perf_counter()-tick)
    tmp.replace(out);return f'{out.name} selected={config} elapsed={time.perf_counter()-tick:.1f}'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repeats',type=int,default=20)
    parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
    jobs=[(n,r,f) for n in ['BCCD','AAC','RAC'] for r in range(args.repeats) for f in range(5)]
    state=dict(total=len(jobs),completed=[],failed={})
    for attempt in range(2):
        retry=[]
        with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
            pending={pool.submit(cell,j):j for j in jobs}
            for fut in concurrent.futures.as_completed(pending):
                j=pending[fut]
                try:print(fut.result(),flush=True);state['completed'].append(str(j));state['failed'].pop(str(j),None)
                except Exception as e:state['failed'][str(j)]=repr(e);retry.append(j);print(j,repr(e),flush=True)
                tmp=ROOT/'status_P3.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(ROOT/'status_P3.json')
        jobs=retry
        if not jobs:break
    if state['failed']:raise SystemExit(1)
if __name__=='__main__':main()
