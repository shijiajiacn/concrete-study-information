from salp import *
import argparse,itertools,time,traceback,concurrent.futures,logging,subprocess

def gp_predict(a,z,y,g,h,config):
    import gpboost as gpb
    rate,rounds,leaves=config
    # One shared encoding prevents collisions between train and new labels.
    allg=np.unique(np.r_[g,h]);gt=np.searchsorted(allg,g);gz=np.searchsorted(allg,h)
    gp=gpb.GPModel(group_data=gt[:,None],likelihood='gaussian',num_parallel_threads=1,seed=SEED)
    model=gpb.train(dict(objective='regression_l2',learning_rate=rate,num_leaves=leaves,min_data_in_leaf=20,lambda_l2=1,line_search_step_length=True,num_threads=1,verbose=-1,seed=SEED),gpb.Dataset(a,label=y),num_boost_round=rounds,gp_model=gp)
    return np.asarray(model.predict(data=z,group_data_pred=gz[:,None],predict_var=False)['response_mean'])

def merf_predict(a,z,y,g,h,config):
    from merf import MERF
    logging.getLogger('merf.merf').setLevel(logging.ERROR)
    leaf,iterations=config
    rf=RandomForestRegressor(n_estimators=300,min_samples_leaf=leaf,random_state=SEED,n_jobs=1)
    fit=MERF(fixed_effects_model=rf,max_iterations=iterations).fit(a,np.ones((len(a),1)),pd.Series(g),y)
    return fit.predict(z,np.ones((len(z),1)),pd.Series(h))

def quota(a,z,y,g):
    from sklearn.metrics import pairwise_distances
    ids=np.argsort(pairwise_distances(z,a),axis=1,kind='stable');out={}
    for m in [10,5,3,2,1]:
        vals=[]
        for ii in ids:
            count={};chosen=[]
            for j in ii:
                s=g[j]
                if count.get(s,0)<m:chosen.append(j);count[s]=count.get(s,0)+1
                if len(chosen)==10:break
            vals.append(np.mean(y[chosen]))
        out[m]=np.asarray(vals)
    return out

def cell(job):
    name,rep,protocol,family,fold=job
    h=lock();out=ROOT/f'results/cells/{name}_{protocol}_{family}_r{rep:02d}_f{fold}.npz'
    x,y,g=load(name);tr,te=splits(g,rep,protocol)[fold]
    if out.exists():
        with np.load(out,allow_pickle=False) as v:
            assert str(v['protocol_hash'])==h
            assert np.array_equal(v['row'],te) and np.array_equal(v['train_indices'],tr)
        return dict(job=job,cached=True)
    check=json.loads((ROOT/'results/correctness.json').read_text(encoding='utf-8'))
    assert all(check[k]['passed'] for k in ['theorem','zero_limits','GPBoost_synthetic'])
    tick=time.perf_counter();gt=g[tr]
    assert protocol!='study' or not set(gt)&set(g[te])
    payload={};oof=np.zeros(len(tr));loss={};selected={};configs=GRID
    if family in ['GPBoost','MERF']:
        configs=list(itertools.product([.03,.06,.1],[200,500],[15,31])) if family=='GPBoost' else list(itertools.product([3,10],[10,20]))
        fn=gp_predict if family=='GPBoost' else merf_predict
        costs=np.zeros(len(configs))
        for it,iv in GroupKFold(5).split(x[tr],y[tr],gt):
            a,z=transform(x[tr[it]],x[tr[iv]])
            for j,c in enumerate(configs):costs[j]+=np.sum((fn(a,z,y[tr[it]],g[tr[it]],g[tr[iv]],c)-y[tr[iv]])**2)
        c=configs[int(np.argmin(costs))];a,z=transform(x[tr],x[te]);p=fn(a,z,y[tr],gt,g[te],c)
        payload.update(prediction=p,selected=json.dumps(c),cv_losses=costs/len(tr))
    elif family=='HGB':
        a,z=transform(x[tr],x[te]);p=HistGradientBoostingRegressor(max_iter=200,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=SEED).fit(a,y[tr]).predict(z)
        payload['prediction']=p
    else:
        if family=='kNN':configs=[10,5,3,2,1]
        for mode,inner in [('group',list(GroupKFold(5).split(x[tr],y[tr],gt))),('random',list(KFold(5,shuffle=True,random_state=SEED+rep).split(tr)))]:
            costs=np.zeros(len(configs))
            for it,iv in inner:
                tt,vv=tr[it],tr[iv];a,z=transform(x[tt],x[vv])
                ps=quota(a,z,y[tt],g[tt]) if family=='kNN' else predictions(family,a,z,y[tt],g[tt],configs)
                for j,c in enumerate(configs):
                    pp=ps[c] if family=='kNN' else ps[c][0];costs[j]+=np.sum((pp-y[vv])**2)
                if mode=='group' and family!='kNN':oof[iv]=ps[0][0]
            selected[mode]=configs[int(np.argmin(costs))];loss[mode]=costs/len(tr)
        a,z=transform(x[tr],x[te]);basek=10 if family=='kNN' else 0
        if family=='kNN':
            ps=quota(a,z,y[tr],gt);payload.update(baseline=ps[10],prediction=ps[selected['group']],random_prediction=ps[selected['random']])
        else:
            selected['reml']=reml_ratio(y[tr]-oof,gt)
            ps=predictions(family,a,z,y[tr],gt,list(dict.fromkeys([0,*selected.values()])),geometry=True)
            payload.update(baseline=ps[0][0],baseline_q=ps[0][1],prediction=ps[selected['group']][0],q=ps[selected['group']][1],random_prediction=ps[selected['random']][0],reml_prediction=ps[selected['reml']][0])
        payload.update(selected=json.dumps(selected),cv_losses_group=loss['group'],cv_losses_random=loss['random'])
    assert all(np.isfinite(v).all() for k,v in payload.items() if isinstance(v,np.ndarray))
    code_hash=sha(Path(__file__));payload.update(row=te,train_indices=tr,y=y[te],group=g[te].astype(str),protocol_hash=h,utc=utc(),elapsed=time.perf_counter()-tick,code_hash=code_hash,implementation_hash=sha(ROOT/'code/salp.py'),amendment_hash=sha(ROOT/'PREREG_v5_AMENDMENT.md'))
    out.parent.mkdir(exist_ok=True,parents=True);tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,**payload);tmp.replace(out)
    return dict(job=job,seconds=time.perf_counter()-tick,selected=selected)

def main():
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=['BCCD']);p.add_argument('--families',nargs='+',default=['RF','GBM','kNN','HGB','GPBoost','MERF']);p.add_argument('--protocols',nargs='+',default=['study','record']);p.add_argument('--repeats',type=int,default=20);p.add_argument('--folds',nargs='+',type=int,default=list(range(5)));p.add_argument('--workers',type=int,default=4);p.add_argument('--tag',default='production');a=p.parse_args()
    jobs=list(itertools.product(a.datasets,range(a.repeats),a.protocols,a.families,a.folds));state=dict(utc=utc(),args=vars(a),total=len(jobs),completed=[],failed={})
    path=ROOT/f'status_{a.tag}.json';pending=jobs
    for attempt in range(2):
        retry=[]
        with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
            fs={pool.submit(isolated,j):j for j in pending}
            for f in concurrent.futures.as_completed(fs):
                j=fs[f];key='|'.join(map(str,j))
                try:
                    result=f.result();state['completed'].append(key);state['failed'].pop(key,None);print(json.dumps(result),flush=True)
                except Exception as ex:
                    retry.append(j);state['failed'][key]=repr(ex);print(key,repr(ex),flush=True)
                state['updated']=utc();dump(path,state)
        pending=retry
        if not pending:break
    if pending:raise SystemExit(1)
def isolated(job):
    # Native failures affect one cell only, not other queued/fitting cells.
    out=ROOT/f'results/cells/{job[0]}_{job[2]}_{job[3]}_r{job[1]:02d}_f{job[4]}.npz'
    if out.exists():return cell(job)
    process=subprocess.run([sys.executable,str(Path(__file__)),'--cell',json.dumps(job)],capture_output=True,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if process.returncode:
        dump(ROOT/f'results/errors/{out.stem}_{int(time.time()*1000)}.json',dict(job=job,returncode=process.returncode,stdout=process.stdout,stderr=process.stderr,utc=utc()))
        raise RuntimeError(f'Isolated cell exit={process.returncode}: {process.stderr[-1000:]}')
    return json.loads(process.stdout.strip().splitlines()[-1])
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--cell':print(json.dumps(cell(tuple(json.loads(sys.argv[2])))),flush=True)
    else:main()
