"""No imports from production modules. Refit five deterministic benchmark cells."""
from pathlib import Path
import sys,os,json,datetime,hashlib,re
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
R=Path(__file__).resolve().parents[1];B=R.parent
sys.path.insert(0,str(B/'task_brief_v2_validation/.analysis_env'));sys.path.append(str(B/'v4_delivery/.solver_env'))
sys.path.append(str(R/'.competitor_env'))
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits
threadpool_limits(1)
S=20261009
d=pd.read_csv(B/'v4_delivery/inputs/v3/source_package/reproducibility/data/D28.csv');d=d[d.dataset=='BCCD'].reset_index(drop=True)
cols=['cement','slag','fly_ash','silica_fume','limestone_powder','calcined_clay','water','superplasticizer','coarse_aggregate','fine_aggregate','age_days','curing_temp_C','curing_RH_pct','specimen_volume','aspect_ratio','is_cylindrical','wb','binder_total','scm_ratio','sp_ratio','sand_ratio','paste_volume','agg_total','log_age']
x=d[cols].to_numpy(float);y=d.strength_cube_eq.to_numpy(float);g=d.source_study_id.astype(str).to_numpy();checks=[]
random_mode='--random' in sys.argv
paths=sorted((R/'results/cells').glob('*.npz'))
if random_mode:paths=list(np.random.default_rng(S).choice(paths,size=5,replace=False))
else:paths=[R/f'results/cells/BCCD_study_{family}_r00_f0.npz' for family in ['RF','GBM','kNN','HGB','GPBoost']]
for p in paths:
    match=re.fullmatch(r'(.+)_(study|record)_(RF|GBM|kNN|HGB|GPBoost|MERF)_r\d+_f\d+',p.stem);name,protocol,family=match.groups()
    if name=='BCCD':frame=d;features=cols
    elif name.startswith('AAC'):
        frame=pd.read_csv(B/'v4_delivery/data/AAC_fixed.csv');features=[c for c in frame if c not in ['source_study_id','strength_cube_eq','original_row']]
    elif name.startswith('RAC'):
        frame=pd.read_csv(B/'v4_delivery/data/RAC.csv');features=[c for c in frame if c not in ['source_study_id','strength_cube_eq','original_row']]
        if name=='RACdedup':frame=frame.drop_duplicates(features,keep='first').reset_index(drop=True)
    else:
        frame=pd.read_csv(R/f'data/{name}.csv');features=json.loads((R/f'data/{name}_schema.json').read_text(encoding='utf-8'))['features']
    if name.endswith('clean'):frame=frame.iloc[json.loads((R/f'data/{name}_rows.json').read_text(encoding='utf-8'))].reset_index(drop=True)
    x=frame[features].to_numpy(float);y=frame.strength_cube_eq.to_numpy(float);g=frame.source_study_id.astype(str).to_numpy()
    with np.load(p,allow_pickle=False) as v:
        tr=v['train_indices'];te=v['row'];expect=v['prediction'];config=json.loads(str(v['selected'])) if 'selected' in v else None
    if protocol=='study':assert not set(g[tr])&set(g[te])
    imp=SimpleImputer(strategy='median',keep_empty_features=True);sc=StandardScaler();a=sc.fit_transform(imp.fit_transform(x[tr]));z=sc.transform(imp.transform(x[te]))
    if family=='RF':
        rf=RandomForestRegressor(n_estimators=300,min_samples_leaf=3,random_state=S,n_jobs=1).fit(a,y[tr]);pred=np.zeros(len(te));k=config['group'];reconstructed=0.
        for tree,ii in zip(rf.estimators_,rf.estimators_samples_):
            trainleaf=tree.apply(a[ii]);testleaf=tree.apply(z);vals={}
            for node in np.unique(testleaf):
                drawn=ii[trainleaf==node];gs,c=np.unique(g[tr[drawn]],return_inverse=True);n=np.bincount(c);means=np.bincount(c,weights=y[tr[drawn]])/n
                w=np.ones(len(n)) if np.isinf(k) else n/(1+k*n);vals[node]=float(w@means/w.sum())
                reconstructed=max(reconstructed,abs(float(n@means/n.sum())-tree.tree_.value[node,0,0]))
            pred+=np.array([vals[node] for node in testleaf])/300
        assert reconstructed<1e-8,reconstructed
    elif family=='GBM':
        k=config['group'];f=np.full(len(tr),y[tr].mean());pred=np.full(len(te),y[tr].mean());rng=np.random.RandomState(S)
        for _ in range(200):
            res=y[tr]-f;t=DecisionTreeRegressor(criterion='friedman_mse',max_leaf_nodes=15,min_samples_leaf=20,max_depth=3,random_state=rng).fit(a,res)
            ll=t.apply(a);v=t.tree_.value[:,0,0].copy()
            for node in np.unique(ll):
                ids=np.flatnonzero(ll==node);gs,c=np.unique(g[tr[ids]],return_inverse=True);n=np.bincount(c);m=np.bincount(c,weights=res[ids])/n;w=np.ones(len(n)) if np.isinf(k) else n/(1+k*n);v[node]=w@m/w.sum()
            f+=.06*v[ll];pred+=.06*v[t.apply(z)]
    elif family=='kNN':
        ids=np.argsort(pairwise_distances(z,a),axis=1,kind='stable');pred=[];m=config['group']
        for row in ids:
            used={};chosen=[]
            for j in row:
                label=g[tr[j]]
                if used.get(label,0)<m:used[label]=used.get(label,0)+1;chosen.append(j)
                if len(chosen)==10:break
            pred.append(y[tr[chosen]].mean())
        pred=np.asarray(pred)
    elif family=='HGB':pred=HistGradientBoostingRegressor(max_iter=200,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=S).fit(a,y[tr]).predict(z)
    elif family=='GPBoost':
        import gpboost as gp
        groups=np.unique(g);gt=np.searchsorted(groups,g[tr]);gz=np.searchsorted(groups,g[te]);rate,rounds,leaves=config
        random=gp.GPModel(group_data=gt[:,None],likelihood='gaussian',num_parallel_threads=1,seed=S)
        model=gp.train(dict(objective='regression_l2',learning_rate=rate,num_leaves=leaves,min_data_in_leaf=20,lambda_l2=1,line_search_step_length=True,num_threads=1,verbose=-1,seed=S),gp.Dataset(a,label=y[tr]),num_boost_round=rounds,gp_model=random)
        pred=model.predict(data=z,group_data_pred=gz[:,None])['response_mean']
    else:
        from merf import MERF
        import logging
        logging.getLogger('merf.merf').setLevel(logging.ERROR)
        leaf,iterations=config
        model=MERF(fixed_effects_model=RandomForestRegressor(n_estimators=300,min_samples_leaf=leaf,random_state=S,n_jobs=1),max_iterations=iterations).fit(a,np.ones((len(a),1)),pd.Series(g[tr]),y[tr])
        pred=model.predict(z,np.ones((len(z),1)),pd.Series(g[te]))
    error=float(np.max(abs(pred-expect)));assert error<1e-6,(family,error)
    checks.append(dict(cell=p.name,max_prediction_difference=error,selected=config));print(checks[-1],flush=True)
(R/('results/independent_random_five_refits.json' if random_mode else 'results/independent_five_refits.json')).write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=checks,passed=True,scope='Final fits, not independent re-selection of nested hyperparameters; '+('five saved cells sampled with fixed seed20261009.' if random_mode else 'first benchmark cells by family.')),indent=2),encoding='utf-8')
