"""Fold-local implementations. No target responses enter prediction geometry."""
from pathlib import Path
import sys, os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
SOURCE_V3=BASE/'manuscript_validated_v3_20261020'
if not SOURCE_V3.is_dir():SOURCE_V3=ROOT/'inputs/v3'
sys.path.insert(0,str(BASE/'task_brief_v2_validation/.analysis_env'))
if (ROOT/'.analysis_env').is_dir():sys.path.insert(0,str(ROOT/'.analysis_env'))
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GroupKFold,KFold
from threadpoolctl import threadpool_limits
threadpool_limits(1)
SEED=20261009
COLS=['cement','slag','fly_ash','silica_fume','limestone_powder','calcined_clay','water','superplasticizer','coarse_aggregate','fine_aggregate','age_days','curing_temp_C','curing_RH_pct','specimen_volume','aspect_ratio','is_cylindrical','wb','binder_total','scm_ratio','sp_ratio','sand_ratio','paste_volume','agg_total','log_age']
def load(name):
    if name=='BCCD':
        d=pd.read_csv(SOURCE_V3/'source_package/reproducibility/data/D28.csv')
        d=d[d.dataset=='BCCD'].reset_index(drop=True);cols=COLS
    elif name=='AAC':
        from audit_inputs import MASS,DESCRIPTORS
        d=pd.read_csv(ROOT/'data/AAC_fixed.csv');cols=MASS+DESCRIPTORS
    elif name in ['RAC','RACdedup']:
        d=pd.read_csv(ROOT/'data/RAC.csv')
        cols=[c for c in d.columns if c not in ['source_study_id','strength_cube_eq','original_row']]
        if name=='RACdedup':d=d.drop_duplicates(cols,keep='first').reset_index(drop=True)
    elif name=='AAC_old':
        from audit_inputs import MASS,DESCRIPTORS
        d=pd.read_csv(SOURCE_V3/'results/T8_AAC_analysis.csv');cols=MASS+DESCRIPTORS
    else: raise ValueError(name)
    return d[cols].to_numpy(float),d.strength_cube_eq.to_numpy(float),d.source_study_id.astype(str).to_numpy()
def study_splits(g,seed):
    groups,c=np.unique(g,return_inverse=True);sizes=np.bincount(c);rng=np.random.default_rng(seed)
    totals=np.zeros(5,int);a=np.zeros(len(groups),int)
    for j in rng.permutation(len(groups)):
        f=rng.choice(np.flatnonzero(totals==totals.min()));a[j]=f;totals[f]+=sizes[j]
    for f in range(5): yield np.flatnonzero(a[c]!=f),np.flatnonzero(a[c]==f)
def transform(a,z):
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    sc=StandardScaler()
    return sc.fit_transform(imp.fit_transform(a)),sc.transform(imp.transform(z))
def neighbors(a,z,g):
    D=pairwise_distances(z,a)
    ids=np.argsort(D,axis=1,kind='stable')
    return ids,np.take_along_axis(D,ids,axis=1),g[ids]
def quota_predictions(a,z,y,g):
    ids,ds,gs=neighbors(a,z,g);out={}
    for m in [10,5,3,2,1]:
        pred=[];geom=[]
        for ii,dd,gg in zip(ids,ds,gs):
            count={};chosen=[]
            for j,s in enumerate(gg):
                if count.get(s,0)<m:
                    chosen.append(j);count[s]=count.get(s,0)+1
                if len(chosen)==10:break
            n=len(chosen);p=y[ii[chosen]].mean()
            pred.append(p);geom.append([sum((v/n)**2 for v in count.values()),1/n,dd[chosen].mean(),n])
        out[m]=(np.array(pred),np.array(geom))
    return out
def qp_weights(d,g,l1,l2):
    from qp_solver import solve
    return solve(d,g,l1,l2)
def qp_predictions(a,z,y,g,configs):
    ids,ds,gs=neighbors(a,z,g);ids=ids[:,:50];ds=ds[:,:50];gs=gs[:,:50]
    out={}
    for l1,l2 in configs:
        pp=[];geo=[]
        for ii,dd,gg in zip(ids,ds,gs):
            w=qp_weights(dd,gg,l1,l2)
            q=float(w@(gg[:,None]==gg[None,:])@w)
            pp.append(w@y[ii]);geo.append([q,w@w,w@dd,len(w)])
        out[(l1,l2)]=(np.array(pp),np.array(geo))
    return out
def model(name,alpha=0):
    if name=='RF':return RandomForestRegressor(n_estimators=300,min_samples_leaf=3,n_jobs=1,random_state=SEED)
    if name=='HGB':return HistGradientBoostingRegressor(max_iter=200,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=SEED)
    raise ValueError(name)
def weighted_predict(name,a,z,y,g,alpha):
    _,c=np.unique(g,return_inverse=True);w=np.bincount(c)[c].astype(float)**(-alpha);w/=w.mean()
    m=model(name);m.fit(a,y,sample_weight=w)
    return m.predict(z)
def cluster_forest(a,z,y,g):
    groups=np.unique(g);rng=np.random.default_rng(SEED);pred=np.zeros(len(z))
    index=[np.flatnonzero(g==s) for s in groups]
    for j in range(300):
        draws=rng.integers(0,len(groups),size=len(groups))
        ii=np.concatenate([index[k] for k in draws])
        m=DecisionTreeRegressor(min_samples_leaf=3,random_state=SEED+j)
        m.fit(a[ii],y[ii]);pred+=m.predict(z)/300
    return pred
