"""Independent retraining of five fixed-seed randomly sampled complete tree cells."""
from pathlib import Path
import sys,os,json
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'task_brief_v2_validation/.analysis_env'))
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor,RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
threadpool_limits(1)
def main():
    paths=sorted(p for p in (ROOT/'results/P1_cells').glob('BCCD_*.npz') if any('_'+f+'_' in p.name for f in ['HGB','RF','clusterRF']))
    chosen=np.random.default_rng(20261020).choice(paths,5,replace=False)
    d=pd.read_csv(ROOT.parent/'manuscript_validated_v3_20261020/source_package/reproducibility/data/D28.csv')
    d=d[d.dataset=='BCCD'].reset_index(drop=True)
    cols='cement slag fly_ash silica_fume limestone_powder calcined_clay water superplasticizer coarse_aggregate fine_aggregate age_days curing_temp_C curing_RH_pct specimen_volume aspect_ratio is_cylindrical wb binder_total scm_ratio sp_ratio sand_ratio paste_volume agg_total log_age'.split()
    X=d[cols].to_numpy();y=d.strength_cube_eq.to_numpy();g=d.source_study_id.astype(str).to_numpy();checks=[]
    for p in chosen:
        family=p.stem.split('_')[2]
        z=np.load(p,allow_pickle=True);tr=z['train_indices'];te=z['row']
        imputer=SimpleImputer(strategy='median',keep_empty_features=True);scaler=StandardScaler()
        a=scaler.fit_transform(imputer.fit_transform(X[tr]));b=scaler.transform(imputer.transform(X[te]))
        results={}
        for kind,alpha in [('baseline',0),('prediction',float(z['selected']) if family!='clusterRF' else 0)]:
            if family=='clusterRF' and kind=='prediction':
                groups=np.unique(g[tr]);rng=np.random.default_rng(20261009);pred=np.zeros(len(te))
                for j in range(300):
                    draws=rng.integers(0,len(groups),size=len(groups))
                    rows=np.concatenate([np.flatnonzero(g[tr]==groups[v]) for v in draws])
                    fit=DecisionTreeRegressor(min_samples_leaf=3,random_state=20261009+j)
                    fit.fit(a[rows],y[tr][rows]);pred+=fit.predict(b)/300
            else:
                _,inv=np.unique(g[tr],return_inverse=True);w=np.bincount(inv)[inv].astype(float)**(-alpha);w/=w.mean()
                fit=HistGradientBoostingRegressor(max_iter=200,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1,early_stopping=False,random_state=20261009) if family=='HGB' else RandomForestRegressor(n_estimators=300,min_samples_leaf=3,n_jobs=1,random_state=20261009)
                fit.fit(a,y[tr],sample_weight=w);pred=fit.predict(b)
            results[kind]=float(np.max(abs(pred-z[kind])))
        assert max(results.values())<1e-9
        checks.append(dict(cell=p.name,differences=results))
    (ROOT/'results/P1_independent_tree_retraining.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
