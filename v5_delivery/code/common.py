from pathlib import Path
import os,sys,json,hashlib,datetime
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
sys.path.insert(0,str(BASE/'task_brief_v2_validation/.analysis_env'))
sys.path.append(str(BASE/'v4_delivery/.solver_env'))
sys.path.append(str(ROOT/'.competitor_env'))
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold,GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
threadpool_limits(1)
SEED=20261009
GRID=[0,.003,.01,.03,.1,.3,1,float('inf')]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8');t.replace(p)
def lock():
    h=sha(ROOT/'PREREG_v5.md');assert h==(ROOT/'PREREG_v5.sha256').read_text().split()[0]
    return h
def load(name):
    v4=BASE/'v4_delivery'
    if name=='BCCD':
        d=pd.read_csv(v4/'inputs/v3/source_package/reproducibility/data/D28.csv');d=d[d.dataset=='BCCD'].reset_index(drop=True)
        cols=['cement','slag','fly_ash','silica_fume','limestone_powder','calcined_clay','water','superplasticizer','coarse_aggregate','fine_aggregate','age_days','curing_temp_C','curing_RH_pct','specimen_volume','aspect_ratio','is_cylindrical','wb','binder_total','scm_ratio','sp_ratio','sand_ratio','paste_volume','agg_total','log_age']
    elif name.startswith('AAC'):
        d=pd.read_csv(v4/'data/AAC_fixed.csv')
        cols=[c for c in d.columns if c not in ['source_study_id','strength_cube_eq','original_row']]
    elif name.startswith('RAC'):
        d=pd.read_csv(v4/'data/RAC.csv')
        cols=[c for c in d.columns if c not in ['source_study_id','strength_cube_eq','original_row']]
        if name=='RACdedup':d=d.drop_duplicates(cols,keep='first').reset_index(drop=True)
    else:
        note=ROOT/f'DATA_ADMISSION_{name}.md'
        assert sha(note)==note.with_suffix('.sha256').read_text().split()[0]
        meta=json.loads((ROOT/f'data/{name}_schema.json').read_text(encoding='utf-8'))
        d=pd.read_csv(ROOT/f'data/{name}.csv');cols=meta['features']
    if name.endswith('clean'):
        p=ROOT/f'data/{name}_rows.json';note=ROOT/f'DATA_ADMISSION_{name}.md'
        assert sha(note)==(note.with_suffix('.sha256')).read_text().split()[0]
        ii=json.loads(p.read_text(encoding='utf-8'));d=d.iloc[ii].reset_index(drop=True)
    return d[cols].to_numpy(float),d.strength_cube_eq.to_numpy(float),d.source_study_id.astype(str).to_numpy()
def transform(a,z):
    imp=SimpleImputer(strategy='median',keep_empty_features=True);sc=StandardScaler()
    return sc.fit_transform(imp.fit_transform(a)),sc.transform(imp.transform(z))
def splits(g,rep,protocol):
    if protocol=='record':return list(KFold(5,shuffle=True,random_state=SEED+rep).split(g))
    groups,c=np.unique(g,return_inverse=True);sizes=np.bincount(c);rng=np.random.default_rng(SEED+rep)
    totals=np.zeros(5,int);assign=np.zeros(len(groups),int)
    for j in rng.permutation(len(groups)):
        f=rng.choice(np.flatnonzero(totals==totals.min()));assign[j]=f;totals[f]+=sizes[j]
    return [(np.flatnonzero(assign[c]!=f),np.flatnonzero(assign[c]==f)) for f in range(5)]
