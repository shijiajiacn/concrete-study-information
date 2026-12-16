"""Independently aggregate saved predictions; never imports fitting modules."""
from pathlib import Path
import sys,json,hashlib,datetime,re
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parent/'task_brief_v2_validation/.analysis_env'))
import numpy as np,pandas as pd
S=20261009
def interval(err1,err2,g,level):
    groups,c=np.unique(g,return_inverse=True);n=np.bincount(c)
    a=np.bincount(c,weights=err1);b=np.bincount(c,weights=err2);rng=np.random.default_rng(S)
    gain=[];rd=[]
    for _ in range(2000):
        ids=rng.integers(0,len(groups),len(groups));den=n[ids].sum();aa=a[ids].sum()/den;bb=b[ids].sum()/den
        gain.append(aa-bb);rd.append(np.sqrt(bb)-np.sqrt(aa))
    al=(1-level)/2
    return np.quantile(gain,[al,1-al]).tolist(),np.quantile(rd,[al,1-al]).tolist()
def main():
    plan=json.loads((R/'execution_plan.json').read_text(encoding='utf-8')) if (R/'execution_plan.json').exists() else dict(jobs=[dict(dataset='BCCD',repeats=20)])
    rows=[];details=[];issues=[];frames={}
    for j in plan['jobs']:
        name=j['dataset'];reps=j['repeats']
        for protocol in ['study','record']:
            for family in ['RF','GBM','kNN','HGB','GPBoost','MERF']:
                paths=[R/f'results/cells/{name}_{protocol}_{family}_r{r:02d}_f{f}.npz' for r in range(reps) for f in range(5)]
                present=sum(p.exists() for p in paths)
                if present<len(paths):
                    details.append(dict(dataset=name,protocol=protocol,family=family,status='not_complete',cells=present,expected=len(paths)));continue
                records=[];selections=[]
                for r in range(reps):
                    for f in range(5):
                        p=paths[r*5+f]
                        with np.load(p,allow_pickle=False) as v:
                            if str(v['protocol_hash'])!=(R/'PREREG_v5.sha256').read_text().split()[0]:raise ValueError('protocol hash '+str(p))
                            z=dict(row=v['row'],repeat=r,source=v['group'],truth=v['y'],prediction=v['prediction'])
                            for key in ['baseline','random_prediction','reml_prediction','q','baseline_q']:
                                if key in v:z[key]=v[key]
                            frame=pd.DataFrame(z);records.append(frame)
                            if 'selected' in v:selections.append(json.loads(str(v['selected'])))
                data=pd.concat(records,ignore_index=True)
                count=data.groupby(['repeat','row']).size();assert count.eq(1).all()
                Ns=data.groupby('repeat').size();assert Ns.nunique()==1
                assert data.groupby('row').repeat.nunique().eq(reps).all()
                assert data.groupby('row').truth.nunique().eq(1).all()
                assert np.isfinite(data[['prediction','truth']].to_numpy()).all()
                data['e']=(data.prediction-data.truth)**2
                rec=data.groupby('row').agg(e=('e','mean'),source=('source','first'))
                row=dict(dataset=name,protocol=protocol,family=family,repeats=reps,rows=len(rec),sources=rec.source.nunique(),RMSE=float(np.sqrt(rec.e.mean())),MSE=float(rec.e.mean()))
                for key,prefix,level in [('baseline','H1',.975),('random_prediction','H2',1-.05/3),('reml_prediction','H4',.95)]:
                    if key not in data:continue
                    ekey=(data[key]-data.truth)**2
                    if key=='reml_prediction':
                        if 'baseline' not in data:continue
                        compare=(data.baseline-data.truth)**2;target=ekey
                    else:compare=ekey;target=data.e
                    by=pd.DataFrame(dict(row=data.row,compare=compare,target=target)).groupby('row').mean()
                    ci,_=interval(by['compare'].to_numpy(),by.target.to_numpy(),rec.source.to_numpy(),level)
                    nominal,_=interval(by['compare'].to_numpy(),by.target.to_numpy(),rec.source.to_numpy(),.95)
                    row.update({prefix+'_gain':float((by['compare']-by.target).mean()),prefix+'_CI_low':ci[0],prefix+'_CI_high':ci[1],prefix+'_nominal95_low':nominal[0],prefix+'_nominal95_high':nominal[1]})
                    if key=='baseline':row['baseline_RMSE']=float(np.sqrt(by['compare'].mean()))
                if 'q' in data:
                    row['q']=float(data.q.mean());row['baseline_q']=float(data.baseline_q.mean());row['mean_effective_studies']=float((1/data.q).mean())
                for rep,sub in data.groupby('repeat'):
                    details.append(dict(dataset=name,protocol=protocol,family=family,repeat=int(rep),MSE=float(sub.e.mean()),gain=float(((sub.baseline-sub.truth)**2-sub.e).mean()) if 'baseline' in sub else None,delta_q=float((sub.q-sub.baseline_q).mean()) if 'q' in sub else None))
                rows.append(row);frames[(name,protocol,family)]=data
                (R/f'results/selections_{name}_{protocol}_{family}.json').write_text(json.dumps(selections,indent=2),encoding='utf-8')
    for row in rows:
        key=(row['dataset'],row['protocol'],'HGB')
        own=frames[(row['dataset'],row['protocol'],row['family'])]
        if key in frames:
            a=frames[key].groupby('row').agg(e=('e','mean'),source=('source','first'));b=own.groupby('row').e.mean()
            _,ci=interval(a.e.to_numpy(),b.to_numpy(),a.source.to_numpy(),.95)
            row.update(RMSE_minus_HGB=row['RMSE']-np.sqrt(a.e.mean()),RMSE_minus_HGB_CI_low=ci[0],RMSE_minus_HGB_CI_high=ci[1])
    out=pd.DataFrame(rows);out.to_csv(R/'results/summary_v5.csv',index=False);pd.DataFrame(details).to_csv(R/'results/completeness_and_repeats.csv',index=False)
    h1=[];h2=[];externals=['AACclean','RACclean','SCM']
    for f in ['RF','GBM','kNN']:
        bb=next((q for q in rows if q['dataset']=='BCCD' and q['protocol']=='study' and q['family']==f),None)
        for endpoint,bucket in [('H1',h1),('H2',h2)]:
            if endpoint=='H1' and f=='kNN':continue
            ee=[q for q in rows if q['dataset'] in externals and q['protocol']=='study' and q['family']==f]
            complete=bool(bb and len(ee)==len(externals));positive=sum(q.get(endpoint+'_gain',0)>0 for q in ee)
            bucket.append(dict(family=f,status='not_complete' if not complete else ('criterion_met_with_provenance_caveat' if bb.get(endpoint+'_CI_low',-np.inf)>0 and positive>=2 else 'criterion_not_met'),BCCD=bb,external_positive=positive,external_complete=len(ee)))
    report=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),H1=h1,H2=h2,rows=len(rows),all_complete=not any(d.get('status')=='not_complete' for d in details),issues=issues,interval_scope='Source-cluster conditional on saved fits; repeated partitions are not independent experiments.',external_scope='AACclean/RACclean already exposed; only SCM newly downloaded; unresolved comparator sources leave overlap uncertainty.')
    (R/'results/endpoint_decisions.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    # Confirm that every original v4 byte remains unchanged; list new files separately.
    snap=json.loads((R/'v4_preservation_snapshot.json').read_text(encoding='utf-8'));changed=[]
    for path,digest in snap.items():
        p=R.parent/'v4_delivery'/path
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:changed.append(path)
    (R/'results/v4_preservation_audit.json').write_text(json.dumps(dict(utc=report['utc'],checked=len(snap),changed=changed,passed=not changed),indent=2),encoding='utf-8')
    assert not changed,changed
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
