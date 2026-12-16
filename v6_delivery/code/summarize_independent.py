"""Independent aggregation: deliberately imports no fitting/production code."""
from pathlib import Path
import sys,json,hashlib,datetime
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R.parent/'task_brief_v2_validation/.analysis_env'))
import numpy as np
import pandas as pd
def main():
    records=[];counts={};issues=[]
    for p in sorted((R/'results/cells').glob('*.json')):
        v=json.loads(p.read_text());name,fam,rep,fold=v['job'];counts[(name,fam)]=counts.get((name,fam),0)+1
        assert v['prereg_hash']==hashlib.sha256((R/'PREREG_v6.md').read_bytes()).hexdigest()
        for row in v['rows']:
            if row['valid_draws']:records.append(dict(dataset=name,family=fam,rep=rep,fold=fold,**row))
            else:issues.append(dict(dataset=name,family=fam,rep=rep,fold=fold,**row))
    if not records:return
    d=pd.DataFrame(records);d.to_csv(R/'results/study_draw_averages.csv',index=False);pd.DataFrame(issues).to_csv(R/'results/empty_draw_cells.csv',index=False)
    summary=[]
    for (name,fam,k,dedup),z in d.groupby(['dataset','family','k','dedup']):
        s=z.groupby('group')[['base','blup','unshrunk','theory','eval_n']].mean();n=len(s);seed=int(hashlib.sha256(f'{name}|{fam}|{k}|{dedup}|20261022'.encode()).hexdigest()[:16],16);rng=np.random.default_rng(seed);ii=rng.integers(n,size=(2000,n));a=s.base.to_numpy();b=s.blup.to_numpy();gain=1-b[ii].mean(axis=1)/a[ii].mean(axis=1);ci=np.quantile(gain,[.025,.975]);rmse=np.quantile(np.sqrt(b[ii].mean(axis=1)),[.025,.975]);base_rmse=np.quantile(np.sqrt(a[ii].mean(axis=1)),[.025,.975]);theory=float(s.theory.mean());actual=float(b.mean())
        summary.append(dict(dataset=name,family=fam,k=int(k),dedup=bool(dedup),outer_cells=counts[(name,fam)],complete=counts[(name,fam)]==100,studies=n,base_MSE=float(a.mean()),BLUP_MSE=actual,unshrunk_MSE=float(s.unshrunk.mean()),gain=float(1-b.mean()/a.mean()),CI_low=float(ci[0]),CI_high=float(ci[1]),base_RMSE=float(np.sqrt(a.mean())),BLUP_RMSE=float(np.sqrt(b.mean())),RMSE_CI_low=float(rmse[0]),RMSE_CI_high=float(rmse[1]),base_RMSE_CI_low=float(base_rmse[0]),base_RMSE_CI_high=float(base_rmse[1]),theory_MSE=theory,theory_relative_error=abs(theory/actual-1),record_weighted_BLUP_MSE=float(np.average(b,weights=s.eval_n))))
    q=pd.DataFrame(summary);q.to_csv(R/'results/C1_C2_summary.csv',index=False)
    primary=q[(q.family=='HGB')&(q.k==3)&q.dedup&q.dataset.isin(['BCCD','AACclean','RACclean','SCM'])];decisions={'H6':'pending','H7':'pending','H8':'pending','H9':'pending','H11':'pending','secondary_unimplemented':['CV shrinkage','two-parameter ridge','augmentation','MERF-native','SA-kNN and MERF C1 calibration']}
    if len(primary)==4 and primary.complete.all():
        bb=primary[primary.dataset=='BCCD'].iloc[0];ext=primary[primary.dataset!='BCCD'];decisions['H6']=bool(bb.gain>=.2 and bb.CI_low>0 and ((ext.gain>0)&(ext.CI_low>0)).sum()>=2)
        h7=q[(q.family=='HGB')&q.k.isin([1,2,3,5])&q.dedup&q.dataset.isin(['BCCD','AACclean','RACclean','SCM'])];decisions['H7']=bool(len(h7)==16 and h7.complete.all() and h7.theory_relative_error.median()<=.2);decisions['H7_median_error']=float(h7.theory_relative_error.median())
    intervals=[]
    for p in (R/'results/intervals').glob('*.json'):
        v=json.loads(p.read_text());name,rep,fold=v['job']
        for row in v.get('rows',[]):intervals.append(dict(dataset=name,rep=rep,fold=fold,**row))
    if intervals:
        z=pd.DataFrame(intervals);z=z.groupby(['dataset','rep','group','k','dedup'])[['coverage','base_coverage','width','base_width','finite']].mean().reset_index();z=z.groupby(['dataset','group','k','dedup'])[['coverage','base_coverage','width','base_width','finite']].mean().reset_index();s=z.groupby(['dataset','k','dedup'])[['coverage','base_coverage','width','base_width','finite']].mean().reset_index();s.to_csv(R/'results/C3_summary.csv',index=False)
        # All400 saved cells required before formal H8 adjudication.
        if len(list((R/'results/intervals').glob('*.json')))==400:
            h=s[(s.k==3)&s.dedup];passed=h[(h.coverage>=.93)&(h.coverage<=.97)&(h.width<=.8*h.base_width)&np.isfinite(h.width)&np.isfinite(h.base_width)];decisions['H8']=bool('BCCD' in set(passed.dataset) and len(passed)>=2)
    if (R/'results/H11_decision.json').exists():decisions['H11']=json.loads((R/'results/H11_decision.json').read_text())['H11']
    (R/'results/endpoint_decisions.json').write_text(json.dumps(decisions,indent=2),encoding='utf-8');print(json.dumps(decisions,indent=2));print(primary[['dataset','outer_cells','gain','CI_low','CI_high']].to_string(index=False))
if __name__=='__main__':main()
