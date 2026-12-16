"""Background completion of numerical summaries; manuscript remains an agent task."""
from pathlib import Path
import sys,json,time,subprocess,hashlib,datetime,traceback
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True
sys.path.insert(0,str(R.parent/'task_brief_v2_validation/.analysis_env'))
import numpy as np
import pandas as pd
def read(p):return json.loads(p.read_text())
def ready():
    try:
        a=read(R/'status_primary.json');b=read(R/'status_leaves.json');c=read(R/'status_secondary.json')
        return a['phase']!='running_C1_C2_training_only' and b['complete']+len(b['errors'])==b['total'] and c['completed']+len(c['errors'])==c['total']
    except (FileNotFoundError,json.JSONDecodeError):return False
def main():
    while not ready():time.sleep(30)
    for script in ['random_split_diagnostic.py','summarize_independent.py']:subprocess.run([sys.executable,'-B',str(R/'code'/script)],check=True)
    learning=[];leaves=[];secondary=[]
    for kind,target in [('learning',learning),('leaves',leaves),('secondary',secondary)]:
        for p in (R/'results'/kind).glob('*.json'):
            v=read(p)
            for row in v['rows']:target.append(dict(dataset=v['job'][0],**({'family':v['job'][1]} if kind=='secondary' else {}),**row))
    if learning:
        d=pd.DataFrame(learning);z=d.groupby(['dataset','group','fraction'])[['mse','studies']].mean().reset_index();s=z.groupby(['dataset','fraction'])[['mse','studies']].mean().reset_index();s.to_csv(R/'results/C4_summary.csv',index=False)
        c=pd.read_csv(R/'results/C1_C2_summary.csv');equiv=[]
        for name,a in s.groupby('dataset'):
            slope,intercept=np.polyfit(1/a.studies,a.mse,1);target=float(c[(c.dataset==name)&(c.family=='HGB')&(c.k==3)&c.dedup].BLUP_MSE.iloc[0]);minimum=float(a.studies.min());maximum=float(a.studies.max());den=target-intercept
            estimate=slope/den if den>0 and slope>0 else None
            result='not interpretable: nonpositive learning slope' if slope<=0 else 'beyond observed 100% training-study range' if estimate is None or estimate>maximum or target<intercept+slope/maximum else 'within observed range' if estimate>=minimum else 'below observed minimum'
            equiv.append(dict(dataset=name,slope=float(slope),intercept=float(intercept),local_k3_MSE=target,equivalent_studies=float(estimate) if result=='within observed range' else None,result=result))
        (R/'results/C4_equivalence.json').write_text(json.dumps(equiv,indent=2),encoding='utf-8')
    if leaves:
        d=pd.DataFrame(leaves);summary=[]
        for (name,fam),z in d.groupby(['dataset','family']):summary.append(dict(dataset=name,family=fam,leaves=len(z),single_study_fraction=float((z.studies==1).mean()),one_or_two_fraction=float((z.studies<=2).mean()),mean_distinct=float(z.studies.mean()),mean_effective=float(z.effective.mean()),occupancy_weighted_effective=float(np.average(z.effective,weights=z.occupancy))))
        pd.DataFrame(summary).to_csv(R/'results/leaf_summary.csv',index=False)
    if secondary:
        d=pd.DataFrame(secondary);s=d.groupby(['dataset','family','group','k','dedup'])[['cv_MSE','ridge_MSE']].mean().reset_index().groupby(['dataset','family','k','dedup'])[['cv_MSE','ridge_MSE']].mean().reset_index();s.to_csv(R/'results/secondary_summary.csv',index=False)
    decisions=read(R/'results/endpoint_decisions.json');decisions['H9']='reported: descriptive, no success threshold';decisions['secondary_unimplemented']=['BCCD retraining augmentation','MERF-native','SA-kNN and MERF C1 calibration'];(R/'results/endpoint_decisions.json').write_text(json.dumps(decisions,indent=2),encoding='utf-8')
    inventory=read(R/'input_preservation_baseline.json')['files'];changed=[]
    for name,h in inventory.items():
        p=R.parent/name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:changed.append(name)
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),phase='numerical_outputs_finished_manuscript_pending',protected_files=len(inventory),changed_inputs=changed,preservation_passed=not changed,primary=read(R/'status_primary.json'),C3=read(R/'status_C3.json'),C4=read(R/'status_C4.json'),leaves=read(R/'status_leaves.json'),secondary=read(R/'status_secondary.json'))
    (R/'status_overall.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        (R/'finalizer_error.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
