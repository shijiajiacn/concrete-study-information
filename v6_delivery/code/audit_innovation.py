"""Post-result descriptive synthesis. No refitting or new confirmatory endpoints."""
from pathlib import Path
import sys,json,datetime
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R.parent/'task_brief_v2_validation/.analysis_env'))
import pandas as pd
import numpy as np

primary=['BCCD','AACclean','RACclean','SCM']
d=pd.read_csv(R/'results/C1_C2_summary.csv')
s=pd.read_csv(R/'results/secondary_summary.csv')
m=d.merge(s,on=['dataset','family','k','dedup'])
m=m[m.dataset.isin(primary)&m.dedup]
out={'scope':'Post-result interpretation audit; existing endpoints unchanged; no new empirical hypothesis tests.', 'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
cols=['dataset','family','studies','base_MSE','BLUP_MSE','unshrunk_MSE','cv_MSE','ridge_MSE','gain','CI_low','CI_high']
out['k3_comparisons']=m[m.k.eq(3)][cols].to_dict('records')
h=m[m.family.eq('HGB')&m.k.isin([1,2,3,5])]
out['H7']=dict(combinations=len(h),median_relative_error=float(h.theory_relative_error.median()),maximum_relative_error=float(h.theory_relative_error.max()),interpretation='Aggregate risk prediction; not physical variance identification or individual-study accuracy.')
b=m[(m.dataset=='BCCD')&(m.family=='HGB')&(m.k==3)].iloc[0]
out['BCCD_k3_arithmetic']=dict(total_gain=float(b.base_MSE-b.BLUP_MSE),unshrunk_gain=float(b.base_MSE-b.unshrunk_MSE),additional_BLUP_gain=float(b.unshrunk_MSE-b.BLUP_MSE),interpretation='Arithmetic contrasts on matched records, not a causal variance decomposition.')
out['interval_support']={}
for name in primary:
    unavailable=0;finite=0;total=0;counts=[]
    for p in (R/'results/intervals').glob(name+'_*.json'):
        v=json.loads(p.read_text())
        if 'rows' not in v:unavailable+=1;continue
        for a in v['rows']:
            if a['k']==3 and a['dedup']:
                total+=1;finite+=a['finite'];counts.append(a['cal_studies'])
    out['interval_support'][name]=dict(unavailable_outer_cells=unavailable,finite_study_draw_rows=finite,total_study_draw_rows=total,min_eligible_calibration_studies=min(counts),max_eligible_calibration_studies=max(counts))
out['important_corrections']=[
 'C3 scale is constant across calibration and target studies within fold/k: s*Q(abs(error)/s)=Q(abs(error)); scale normalization itself cannot explain interval shrinkage.',
 'At95% coverage, finite augmented-order-statistic intervals in this protocol require at least19 eligible calibration study scores. This is a property of this construction, not an impossibility theorem for every interval procedure.',
 'RACclean/SCM failures reflect the frozen reservation-plus-eligibility pipeline; do not claim the full corpora lack19 eligible studies.',
 'AACclean has only16 primary eligible studies;90 of100 C3 outer cells also lack10 proper-training studies after reservation.',
 'H11 strict monotonicity fails at m1 to m2 (small difference); strata have different populations, so no causal allocation or universal equivalence is established.',
 'C4 lacks the full training-fraction by local-k factorial; cannot claim three records replace a specific count of literature studies.',
 'k counts sampled records, not necessarily distinct mixtures or independent physical specimens. Source IDs are publications, not validated laboratory IDs.',
 'k5/k10 eligible groups and evaluation rows differ; do not interpret cross-k loss differences as a fixed-cohort causal dose curve.',
 'Leaf sparsity is plausible for RF but contradicted as a universal GBM explanation; stage-average GBM concentration is not a final response-weight risk decomposition.'
]
out['recommended_contribution']='Controlled evidence for the value of target-study labels, training-only prediction of aggregate calibration risk, and separate requirements for point accuracy and study-level interval validity; classical methods and bounded novelty.'
out['not_claimed']=['new BLUP algorithm','new universal noise floor','first concrete few-shot calibration with intervals','variance identification','causal decomposition of random-split optimism','automatic equivalence of publications and laboratories']
out['future_frozen_diagnostics']=['training-only global intercept correction and mismatched-study calibration controls','fixed evaluation mixtures across k','training fraction by local k factorial','eligible-study-first calibration allocation, retaining original H8 failure']
(R/'results/innovation_evidence.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
with (R/'SESSION_LOG.md').open('a',encoding='utf-8') as f:
    f.write('\n'+out['utc']+' Post-result innovation audit saved. Reframed contribution around target-study information and risk prediction; identified C3 constant-scale cancellation, reservation/eligibility bottleneck, H11 small monotonicity violation and C4 nonfactorial limitation. No frozen protocol or prior inputs changed. Manuscript remains pending.\n')
print(json.dumps({'H7':out['H7'],'BCCD':out['BCCD_k3_arithmetic'],'support':out['interval_support']},indent=2))
