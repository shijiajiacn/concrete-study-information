"""Second implementation of new summary point estimates; no model-code imports."""
from pathlib import Path
import sys,json,math,collections
R=Path(__file__).resolve().parents[1];sys.dont_write_bytecode=True
sys.path.insert(0,str(R.parent/'task_brief_v2_validation/.analysis_env'))
import numpy as np
import pandas as pd
checks=[]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def compare(x,y,label):
 if (math.isnan(x) and math.isnan(y)) or (math.isinf(x) and x==y):return
 error=abs(x-y);assert error<1e-8,(label,x,y,error);checks.append(error)
def mean(x):return sum(x)/len(x)
def repeated_mean(bucket):
 studies=collections.defaultdict(list)
 for (g,r),values in bucket.items():studies[g].append(mean(values))
 return mean([mean(v) for v in studies.values()])

# Source-filtered N1 from retained per-record contrasts, independently aggregated.
d=pd.read_csv(R/'results/N4_matched_rows.csv')
for record in read(R/'results/N4_matched_summary.json'):
 a=d[(d.family==record['family'])&(d.variant==record['variant'])]
 for col in ['A','B','B1','C','theory']:
  bucket=collections.defaultdict(list)
  for row in a.itertuples(index=False):bucket[(row.group,row.rep)].append(getattr(row,col))
  compare(repeated_mean(bucket),record[col],('N4 matched',record['family'],col))
 compare((record['A']-record['B'])/(record['A']-record['C']),record['rho'],'N4 rho')

# N5: average draws, then repeat means, then studies. Infinity is never discarded.
buckets=collections.defaultdict(lambda:collections.defaultdict(list));pooled=collections.defaultdict(list)
for p in (R/'results/filtered_fits').glob('*.npz'):
 _,protocol,family,rep,fold=p.stem.split('_');rep=int(rep[1:])
 with np.load(p) as z:
  for g,e in zip(z['group'],z['y']-z['prediction']):buckets[(family,protocol)][(str(g),rep)].append(float(e*e));pooled[(family,protocol)].append(float(e*e))
for r in read(R/'results/N4_repeated_validation.json'):
 key=(r['family'],r['protocol']);compare(repeated_mean(buckets[key]),r['study_equal_MSE'],'N4 repeated');compare(mean(pooled[key]),r['record_weighted_MSE'],'N4 record weighted')
buckets=collections.defaultdict(lambda:collections.defaultdict(list))
for p in (R/'results/filtered_calibration').glob('*.json'):
 v=read(p);family,rep,_,fold=v['job']
 for row in v['rows']:
  if not row['valid_draws']:continue
  for c in ['base','blup','unshrunk','theory']:buckets[(family,row['k'],row['dedup'],c)][(row['group'],rep)].append(row[c])
for r in read(R/'results/N4_calibration_summary.json'):
 for a,b in [('base','base_MSE'),('blup','BLUP_MSE'),('theory','theory_MSE')]:compare(repeated_mean(buckets[(r['family'],r['k'],r['dedup'],a)]),r[b],'N4 calibration')

# N5: average draws, then repeat means, then studies. Infinity is never discarded.
buckets=collections.defaultdict(lambda:collections.defaultdict(list))
for p in (R/'results/intervals').glob('*.json'):
 v=read(p);n,rep,fold,k=v['job']
 for row in v['rows']:
  for col in ['coverage','base_coverage','width','base_width','finite']:buckets[(n,k,row['dedup'],col)][(row['group'],rep)].append(float(row[col]))
for r in read(R/'results/N5_summary.json'):
 for c in ['coverage','base_coverage','width','base_width','finite']:compare(repeated_mean(buckets[(r['dataset'],r['k'],r['dedup'],c)]),r[c],('N5',r['dataset'],r['k'],c))

# Conversion grid: preserve original row/repeat residuals and study-level contrasts.
buckets=collections.defaultdict(lambda:collections.defaultdict(list));shape=collections.defaultdict(list)
for p in (R/'results/conversion').glob('*.npz'):
 with np.load(p) as z:
  c=float(z['coefficient']);rep=int(p.stem.split('_')[1][1:]);e=z['y']-z['prediction']
  for g,err,cyl in zip(z['group'],e,z['cylinder']):buckets[(c,'mse')][(str(g),rep)].append(float(err*err));buckets[(c,'error')][(str(g),rep)].append(float(err));shape[str(g)].append(float(cyl))
for r in read(R/'results/N3_conversion_summary.json'):
 c=r['coefficient'];compare(repeated_mean(buckets[(c,'mse')]),r['study_equal_MSE'],('conversion',c))
 s=collections.defaultdict(list)
 for (g,rep),v in buckets[(c,'error')].items():s[g].append(mean(v))
 difference=mean([mean(v) for g,v in s.items() if mean(shape[g])>.5])-mean([mean(v) for g,v in s.items() if mean(shape[g])<=.5]);compare(difference,r['offset_gap'],'conversion gap')

# Metadata observed statistics and the complete permutation tail count.
for r in read(R/'results/N3_metadata_summary.json'):
 obs=read(R/'results/metadata_permutations'/f'{r["dataset"]}_observed.json')['results'][r['family']];compare(mean(obs['repeat_R2']),r['mean_R2'],'N3 mean')
 permutations=[read(p) for p in (R/'results/metadata_permutations').glob(r['dataset']+'_*.json') if 'observed' not in p.name]
 assert len(permutations)==1000
 tail=sum(v['results'][r['family']]['mean_R2']>=r['mean_R2'] for v in permutations);compare((tail+1)/1001,r['permutation_p'],'N3 p')

# Training-size matched comparisons: check exact counts and independently pool output rows.
buckets=collections.defaultdict(lambda:collections.defaultdict(list))
for p in (R/'results/size_matched').glob('*.npz'):
 with np.load(p) as z:
  if 'unavailable' in z or not len(z['row']):continue
  assert len(z['train_A'])==len(z['train_C'])==int(z['matched_count'])
  n,rep,*_=p.stem.split('_');rep=int(rep[1:]);arrays={c:z[c] for c in ['group','variant','A','B','B1','C']}
  for i,g in enumerate(arrays['group']):
   for c in ['A','B','B1','C']:buckets[(n,str(arrays['variant'][i]),c)][(str(g),rep)].append(float(arrays[c][i]))
for r in read(R/'results/N1_size_matched_summary.json'):
 for c in ['A','B','B1','C']:compare(repeated_mean(buckets[(r['dataset'],r['variant'],c)]),r[c],('size',r['dataset'],c))

out=dict(passed=True,scalar_checks=len(checks),max_difference=max(checks,default=0),scope='Second independent arithmetic check of N4 matched points, N5 points, N3 conversion and metadata/permutation p, and size-matched A/B/B1/C. Fitting and bootstrap intervals are not independently reimplemented.')
(R/'results/independent_extension_summary_audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out),flush=True)
