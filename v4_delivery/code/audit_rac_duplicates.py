from study_models import *
import json
d=pd.read_csv(ROOT/'data/RAC.csv')
cols=[c for c in d if c not in ['source_study_id','strength_cube_eq','original_row']]
dups=d[d.duplicated(cols,keep=False)].copy()
dups['duplicate_set']=dups.groupby(cols,dropna=False).ngroup()
dups.to_csv(ROOT/'results/RAC_duplicate_records.csv',index=False)
z=dups.groupby('duplicate_set').agg(records=('original_row','size'),sources=('source_study_id','nunique'),
                                 distinct_strengths=('strength_cube_eq','nunique'))
z.to_csv(ROOT/'results/RAC_duplicate_sets.csv')
result=dict(original_records=len(d),duplicate_member_records=len(dups),sets=len(z),
            retained_records=len(d.drop_duplicates(cols)),cross_source_sets=int((z.sources>1).sum()),
            conflicting_strength_sets=int((z.distinct_strengths>1).sum()),
            rule='first original row per exact 11-feature set; post-interim sensitivity',
            methods=['kNN','HGB'])
(ROOT/'results/RAC_duplicate_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
