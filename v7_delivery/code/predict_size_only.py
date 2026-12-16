"""Generate N2 size-only forecasts without reading random-split membership/predictions."""
from common_v7 import *
def main():
 rows=[]
 for name in DATASETS:
  x,y,g=load(name);N=len(y);mix=mixtures(x,name)
  for rep in range(20):
   for fold,(tr,te) in enumerate(splits(g,rep,'study')):
    p=variance(name,'HGB',rep,fold,x,y,g)
    for group in np.unique(g[te]):
     ids=te[g[te]==group];n=len(ids)
     if n<2:continue
     value=size_risk(N,n-1,p);sizes={int(np.sum(mix[ids]!=mix[i])) for i in ids};lookup={m:size_risk(N,m,p) for m in sizes if m>0};enhanced=[lookup[m] for i in ids if (m:=int(np.sum(mix[ids]!=mix[i])))>0]
     rows.append(dict(dataset=name,rep=rep,fold=fold,group=str(group),n=n,size_only=value,composition_aware=float(np.mean(enhanced)) if enhanced else None))
 d=pd.DataFrame(rows);d.to_csv(R/'results/N2_size_only_studies.csv',index=False)
 s=d.groupby(['dataset','group'])[['size_only','composition_aware']].mean().groupby('dataset').mean().reset_index();s.to_csv(R/'results/N2_size_only_forecast.csv',index=False)
 dump(R/'results/N2_size_only_provenance.json',dict(prereg_hash=lock(),code_hash=sha(__file__),random_prediction_or_membership_files_read=False,cohort='All studies with n>=2, averaged equally; composition-aware excludes rows without nonidentical possible mates. Comparison with N1 excluded-mate C has a disclosed cohort mismatch.'))
 print(s.to_string(index=False),flush=True)
if __name__=='__main__':main()
