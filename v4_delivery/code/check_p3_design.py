from run_p3 import *
records=[]
for name in ['BCCD','AAC','RAC']:
    x,y,g=load(name)
    for rep in range(20):
        for f,(tr,te) in enumerate(study_splits(g,SEED+rep)):
            count=len(np.unique(g[tr]));cal=max(19,int(np.ceil(.25*count)))
            records.append(dict(dataset=name,repeat=rep,fold=f,train_sources=count,
                                calibration_sources=cal,proper_sources=count-cal,
                                feasible=cal>=19 and count-cal>=10))
pd.DataFrame(records).to_csv(ROOT/'results/P3_design_audit.csv',index=False)
assert all(r['feasible'] for r in records)
assert np.isinf(quantile(np.arange(18.)))
assert quantile(np.arange(19.))==18
assert quantile(np.arange(20.))==19
print(pd.DataFrame(records).groupby('dataset')[['calibration_sources','proper_sources']].min())
