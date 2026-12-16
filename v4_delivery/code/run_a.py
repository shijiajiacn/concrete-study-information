"""Secondary cross-surface calibration; must run after P1--P3."""
from study_models import *
import importlib.util,json
from sklearn.neighbors import KNeighborsRegressor

def main():
    # Reuse the audited fixed-design slope/cluster bootstrap, not a new estimator.
    path=BASE/'task_brief_v2_validation/code/common.py'
    if not path.is_file():path=SOURCE_V3/'code/common.py'
    spec=importlib.util.spec_from_file_location('legacy_regression',path)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    threadpool_limits(1)
    x,y,g=load('BCCD');a,_=transform(x,x)
    source=BASE/'task_brief_v2_validation/results'
    if not source.is_dir():source=SOURCE_V3/'results'
    frame=pd.read_csv(source/'T2_paired_regression.csv')
    near=np.load(source/'T2_neighbors.npz');same,other=near['s'],near['n']
    assert np.array_equal(frame.g.astype(str).to_numpy(),g)
    _,codes=np.unique(g,return_inverse=True)
    centered=y-pd.Series(y).groupby(g).transform('mean').to_numpy()+y.mean()
    truths={
        'knn30':KNeighborsRegressor(n_neighbors=30).fit(a,y).predict(a),
        'strong_HGB':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,l2_regularization=10,early_stopping=False,random_state=SEED).fit(a,y).predict(a),
        'source_centered_knn30':KNeighborsRegressor(n_neighbors=30).fit(a,centered).predict(a)}
    regs=old.regressions(frame);directory=ROOT/'results/A_cells';directory.mkdir(exist_ok=True)
    records=[]
    for surface_no,(surface,truth) in enumerate(truths.items()):
        for sigma in [20,80]:
            for tau in [0,60,200]:
                p=directory/f'{surface}_sigma{sigma}_tau{tau}.csv'
                if not p.exists():
                    rng=np.random.default_rng(SEED+surface_no*100000+sigma*100+tau)
                    rows=[]
                    for rep in range(100):
                        sim=truth+rng.normal(0,np.sqrt(tau),codes.max()+1)[codes]+rng.normal(0,np.sqrt(sigma),len(y))
                        delta=(sim-sim[other].mean(1))**2-(sim-sim[same].mean(1))**2
                        for label,reg in regs.items():
                            r=reg.fit(delta);lo,hi=r['bootstrap_CI']
                            rows.append(dict(surface=surface,sigma=sigma,tau=tau,rep=rep,model=label,beta=r['slope'],beta_low=lo,beta_high=hi))
                    pd.DataFrame(rows).to_csv(p,index=False)
                records.append(pd.read_csv(p));print(p.name,flush=True)
    data=pd.concat(records,ignore_index=True);data.to_csv(ROOT/'results/A_raw_simulations.csv',index=False)
    output=[]
    for (truth,sigma,tau,model),test in data.groupby(['surface','sigma','tau','model']):
        for calibration in truths:
            if calibration==truth:continue
            train=data[(data.surface==calibration)&(data.sigma==sigma)&(data.model==model)]
            means=train.groupby('tau').beta.mean()
            offset=float(means.loc[0])
            # Fit through the independently simulated zero-null offset.
            gain=float(sum(t*(means.loc[t]-offset) for t in [60,200])/(60**2+200**2))
            estimate=(test.beta.to_numpy()-offset)/gain
            bounds=np.sort(np.column_stack([(test.beta_low-offset)/gain,(test.beta_high-offset)/gain]),axis=1)
            coverage=float(np.mean((bounds[:,0]<=tau)&(bounds[:,1]>=tau)))
            bias=float(estimate.mean()-tau)
            output.append(dict(truth_surface=truth,calibration_surface=calibration,sigma2=sigma,tau2=tau,model=model,
                               repetitions=len(test),offset=offset,gain=gain,mean_estimate=float(estimate.mean()),
                               bias=bias,coverage=coverage,relative_bias=abs(bias)/tau if tau else np.nan,
                               passes_positive=abs(bias)<.15*tau and .9<=coverage<=.98 if tau else False))
    pd.DataFrame(output).to_csv(ROOT/'results/A_summary.csv',index=False)
    print('A complete; uncertainty is conditional on independently estimated calibration offset/gain.')
if __name__=='__main__':main()
