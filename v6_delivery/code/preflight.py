from run_primary import *

def main():
    ph=sha(R/'PREREG_v6.md');assert ph==(R/'PREREG_v6.sha256').read_text().split()[0]
    inventory={}
    for folder in ['v4_delivery','v5_delivery']:
        for p in (R.parent/folder).rglob('*'):
            if p.is_file():inventory[str(p.relative_to(R.parent))]=sha(p)
    dump(R/'input_preservation_baseline.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=inventory))
    summary=pd.read_csv(V/'results/summary_v5.csv');checks=[]
    for name in ['BCCD','AACclean','RACclean','SCM','AAC','RAC','RACdedup']:
        x,y,g=load(name)
        for fam in ['HGB','RF','kNN','MERF']:
            ss=0.;n=0
            for rep in range(20):
                seen=[]
                for fold in range(5):
                    tr,te=splits(g,rep,'study')[fold]
                    with np.load(V/'results/cells'/f'{name}_study_{fam}_r{rep:02d}_f{fold}.npz') as z:
                        assert np.array_equal(z['row'],te) and np.array_equal(z['train_indices'],tr)
                        assert np.array_equal(y[te],z['y']) and not set(g[tr])&set(g[te])
                        pred=z['baseline' if fam=='RF' else 'prediction'];ss+=float(np.sum((y[te]-pred)**2));n+=len(te);seen.extend(te)
                assert sorted(seen)==list(range(len(y)))
            row=summary[(summary.dataset==name)&(summary.protocol=='study')&(summary.family==fam)].iloc[0]
            expected=float(row.baseline_RMSE)**2 if fam=='RF' else float(row.MSE)
            delta=abs(ss/n-expected);assert delta<1e-9
            checks.append(dict(dataset=name,family=fam,mse=ss/n,difference=delta))
    rng=np.random.default_rng(20261022);mc=[]
    for tau,sigma in [(0.,1.),(1.,1.),(4.,1.),(1.,4.)]:
        for k in [1,2,3,5,10]:
            lam=k*tau/(sigma+k*tau);theory=sigma+tau*sigma/(sigma+k*tau)
            # Independent target/calibration noise and shared Gaussian study effect.
            u=rng.normal(0,np.sqrt(tau),2000000);target=rng.normal(0,np.sqrt(sigma),len(u));cal=rng.normal(0,np.sqrt(sigma/k),len(u))
            actual=float(np.mean(((1-lam)*u+target-lam*cal)**2));rel=abs(actual/theory-1);assert rel<.01
            mc.append(dict(tau2=tau,sigma2=sigma,k=k,theory=theory,actual=actual,relative_error=rel))
    dump(R/'results/preflight.json',dict(passed=True,prereg_hash=ph,cache=checks,monte_carlo=mc,input_files=len(inventory)))
    print('PASS',len(checks),'cache branches;',len(mc),'theory cases;',len(inventory),'protected files',flush=True)
if __name__=='__main__':main()
