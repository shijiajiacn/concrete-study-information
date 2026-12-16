from run_primary import *

def main():
    rows=[];status={}
    for name in ['BCCD','AACclean','RACclean','SCM','AAC','RAC','RACdedup']:
        x,y,g=load(name)
        for family in ['HGB','RF']:
            estimates=[R/'results/cells'/f'{name}_{family}_r{r:02d}_f{f}.json' for r in range(20) for f in range(5)]
            if not all(p.exists() for p in estimates):status[name+'_'+family]='pending variance cells';continue
            params=[json.loads(p.read_text())['parameters'] for p in estimates]
            # Theory for a record uses the study-disjoint fold in the same repeat.
            for rep in range(20):
                parmap={}
                for fold,(_,te) in enumerate(splits(g,rep,'study')):
                    for i in te:parmap[i]=params[rep*5+fold]
                for fold,(tr,te) in enumerate(splits(g,rep,'record')):
                    with np.load(V/'results/cells'/f'{name}_record_{family}_r{rep:02d}_f{fold}.npz') as z:
                        assert np.array_equal(z['row'],te);pred=z['baseline' if family=='RF' else 'prediction']
                        for i,prediction in zip(te,pred):
                            m=int(np.sum(g[tr]==g[i]));bin_=str(m) if m<4 else '4-5' if m<6 else '6-10' if m<=10 else '>10';p=parmap[i];theory=p['sigma2']+p['tau2']/(1+m*p['kappa'])
                            rows.append(dict(dataset=name,family=family,rep=rep,row=int(i),group=str(g[i]),m=m,bin=bin_,error=float((y[i]-prediction)**2),theory=theory))
            status[name+'_'+family]='complete'
    d=pd.DataFrame(rows);d.to_csv(R/'results/H11_record_strata.csv',index=False)
    summary=d.groupby(['dataset','family','bin']).agg(MSE=('error','mean'),theory_MSE=('theory','mean'),records=('row','nunique'),studies=('group','nunique'),observations=('row','size'),mean_m=('m','mean')).reset_index();summary['theory_minus_observed']=summary.theory_MSE-summary.MSE;summary.to_csv(R/'results/H11_summary.csv',index=False)
    b=summary[(summary.dataset=='BCCD')&(summary.family=='HGB')].set_index('bin');order=['0','1','2','3','4-5','6-10','>10'];values=[float(b.loc[s,'MSE']) for s in order if s in b.index]
    ref=pd.read_csv(V/'results/summary_v5.csv');ref=float(ref[(ref.dataset=='BCCD')&(ref.protocol=='study')&(ref.family=='HGB')].MSE.iloc[0]);decision='not estimable: m0 empty'
    if '0' in b.index and len(values)>=2:decision=bool(abs(float(b.loc['0','MSE'])/ref-1)<=.25 and all(values[i+1]<=values[i] for i in range(len(values)-1)))
    dump(R/'results/H11_decision.json',dict(H11=decision,status=status,reference_study_MSE=ref,interpretation='Unadjusted association; differences do not identify causal mixture-information benefits.'));print(decision)
if __name__=='__main__':main()
