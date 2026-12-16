"""Frozen P2 meta-models; kNN geometry is explicitly a shared covariate proxy."""
from run_p2_knn import features
from study_models import *
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
import argparse

def corpus_tree(name,family):
    x,y,g=load(name)
    d=pd.read_csv(ROOT/'results'/f'P2_{name}_knn_repeat_features.csv',dtype={'g':str})
    for rep in range(20):
        for protocol,col in [('record','random_mse'),('study','observed_mse')]:
            loss=np.full(len(y),np.nan)
            for fold in range(5):
                with np.load(ROOT/'results/P1_cells'/f'{name}_{protocol}_{family}_r{rep:02d}_f{fold}.npz',allow_pickle=True) as z:
                    loss[z['row']]=(y[z['row']]-z['baseline'])**2
            assert np.isfinite(loss).all()
            values=pd.DataFrame({'g':g,'loss':loss}).groupby('g').loss.mean()
            ix=d.repeat==rep;d.loc[ix,col]=d.loc[ix,'g'].map(values)
    d.to_csv(ROOT/'results'/f'P2_{name}_{family}_repeat_features.csv',index=False)
    d=d.groupby('g').mean(numeric_only=True).reset_index();d['dataset']=name
    sizes=pd.Series(g).value_counts().to_numpy()
    d['total_records']=len(y);d['total_groups']=len(sizes);d['size_concentration']=np.sum(sizes**2)/len(y)
    return d

def main():
    for family in ['RF','HGB']:
        allrows=pd.concat([corpus_tree(d,family) for d in ['BCCD','AAC','RAC']],ignore_index=True)
        allrows.to_csv(ROOT/'results'/f'P2_{family}_corpus_features.csv',index=False)
        output=[]
        for target in ['BCCD','AAC','RAC']:
            for mode in ['leave_one_corpus_out','BCCD_to_external']:
                if mode=='BCCD_to_external' and target=='BCCD':continue
                tr=allrows[allrows.dataset!=target] if mode=='leave_one_corpus_out' else allrows[allrows.dataset=='BCCD']
                te=allrows[allrows.dataset==target];a,z=features(tr),features(te)
                models={'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=1)),
                        'monotone_HGB':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,l2_regularization=10,early_stopping=False,monotonic_cst=[1,0,0,0,1,0,0,0,0],random_state=SEED)}
                for nm,m in models.items():
                    m.fit(a,np.log(tr.observed_mse.to_numpy()+1e-6));pp=np.exp(m.predict(z))
                    for j,(_,r) in enumerate(te.iterrows()):
                        output.append(dict(target=target,mode=mode,meta_model=nm,source=r.g,observed=r.observed_mse,predicted=pp[j],naive=r.random_mse,provenance='exploratory; unresolved provenance',geometry='fixed 10NN covariate proxy, not tree weights'))
        d=pd.DataFrame(output)
        d['relative_error']=abs(d.predicted-d.observed)/np.maximum(d.observed,1e-6)
        d['naive_relative_error']=abs(d.naive-d.observed)/np.maximum(d.observed,1e-6)
        d.to_csv(ROOT/'results'/f'P2_{family}_predictions.csv',index=False)
        s=d.groupby(['mode','target','meta_model'])[['relative_error','naive_relative_error']].mean().reset_index()
        s['meets_numeric_threshold']=(s.relative_error<=.2)&(s.relative_error<=.5*s.naive_relative_error)
        s.to_csv(ROOT/'results'/f'P2_{family}_summary.csv',index=False)
        print(family,s.to_string(index=False),flush=True)
if __name__=='__main__':main()
