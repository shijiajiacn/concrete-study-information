"""Cross-corpus exploratory P2 for the completed fixed kNN baseline."""
from study_models import *
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
import json
def corpus(name):
    x,y,g=load(name);tables=[]
    for rep in range(20):
        rows=[]
        for fold in range(5):
            p=ROOT/'results/P1_cells'/f'{name}_record_kNN_r{rep:02d}_f{fold}.npz'
            z=np.load(p,allow_pickle=True);tr,te=z['train_indices'],z['row']
            a,b=transform(x[tr],x[te]);ids,ds,gs=neighbors(a,b,g[tr]);ids=ids[:,:10];ds=ds[:,:10];gs=gs[:,:10]
            W=(gs==g[te,None]).mean(1)
            q=np.mean(gs[:,:,None]==gs[:,None,:],axis=(1,2))
            rows.append(pd.DataFrame(dict(row=te,g=g[te],random_sq=(y[te]-z['baseline'])**2,W=W,q=q,distance=ds.mean(1))))
        record=pd.concat(rows).set_index('row')
        for fold in range(5):
            z=np.load(ROOT/'results/P1_cells'/f'{name}_study_kNN_r{rep:02d}_f{fold}.npz',allow_pickle=True)
            te=z['row'];record.loc[te,'study_sq']=(y[te]-z['baseline'])**2
        result=record.groupby('g').agg(random_mse=('random_sq','mean'),observed_mse=('study_sq','mean'),W=('W','mean'),W_sd=('W','std'),q=('q','mean'),distance=('distance','mean'),n=('row','size')) if 'row' in record else record.groupby('g').agg(random_mse=('random_sq','mean'),observed_mse=('study_sq','mean'),W=('W','mean'),W_sd=('W','std'),q=('q','mean'),distance=('distance','mean'),n=('W','size'))
        result['repeat']=rep;tables.append(result.reset_index())
    full=pd.concat(tables);full.to_csv(ROOT/'results'/f'P2_{name}_knn_repeat_features.csv',index=False)
    d=full.groupby('g').mean(numeric_only=True).reset_index();d['dataset']=name
    sizes=pd.Series(g).value_counts().to_numpy()
    d['total_records']=len(y);d['total_groups']=len(sizes);d['size_concentration']=np.sum(sizes**2)/len(y)
    return d
def features(d):
    a=d[['random_mse','W','W_sd','q','distance','n','total_records','total_groups','size_concentration']].copy()
    a['W_sd']=a.W_sd.fillna(0)
    for c in ['random_mse','n','total_records','total_groups']:a[c]=np.log(a[c]+1e-6)
    return a.to_numpy()
def main():
    allrows=pd.concat([corpus(d) for d in ['BCCD','AAC','RAC']],ignore_index=True)
    allrows.to_csv(ROOT/'results/P2_knn_corpus_features.csv',index=False)
    output=[]
    for target in ['BCCD','AAC','RAC']:
        for mode in ['leave_one_corpus_out','BCCD_to_external']:
            if mode=='BCCD_to_external' and target=='BCCD':continue
            tr=allrows[allrows.dataset!=target] if mode=='leave_one_corpus_out' else allrows[allrows.dataset=='BCCD']
            te=allrows[allrows.dataset==target]
            a,z=features(tr),features(te);yy=np.log(tr.observed_mse.to_numpy()+1e-6)
            models={'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=1)),
                'monotone_HGB':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=7,l2_regularization=10,early_stopping=False,monotonic_cst=[1,0,0,0,1,0,0,0,0],random_state=SEED)}
            for nm,m in models.items():
                m.fit(a,yy);pp=np.exp(m.predict(z))
                for j,(_,r) in enumerate(te.iterrows()):
                    output.append(dict(target=target,mode=mode,meta_model=nm,source=r.g,observed=r.observed_mse,predicted=pp[j],naive=r.random_mse,provenance='exploratory; unresolved source citations'))
    d=pd.DataFrame(output);d['relative_error']=abs(d.predicted-d.observed)/np.maximum(d.observed,1e-6)
    d['naive_relative_error']=abs(d.naive-d.observed)/np.maximum(d.observed,1e-6)
    d.to_csv(ROOT/'results/P2_knn_predictions.csv',index=False)
    s=d.groupby(['mode','target','meta_model'])[['relative_error','naive_relative_error']].mean().reset_index()
    s['meets_numeric_threshold']=(s.relative_error<=.2)&(s.relative_error<=.5*s.naive_relative_error)
    s.to_csv(ROOT/'results/P2_knn_summary.csv',index=False);print(s.to_string(index=False))
if __name__=='__main__':main()
