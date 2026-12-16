from study_models import *
import json
def main():
    rows=[]
    for name in ['BCCD','AAC','RAC']:
        paths=list((ROOT/'results/GPBoost_cells').glob(name+'_r*_f*.npz'))
        if len(paths)!=100:continue
        x,y,g=load(name);pred=[]
        for rep in range(20):
            pp=np.full(len(y),np.nan);seen=[]
            for fold in range(5):
                with np.load(ROOT/'results/GPBoost_cells'/f'{name}_r{rep:02d}_f{fold}.npz',allow_pickle=True) as z:
                    te=z['row'];seen.extend(te.tolist());assert np.array_equal(z['y'],y[te])
                    pp[te]=z['prediction']
            assert sorted(seen)==list(range(len(y)));pred.append(pp)
        _,c=np.unique(g,return_inverse=True);n=np.bincount(c);loss=(np.array(pred)-y)**2
        rows.append(dict(dataset=name,protocol='study',family='GPBoost',repeats=20,
                         RMSE=float(np.sqrt(loss.mean(1)).mean()),
                         study_RMSE=float(np.mean([np.sqrt(np.mean(np.bincount(c,weights=v)/n)) for v in loss])),
                         R2=float(np.mean(1-loss.sum(1)/np.sum((y-y.mean())**2)))))
    pd.DataFrame(rows).to_csv(ROOT/'results/GPBoost_summary.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
