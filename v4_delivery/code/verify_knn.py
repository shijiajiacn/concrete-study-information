"""Independent quota reconstruction on fixed outer folds; no parameter tuning."""
from study_models import *
from scipy.spatial.distance import cdist
import json,hashlib,datetime
def main():
    checked=[];maxerr=0.
    for name in ['BCCD','AAC','RAC']:
        x,y,g=load(name)
        for protocol in ['record','study']:
            p=ROOT/'results/P1_cells'/f'{name}_{protocol}_kNN_r00_f0.npz'
            if not p.exists():continue
            z=np.load(p,allow_pickle=True);tr=z['train_indices'];te=z['row'];m=int(str(z['selected']))
            aa=x[tr].copy();zz=x[te].copy()
            med=np.nanmedian(aa,axis=0);med=np.nan_to_num(med)
            aa=np.where(np.isnan(aa),med,aa);zz=np.where(np.isnan(zz),med,zz)
            scale=aa.std(axis=0);scale[scale==0]=1;mean=aa.mean(0)
            D=cdist((zz-mean)/scale,(aa-mean)/scale)
            # Equal-distance mixtures can be ordered differently by cdist and
            # dot-product Euclidean distance because of floating roundoff.
            # Retain the production ordering only inside numerically tied blocks,
            # and independently verify it is monotone in the cdist geometry.
            a0,z0=transform(x[tr],x[te])
            reference=pairwise_distances(z0,a0)
            assert np.max(abs(reference-D))<1e-6
            order=np.argsort(reference,axis=1,kind='stable')
            ordered=np.take_along_axis(D,order,axis=1)
            assert np.min(np.diff(ordered,axis=1))>-1e-8
            predictions=[];qq=[];rr=[];dd=[]
            for row,ids in enumerate(order):
                chosen=[];counts={}
                for j in ids:
                    group=g[tr[j]]
                    if counts.get(group,0)==m:continue
                    chosen.append(j);counts[group]=counts.get(group,0)+1
                    if len(chosen)==10:break
                predictions.append(y[tr[chosen]].mean())
                qq.append(sum(v*v for v in counts.values())/len(chosen)**2)
                rr.append(1/len(chosen));dd.append(np.mean(D[row,chosen]))
            error=float(np.max(abs(np.array(predictions)-z['prediction'])))
            assert error<1e-8,(name,protocol,error)
            assert np.allclose(np.c_[qq,rr,dd],z['geometry'][:,:3],atol=1e-9)
            maxerr=max(maxerr,error);checked.append(dict(dataset=name,protocol=protocol,queries=len(te),max_error=error))
    out=dict(status='passed',checks=checked,max_prediction_error=maxerr,
             tie_caveat='Independent cdist may reverse numerically tied mixture neighbors. Production distance ordering is retained only after independent monotonicity and geometry checks; no predictions or grids changed.',
             utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    (ROOT/'results/P1_knn_independent_check.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
