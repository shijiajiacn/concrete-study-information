from study_models import *
import json,collections
def main():
    rows=[];mechanism=[];checks=[];controls=[]
    paths=list((ROOT/'results/P1_cells').glob('*.npz'))
    groups=collections.defaultdict(list)
    for p in paths:
        if '.tmp.' in p.name:continue
        a=p.stem.split('_');groups[tuple(a[:-2])].append(p)
    for key,files in sorted(groups.items()):
        name,protocol,family=key;byrep=collections.defaultdict(list)
        for p in files:byrep[int(p.stem.split('_')[-2][1:])].append(p)
        complete=[r for r,p in byrep.items() if len(p)==5]
        if len(complete)!=20:continue
        x,y,g=load(name);base=[];pred=[];geo=[];bg=[];selected=[];control_predictions=[]
        for r in sorted(complete):
            bp=np.full(len(y),np.nan);sp=bp.copy();cp=bp.copy();gg=np.full((len(y),4),np.nan);gb=gg.copy();seen=[]
            for p in byrep[r]:
                z=np.load(p,allow_pickle=True);ii=z['row'];seen.extend(ii.tolist())
                assert np.allclose(z['y'],y[ii]);assert np.array_equal(z['group'],g[ii])
                if protocol=='study':assert not set(g[z['train_indices']])&set(g[ii])
                bp[ii]=z['baseline'];sp[ii]=z['prediction'];gg[ii]=z['geometry'];gb[ii]=z['baseline_geometry'];selected.append(str(z['selected']))
                if family=='QP':cp[ii]=z['control_prediction']
            assert len(seen)==len(y) and len(set(seen))==len(y)
            base.append(bp);pred.append(sp);geo.append(gg);bg.append(gb)
            if family=='QP':control_predictions.append(cp)
        base=np.array(base);pred=np.array(pred)
        loss0=(base-y)**2;loss1=(pred-y)**2;delta=(loss0-loss1).mean(0)
        unique,c=np.unique(g,return_inverse=True);n=np.bincount(c);sums=np.bincount(c,weights=delta)
        rng=np.random.default_rng(SEED);mult=rng.multinomial(len(n),np.full(len(n),1/len(n)),size=2000)
        boot=(mult@sums)/(mult@n);ci=np.quantile(boot,[.025,.975]);sim=np.quantile(boot,[.005,.995])
        row=dict(dataset=name,protocol=protocol,family=family,repeats=20,studies=len(n),records=len(y),
                 mse_gain=float(delta.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),simultaneous_low=float(sim[0]),simultaneous_high=float(sim[1]),
                 baseline_RMSE=float(np.sqrt(loss0.mean(axis=1)).mean()),selected_RMSE=float(np.sqrt(loss1.mean(axis=1)).mean()),
                 baseline_study_RMSE=float(np.mean([np.sqrt(np.mean(np.bincount(c,weights=l)/n)) for l in loss0])),
                 selected_study_RMSE=float(np.mean([np.sqrt(np.mean(np.bincount(c,weights=l)/n)) for l in loss1])),
                 baseline_R2=float(np.mean(1-loss0.sum(axis=1)/np.sum((y-y.mean())**2))),
                 selected_R2=float(np.mean(1-loss1.sum(axis=1)/np.sum((y-y.mean())**2))),
                 positive_repeats=int(np.sum(loss0.mean(1)>loss1.mean(1))),selection_counts=json.dumps(dict(collections.Counter(selected))))
        rows.append(row)
        if family=='QP':
            cp=np.array(control_predictions);closs=(cp-y)**2
            change=(closs-loss1).mean(0);csums=np.bincount(c,weights=change)
            cci=np.quantile((mult@csums)/(mult@n),[.025,.975])
            controls.append(dict(dataset=name,protocol=protocol,repeats=20,
                                 lambda2_zero_RMSE=float(np.sqrt(closs.mean(1)).mean()),
                                 selected_RMSE=row['selected_RMSE'],
                                 mse_gain_over_lambda2_zero=float(change.mean()),
                                 ci_low=float(cci[0]),ci_high=float(cci[1]),
                                 positive_repeats=int(np.sum(closs.mean(1)>loss1.mean(1)))))
        if family in ['kNN','QP']:
            dg=np.array(geo)-np.array(bg)
            mechanism.append(dict(dataset=name,protocol=protocol,family=family,delta_q=float(dg[:,:,0].mean()),delta_r=float(dg[:,:,1].mean()),delta_distance=float(dg[:,:,2].mean()),mse_gain=float(delta.mean())))
        checks.append(dict(dataset=name,protocol=protocol,family=family,unique_test_rows_per_repeat=True,source_disjoint=(protocol=='study')))
    pd.DataFrame(rows).to_csv(ROOT/'results/P1_summary.csv',index=False)
    absolute=[]
    for r in rows:
        for prefix,label in [('baseline','ordinary'),('selected','study-aware')]:
            absolute.append(dict(dataset=r['dataset'],protocol=r['protocol'],family=r['family'],
                                 method=label,repeats=r['repeats'],
                                 RMSE=r[prefix+'_RMSE'],study_RMSE=r[prefix+'_study_RMSE'],
                                 R2=r[prefix+'_R2']))
    pd.DataFrame(absolute).to_csv(ROOT/'results/P1_absolute_performance.csv',index=False)
    pd.DataFrame(mechanism).to_csv(ROOT/'results/P1_mechanism.csv',index=False)
    pd.DataFrame(controls).to_csv(ROOT/'results/P1_QP_control.csv',index=False)
    (ROOT/'results/P1_summary_verification.json').write_text(json.dumps(checks,indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
