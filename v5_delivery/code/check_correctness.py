from salp import *
import quadprog,time,traceback

def theorem():
    rng=np.random.default_rng(SEED);err=0.;mismatches=[]
    for _ in range(100):
        m=int(rng.integers(2,15));n=rng.integers(1,100,m);k=10**rng.uniform(-4,3);j=int(rng.integers(m))
        a=1/n+k;t=1/a;W=t/t.sum();h=k*t[j];V=(1-h)*W;V[j]+=h
        for represented,expected in [(False,W),(True,V)]:
            lin=np.zeros(m)
            if represented:lin[j]=2*k
            C=np.column_stack([np.ones(m),np.eye(m)]);b=np.r_[1.,np.zeros(m)]
            sol=quadprog.solve_qp(np.diag(2*a),lin,C,b,meq=1)[0]
            err=max(err,float(np.max(abs(sol-expected))))
        mismatches.append(float(np.sum(a*(W-V)**2)))
    assert err<1e-8
    return dict(cases=100,max_weight_difference=err,min_strict_mismatch_penalty=min(mismatches),passed=True)

def zero():
    rng=np.random.default_rng(SEED);x=rng.normal(size=(330,5));g=np.repeat(np.arange(33),10).astype(str)
    y=5*x[:,0]+x[:,1]**2+rng.normal(size=330)+rng.normal(size=33).repeat(10)
    z=rng.normal(size=(93,5));rf=SALPRF().fit(x,y,g)
    er=float(np.max(abs(rf.predict(z,0)[0]-rf.rf.predict(z))))
    gb=SALPGBM().fit(x,y,g,0)
    ref=GradientBoostingRegressor(loss='squared_error',n_estimators=200,learning_rate=.06,max_leaf_nodes=15,min_samples_leaf=20,max_depth=3,random_state=SEED).fit(x,y)
    eg=float(np.max(abs(gb.predict(z)[0]-ref.predict(z))))
    assert er<1e-8,(er,'RF');assert eg<1e-6,(eg,'GBM')
    return dict(RF_max_difference_MPa=er,GBM_max_difference_MPa=eg,passed=True)

def gpcheck():
    import gpboost as gpb
    rng=np.random.default_rng(SEED);x=rng.normal(size=(1200,4));g=np.repeat(np.arange(60),20)
    u=rng.normal(0,2,60);y=10*x[:,0]+3*np.sin(x[:,1])+u[g]+rng.normal(0,.5,len(x))
    tr=np.flatnonzero(g<45);te=np.flatnonzero(g>=45)
    gp=gpb.GPModel(group_data=g[tr,None],likelihood='gaussian',num_parallel_threads=1,seed=SEED)
    fit=gpb.train(dict(objective='regression_l2',learning_rate=.06,num_leaves=15,min_data_in_leaf=20,lambda_l2=1,line_search_step_length=True,num_threads=1,verbose=-1,seed=SEED),gpb.Dataset(x[tr],label=y[tr]),num_boost_round=200,gp_model=gp)
    result=fit.predict(data=x[te],group_data_pred=g[te,None],predict_var=False)
    latent=fit.predict(data=x[te],group_data_pred=g[te,None],pred_latent=True,predict_var=False)
    pred=np.asarray(result['response_mean']);fixed=np.asarray(latent['fixed_effect'])
    mse=float(np.mean((pred-y[te])**2));base=float(np.mean((y[tr].mean()-y[te])**2))
    error=float(np.max(abs(pred-fixed)))
    assert mse<.5*base,(mse,base);assert error<1e-8,error
    return dict(version=gpb.__version__,MSE=mse,mean_baseline_MSE=base,response_minus_fixed_max=error,passed=True)

if __name__=='__main__':
    lock();out=dict(utc=utc(),prereg_sha=lock())
    old=ROOT/'results/correctness.json'
    if old.exists():old.rename(ROOT/('results/correctness_history_'+datetime.datetime.now().strftime('%H%M%S')+'.json'))
    for key,fn in [('theorem',theorem),('zero_limits',zero),('GPBoost_synthetic',gpcheck)]:
        tick=time.perf_counter()
        try:out[key]=fn();print(key,out[key],flush=True)
        except Exception as exc:out[key]=dict(passed=False,error=repr(exc),traceback=traceback.format_exc());print(out[key],flush=True)
        out[key]['seconds']=time.perf_counter()-tick;dump(ROOT/'results/correctness.json',out)
    assert all(out[k]['passed'] for k in ['theorem','zero_limits','GPBoost_synthetic'])
