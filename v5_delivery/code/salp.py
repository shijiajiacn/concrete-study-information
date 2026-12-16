from common import *
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from scipy.optimize import minimize_scalar

def study_weights(n,k):
    v=np.ones(len(n)) if np.isinf(k) else n/(1+k*n)
    return v/v.sum()

def leaf_maps(tree,a,y,g,counts,k):
    leaf=tree.apply(a);p=tree.tree_.value[:,0,0].copy();weights={}
    for node in np.unique(leaf[counts>0]):
        ii=np.flatnonzero((leaf==node)&(counts>0));groups,c=np.unique(g[ii],return_inverse=True)
        ns=np.bincount(c,weights=counts[ii]);ws=study_weights(ns,k)
        means=np.bincount(c,weights=counts[ii]*y[ii])/ns
        if k!=0:p[node]=ws@means
        weights[node]=(groups,ws)
    return p,weights

class SALPRF:
    def fit(self,a,y,g):
        self.a=a;self.y=y;self.g=g
        self.rf=RandomForestRegressor(n_estimators=300,min_samples_leaf=3,random_state=SEED,n_jobs=1).fit(a,y)
        self.counts=[np.bincount(ii,minlength=len(y)) for ii in self.rf.estimators_samples_]
        self.packed=[]
        self.groups,self.codes=np.unique(g,return_inverse=True)
        for tree,cnt in zip(self.rf.estimators_,self.counts):
            ii=np.flatnonzero(cnt);nodes=tree.apply(a[ii]);G=len(self.groups)
            key=nodes*G+self.codes[ii];keys,inv=np.unique(key,return_inverse=True)
            n=np.bincount(inv,weights=cnt[ii]);mean=np.bincount(inv,weights=cnt[ii]*y[ii])/n
            self.packed.append((keys//G,keys%G,n,mean))
        return self
    def predict(self,z,k,geometry=False):
        pred=np.zeros(len(z));groups=np.unique(self.g)
        agg=np.zeros((len(z),len(groups))) if geometry else None
        for tree,pack in zip(self.rf.estimators_,self.packed):
            nodes,gcodes,n,mean=pack;raw=np.ones(len(n)) if np.isinf(k) else n/(1+k*n)
            den=np.bincount(nodes,weights=raw,minlength=tree.tree_.node_count);ws=raw/den[nodes]
            values=tree.tree_.value[:,0,0] if k==0 else np.bincount(nodes,weights=ws*mean,minlength=tree.tree_.node_count)
            leaves=tree.apply(z)
            pred+=values[leaves]/len(self.counts)
            if geometry:
                for node in np.unique(leaves):
                    hit=nodes==node;agg[np.ix_(leaves==node,gcodes[hit])]+=ws[hit]/len(self.counts)
        return pred, np.sum(agg*agg,axis=1) if geometry else None

class SALPGBM:
    def fit(self,a,y,g,k):
        self.init=float(np.mean(y));self.stages=[];f=np.full(len(y),self.init)
        rng=np.random.RandomState(SEED)
        for stage in range(200):
            residual=y-f
            tree=DecisionTreeRegressor(criterion='friedman_mse',max_leaf_nodes=15,min_samples_leaf=20,max_depth=3,random_state=rng).fit(a,residual,check_input=True)
            p,w=leaf_maps(tree,a,residual,g,np.ones(len(y)),k)
            f+=.06*p[tree.apply(a)];self.stages.append((tree,p,w))
        return self
    def predict(self,z,geometry=False):
        pred=np.full(len(z),self.init);q=np.zeros(len(z))
        for tree,p,w in self.stages:
            leaves=tree.apply(z);pred+=.06*p[leaves]
            if geometry:
                for node in np.unique(leaves):q[leaves==node]+=np.sum(w[node][1]**2)/len(self.stages)
        return pred,q if geometry else None

def predictions(family,a,z,y,g,configs=GRID,geometry=False):
    if family=='RF':
        model=SALPRF().fit(a,y,g)
        return {k:model.predict(z,k,geometry) for k in configs}
    return {k:SALPGBM().fit(a,y,g,k).predict(z,geometry) for k in configs}

def reml_ratio(residual,g):
    _,c=np.unique(g,return_inverse=True);n=np.bincount(c);s=np.bincount(c,weights=residual)
    N=len(c)
    def prof(k):
        # V=sigma2*(I+k*ZZ'); profile fixed intercept and residual scale.
        fac=k/(1+k*n);den=np.sum(n/(1+k*n));mu=np.sum(s/(1+k*n))/den
        e=residual-mu;ss=np.bincount(c,weights=e)
        rss=float(e@e-np.sum(fac*ss*ss))
        return (N-1)*np.log(max(rss/(N-1),1e-300))+np.log1p(k*n).sum()+np.log(den)
    opt=minimize_scalar(lambda t:prof(np.expm1(t)),bounds=(0,np.log1p(1e6)),method='bounded',options={'xatol':1e-10})
    k=float(np.expm1(opt.x));return 0. if prof(0)<=prof(k) else k
