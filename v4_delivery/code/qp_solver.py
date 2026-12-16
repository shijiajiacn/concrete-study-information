"""Simplex convex QP with checked certificates and deterministic fallbacks."""
import sys
from pathlib import Path
import numpy as np
sys.path.append(str(Path(__file__).resolve().parents[1]/'.solver_env'))
import quadprog

STATS = {}

def reset_stats():
    STATS.clear()
    STATS.update(calls=0, solvers={}, max_primal=0., max_dual=0.,
                 max_stationarity=0., max_complementarity=0., jitter=1e-10)

reset_stats()

def certificate(Q, w):
    grad=2*(Q@w)
    active=w>1e-10
    nu=float(np.mean(grad[active]))
    residual=grad-nu
    return dict(primal=max(abs(w.sum()-1), max(0.,-float(w.min()))),
                dual=max(0.,-float(residual.min())),
                stationarity=float(np.max(np.abs(residual[active]))),
                complementarity=float(np.max(np.abs(w*residual))))

def valid(c):
    return all(np.isfinite(v) and v<=1e-8 for v in c.values())

def active_set(Q):
    # Feasible active-set algorithm; adds violating inactive coordinates.
    # Merely deleting negative coordinates is not a correct general solver.
    n=len(Q); w=np.zeros(n);w[np.argmin(np.diag(Q))]=1
    free=list(np.flatnonzero(w))
    for _ in range(20*n*n):
        H=Q[np.ix_(free,free)]
        v=np.linalg.solve(H,np.ones(len(free)));v/=v.sum()
        candidate=np.zeros(n);candidate[free]=v
        if np.min(v)<-1e-12:
            direction=candidate-w
            losing=np.flatnonzero(direction< -1e-14)
            alpha=min(1.,float(np.min(-w[losing]/direction[losing])))
            w+=alpha*direction
            free=[j for j in free if w[j]>1e-12]
            w[np.abs(w)<1e-12]=0
            continue
        w=candidate
        grad=Q@w;nu=float(w@grad)
        inactive=[j for j in range(n) if j not in free]
        if not inactive or min(grad[inactive])-nu>=-1e-10:return w
        free.append(min(inactive,key=lambda j:grad[j]))
    raise RuntimeError('Active-set iteration limit')

def solve(d,g,l1,l2):
    scale=max(float(np.median(d)**2),1e-12)
    Q=np.outer(d,d)/scale+l1*np.eye(len(d))+l2*(g[:,None]==g[None,:])
    Qj=Q+1e-10*np.eye(len(d))
    n=len(d); errors=[]
    for solver in ['quadprog','OSQP','active_set']:
        try:
            if solver=='quadprog':
                C=np.column_stack([np.ones(n),np.eye(n)])
                w=quadprog.solve_qp(2*Qj,np.zeros(n),C,np.r_[1.,np.zeros(n)],meq=1)[0]
            elif solver=='OSQP':
                import osqp
                from scipy import sparse
                engine=osqp.OSQP()
                A=sparse.csc_matrix(np.vstack([np.ones(n),np.eye(n)]))
                engine.setup(P=sparse.csc_matrix(2*Qj),q=np.zeros(n),A=A,
                             l=np.r_[1.,np.zeros(n)],u=np.r_[1.,np.full(n,np.inf)],
                             eps_abs=1e-11,eps_rel=1e-11,max_iter=100000,
                             polishing=True,verbose=False)
                result=engine.solve()
                if result.info.status_val not in [1,2]:raise RuntimeError(result.info.status)
                w=result.x
            else:w=active_set(Qj)
            c=certificate(Q,w)  # Check the original, unjittered objective.
            if not valid(c):raise RuntimeError(f'KKT {c}')
            STATS['calls']+=1
            STATS['solvers'][solver]=STATS['solvers'].get(solver,0)+1
            for k,v in c.items():STATS['max_'+k]=max(STATS['max_'+k],v)
            return w
        except Exception as e:errors.append(f'{solver}: {e}')
    raise RuntimeError('; '.join(errors))
