"""Restricted hierarchical byte DP with a single decoded-slot state."""
from common import OUT, ROOT
import numpy as np
from numba import njit
from time import perf_counter

@njit(cache=True)
def fill(times, weights, enc, dec, step, G):
    N=len(times)-1
    r0=np.full((N+1,N+1,G+1),np.inf)
    r1=np.full((N+1,N+1,G+1),np.inf)
    c0=np.full((N+1,N+1,G+1),-2,dtype=np.int16)
    c1=np.full((N+1,N+1,G+1),-2,dtype=np.int16)
    first=np.zeros((N+1,G+1))
    cf=np.full((N+1,G+1),-2,dtype=np.int16)
    for a in range(N):
        for q in range(G+1):
            r0[a,a+1,q]=r1[a,a+1,q]=step*(times[a+1]-times[a]-1)
    for length in range(2,N+1):
        for a in range(N-length+1):
            b=a+length
            da=dec[a] if a>0 else 0.0
            for q in range(G+1):
                peel=step*(times[b]-times[a]-1)+r1[a,b-1,q]
                best=np.inf;choice=-1
                for c in range(a+1,b-1):
                    qc=weights[c]
                    if qc<=q:
                        value=step*(times[c]-times[a])+enc[c]+r0[c,b,q-qc]+da+r1[a,c,q]
                        if value<best:best=value;choice=c
                r0[a,b,q]=peel+da;c0[a,b,q]=-1
                r1[a,b,q]=peel;c1[a,b,q]=-1
                if best<r0[a,b,q]:r0[a,b,q]=best;c0[a,b,q]=choice
                if best<r1[a,b,q]:r1[a,b,q]=best;c1[a,b,q]=choice
    for a in range(N-2,-1,-1):
        da=dec[a] if a>0 else 0.0
        for q in range(G+1):
            first[a,q]=da+r1[a,N-1,q];cf[a,q]=-1
            for c in range(a+1,N-1):
                qc=weights[c]
                if qc<=q:
                    value=enc[c]+first[c,q-qc]+da+r1[a,c,q]
                    if value<first[a,q]:first[a,q]=value;cf[a,q]=c
    return r0,r1,c0,c1,first,cf

class Plan:
    def __init__(self,sizes,B,T,G=64,S=16,step=1.0,enc=None,dec=None):
        if min(B,T,G,S)<1:raise ValueError('Positive budget, horizon, buckets and stride required')
        N=(T+S-1)//S
        self.times=np.array([min(k*S,T) for k in range(N+1)],dtype=np.int64)
        self.weights=np.array([0,*[(int(sizes[k*S])*G+B-1)//B for k in range(1,N)],0],dtype=np.int64)
        self.enc=np.array([float((enc or {}).get(int(t),0)) for t in self.times])
        self.dec=np.array([float((dec or {}).get(int(t),0)) for t in self.times])
        if np.any(self.enc<0) or np.any(self.dec<0) or step<0:raise ValueError('Costs must be nonnegative')
        self.N,self.G,self.B,self.T,self.S,self.step=N,G,B,T,S,float(step)
        self.sizes=sizes
        tick=perf_counter()
        self.r0,self.r1,self.c0,self.c1,self.first,self.cf=fill(
            self.times,self.weights,self.enc,self.dec,self.step,G)
        self.kernel_seconds=perf_counter()-tick
        self.objective=float(self.first[0,G])
        self.table_bytes=sum(a.nbytes for a in (self.r0,self.r1,self.c0,self.c1,self.first,self.cf))

    def tree_rep(self,a,b,q,cached):
        if b==a+1:return ('Rleaf',a,b)
        c=int((self.c1 if cached else self.c0)[a,b,q])
        if c<0:return ('Rpeel',a,b,self.tree_rep(a,b-1,q,True))
        return ('Rsplit',a,b,c,self.tree_rep(c,b,q-int(self.weights[c]),False),self.tree_rep(a,c,q,True))

    def tree_first(self,a=0,q=None):
        if q is None:q=self.G
        if a==self.N-1:return ('Fleaf',a,self.N)
        c=int(self.cf[a,q])
        if c<0:return ('Fpeel',a,self.N,self.tree_rep(a,self.N-1,q,True))
        return ('Fsplit',a,self.N,c,self.tree_first(c,q-int(self.weights[c])),self.tree_rep(a,c,q,True))

    def counts(self,tree=None,cached=False):
        if tree is None:tree=self.tree_first()
        kind,a,b,*rest=tree
        t=self.times;da=int(a>0)
        if kind=='Rleaf':return (int(t[b]-t[a]-1),0,0)
        if kind=='Fleaf':return (0,0,0)
        if kind in ('Rpeel','Fpeel'):
            x=self.counts(rest[0],True)
            return (x[0]+(int(t[b]-t[a]-1) if kind=='Rpeel' else 0),x[1],x[2]+da*int(not cached if kind=='Rpeel' else True))
        c,right,left=rest
        x=self.counts(right,False);y=self.counts(left,True)
        return (x[0]+y[0]+(int(t[c]-t[a]) if kind=='Rsplit' else 0),x[1]+y[1]+1,x[2]+y[2]+da)

def warm():
    tick=perf_counter();Plan({16:10},100,32,8)
    return perf_counter()-tick
