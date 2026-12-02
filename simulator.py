"""Independent tree-to-action simulation for exhaustive model checks."""
from functools import lru_cache

def all_trees(plan,mode,a,b,q):
    # Includes splits at the final block, which the DP omits as nonnegative-cost dominated.
    @lru_cache(None)
    def enumerate_trees(mode,a,b,q):
        if b==a+1:return ((mode+'leaf',a,b),)
        result=[(mode+'peel',a,b,child) for child in enumerate_trees('R',a,b-1,q)]
        for c in range(a+1,b):
            qc=int(plan.weights[c])
            if qc>q:continue
            for right in enumerate_trees(mode,c,b,q-qc):
                for left in enumerate_trees('R',a,c,q):
                    result.append((mode+'split',a,b,c,right,left))
        return tuple(result)
    return enumerate_trees(mode,a,b,q)

class Tape:
    def __init__(self,plan,anchor=0,cached=False,capacity=None):
        self.plan=plan;self.position=int(plan.times[anchor]);self.cache=anchor if cached and anchor else None
        self.live={anchor:int(plan.weights[anchor])} if anchor else {}
        self.capacity=capacity if capacity is not None else plan.G
        self.next_reverse=plan.N;self.first=True
        self.replays=self.encodes=self.decodes=self.peak=0
        self.cost=0.0;self.log=[]

    def advance(self,end,first=False):
        assert end>=self.position
        n=end-self.position
        if not first:self.replays+=n;self.cost+=n*self.plan.step
        self.log.append(('forward' if first else 'replay',self.position,end));self.position=end

    def write(self,c):
        assert self.position==self.plan.times[c]
        self.encodes+=1;self.cost+=self.plan.enc[c]
        if self.cache==c:self.cache=None
        self.live[c]=int(self.plan.weights[c]);self.peak=max(self.peak,sum(self.live.values()))
        assert sum(self.live.values())<=self.capacity
        self.log.append(('write',c))

    def read(self,a):
        if a:
            assert a in self.live
            if self.cache!=a:self.decodes+=1;self.cost+=self.plan.dec[a];self.cache=a
        self.position=int(self.plan.times[a]);self.log.append(('read',a))

    def drop(self,c):
        self.live.pop(c)
        if self.cache==c:self.cache=None
        self.log.append(('drop',c))

    def reverse(self,a,b):
        assert b==self.next_reverse,(a,b,self.next_reverse)
        self.next_reverse=a;self.log.append(('reverse',a,b))

    def execute(self,node):
        kind,a,b,*rest=node;t=self.plan.times
        assert self.position==t[a],(kind,a,b,self.position)
        if kind.endswith('leaf'):
            self.advance(int(t[b]) if kind.startswith('F') else int(t[b]-1),kind.startswith('F'))
            self.reverse(a,b);return
        if kind.endswith('peel'):
            self.advance(int(t[b]) if kind.startswith('F') else int(t[b]-1),kind.startswith('F'))
            self.reverse(b-1,b);self.read(a);self.execute(rest[0]);return
        c,right,left=rest
        self.advance(int(t[c]),kind.startswith('F'));self.write(c)
        self.execute(right);self.drop(c);self.read(a);self.execute(left)

def simulate(plan,tree,anchor=0,cached=False,capacity=None):
    machine=Tape(plan,anchor,cached,capacity)
    machine.next_reverse=tree[2]
    machine.execute(tree)
    assert machine.next_reverse==anchor
    return machine
