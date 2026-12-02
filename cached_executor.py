"""One shared versioned decoded cache for H-Revolve and the hierarchical executor."""
from common import OUT
from physical import InstrumentedRun,perf_counter,np

class Storage:
    def __init__(self,owner,cache=True):
        self.owner=owner;self.enabled=cache
        self.live={};self.versions={};self.key=self.pair=None
        self.used=self.peak=self.hits=self.misses=self.invalidations=0
    def invalidate(self,t):
        if self.key is not None and self.key[0]==t:
            self.key=self.pair=None;self.invalidations+=1
    def prepare_write(self,t):self.invalidate(t)
    def admit(self,t,code):
        needed=self.used+len(code)-len(self.live.get(t,b''))
        if needed>self.owner.budget:return False
        self.live[t]=code;self.used=needed;self.peak=max(self.peak,self.used)
        self.versions[t]=self.versions.get(t,0)+1
        assert self.used==sum(map(len,self.live.values())) and self.used<=self.owner.budget
        return True
    def cached(self,t):return t>0 and self.key==(t,self.versions.get(t))
    def read(self,t):
        if t==0:self.owner.restore(0,None);return
        key=(t,self.versions[t])
        if self.enabled and key==self.key:self.hits+=1
        else:
            self.key=self.pair=None
            self.pair=self.owner.decode(self.live[t]);self.key=key;self.misses+=1
        self.owner.restore(t,self.pair)
        if not self.enabled:self.key=self.pair=None
    def drop(self,t):
        self.used-=len(self.live.pop(t,b''));self.invalidate(t)
    def close(self):
        self.key=self.pair=None
        self.live.clear();self.used=0

class CachedRun(InstrumentedRun):
    def __init__(self,*args,cache=True):
        super().__init__(*args);self.store=Storage(self,cache)
        self.fallbacks=self.next_reverse=0
    def report(self,complete=True,**extra):
        if self.forward_seconds is None:self.forward_seconds=perf_counter()-self.start
        row=super().finish(self.store.peak)
        row.update(completed=complete,encodes=self.saves,decodes=self.restores,
                   cache_hits=self.store.hits,cache_misses=self.store.misses,
                   cache_invalidations=self.store.invalidations,fallback_rejects=self.fallbacks,**extra)
        return row
    def hrevolve_shared(self,plan):
        actions,writes,final_reads=plan
        position=0;self.next_reverse=self.wave.steps
        for i,action in enumerate(actions):
            kind,idx=action.type,action.index
            if kind in ('Forward','Forwards'):
                low,high=(idx,idx) if kind=='Forward' else idx
                assert position==low*self.stride
                end=min((high+1)*self.stride,self.wave.steps)
                self.advance(position,end);position=end
            elif kind=='Write' and i in writes:
                assert position==idx[1]*self.stride
                self.store.prepare_write(position);code=self.encode(position)
                if not self.store.admit(position,code):
                    needed=self.store.used+len(code)-len(self.store.live.get(position,b''))
                    self.store.close();return self.report(False,overflow_position=position,needed_checkpoint_bytes=needed)
            elif kind=='Read':
                position=idx[1]*self.stride
                assert self.loss is not None
                self.store.read(position)
                if i in final_reads:self.store.drop(position)
            elif kind=='Discard':self.store.drop(idx[1]*self.stride)
            elif kind=='Backward':
                assert position==idx*self.stride
                end=min(position+self.stride,self.wave.steps)
                assert end==self.next_reverse
                if self.loss is None:self.advance(position,end);self.begin_reverse()
                else:self.advance(position,end-1)
                self.reverse(position,end);self.next_reverse=position
            elif kind!='Write':raise ValueError(kind)
        assert self.next_reverse==0 and self.store.used==0
        self.store.close();return self.report()

    def hierarchy(self,plan):
        self.plan=plan;self.next_reverse=self.wave.steps
        self._first(0,plan.G)
        assert self.next_reverse==0 and self.store.used==0
        self.store.close()
        row=self.report(planned_objective=plan.objective,planned_counts=plan.counts())
        if not self.fallbacks:
            assert (row['replay_steps'],row['encodes'],row['decodes'])==plan.counts(),row
        return row
    def _reverse_block(self,a,b):
        t=self.plan.times
        assert t[b]==self.next_reverse
        self.reverse(int(t[a]),int(t[b]));self.next_reverse=int(t[a])
    def _remaining(self):
        return min(self.plan.G,(self.budget-self.store.used)*self.plan.G//self.budget)
    def _write(self,c):
        t=int(self.plan.times[c]);self.store.prepare_write(t);code=self.encode(t)
        accepted=self.store.admit(t,code)
        if not accepted:self.fallbacks+=1
        return accepted
    def _first(self,a,q):
        p=self.plan;t=p.times;N=p.N
        if a==N-1:
            self.advance(int(t[a]),int(t[N]));self.begin_reverse();self._reverse_block(a,N);return
        c=int(p.cf[a,q])
        if c<0:
            self.advance(int(t[a]),int(t[N]));self.begin_reverse();self._reverse_block(N-1,N)
            self.store.read(int(t[a]));self._rep(a,N-1,q);return
        self.advance(int(t[a]),int(t[c]))
        if self._write(c):
            self._first(c,q-int(p.weights[c]));self.store.drop(int(t[c]))
            self.store.read(int(t[a]));self._rep(a,c,q)
        else:
            self.advance(int(t[c]),int(t[N]));self.begin_reverse();self._reverse_block(N-1,N)
            self.store.read(int(t[a]));self._rep(a,N-1,self._remaining())
    def _rep(self,a,b,q):
        p=self.plan;t=p.times
        if b==a+1:
            self.advance(int(t[a]),int(t[b]-1));self._reverse_block(a,b);return
        cached=self.store.cached(int(t[a])) or a==0
        c=int((p.c1 if cached else p.c0)[a,b,q])
        if c<0:
            self.advance(int(t[a]),int(t[b]-1));self._reverse_block(b-1,b)
            self.store.read(int(t[a]));self._rep(a,b-1,q);return
        self.advance(int(t[a]),int(t[c]))
        if self._write(c):
            self._rep(c,b,q-int(p.weights[c]));self.store.drop(int(t[c]))
            self.store.read(int(t[a]));self._rep(a,c,q)
        else:
            self.advance(int(t[c]),int(t[b]-1));self._reverse_block(b-1,b)
            self.store.read(int(t[a]));self._rep(a,b-1,self._remaining())
