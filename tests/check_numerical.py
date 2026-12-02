"""Lossless hierarchy, forced refusal and cache-controlled gradient smoke test."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import bind
bind(4)
from physical import np,WaveOperators,telemetry,revolve_schedule
from hierarchy import Plan
from cached_executor import CachedRun
from runtime_v2 import pin,check_pin
shape=(16,16,12);T=64
wave=WaveOperators(shape,T,17,4,np.float64)
for op in (wave.first,wave.replay,wave.reverse):_=op.cfunction
affinity=pin(bind(4))
initial=np.full(shape,.12,np.float64);true=initial.copy();true[6:10,6:10,4:8]*=1.04
shot=(.35,.45);target=wave.target(true,shot);wave.set_shot(initial,shot)
full=wave.full_trajectory()
for op in full:_=op.cfunction
reference,_,_=wave.reference(target,full);norm=np.linalg.norm(reference)
assert norm>0
pair_bytes=2*initial.nbytes
sizes={t:pair_bytes for t in range(16,T,16)};rates=(.1,.1)
rows=[]
for label,budget,prior in [('normal',pair_bytes*2,sizes),('forced_refusal',pair_bytes//2,{t:pair_bytes//8 for t in sizes})]:
    wave.set_shot(initial,shot);plan=Plan(prior,budget,T,64)
    result=CachedRun(wave,target,budget,16,None).hierarchy(plan)
    error=float(np.linalg.norm(wave.gradient.data-reference)/norm)
    assert error<1e-11 and result['peak_checkpoint_bytes']<=budget
    if label=='forced_refusal':assert result['fallback_rejects']>0
    rows.append(dict(test=label,gradient_error=error,refusals=result['fallback_rejects']))
wave.set_shot(initial,shot)
result=CachedRun(wave,target,pair_bytes*2,16,None).hrevolve_shared(revolve_schedule(T,16,2,rates))
error=float(np.linalg.norm(wave.gradient.data-reference)/norm)
assert result['completed'] and error<1e-11
check_pin(affinity)
print(json.dumps(dict(status='PASS',hierarchy=rows,cached_H_gradient_error=error)))
