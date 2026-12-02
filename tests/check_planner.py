"""Compare against independently enumerated action trees and inspect rounding."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from hierarchy import Plan
from simulator import all_trees,simulate
rng=np.random.default_rng(20261202)
for case in range(20):
    N=int(rng.integers(3,7));G=int(rng.integers(3,9));B=100
    sizes={k*16:int(rng.integers(15,65)) for k in range(1,N)}
    enc={t:float(rng.random()) for t in sizes};dec={t:float(rng.random()) for t in sizes}
    p=Plan(sizes,B,N*16,G,step=.02,enc=enc,dec=dec)
    costs=[simulate(p,t).cost for t in all_trees(p,'F',0,N,G)]
    assert abs(min(costs)-p.objective)<1e-11
    tape=simulate(p,p.tree_first())
    assert (tape.replays,tape.encodes,tape.decodes)==p.counts()
    assert tape.peak<=G
p=Plan({16:33,32:33,48:33},100,64,4)
assert p.weights[1:4].tolist()==[2,2,2]
print(json.dumps(dict(status='PASS',exhaustive_cases=20,rounding_counterexample=True)))
