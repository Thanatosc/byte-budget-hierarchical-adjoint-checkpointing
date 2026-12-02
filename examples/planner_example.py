"""Small variable-byte planning example; no seismic data or physical solver needed."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hierarchy import Plan
sizes={16:180,32:330,48:240,64:120,80:260}
plan=Plan(sizes,700,96,64,step=.001,
          enc={t:.005 for t in sizes},dec={t:.007 for t in sizes})
print(json.dumps(dict(objective_seconds=plan.objective,counts=plan.counts(),
                     predicted_weights=plan.weights.tolist(),table_bytes=plan.table_bytes)))
