"""Fresh work-objective scaling and independent measured-cost G sensitivity."""
from common import OUT,ROOT,save,append,digest,bind
from hierarchy import Plan,warm
from numba import njit
import json,numpy as np
from statistics import median
from time import perf_counter


@njit(cache=True)
def flat_value(times,weights,G,S):
    n=len(times);dp=np.full((n,G+1),np.inf);dp[0,0]=0.
    for j in range(1,n):
        w=weights[j]
        if w>G:continue
        for i in range(j):
            length=times[j]-times[i];chunks=(length+S-1)//S
            edge=chunks*(length-1)-S*chunks*(chunks-1)//2
            if j==n-1:edge-=length-1
            for q in range(G-w+1):
                dp[j,q+w]=min(dp[j,q+w],dp[i,q]+edge)
    return np.min(dp[-1]),dp.nbytes


def main():
    bind(4)
    profile_path=ROOT/'.data/parallel_computing/planner_profile.json'
    source=json.loads(profile_path.read_text(encoding='utf-8'))
    sizes0={int(t):int(b) for t,b in source['sizes'].items()}
    jit=warm();tick=perf_counter();flat_value(np.array([0,16,32]),np.array([0,1,0]),8,16)
    flat_jit=perf_counter()-tick;rows=[]
    for N in (16,32,64,128):
        T=N*16;sizes={t:b for t,b in sizes0.items() if 0<t<T and t%16==0}
        assert len(sizes)==N-1
        for G in (32,64,128,256):
            times=np.array([0,*sorted(sizes),T],dtype=np.int64)
            weights=np.array([0,*[(sizes[t]*G+4321002)//4321003 for t in sorted(sizes)],0],dtype=np.int64)
            for kind in ('hierarchical','retained_flat'):
                repetitions=[]
                for rep in range(5):
                    tick=perf_counter()
                    if kind=='hierarchical':
                        plan=Plan(sizes,4321003,T,G);objective=plan.objective;table=plan.table_bytes
                    else:objective,table=flat_value(times,weights,G,16)
                    repetitions.append(perf_counter()-tick)
                row=dict(kind=kind,objective_mode='work',N=N,T=T,G=G,objective=float(objective),
                    median_planning_seconds=median(repetitions),raw_seconds=repetitions,
                    table_bytes=int(table),table_scope='All hierarchy value/choice arrays; flat objective-only value array',
                    source_sha256=digest(profile_path))
                rows.append(row);append('results/planner_tradeoff_raw_v2.jsonl',row)
    for row in rows:
        reference=next(r for r in rows if r['kind']==row['kind'] and r['N']==row['N'] and r['G']==256)
        row['excess_objective_vs_G256_percent']=100*(row['objective']/reference['objective']-1)
    costs=[]
    for path in sorted((OUT/'results').glob('overthrust_t*_profile_v2.json')):
        if '_e1e5' in path.name:continue
        p=json.loads(path.read_text(encoding='utf-8'));sizes={int(t):int(b) for t,b in p['sizes'].items()}
        telemetry={int(t):v for t,v in p['profiles'][0].items()}
        step=median(v[0] for v in telemetry.values())/16
        enc={t:v[1] for t,v in telemetry.items()};dec={t:v[2] for t,v in telemetry.items()}
        for fraction in (.5,.75,1.,1.5):
            B=int(4321003*fraction)
            for G in (32,64,128,256):
                repetitions=[]
                for rep in range(3):
                    tick=perf_counter();plan=Plan(sizes,B,p['steps'],G,step=step,enc=enc,dec=dec)
                    repetitions.append(perf_counter()-tick)
                costs.append(dict(data_id=p['data_id'],T=p['steps'],G=G,budget_fraction=fraction,
                    modeled_objective_seconds=plan.objective,planned_counts=plan.counts(),
                    median_planning_seconds=median(repetitions),raw_seconds=repetitions,
                    table_bytes=plan.table_bytes,source_sha256=digest(path)))
    for row in costs:
        reference=next(r for r in costs if r['data_id']==row['data_id'] and r['budget_fraction']==row['budget_fraction'] and r['G']==256)
        row['excess_objective_vs_G256_percent']=100*(row['modeled_objective_seconds']/reference['modeled_objective_seconds']-1)
    for N in (16,32,64,128):
        for kind in ('hierarchical','retained_flat'):
            values=[r['objective'] for r in rows if r['N']==N and r['kind']==kind]
            assert all(a>=b for a,b in zip(values,values[1:]))
    save('results/planner_tradeoff_v2.json',dict(work_scaling=rows,measured_cost=costs,
        first_hierarchy_call_seconds=jit,first_flat_call_seconds=flat_jit,
        limits='G256 is a finer integer reference, not an unquantized oracle. Objective comparisons are within each schedule family; no wall-time or accuracy regret guarantee. Flat timing uses value-only DP without frontier pruning/backtracking.'))
    print('Planner tradeoff complete: 32 work scaling + 48 measured-cost cases.',flush=True)


if __name__=='__main__':main()
