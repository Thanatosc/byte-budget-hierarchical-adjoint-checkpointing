"""Resume-safe five-block matrix with retained failed and negative results."""
from common import OUT,save,append
import argparse,json,sys,subprocess
from time import perf_counter

POLICIES=['hrevolve_cached','byte_hrevolve_cost','hrevolve_cached_light','retained_byte_work',
          'byte_hrevolve_work','uniform','hrevolve_uncached']


def launch(action,case,policy=None,slots=0,block=0):
    tag=f"{case['case_id']}_{action}_{policy or 'none'}_k{slots}_r{block}_v2"
    target=OUT/'logs'/f'{tag}.json'
    if target.exists():return json.loads(target.read_text(encoding='utf-8'))
    cmd=[sys.executable,'-B',str(OUT/'benchmark_v2.py'),action,'--dataset',case['dataset'],
         '--steps',str(case['steps']),'--data-id',case['data_id'],'--case-id',case['case_id'],
         '--budget',str(case['budget']),'--slots',str(slots),'--block',str(block)]
    if policy:cmd+=['--policy',policy]
    print('START '+tag,flush=True);tick=perf_counter()
    with (OUT/'logs'/f'{tag}.stdout').open('x',encoding='utf-8') as stdout,(OUT/'logs'/f'{tag}.stderr').open('x',encoding='utf-8') as stderr:
        proc=subprocess.Popen(cmd,stdout=stdout,stderr=stderr,cwd=OUT)
        append('results/process_status_v2.jsonl',dict(event='started',tag=tag,pid=proc.pid,command=cmd,hard_timeout_seconds=1800))
        try:code=proc.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            print(f'HARD TIMEOUT: terminating owned process {proc.pid}',flush=True)
            import psutil
            for child in psutil.Process(proc.pid).children(recursive=True):child.kill()
            proc.kill();proc.wait();code=-1
    if code:
        row=dict(status='TIMEOUT' if code==-1 else 'ERROR',completed=False,tag=tag,
                 stderr=(OUT/'logs'/f'{tag}.stderr').read_text(encoding='utf-8')[-3500:])
    else:
        row=json.loads((OUT/'logs'/f'{tag}.stdout').read_text(encoding='utf-8').strip().splitlines()[-1])
        row['tag']=tag
    row['worker_wall_seconds']=perf_counter()-tick
    save(target.relative_to(OUT),row)
    append('results/process_status_v2.jsonl',dict(event='completed',tag=tag,exit_code=code,worker_wall_seconds=row['worker_wall_seconds']))
    print(f"END {tag} {row.get('status','OK')} {row.get('total_solve_seconds',0):.3f}s quality={row.get('quality_valid')}",flush=True)
    if code:raise RuntimeError(row)
    return row


def study(args):
    from physical import RuntimeCosts,revolve_schedule
    from runtime_v2 import model_h_schedule
    all_rows=[]
    for dataset,T in [('overthrust',256),('overthrust',512),('overthrust',1024),('marmousi',256)]:
        data_id=f'{dataset}_t{T}'
        if args.dataset and args.dataset!=dataset:continue
        c=dict(case_id=data_id,data_id=data_id,dataset=dataset,steps=T,budget=4321003)
        profile_path=OUT/'results'/f'{data_id}_profile_v2.json'
        if not profile_path.exists():launch('prepare',c)
        profile=json.loads(profile_path.read_text(encoding='utf-8'))
        prior={int(t):int(b) for t,b in profile['sizes'].items()}
        cost=RuntimeCosts([{int(t):v for t,v in profile['profiles'][0].items()}],T,16)
        if dataset=='overthrust':budgets=[(.5,int(4321003*.5)),(.75,int(4321003*.75)),(1.,4321003),(1.5,int(4321003*1.5))]
        else:
            n=1
            for value in profile['shape']:n*=value
            budgets=[(1.,int(4321003*n/(101*101*36)))]
        for fraction,budget in budgets:
            case=dict(c,case_id=f'{data_id}_b{fraction:g}',budget=budget)
            safe=budget//max(prior.values());mean=budget//int(sum(prior.values())/len(prior))
            shortlist=sorted(k for k in {0,1,2,3,4,safe,max(0,safe-1),safe+1,mean,mean+1} if k<=len(prior))
            trials=[launch('calibrate',case,'hrevolve_cached',k) for k in shortlist]
            viable=[r for r in trials if r['quality_valid']]
            assert viable,case
            reuse=min(viable,key=lambda r:r['total_solve_seconds'])['slots']
            tick=perf_counter();models=[]
            for k in range(len(prior)+1):
                model=model_h_schedule(revolve_schedule(T,16,k,profile['rates']),prior,cost.block_seconds/16,cost.encode,cost.decode)
                models.append(dict(slots=k,**model))
            eligible=[r for r in models if r['predicted_peak_bytes']<=budget]
            light=min(eligible,key=lambda r:r['predicted_seconds'])['slots']
            selection=dict(case_id=case['case_id'],dataset=dataset,steps=T,budget_bytes=budget,budget_fraction=fraction,
                           empirical_cached_slots=reuse,same_slots_uncached=reuse,light_cached_slots=light,
                           light_selection_seconds=perf_counter()-tick,light_models=models,shortlist=shortlist,
                           profile_seconds=profile['profile_seconds'],
                           empirical_search_wall_seconds=sum(r['worker_wall_seconds'] for r in trials),
                           empirical_search_solve_seconds=sum(r['total_solve_seconds'] for r in trials),
                           scope='One independent calibration-shot trial per candidate; not global optimal certification')
            selection_path=OUT/'results'/f"{case['case_id']}_selection_v2.json"
            if not selection_path.exists():save(selection_path.relative_to(OUT),selection)
            rows=[]
            # Five distinct cyclic positions in a seven-policy incomplete Latin design.
            for block,offset in enumerate([0,3,6,2,5]):
                order=POLICIES[offset:]+POLICIES[:offset]
                for policy in order:
                    slots=light if policy=='hrevolve_cached_light' else reuse if policy.startswith('hrevolve') else 0
                    rows.append(launch('solve',case,policy,slots,block))
            all_rows+=rows
            summary_path=OUT/'results'/f"{case['case_id']}_summary_v2.json"
            if not summary_path.exists():
                save(summary_path.relative_to(OUT),dict(case_id=case['case_id'],selection=selection,
                                                        workers=len(rows),quality_passes=sum(s.get('quality_valid',False) for r in rows for s in r['results']),
                                                        field_checks=sum(len(r['results']) for r in rows)))
            print(f"CASE COMPLETE {case['case_id']}",flush=True)
    # Reconstructed consolidated record preserves existing per-worker evidence.
    target=OUT/'results'/f"benchmark_{args.dataset or 'all'}_v2.jsonl"
    if not target.exists():
        with target.open('x',encoding='utf-8') as stream:
            for row in all_rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(f'MATRIX COMPLETE {len(all_rows)} timing workers',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['overthrust','marmousi'])
    study(p.parse_args())
