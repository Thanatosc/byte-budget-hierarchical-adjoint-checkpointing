"""Fair physical timing workers and independent one-pass calibration assets."""
from common import OUT,save,digest
from runtime_v2 import setup_wave,check_pin,model_h_schedule
from time import perf_counter
from functools import partial
import argparse,json


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf-8'))


def prepare(args):
    from physical import np,telemetry,CALIBRATION_SHOT,TEST_SHOTS,InstrumentedRun,memory
    wave,true,initial,meta=setup_wave(args.dataset,args.steps)
    prior_profile={};wave.set_shot(initial,CALIBRATION_SHOT)
    sizes,profile_seconds,rates=telemetry(wave,16,args.atol,True,profile=prior_profile)
    directory=OUT/'references'/args.data_id;directory.mkdir(exist_ok=True)
    available=memory()['available_memory_bytes']
    estimated=(args.steps+2)*int(np.prod([n+4 for n in initial.shape]))*4
    use_full=estimated<.45*available
    operators=wave.full_trajectory() if use_full else None
    if operators:
        for op in operators:_=op.cfunction
    references=[];tick=perf_counter()
    for index,shot in [(-1,CALIBRATION_SHOT),*enumerate(TEST_SHOTS[:2])]:
        target=wave.target(true,shot);wave.set_shot(initial,shot)
        if operators:grad,_,loss=wave.reference(target,operators)
        else:
            result=InstrumentedRun(wave,target,0,16,None).forecast((),reuse_tail=True)
            grad=np.array(wave.gradient.data);loss=result['objective']
        fields={}
        for name,array in [('target',target),('gradient',grad)]:
            path=directory/f'{name}_{index}_v2.npy';assert not path.exists()
            np.save(path,array,allow_pickle=False)
            fields[name+'_path']=path.relative_to(OUT).as_posix()
            fields[name+'_sha256']=digest(path)
        references.append(dict(index=index,shot=shot,objective=loss,
                               gradient_norm=float(np.linalg.norm(grad.astype(np.float64))),**fields))
    check_pin(meta['manual_affinity'])
    row=dict(action='prepare',data_id=args.data_id,dataset=args.dataset,steps=args.steps,atol=args.atol,
             sizes=sizes,profiles=[prior_profile],rates=rates,profile_seconds=profile_seconds,
             reference_seconds=perf_counter()-tick,reference_mode='full_trajectory' if use_full else 'lossless_zero_anchor_replay',
             full_reference_estimated_bytes=estimated,references=references,**meta,**memory())
    save(f'results/{args.data_id}_profile_v2.json',row)
    print(json.dumps(row),flush=True)


def worker(args):
    from physical import np,RuntimeCosts,InstrumentedRun,revolve_schedule,select_anchors,replay_with_tail,relative_error,memory
    from cached_executor import CachedRun
    from hierarchy import Plan,warm
    wave,true,initial,meta=setup_wave(args.dataset,args.steps)
    profile=read(f'results/{args.data_id}_profile_v2.json')
    prior={int(t):int(b) for t,b in profile['sizes'].items()}
    costs=RuntimeCosts([{int(t):v for t,v in profile['profiles'][0].items()}],args.steps,16)
    tick=perf_counter();jit=warm() if args.policy.startswith('byte_hrevolve') else 0
    if jit:tick=perf_counter()
    anchors=None;model=None
    if args.policy=='byte_hrevolve_cost':
        plan=Plan(prior,args.budget,args.steps,64,step=costs.block_seconds/16,enc=costs.encode,dec=costs.decode)
    elif args.policy=='byte_hrevolve_work':plan=Plan(prior,args.budget,args.steps,64)
    elif args.policy=='retained_byte_work':
        anchors=select_anchors(prior,args.budget,args.steps,16,edge_cost=partial(replay_with_tail,horizon=args.steps,stride=16))
        plan=None
    elif args.policy=='uniform':
        keys=sorted(prior);options=[]
        for k in range(len(keys)+1):
            selected=[keys[(i+1)*len(keys)//(k+1)] for i in range(k)]
            if sum(prior[t] for t in selected)<=args.budget:
                replay=sum(replay_with_tail(a,b,horizon=args.steps,stride=16) for a,b in zip([0,*selected],[*selected,args.steps]))
                options.append((replay,selected))
        anchors=min(options,key=lambda item:item[0])[1];plan=None
    else:
        plan=revolve_schedule(args.steps,16,args.slots,profile['rates'])
        model=model_h_schedule(plan,prior,costs.block_seconds/16,costs.encode,costs.decode,cache=args.policy!='hrevolve_uncached')
    planning=perf_counter()-tick
    specs=[r for r in profile['references'] if (r['index']==-1 if args.action=='calibrate' else r['index']>=0)]
    results=[];initial_plan=plan
    for spec in specs:
        assert digest(OUT/spec['target_path'])==spec['target_sha256']
        target=np.load(OUT/spec['target_path'],allow_pickle=False)
        wave.set_shot(initial,spec['shot']);tick=perf_counter();attempts=[];retry_planning=0
        if args.policy.startswith('hrevolve'):
            slots=args.slots;plan=initial_plan
            while True:
                if slots!=args.slots:
                    wave.set_shot(initial,spec['shot']);pt=perf_counter()
                    plan=revolve_schedule(args.steps,16,slots,profile['rates']);retry_planning+=perf_counter()-pt
                runner=CachedRun(wave,target,args.budget,16,args.atol,cache=args.policy!='hrevolve_uncached')
                measured=runner.hrevolve_shared(plan);attempts.append(dict(slots=slots,**measured))
                if measured['completed'] or args.action=='calibrate':break
                assert slots>0;slots-=1
            if measured['completed'] and len(attempts)==1:
                assert [measured[k] for k in ('replay_steps','encodes','decodes')]==[model[k] for k in ('replay_steps','encodes','decodes')],(measured,model)
        elif anchors is not None:
            measured=InstrumentedRun(wave,target,args.budget,16,args.atol).forecast(anchors,reuse_tail=True,retention_cost=partial(replay_with_tail,horizon=args.steps,stride=16))
            measured.update(encodes=measured['compressed_candidates'],decodes=measured['restores'],fallback_rejects=0)
        else:measured=CachedRun(wave,target,args.budget,16,args.atol).hierarchy(plan)
        seconds=perf_counter()-tick
        if measured['completed']:
            assert digest(OUT/spec['gradient_path'])==spec['gradient_sha256']
            exact=np.load(OUT/spec['gradient_path'],allow_pickle=False)
            error=relative_error(wave.gradient.data,exact,spec['gradient_norm'])
            measured.update(relative_gradient_error=error,quality_valid=error<=1e-5,
                            budget_valid=measured['peak_checkpoint_bytes']<=args.budget)
        if attempts:
            for key in ('replay_steps','encodes','decodes','compress_seconds','decompress_seconds','replay_seconds','adjoint_seconds','forward_compute_seconds','copy_restore_seconds'):
                measured[key]=sum(a.get(key,0) for a in attempts)
            measured['peak_checkpoint_bytes']=max(a['peak_checkpoint_bytes'] for a in attempts)
        results.append(dict(index=spec['index'],shot=spec['shot'],elapsed_seconds=seconds,
                            shot_restarts=max(0,len(attempts)-1),retry_planning_seconds=retry_planning,
                            attempts=attempts,**measured))
    check_pin(meta['manual_affinity'])
    completed=all(r['completed'] for r in results)
    print(json.dumps(dict(action=args.action,case_id=args.case_id,data_id=args.data_id,dataset=args.dataset,
                          steps=args.steps,atol=args.atol,budget_bytes=args.budget,block=args.block,policy=args.policy,slots=args.slots,
                          results=results,planning_seconds=planning,total_solve_seconds=planning+sum(r['elapsed_seconds'] for r in results),
                          jit_or_cache_load_seconds=jit,completed=completed,
                          quality_valid=completed and all(r.get('quality_valid',False) for r in results),
                          profile_seconds=profile['profile_seconds'],predicted_h_model=model,
                          **meta,**memory())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','calibrate','solve'])
    p.add_argument('--dataset',default='overthrust');p.add_argument('--steps',type=int,default=256)
    p.add_argument('--data-id',default='overthrust_t256');p.add_argument('--case-id',default='overthrust_t256_b1')
    p.add_argument('--budget',type=int,default=4321003);p.add_argument('--policy',default='byte_hrevolve_cost')
    p.add_argument('--atol',type=float,default=1e-5);p.add_argument('--slots',type=int,default=0);p.add_argument('--block',type=int,default=0)
    args=p.parse_args();prepare(args) if args.action=='prepare' else worker(args)
