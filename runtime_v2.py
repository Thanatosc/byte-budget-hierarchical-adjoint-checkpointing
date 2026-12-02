"""Isolated native affinity, physical inputs and single-profile H planning."""
from common import OUT, ROOT, bind, digest
import ctypes
from time import perf_counter


def pin(topology):
    from physical import thread_affinities
    helper=ctypes.CDLL(str(OUT/'cache/omp_affinity_probe.dll'))
    fn=helper.bind_omp_workers
    fn.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_int),ctypes.POINTER(ctypes.c_ulong),ctypes.POINTER(ctypes.c_uint64)]
    fn.restype=ctypes.c_int
    n=4
    ids=(ctypes.c_int*n)(*topology['logical_ids'])
    tids=(ctypes.c_ulong*n)();masks=(ctypes.c_uint64*n)()
    actual=fn(n,ids,tids,masks)
    expected={int(tids[i]):[int(ids[i])] for i in range(n)}
    observed={r['tid']:r['logical_ids'] for r in thread_affinities()}
    assert actual==n and all(observed.get(t)==v for t,v in expected.items()),(expected,observed)
    return dict(expected=expected,verified=True)


def check_pin(record):
    from physical import thread_affinities
    observed={r['tid']:r['logical_ids'] for r in thread_affinities()}
    record['verified']=all(observed.get(int(t))==v for t,v in record['expected'].items())
    assert record['verified'],(record,observed)


def velocity_path(dataset):
    return ROOT/('inputs/overthrust_base.npy' if dataset=='overthrust' else 'inputs/MarmousiVP_3d.raw')


def setup_wave(dataset,steps,dtype=None,downsample=1):
    topology=bind(4)
    from physical import np,load_model,WaveOperators,CALIBRATION_SHOT
    tick=perf_counter()
    path=velocity_path(dataset)
    true,initial=load_model(path,downsample,3)
    wave=WaveOperators(initial.shape,steps,17,4,dtype or np.float32)
    for op in (wave.first,wave.replay,wave.reverse):_=op.cfunction
    wave.check_receiver_sampling(initial)
    wave.set_shot(initial,CALIBRATION_SHOT);wave.restore(0,None)
    for op in (wave.first,wave.replay,wave.reverse):wave.apply(op,0,16)
    affinity=pin(topology)
    return wave,true,initial,dict(topology=topology,manual_affinity=affinity,setup_seconds=perf_counter()-tick,
                                 velocity_sha256=digest(path),shape=list(initial.shape),
                                 decoded_slot_bytes=2*initial.nbytes,ring_bytes=wave.u.data_with_halo.nbytes)


def model_h_schedule(plan,prior,step,enc,dec,stride=16,cache=True):
    actions,writes,final_reads=plan
    live={};versions={};key=None;position=peak=replay=encodes=decodes=0
    cost=0.0;reverse_started=False
    for i,action in enumerate(actions):
        kind,idx=action.type,action.index
        if kind in ('Forward','Forwards'):
            lo,hi=(idx,idx) if kind=='Forward' else idx
            position=(hi+1)*stride
        elif kind=='Write' and i in writes:
            t=idx[1]*stride
            if key is not None and key[0]==t:key=None
            live[t]=prior[t];versions[t]=versions.get(t,0)+1
            peak=max(peak,sum(live.values()));cost+=enc.get(t,0);encodes+=1
        elif kind=='Read':
            t=idx[1]*stride;position=t
            if t:
                k=(t,versions[t])
                if not cache or k!=key:cost+=dec.get(t,0);decodes+=1;key=k if cache else None
            if i in final_reads:
                live.pop(t,None)
                if key is not None and key[0]==t:key=None
        elif kind=='Discard':
            t=idx[1]*stride;live.pop(t,None)
            if key is not None and key[0]==t:key=None
        elif kind=='Backward':
            # Only the final block uses mandatory first-forward states.
            if reverse_started:replay+=stride-1
            reverse_started=True
        if kind in ('Forward','Forwards') and reverse_started:
            lo,hi=(idx,idx) if kind=='Forward' else idx
            replay+=(hi+1-lo)*stride
    return dict(predicted_peak_bytes=peak,predicted_seconds=cost+replay*step,
                replay_steps=replay,encodes=encodes,decodes=decodes)
