"""Serialized three-block formal inversion matrix with lossless recovery gating."""
from common import OUT,save
import subprocess,sys,json
from datetime import datetime,timezone
from common import digest


def preserve_interrupted(tag):
    """Keep interrupted outputs; never overwrite them when restarting a worker."""
    base=OUT.resolve()
    paths=[OUT/'logs'/f'{tag}.stdout',OUT/'logs'/f'{tag}.stderr',
           OUT/'data'/f'{tag}_trajectory',OUT/'data'/f'{tag}_velocity.npy',
           OUT/'data'/f'{tag}_theta.npy']
    moves=[]
    for source in paths:
        if not source.exists():continue
        number=1
        while source.with_name(source.name+f'.interrupted{number}').exists():number+=1
        destination=source.with_name(source.name+f'.interrupted{number}')
        assert source.resolve().is_relative_to(base) and destination.resolve().is_relative_to(base)
        source.rename(destination)
        moves.append(dict(source=source.relative_to(OUT).as_posix(),preserved=destination.relative_to(OUT).as_posix()))
    if moves:
        record=dict(tag=tag,time_utc=datetime.now(timezone.utc).isoformat(),reason='Worker interrupted before final result; completed workers retained',moves=moves)
        with (OUT/'logs/resume_events_v3.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(record)+'\n')


def completed(tag,policy,block):
    path=OUT/'results'/f'{tag}.json'
    if not path.exists():return None
    row=json.loads(path.read_text(encoding='utf-8'))
    assert row['tag']==tag and row['policy']==policy and row['block']==block
    assert (OUT/row['velocity_path']).is_file() and (OUT/row['theta_path']).is_file()
    print('REUSE COMPLETED '+tag,flush=True)
    return row


def launch(tag,args,timeout=1800):
    preserve_interrupted(tag)
    print('START '+tag,flush=True)
    with (OUT/'logs'/f'{tag}.stdout').open('x',encoding='utf-8') as out,(OUT/'logs'/f'{tag}.stderr').open('x',encoding='utf-8') as err:
        proc=subprocess.Popen([sys.executable,'-B','formal_fwi_v3.py',*args],stdout=out,stderr=err,cwd=OUT)
        try:code=proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill();proc.wait();code=-1
    print(f'END {tag} exit={code}',flush=True)
    assert code==0,(tag,code,(OUT/'logs'/f'{tag}.stderr').read_text(encoding='utf-8')[-3000:])


gate=json.loads((OUT/'results/interior_precheck_v3.json').read_text(encoding='utf-8'));assert gate['status']=='PASS'
assets_path=OUT/'results/formal_assets_v3.json'
if not assets_path.exists():launch('formal_prepare_v3',['prepare'])
assets=json.loads(assets_path.read_text(encoding='utf-8'))
assert all(digest(OUT/path)==sha for path,sha in zip(assets['target_paths'],assets['target_sha256']))
first=completed('fwi_full_r0_v3','full',0)
if first is None:
    launch('fwi_full_r0_v3',['worker','--policy','full','--block','0'])
    first=completed('fwi_full_r0_v3','full',0)
assert first['recovery_valid'],'FP32 full reference did not reproduce recovery; compressed matrix stopped'
rows=[first]
policies=['full','hrevolve_cached','byte_hrevolve_cost','retained_byte_work']
for block in range(3):
    order=policies[block:]+policies[:block]
    for policy in order:
        if block==0 and policy=='full':continue
        tag=f'fwi_{policy}_r{block}_v3'
        row=completed(tag,policy,block)
        if row is None:
            launch(tag,['worker','--policy',policy,'--block',str(block)])
            row=completed(tag,policy,block)
        rows.append(row)
matrix=dict(workers=len(rows),rows=rows,
    order='Three cyclic four-policy blocks; block0 full ran first as the FP32 gate',
    profile_frozen=True,published_or_submitted=False)
if not (OUT/'results/FORMAL_FWI_MATRIX_v3.json').exists():save('results/FORMAL_FWI_MATRIX_v3.json',matrix)
print('FORMAL FWI MATRIX COMPLETE: 12 workers',flush=True)
