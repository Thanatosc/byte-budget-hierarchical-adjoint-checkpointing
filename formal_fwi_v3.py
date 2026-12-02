"""Four-policy FWI workers, frozen one-pass profiles and post-optimization audits."""
from common import OUT,save,digest
from interior_fwi_v3 import Problem,STEPS,STRIDE,ITERATIONS
from runtime_v2 import check_pin,model_h_schedule
from time import perf_counter
from functools import partial
import argparse,json


def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))


def prepare():
    from physical import np,telemetry,RuntimeCosts,revolve_schedule
    p=Problem('float32',True);p.precondition=np.load(OUT/'data/precondition_v3.npy',allow_pickle=False)
    directory=OUT/'data/formal_assets';directory.mkdir(exist_ok=True);paths=[]
    for i,target in enumerate(p.targets):
        path=directory/f'target_{i}.npy';assert not path.exists();np.save(path,target,allow_pickle=False)
        paths.append(path.relative_to(OUT).as_posix())
    # A distinct calibration source, not one of the eight inversion sources.
    w=4;source=(w+int((p.shape[0]-2*w-1)*.45),w+int((p.shape[1]-2*w-1)*.58),w)
    p.set_source((p.initial_velocity*p.scale)**2,source)
    profile={};sizes,seconds,rates=telemetry(p.wave,STRIDE,1e-5,True,profile=profile)
    budget=int(4321003*int(np.prod(p.shape))/(101*101*36))
    costs=RuntimeCosts([profile],STEPS,STRIDE);models=[];tick=perf_counter()
    for slots in range(len(sizes)+1):
        item=model_h_schedule(revolve_schedule(STEPS,STRIDE,slots,rates),sizes,costs.block_seconds/STRIDE,costs.encode,costs.decode)
        models.append(dict(slots=slots,**item))
    selected=min((r for r in models if r['predicted_peak_bytes']<=budget),key=lambda r:r['predicted_seconds'])
    row=dict(dtype='float32',budget_bytes=budget,atol=1e-5,G=64,sizes=sizes,profile=profile,rates=rates,
        profile_seconds=seconds,calibration_source=source,h_slots=selected['slots'],h_selection_seconds=perf_counter()-tick,
        h_selection='Single frozen profile, predicted live bytes and cached replay/codec model; no test-outcome selection',
        h_models=models,target_paths=paths,target_sha256=[digest(OUT/path) for path in paths],
        precondition_path='data/precondition_v3.npy',precondition_sha256=digest(OUT/'data/precondition_v3.npy'),
        true_velocity_sha256=digest(OUT/'data/true_velocity_v3.npy'),sources=p.sources)
    check_pin(p.affinity);save('results/formal_assets_v3.json',row)
    print(json.dumps(dict(event='assets',budget=budget,h_slots=row['h_slots'],profile_seconds=seconds)),flush=True)


class FormalProblem(Problem):
    def __init__(self,policy,assets):
        super().__init__('float32',build_full=policy=='full',assets=assets)
        from physical import RuntimeCosts,revolve_schedule,select_anchors,replay_with_tail,memory
        from hierarchy import Plan,warm
        self.policy=policy;self.assets=assets;self.budget=assets['budget_bytes'];self.costs=RuntimeCosts([
            {int(t):v for t,v in assets['profile'].items()}],STEPS,STRIDE)
        prior={int(t):int(v) for t,v in assets['sizes'].items()};self.prior=prior;self.hplans={}
        self.jit_seconds=warm() if policy=='byte_hrevolve_cost' else 0
        tick=perf_counter()
        if policy=='byte_hrevolve_cost':self.plan=Plan(prior,self.budget,STEPS,64,
            step=self.costs.block_seconds/STRIDE,enc=self.costs.encode,dec=self.costs.decode)
        elif policy=='hrevolve_cached':self.hplans[assets['h_slots']]=revolve_schedule(STEPS,STRIDE,assets['h_slots'],assets['rates'])
        elif policy=='retained_byte_work':self.anchors=select_anchors(prior,self.budget,STEPS,STRIDE,
            edge_cost=partial(replay_with_tail,horizon=STEPS,stride=STRIDE))
        self.planning_seconds=perf_counter()-tick
        self.memory=memory

    def solve_shot(self,model,index):
        from physical import InstrumentedRun,revolve_schedule,replay_with_tail
        from cached_executor import CachedRun
        target=self.targets[index];source=self.sources[index];self.set_source(model,source,index)
        tick=perf_counter();attempts=[];byte_events=[]
        class TrackedCached(CachedRun):
            def encode(owner,t):
                code=super().encode(t);byte_events.append(dict(time=int(t),bytes=len(code),forecast=self.prior[int(t)]));return code
        class TrackedRetained(InstrumentedRun):
            def encode(owner,t):
                code=super().encode(t);byte_events.append(dict(time=int(t),bytes=len(code),forecast=self.prior[int(t)]));return code
        if self.policy=='full':
            field,_,loss=self.wave.reference(target,self.full)
            return field,dict(index=index,objective=loss,seconds=perf_counter()-tick,peak_checkpoint_bytes=0,
                fallback_rejects=0,shot_restarts=0,encodes=0,decodes=0,replay_steps=0,byte_events=[],budget_valid=True)
        if self.policy=='hrevolve_cached':
            slots=self.assets['h_slots']
            while True:
                if slots not in self.hplans:self.hplans[slots]=revolve_schedule(STEPS,STRIDE,slots,self.assets['rates'])
                self.set_source(model,source,index)
                runner=TrackedCached(self.wave,target,self.budget,STRIDE,1e-5)
                measured=runner.hrevolve_shared(self.hplans[slots]);attempts.append(measured)
                if measured['completed']:break
                assert slots>0;slots-=1
            for key in ('replay_steps','encodes','decodes','compress_seconds','decompress_seconds','replay_seconds','adjoint_seconds'):
                measured[key]=sum(a.get(key,0) for a in attempts)
            measured['peak_checkpoint_bytes']=max(a['peak_checkpoint_bytes'] for a in attempts)
        elif self.policy=='byte_hrevolve_cost':
            measured=TrackedCached(self.wave,target,self.budget,STRIDE,1e-5).hierarchy(self.plan)
        else:
            measured=TrackedRetained(self.wave,target,self.budget,STRIDE,1e-5).forecast(self.anchors,reuse_tail=True,
                retention_cost=partial(replay_with_tail,horizon=STEPS,stride=STRIDE))
            measured.update(encodes=measured['compressed_candidates'],decodes=measured['restores'],fallback_rejects=0)
        assert measured['completed'] and measured['peak_checkpoint_bytes']<=self.budget
        return self.np.array(self.wave.gradient.data),dict(measured,index=index,seconds=perf_counter()-tick,
            shot_restarts=max(0,len(attempts)-1),attempts=attempts,byte_events=byte_events,budget_valid=True)

    def evaluate(self,theta,record=True):
        np=self.np;tick=perf_counter();velocity,model=self.model(theta);g=np.zeros_like(theta);loss=0.;shots=[]
        for index in range(len(self.sources)):
            field,row=self.solve_shot(model,index);loss+=row['objective'];g+=self.project(model,field)
            row['gradient_norm']=float(np.linalg.norm(field.astype(np.float64)));shots.append(row)
        if self.norm is None:self.norm=loss
        z=self.parameter_scale*self.precondition[self.active]*theta
        value=loss/self.norm+.5*self.regularization*float(z@z)/theta.size
        gradient=g/self.norm+self.regularization*z*self.parameter_scale*self.precondition[self.active]/theta.size
        if record:
            self.by_theta[theta.tobytes()]=value
            self.evaluations.append(dict(evaluation=len(self.evaluations),objective=value,data_objective=loss/self.norm,
                seconds=perf_counter()-tick,errors=self.errors(velocity),shots=shots))
        return value,gradient

    def audits(self,theta,tag):
        from physical import telemetry
        np=self.np;tick=perf_counter();rows=[];drift=[]
        chosen=[('initial',self.zero),('middle',np.load(OUT/self.accepted[len(self.accepted)//2-1]['theta_path'],allow_pickle=False)),('final',theta)]
        if self.policy!='full':
            assert self.full is None
            self.saved=self.wave.wavefield('saved_audit',STEPS+2)
            self.full=(self.wave.forward_operator(self.saved,True,'AuditFullRecord'),self.wave.reverse_operator(self.saved,'AuditFullReverse'))
            for op in self.full:_=op.cfunction
        for label,current in chosen:
            velocity,model=self.model(current)
            if self.policy!='full':
                for index in range(len(self.sources)):
                    field,measured=self.solve_shot(model,index)
                    self.set_source(model,self.sources[index],index)
                    exact,_,_=self.wave.reference(self.targets[index],self.full)
                    norm=float(np.linalg.norm(exact.astype(np.float64)))
                    error=float(np.linalg.norm(field.astype(np.float64)-exact.astype(np.float64))/norm)
                    rows.append(dict(model=label,shot=index,relative_gradient_error=error,quality_valid=error<=1e-5,
                        peak_bytes=measured['peak_checkpoint_bytes'],fallback_rejects=measured.get('fallback_rejects',0)))
            self.set_source(model,self.assets['calibration_source'])
            sizes,seconds,_=telemetry(self.wave,STRIDE,1e-5,False)
            ratios=[sizes[t]/self.prior[t] for t in sizes]
            drift.append(dict(model=label,sizes=sizes,maximum_actual_to_forecast=max(ratios),
                median_actual_to_forecast=float(np.median(ratios)),mean_absolute_relative_mismatch=float(np.mean([abs(sizes[t]-self.prior[t])/sizes[t] for t in sizes])),
                observation_seconds=seconds,used_to_retune=False))
        return dict(seconds=perf_counter()-tick,gradient_checks=rows,byte_drift=drift,
            scope='Initial/middle/final audits only, after optimization; no assertion that every optimizer evaluation was quality audited')


def worker(args):
    assets=read('results/formal_assets_v3.json')
    assert all(digest(OUT/path)==sha for path,sha in zip(assets['target_paths'],assets['target_sha256']))
    p=FormalProblem(args.policy,assets);tag=f'fwi_{args.policy}_r{args.block}_v3'
    theta,velocity,row=p.optimize(tag)
    before_audit=p.memory();audit=p.audits(theta,tag)
    for name,array in [('velocity',velocity),('theta',theta)]:
        path=OUT/'data'/f'{tag}_{name}.npy';assert not path.exists();p.np.save(path,array,allow_pickle=False)
    improvement=100*(1-row['final_errors']['physical']/row['initial_errors']['physical'])
    row.update(tag=tag,policy=args.policy,block=args.block,physical_error_reduction_percent=improvement,
        recovery_valid=improvement>=10 and row['final_objective']<=.5,atol=None if args.policy=='full' else 1e-5,
        budget_bytes=p.budget,G=64,planning_seconds=p.planning_seconds,jit_seconds=p.jit_seconds,
        total_solver_seconds=row['seconds']+p.planning_seconds,solver_memory_before_audit=before_audit,
        audit=audit,manual_affinity=p.affinity,topology=p.topology,
        velocity_path=f'data/{tag}_velocity.npy',theta_path=f'data/{tag}_theta.npy',
        profile_seconds=assets['profile_seconds'],h_slots=assets['h_slots'])
    check_pin(p.affinity);save('results/'+tag+'.json',row)
    print(json.dumps(dict(event='summary',tag=tag,recovery=row['recovery_valid'],physical_reduction=improvement,
        final_objective=row['final_objective'],solver_seconds=row['total_solver_seconds'],
        audit_quality_passes=sum(q['quality_valid'] for q in audit['gradient_checks']),audit_checks=len(audit['gradient_checks']))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','worker']);p.add_argument('--policy',default='full')
    p.add_argument('--block',type=int,default=0);args=p.parse_args();prepare() if args.action=='prepare' else worker(args)
