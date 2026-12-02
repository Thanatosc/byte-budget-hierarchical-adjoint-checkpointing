"""Controlled interior-anomaly 3D FWI with a consistent weighted discrete adjoint."""
from common import OUT,ROOT,bind,save,digest
from runtime_v2 import pin,check_pin
from time import perf_counter
import json

STEPS=512;STRIDE=16;SPONGE=4;WIDTH=8;ITERATIONS=40


class Problem:
    def __init__(self,dtype_name='float64',build_full=True,assets=None):
        self.topology=bind(4)
        from physical import np,WaveOperators
        from devito import SparseTimeFunction
        from scipy.ndimage import gaussian_filter
        self.np=np;self.dtype=getattr(np,dtype_name);self.parameter_scale=.1;self.regularization=.01
        raw=np.load(ROOT/'inputs/overthrust_base.npy',allow_pickle=False)[::2,::2,::2].astype(np.float64)
        self.shape=raw.shape;self.spacing=200;w=SPONGE
        self.initial_velocity=gaussian_filter(raw,sigma=4)
        self.physical=np.zeros(self.shape,bool);self.physical[w:-w,w:-w,w:-w]=True
        self.sources=[(w+int((self.shape[0]-2*w-1)*x),w+int((self.shape[1]-2*w-1)*y),z)
            for z in (w,self.shape[2]-w-1) for x,y in ((.25,.25),(.75,.25),(.25,.75),(.75,.75))]
        coordinates=np.indices(self.shape)
        distance=np.minimum.reduce([np.minimum(coordinates[k],self.shape[k]-1-coordinates[k]) for k in range(3)])
        taper=np.clip((distance-w)/2,0,1)
        self.active=self.physical.copy()
        for source in self.sources:
            radius=np.sqrt(sum((coordinates[k]-source[k])**2 for k in range(3)))
            self.active&=radius>2
            taper*=np.clip((radius-2)/2,0,1)
        anomaly=np.clip(gaussian_filter(raw,sigma=1.5)/self.initial_velocity-1,-.08,.08)
        self.true_velocity=self.initial_velocity*(1+taper*anomaly)
        self.scale=.4/max(float(self.true_velocity.max()),float(self.initial_velocity.max()))
        self.wave=wave=WaveOperators(self.shape,STEPS,STRIDE+1,4,self.dtype)
        wave.damp.data[:]=np.exp(-.075*(np.maximum(0,w-distance)/w)**2).astype(self.dtype)
        rx,ry=np.meshgrid(np.arange(w+1,self.shape[0]-w,5),np.arange(w+1,self.shape[1]-w,5),indexing='ij')
        rx=rx.ravel();ry=ry.ravel();n=rx.size
        wave.receivers=(np.tile(rx,2),np.tile(ry,2),np.repeat([w,self.shape[2]-w-1],n))
        rec_args=dict(grid=wave.grid,npoint=2*n,nt=STEPS+2,coordinates=np.column_stack(wave.receivers).astype(self.dtype))
        wave.traces=SparseTimeFunction(name='rec_bi',**rec_args);wave.residual=SparseTimeFunction(name='res_bi',**rec_args)
        wave.first=wave.forward_operator(wave.u,True,'InteriorRecord')
        wave.replay=wave.forward_operator(wave.u,False,'InteriorReplay')
        wave.reverse=wave.reverse_operator(wave.u,'InteriorReverse')
        period=(np.arange(STEPS)-3*WIDTH)/float(WIDTH)
        wave.wavelet=((1-2*period**2)*np.exp(-period**2)).astype(self.dtype)
        wave.observation_weights=np.ones(2*n,dtype=self.dtype)
        def begin_reverse(target):
            difference=np.asarray(wave.traces.data)-target
            weighted=difference*wave.observation_weights
            wave.v.data.fill(0);wave.gradient.data.fill(0)
            wave.v.data[STEPS%3][wave.receivers]=weighted[STEPS]
            wave.residual.data[1:STEPS+1]=weighted[:STEPS]
            return .5*float(np.sum(difference.astype(np.float64)*weighted.astype(np.float64)))
        wave.begin_reverse=begin_reverse
        for op in (wave.first,wave.replay,wave.reverse):_=op.cfunction
        self.affinity=pin(self.topology)
        self.saved=None;self.full=None
        if build_full:
            self.saved=wave.wavefield('saved_interior',STEPS+2)
            self.full=(wave.forward_operator(self.saved,True,'InteriorFullRecord'),wave.reverse_operator(self.saved,'InteriorFullReverse'))
            for op in self.full:_=op.cfunction
        self.weights=[]
        rec=np.column_stack(wave.receivers)
        for source in self.sources:self.weights.append((np.linalg.norm(rec-source,axis=1)>3).astype(self.dtype))
        self.targets=[]
        if assets:
            self.precondition=np.load(OUT/assets['precondition_path'],allow_pickle=False)
            self.targets=[np.load(OUT/p,allow_pickle=False) for p in assets['target_paths']]
        else:
            self.precondition=self.illumination_scale()
            true=(self.true_velocity*self.scale)**2
            for source in self.sources:
                self.set_source(true,source);wave.restore(0,None);wave.apply(wave.first,0,STEPS)
                self.targets.append(np.array(wave.traces.data))
        self.zero=np.zeros(int(self.active.sum()),dtype=np.float64)
        self.norm=None;self.by_theta={};self.evaluations=[];self.accepted=[]
        self.initial_error=self.errors(self.initial_velocity)
        check_pin(self.affinity)

    def set_source(self,model,source,index=None):
        np=self.np;wave=self.wave;wave.m.data[:]=model
        wave.source.coordinates.data[0]=source
        wave.source.data[1:STEPS+1,0]=wave.damp.data[source]*wave.wavelet
        wave.traces.data.fill(0)
        rec=np.column_stack(wave.receivers)
        wave.observation_weights[:]=(np.linalg.norm(rec-source,axis=1)>3).astype(self.dtype)

    def illumination_scale(self):
        assert self.full is not None
        np=self.np;energy=np.zeros(self.shape,dtype=np.float64);model=(self.initial_velocity*self.scale)**2
        for source in self.sources:
            self.set_source(model,source);self.wave.apply(self.full[0],0,STEPS)
            u=np.asarray(self.saved.data);energy+=np.einsum('tijk,tijk->ijk',u,u,optimize=True)
        median=float(np.median(energy[self.active]));assert median>0
        depth=np.array([float(np.mean(energy[:,:,z][self.active[:,:,z]])) if self.active[:,:,z].any() else median for z in range(self.shape[2])])
        depth_median=float(np.median(depth[SPONGE:-SPONGE]))
        factor=np.sqrt(median/(energy+.05*median))*np.sqrt(depth_median/(depth[None,None,:]+.05*depth_median))
        factor=np.clip(factor,.3,3);factor/=np.median(factor[self.active]);factor=np.clip(factor,.3,3)
        self.initial_illumination=energy
        return factor

    def model(self,theta):
        np=self.np;change=np.zeros(self.shape,dtype=np.float64)
        change[self.active]=self.parameter_scale*self.precondition[self.active]*theta
        velocity=self.initial_velocity*np.exp(change)
        return velocity,((velocity*self.scale)**2).astype(self.dtype)

    def project(self,model,field):
        return (2*self.parameter_scale*self.precondition[self.active]*model[self.active]*self.np.asarray(field,dtype=self.np.float64)[self.active])

    def errors(self,velocity):
        np=self.np;difference=velocity-self.true_velocity
        return dict(physical=float(np.linalg.norm(difference[self.physical])/np.linalg.norm(self.true_velocity[self.physical])),
            active=float(np.linalg.norm(difference[self.active])/np.linalg.norm(self.true_velocity[self.active])),
            global_error=float(np.linalg.norm(difference)/np.linalg.norm(self.true_velocity)))

    def evaluate(self,theta,record=True):
        np=self.np;tick=perf_counter();velocity,model=self.model(theta)
        gradient=np.zeros_like(theta);loss=0.;shots=[]
        for i,(source,target) in enumerate(zip(self.sources,self.targets)):
            self.set_source(model,source,i)
            field,_,value=self.wave.reference(target,self.full)
            gradient+=self.project(model,field);loss+=value
            shots.append(dict(index=i,objective=value,gradient_norm=float(np.linalg.norm(field.astype(np.float64)))))
        if self.norm is None:self.norm=loss
        z=self.parameter_scale*self.precondition[self.active]*theta
        regularizer=.5*self.regularization*float(z@z)/theta.size
        value=loss/self.norm+regularizer
        gradient=gradient/self.norm+self.regularization*z*self.parameter_scale*self.precondition[self.active]/theta.size
        if record:
            self.by_theta[theta.tobytes()]=value
            self.evaluations.append(dict(evaluation=len(self.evaluations),objective=value,data_objective=loss/self.norm,
                seconds=perf_counter()-tick,errors=self.errors(velocity),shots=shots))
        return value,gradient

    def gradient_check(self):
        np=self.np;_,g=self.evaluate(self.zero);rows=[];rng=np.random.default_rng(20261202)
        for index,d in enumerate((g.copy(),rng.standard_normal(g.shape))):
            d/=np.linalg.norm(d);eps=1e-4
            hi=self.evaluate(self.zero+eps*d,False)[0];lo=self.evaluate(self.zero-eps*d,False)[0]
            finite=(hi-lo)/(2*eps);exact=float(d@g)
            rows.append(dict(direction=index,finite_difference=finite,adjoint=exact,
                relative_error=abs(finite-exact)/max(abs(finite),abs(exact),1e-15)))
        assert all(r['relative_error']<5e-5 for r in rows),rows
        return rows

    def optimize(self,tag):
        from scipy.optimize import minimize
        path=OUT/'data'/(tag+'_trajectory');path.mkdir(exist_ok=True)
        def callback(theta):
            row=dict(iteration=len(self.accepted)+1,objective=self.by_theta[theta.tobytes()],errors=self.errors(self.model(theta)[0]))
            file=path/f"theta_{row['iteration']:03d}.npy";assert not file.exists();self.np.save(file,theta,allow_pickle=False)
            self.accepted.append(dict(theta_path=file.relative_to(OUT).as_posix(),**row))
            print(json.dumps(dict(event='accepted',**row)),flush=True)
        limit=.20/(self.parameter_scale*self.precondition[self.active])
        tick=perf_counter();fit=minimize(self.evaluate,self.zero.copy(),jac=True,method='L-BFGS-B',
            bounds=list(zip(-limit,limit)),callback=callback,
            options=dict(maxiter=ITERATIONS,ftol=1e-11,gtol=1e-7,maxls=20,maxcor=10))
        velocity,model=self.model(fit.x)
        return fit.x,velocity,dict(seconds=perf_counter()-tick,iterations=int(fit.nit),nfev=int(fit.nfev),
            optimizer_status=int(fit.status),message=str(fit.message),initial_errors=self.initial_error,
            final_errors=self.errors(velocity),final_objective=float(fit.fun),max_coefficient=float(model.max()),
            accepted=self.accepted,evaluations=self.evaluations)


def protocol():
    save('results/INTERIOR_FWI_PROTOCOL_v3.json',dict(
        data_source='inputs/overthrust_base.npy',downsample=2,shape=[51,51,18],physical_sponge_width=4,
        target='Controlled interior anomaly: sigma1.5 Overthrust/sigma4 background contrast clipped to +/-8%, tapered to zero at physical boundaries and source zones. Sponge and muted source zones share the initial background.',
        geometry='Eight sources, four on each of the top/bottom physical faces; receivers on both faces, five-cell lateral sampling',
        source_mute='Zero update within radius2 cells of sources; zero objective/adjoint channel weights within source-receiver distance3 cells',
        preconditioning='Fixed initial-model forward energy, inverse square-root local/depth scaling clipped [.3,3]; coordinate-map scaling with the exact chain rule',
        parameter='log velocity with +/-0.20 physical change bounds',courant_scale=.4,spacing_m=200,steps=STEPS,width=WIDTH,
        iterations=ITERATIONS,regularization=.01,dtype_precheck='float64',compression_atol_formal=1e-5,G=64,
        gate='Final physical-interior velocity L2 error reduced >=10% relative to initial; normalized data objective <=0.50. Global and active-mask errors also recorded.',
        limitations='Synthetic dual-sided cropped-domain anomaly recovery with matched forward modelling, not a surface-only field inversion or proof of the cause of prior failures',
        source_sha256=digest(OUT/'interior_fwi_v3.py')))


def precheck():
    protocol();p=Problem();checks=p.gradient_check();theta,velocity,row=p.optimize('interior_precheck_v3')
    improvement=100*(1-row['final_errors']['physical']/row['initial_errors']['physical'])
    row.update(status='PASS' if improvement>=10 and row['final_objective']<=.5 else 'FAIL_CONVERGENCE',
        physical_error_reduction_percent=improvement,gradient_checks=checks,shape=p.shape,
        physical_fraction=float(p.physical.mean()),active_fraction=float(p.active.mean()),sources=p.sources,
        receiver_count=len(p.wave.receivers[0]),manual_affinity=p.affinity,topology=p.topology)
    for name,array in [('true_velocity',p.true_velocity),('initial_velocity',p.initial_velocity),('final_velocity',velocity),
        ('physical_mask',p.physical),('active_mask',p.active),('precondition',p.precondition),('initial_illumination',p.initial_illumination),('final_theta',theta)]:
        self_path=OUT/'data'/f'{name}_v3.npy';assert not self_path.exists();p.np.save(self_path,array,allow_pickle=False)
    check_pin(p.affinity);save('results/interior_precheck_v3.json',row)
    print(json.dumps(dict(event='summary',status=row['status'],physical_error_reduction_percent=improvement,
        initial_errors=row['initial_errors'],final_errors=row['final_errors'],objective=row['final_objective'])),flush=True)


if __name__=='__main__':precheck()
