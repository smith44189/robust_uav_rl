"""Exact linear trajectory-feasibility LP, with bounded noise, prefix data only.

Offline identification diagnostic, NOT a closed-loop performance baseline.
This bounded-noise experiment must not be ranked with run_01's Gaussian noise.
Writes only set_membership_results.json beside this script; refuses overwrite.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

OUT=Path(__file__).with_name('set_membership_results.json')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def protocol():
    return {
        'dt':.05,'horizon_s':20.,'query_steps':[0,20,100,400],
        'initial_position_bounds':[-4.,4.],'initial_velocity_bounds':[-.5,.5],
        'constant_position_bias_bounds':[-.5,.5],'constant_velocity_bias_bounds':[-.02,.02],
        'acceleration_process_bounds':[-.1,.1],'velocity_measurement_noise_bounds':[-.05,.05],
        'position_measurement_noise':0.,'dynamic_position_bias_bounds':[-.5,.5],
        'dynamic_position_bias_initial':0.,'dynamic_bias_rate_limit':.1,'total_position_bias_limit':1.,
        'control':'u[k]=0.15*sin(k*dt), known nonadaptive common input',
        'settings':['constant_bias__prior_only','constant_bias__exact_initial_position',
                    'dynamic_bias__prior_only','dynamic_bias__exact_initial_position'],
        'queries':'For each prefix 0..k, independently minimize/maximize p[k] and v[k]. Future observations and future dynamics are absent.',
        'extra_anchor_information':'Only exact_initial_position settings additionally receive true p[0]=2. This is extra information, not a better algorithm.',
        'data_seed':26100442,'true_initial_state':[2.,.05],'true_bp':.2,'true_bv':.01,
        'true_dynamic_bias':'0.1*sin(0.2*t) in dynamic setting; zero otherwise',
        'true_process':'iid Uniform[-.08,.08] acceleration per interval',
        'true_velocity_noise':'iid Uniform[-.04,.04], within the preregistered larger feasible bounds',
        'interpretation':'Finite deterministic feasibility intervals for one synthetic trajectory. No probabilistic coverage, minimax learning, or novelty claim.',
    }


def make_data(cfg):
    dt=cfg['dt']; n=round(cfg['horizon_s']/dt)
    times=np.arange(n+1)*dt
    rng=np.random.default_rng(cfg['data_seed'])
    w=rng.uniform(-.08,.08,n); nv=rng.uniform(-.04,.04,n+1)
    u=.15*np.sin(times[:-1])
    a=np.array([[1.,dt],[0.,1.]]); b=np.array([.5*dt*dt,dt])
    x=np.empty((n+1,2)); x[0]=cfg['true_initial_state']
    for k in range(n): x[k+1]=a@x[k]+b*(u[k]+w[k])
    datasets={}
    for dynamic in [False,True]:
        d=.1*np.sin(.2*times) if dynamic else np.zeros(n+1)
        y=np.column_stack([x[:,0]+cfg['true_bp']+d,x[:,1]+cfg['true_bv']+nv])
        datasets[dynamic]={'state':x,'control':u,'process':w,'velocity_noise':nv,'dynamic':d,'observation':y}
    return datasets


def feasible_program(data,k,cfg,dynamic,anchor):
    # Variables: [p0,v0,...,pk,vk,bp,bv,w0,...,w(k-1),d0,...,dk].
    # The d block is omitted for constant-bias inference.
    bp=2*(k+1); bv=bp+1; wstart=bp+2; dstart=wstart+k
    count=dstart+(k+1 if dynamic else 0)
    bounds=[(None,None)]*(2*(k+1))+[tuple(cfg['constant_position_bias_bounds']),tuple(cfg['constant_velocity_bias_bounds'])]
    bounds+= [tuple(cfg['acceleration_process_bounds'])]*k
    if dynamic: bounds += [tuple(cfg['dynamic_position_bias_bounds'])]*(k+1)
    bounds[0]=(2.,2.) if anchor else tuple(cfg['initial_position_bounds'])
    bounds[1]=tuple(cfg['initial_velocity_bounds'])
    if dynamic: bounds[dstart]=(0.,0.)
    eq=[]; eqrhs=[]; ub=[]; ubrhs=[]
    def equality(terms,value): eq.append(terms); eqrhs.append(float(value))
    def upper(terms,value): ub.append(terms); ubrhs.append(float(value))
    dt=cfg['dt']
    for i in range(k+1):
        terms={2*i:1.,bp:1.}
        if dynamic: terms[dstart+i]=1.
        equality(terms,data['observation'][i,0])
        upper({2*i+1:1.,bv:1.},data['observation'][i,1]+.05)
        upper({2*i+1:-1.,bv:-1.},-data['observation'][i,1]+.05)
        if dynamic:
            upper({bp:1.,dstart+i:1.},1.)
            upper({bp:-1.,dstart+i:-1.},1.)
        if i<k:
            equality({2*(i+1):1.,2*i:-1.,2*i+1:-dt,wstart+i:-.5*dt*dt},.5*dt*dt*data['control'][i])
            equality({2*(i+1)+1:1.,2*i+1:-1.,wstart+i:-dt},dt*data['control'][i])
            if dynamic:
                upper({dstart+i+1:1.,dstart+i:-1.},dt*.1)
                upper({dstart+i+1:-1.,dstart+i:1.},dt*.1)
    def sparse(rows):
        rr=[];cc=[];vv=[]
        for r,terms in enumerate(rows):
            for c,v in terms.items(): rr.append(r);cc.append(c);vv.append(v)
        return coo_matrix((vv,(rr,cc)),shape=(len(rows),count)).tocsr()
    ae,au=sparse(eq),sparse(ub); be=np.array(eqrhs);bu=np.array(ubrhs)
    # Independent feasibility check of the actual synthetic hidden trajectory.
    truth=np.r_[data['state'][:k+1].ravel(),cfg['true_bp'],cfg['true_bv'],data['process'][:k]]
    if dynamic: truth=np.r_[truth,data['dynamic'][:k+1]]
    assert len(truth)==count
    assert np.max(np.abs(ae@truth-be))<1e-10
    assert np.max(au@truth-bu)<1e-10
    for val,(lo,hi) in zip(truth,bounds):
        assert lo is None or val>=lo-1e-10
        assert hi is None or val<=hi+1e-10
    return ae,be,au,bu,bounds


def solve_interval(data,k,cfg,dynamic,anchor):
    ae,be,au,bu,bounds=feasible_program(data,k,cfg,dynamic,anchor)
    result={'query_step':k,'query_time_s':k*cfg['dt'],'observations_used':k+1,
            'future_observations_used':0,'extra_exact_initial_anchor':anchor,'lp_variables':len(bounds),'intervals':{}}
    diagnostics=[]
    for label,index in [('position',2*k),('velocity',2*k+1)]:
        endpoints=[]
        for sign in [1.,-1.]:
            c=np.zeros(len(bounds));c[index]=sign
            sol=linprog(c,A_ub=au,b_ub=bu,A_eq=ae,b_eq=be,bounds=bounds,method='highs',
                        options={'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
            if not sol.success: raise AssertionError((k,dynamic,anchor,sol.message))
            eqerr=float(np.max(np.abs(ae@sol.x-be)))
            ineqerr=float(max(0.,np.max(au@sol.x-bu)))
            assert eqerr<1e-6 and ineqerr<1e-6
            endpoints.append(float(sol.x[index]))
            diagnostics.append({'coordinate':label,'side':'minimum' if sign==1 else 'maximum',
                                'solver_status':int(sol.status),'iterations':int(sol.nit),
                                'max_equality_residual':eqerr,'max_inequality_violation':ineqerr})
        truth=float(data['state'][k,0 if label=='position' else 1])
        assert endpoints[0]-1e-6<=truth<=endpoints[1]+1e-6
        result['intervals'][label]={'minimum':endpoints[0],'maximum':endpoints[1],
                                  'width':max(0.,endpoints[1]-endpoints[0]),'truth':truth,'contains_truth':True}
    result['lp_diagnostics']=diagnostics
    return result


def paired_velocity_witness(data,cfg):
    # A second admissible trajectory with the SAME p0, observations, and controls.
    # Change v0 by +.01; cancel the growing position shift through dynamic spoof
    # and cancel velocity shift with the constant bv. No noise changes needed.
    dt=cfg['dt'];n=len(data['control']);t=dt*np.arange(n+1)
    alternate={key:value.copy() for key,value in data.items()}
    alternate['state'][:,0]+=.01*t;alternate['state'][:,1]+=.01
    alternate['dynamic']-=.01*t
    alternate_cfg=dict(cfg,true_bv=cfg['true_bv']-.01)
    ae,be,au,bu,bounds=feasible_program(alternate,n,alternate_cfg,True,True)
    return {'verified_feasible_with_same_observations_and_inputs':True,
            'same_exact_initial_position':True,'velocity_separation':.01,
            'terminal_position_separation':float(.01*cfg['horizon_s']),
            'alternate_dynamic_max_abs':float(np.max(np.abs(alternate['dynamic']))),
            'interpretation':'Even an exact trajectory-feasibility solver cannot uniquely identify this dynamic-spoof/velocity-bias case. This is a constructive ambiguity, not a KF optimization failure.'}


def main():
    if OUT.exists(): raise FileExistsError('Refusing to overwrite '+str(OUT))
    cfg=protocol();source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cfg_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    record={'status':'protocol_fixed_before_data_generation','protocol_fixed_utc':stamp(),
            'protocol':cfg,'protocol_sha256':cfg_hash,'source_sha256':source}
    OUT.write_text(json.dumps(record,indent=2),encoding='utf-8')
    begin=time.perf_counter();datasets=make_data(cfg);results=[]
    for dynamic in [False,True]:
        for anchor in [False,True]:
            name=('dynamic_bias' if dynamic else 'constant_bias')+'__'+('exact_initial_position' if anchor else 'prior_only')
            queries=[solve_interval(datasets[dynamic],k,cfg,dynamic,anchor) for k in cfg['query_steps']]
            results.append({'setting':name,'queries':queries})
    # Constant-bias gauge remains exactly one metre wide with the unanchored prior.
    widths=[q['intervals']['position']['width'] for q in results[0]['queries']]
    assert np.allclose(widths,1.,atol=1e-6)
    anchor_widths=[q['intervals']['position']['width'] for q in results[1]['queries']]
    assert max(anchor_widths)<1e-6
    witness=paired_velocity_witness(datasets[True],cfg)
    record.update(status='completed',completed_utc=stamp(),elapsed_seconds=time.perf_counter()-begin,
                  results=results,velocity_ambiguity_witness=witness,
                  checks={'all_64_LPs_optimal':True,'all_16_query_intervals_contain_synthetic_truth':True,
                          'constant_bias_prior_only_position_width_1m':True,'constant_bias_exact_anchor_position_width_0':True},
                  limitations=['Bounded-noise experiment differs from main Gaussian benchmark; no cross-benchmark performance ranking.',
                               'One synthetic trajectory per bias model, not a statistical coverage or success-rate experiment.',
                               'Offline prefix inference with a known nonadaptive input; no closed-loop controller was designed or evaluated.',
                               'Exact initial anchor gives additional information. Interval improvement is not an algorithmic advantage.',
                               'Interval width is identification uncertainty, not actual error or expected control cost.',
                               'Classical set-membership linear feasibility and observability; no new RL method or novelty claim.'])
    assert source==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUT.write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf-8')
    for r in results:
        print(r['setting'],[(q['query_step'],round(q['intervals']['position']['width'],6),round(q['intervals']['velocity']['width'],6)) for q in r['queries']])
    print('Elapsed',record['elapsed_seconds'],'seconds; verified ambiguity',witness)


if __name__=='__main__': main()
