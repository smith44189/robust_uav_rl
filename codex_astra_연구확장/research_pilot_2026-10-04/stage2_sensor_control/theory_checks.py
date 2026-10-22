"""Independent small-system theory checks; no training and no artifact writes.

These are textbook observability facts and explicit paired-world constructions,
NOT claims of research novelty or certified performance of any learned method.

API: run_theory_checks(dt=0.05, horizon_s=20.0) -> JSON-compatible dictionary.
CLI: python theory_checks.py prints that dictionary to stdout.

Reference for the classical observability rank criterion:
Astrom and Murray, Feedback Systems, Output Feedback / State Estimation:
https://www.cds.caltech.edu/~murray/FBS/Output_Feedback.html

Pairwise bounds below follow directly from
((a-c)^2 + (b-c)^2)/2 = ((a+b)/2-c)^2 + (a-b)^2/4.
"""
import json
import numpy as np

REFERENCE = 'https://www.cds.caltech.edu/~murray/FBS/Output_Feedback.html'


def double_integrator(dt):
    dt = float(dt)
    if not dt > 0:
        raise ValueError('dt must be positive')
    return np.array([[1., dt], [0., 1.]]), np.array([.5*dt*dt, dt])


def observability_matrix(f, h):
    return np.vstack([h @ np.linalg.matrix_power(f, k) for k in range(f.shape[0])])


def solve_lqr_reference(dt=.05):
    """Independent DARE fixed point for validating the runner's LQR gain."""
    a, b = double_integrator(dt)
    q, r = np.diag([1., .2]), .1
    p = q.copy()
    for iteration in range(10000):
        nxt = q + a.T@p@a - np.outer(a.T@p@b, b@p@a)/(r+b@p@b)
        if np.max(np.abs(nxt-p)) < 1e-12:
            p = nxt
            break
        p = nxt
    else:
        raise AssertionError('Reference Riccati iteration did not converge')
    k = (b@p@a)/(r+b@p@b)
    residual = q+a.T@p@a-np.outer(a.T@p@b,b@p@a)/(r+b@p@b)-p
    assert np.max(np.abs(residual)) < 1e-10
    eig = np.linalg.eigvals(a-np.outer(b,k))
    assert np.max(np.abs(eig)) < 1
    return {'gain':k.tolist(), 'P':p.tolist(), 'dare_residual_max':float(np.max(np.abs(residual))),
            'closed_loop_eigenvalues_real_imag':[[float(x.real),float(x.imag)] for x in eig],
            'note':'Unconstrained LQR stability does not by itself prove global stability with input saturation.'}


def augmented_bias_observability(dt=.05):
    """z=[p,v,bp,bv], where both sensor biases are CONSTANT in this test."""
    a,_ = double_integrator(dt)
    f = np.eye(4)
    f[:2,:2] = a
    h = np.array([[1.,0.,1.,0.],[0.,1.,0.,1.]])
    obs = observability_matrix(f,h)
    gauge = np.array([1.,0.,-1.,0.])
    rank = int(np.linalg.matrix_rank(obs))
    assert rank == 3
    assert np.allclose(obs@gauge,0,rtol=0,atol=1e-13)
    assert np.allclose(f@gauge,gauge,rtol=0,atol=1e-13)
    # Knowing p0 removes the translation direction; constant bv is observable
    # from position differences if bp really is constant.
    with_initial_anchor = np.vstack([obs,[1.,0.,0.,0.]])
    assert np.linalg.matrix_rank(with_initial_anchor)==4
    return {'state_order':['p','v','constant_bp','constant_bv'], 'F':f.tolist(),'H':h.tolist(),
            'observability_rank':rank,'null_direction':gauge.tolist(),
            'null_direction_residual':float(np.linalg.norm(obs@gauge)),
            'rank_with_exact_initial_position_anchor':int(np.linalg.matrix_rank(with_initial_anchor)),
            'source':REFERENCE,
            'interpretation':'Absolute position and constant position bias are inseparable. Constant velocity bias is not an additional unobservable direction under the constant-position-bias model. Arbitrary dynamic spoofing changes this conclusion.'}


def paired_world_check(kind, dt=.05, horizon_s=20., seed=20261004):
    """Couple identical noise across worlds to prove identical observation laws.

    Common inputs imply state difference A^k dx0. The sensor corruption cancels
    exactly that difference. The observed histories therefore coincide under
    any causal controller sharing its random bits between the two worlds.
    The saturated LQR-on-measurement law below is only a numerical check.
    """
    n = int(round(horizon_s/dt))
    assert abs(n*dt-horizon_s)<1e-10
    a,b = double_integrator(dt)
    times = np.arange(n+1)*dt
    if kind == 'unknown_initial_position_bias':
        states0 = np.array([[2.5,0.],[1.5,0.]])
        bp0 = np.array([-.5,.5])
        bv = np.zeros(2)
        attacks = np.zeros((2,n+1))
    elif kind == 'velocity_bias_and_dynamic_spoof':
        states0 = np.array([[2.,.02],[2.,-.02]])
        bp0 = np.zeros(2)
        bv = np.array([-.02,.02])
        attacks = np.stack([-.02*times,.02*times])
    else:
        raise ValueError(kind)
    assert np.max(np.abs(bp0))<=.5
    assert np.max(np.abs(bv))<=.02+1e-12
    assert np.max(np.abs(attacks))<=.5+1e-12
    assert np.max(np.abs(np.diff(attacks,axis=1)/dt))<=.1+1e-12
    assert np.max(np.abs(bp0[:,None]+attacks))<=1.+1e-12
    assert np.all((np.abs(states0[:,0])>=1)&(np.abs(states0[:,0])<=3))
    assert np.all(np.abs(states0[:,1])<=.3)
    rng=np.random.default_rng(seed)
    process=rng.normal(0,.1,n)
    velocity_noise=rng.normal(0,.05,n+1)
    gain=np.array(solve_lqr_reference(dt)['gain'])
    x=np.empty((2,n+1,2)); x[:,0]=states0
    obs=np.empty_like(x); controls=np.empty((2,n))
    for t in range(n+1):
        obs[:,t,0]=x[:,t,0]+bp0+attacks[:,t]
        obs[:,t,1]=x[:,t,1]+bv+velocity_noise[t]
        if t<n:
            controls[:,t]=np.clip(-obs[:,t]@gain,-2,2)
            for world in range(2):
                x[world,t+1]=a@x[world,t]+b*(controls[world,t]+process[t])
    predicted_gap=np.array([(np.linalg.matrix_power(a,t)@(states0[0]-states0[1])) for t in range(n+1)])
    assert np.max(np.abs(obs[0]-obs[1]))<1e-9
    assert np.max(np.abs(controls[0]-controls[1]))<1e-9
    assert np.max(np.abs((x[0]-x[1])-predicted_gap))<1e-9
    # Any common estimate must incur at least this pair-averaged squared error;
    # tracking toward the same absolute zero has the same position lower bound.
    position_lb=predicted_gap[:,0]**2/4
    mean_pair_position_sq=(x[0,:,0]**2+x[1,:,0]**2)/2
    assert np.all(mean_pair_position_sq+1e-12>=position_lb)
    return {'case':kind,'horizon_s':horizon_s,'dt':dt,'initial_states':states0.tolist(),
            'constant_position_bias':bp0.tolist(),'constant_velocity_bias':bv.tolist(),
            'dynamic_attack_max_abs':float(np.max(np.abs(attacks))),
            'dynamic_attack_max_rate':float(np.max(np.abs(np.diff(attacks,axis=1)/dt))),
            'max_observation_difference':float(np.max(np.abs(obs[0]-obs[1]))),
            'max_control_difference':float(np.max(np.abs(controls[0]-controls[1]))),
            'terminal_position_separation':float(abs(predicted_gap[-1,0])),
            'terminal_worst_world_absolute_position_error_lower_bound':float(abs(predicted_gap[-1,0])/2),
            'terminal_pair_mean_squared_position_error_lower_bound':float(position_lb[-1]),
            'discrete_integrated_pair_mean_position_squared_lower_bound':float(dt*position_lb[:-1].sum()),
            'status':'Verified explicit indistinguishable pair; not a distribution-average lower bound under the benchmark random prior.',
            'noise_coupling':'Same acceleration and velocity-noise draws in both worlds. Each marginal has the specified Gaussian law.',
            'scope':'Any causal nonoracle controller with only the stated observations and common random bits; oracle state access breaks the indistinguishability premise.'}


def validate_runner_gain(gain, dt=.05):
    ref=np.array(solve_lqr_reference(dt)['gain'])
    actual=np.asarray(gain,dtype=float).reshape(-1)
    assert actual.shape==(2,)
    assert np.allclose(actual,ref,rtol=1e-8,atol=1e-9), (actual,ref)
    return {'matches_independent_dare_reference':True,'gain':actual.tolist()}


def clean_velocity_reconstruction(dt=.05, horizon_s=20., seed=20261004):
    """Acceleration noise alone does not defeat exact velocity integration."""
    a,b=double_integrator(dt)
    n=int(round(horizon_s/dt))
    rng=np.random.default_rng(seed)
    x=np.array([2.,.2]); estimate_p=float(x[0]); max_error=0.
    for k in range(n):
        u=2*np.sin(.13*k)
        acceleration_noise=rng.normal(0,.1)
        nxt=a@x+b*(u+acceleration_noise)
        # The observer needs only the initial position and noiseless velocity
        # endpoints, not u, the acceleration-noise draw, or future measurements.
        estimate_p += .5*dt*(x[1]+nxt[1])
        max_error=max(max_error,abs(estimate_p-nxt[0]))
        x=nxt
    assert max_error<1e-10
    return {'max_position_reconstruction_error':float(max_error),
            'identity':'p[k+1]-p[k] = dt*(v[k]+v[k+1])/2 under the specified ZOH model',
            'information_used':'Exact initial position plus current/previous clean velocity only; acceleration noise is NOT revealed.',
            'interpretation':'Known clean initial position plus clean velocity is structurally favorable even WITH acceleration process noise. Report it as a sanity case, not evidence of a new robust observer.'}


def observer_integration_checks(build_observer, dt=.05, horizon_s=20.):
    """Audit actual observer implementations in the indistinguishable worlds."""
    names=['raw','integrator','velocity_kf','bias_kf','window4','window20']
    n=int(round(horizon_s/dt)); a,b=double_integrator(dt)
    gain=np.array(solve_lqr_reference(dt)['gain'])
    config={'dt':dt,'process_accel_std':.1,'position_noise_std':.02,'velocity_noise_std':.05}
    rng=np.random.default_rng(20261004)
    process=rng.normal(0,.1,n); vnoise=rng.normal(0,.05,n+1)
    rows=[]
    for kind in ['unknown_initial_position_bias','velocity_bias_and_dynamic_spoof']:
        for name in names:
            x=np.array([[2.5,0.],[1.5,0.]]) if kind=='unknown_initial_position_bias' else np.array([[2.,.02],[2.,-.02]])
            bp=np.array([-.5,.5]) if kind=='unknown_initial_position_bias' else np.zeros(2)
            bv=np.zeros(2) if kind=='unknown_initial_position_bias' else np.array([-.02,.02])
            slope=np.zeros(2) if kind=='unknown_initial_position_bias' else np.array([-.02,.02])
            initial_gap=x[0]-x[1]
            y=x+np.stack([bp,bv+vnoise[0]],axis=1)
            observers=[build_observer(name,config,y[i]) for i in range(2)]
            max_y_delta=max_est_delta=max_u_delta=0.
            min_position_bound_slack=float('inf')
            for k in range(n+1):
                estimates=np.array([o.estimate() for o in observers])
                assert np.all(np.isfinite(estimates))
                max_y_delta=max(max_y_delta,float(np.max(np.abs(y[0]-y[1]))))
                max_est_delta=max(max_est_delta,float(np.max(np.abs(estimates[0]-estimates[1]))))
                dp=initial_gap[0]+k*dt*initial_gap[1]
                mse=float(np.mean((estimates[:,0]-x[:,0])**2))
                min_position_bound_slack=min(min_position_bound_slack,mse-dp*dp/4)
                if k==n: break
                controls=np.clip(-estimates@gain,-2,2)
                max_u_delta=max(max_u_delta,float(abs(controls[0]-controls[1])))
                x=np.array([a@x[i]+b*(controls[i]+process[k]) for i in range(2)])
                y=x+np.stack([bp+slope*(k+1)*dt,bv+vnoise[k+1]],axis=1)
                for i in range(2): observers[i].update(y[i],controls[i])
            assert max_y_delta<1e-8 and max_est_delta<1e-8 and max_u_delta<1e-8
            assert min_position_bound_slack>=-1e-8
            rows.append({'case':kind,'observer':name,'max_observation_delta':max_y_delta,
                         'max_estimate_delta':max_est_delta,'max_control_delta':max_u_delta,
                         'minimum_pair_mean_squared_error_minus_bound':min_position_bound_slack})
    return {'passed':True,'checks':rows,'note':'Actual observers received only y and previous u; the two hidden worlds remain indistinguishable under their own closed-loop controls.'}


def run_theory_checks(dt=.05, horizon_s=20.):
    return {'purpose':'Independent sanity checks, known control theory, no novelty claim',
            'lqr_reference':solve_lqr_reference(dt),
            'augmented_constant_bias_observability':augmented_bias_observability(dt),
            'clean_velocity_exact_reconstruction':clean_velocity_reconstruction(dt,horizon_s),
            'indistinguishable_pairs':[paired_world_check(k,dt,horizon_s) for k in
                ['unknown_initial_position_bias','velocity_bias_and_dynamic_spoof']],
            'design_cautions':[
                'An exact initial position anchor is additional information; compare clean and biased initialization separately.',
                'Do not give a nonoracle observer true initial state or realized process-noise samples.',
                'Piecewise-constant per-step acceleration SD 0.1 gives process covariance sigma^2 B B^T; it is not a continuous-time spectral-density specification.',
                'Known A,B plus noiseless known initial state and no process noise enables exact dead reckoning. Keep that scenario as an explicitly favorable sanity case.',
                'Even with unknown acceleration noise, exact initial position plus clean velocity permits exact trapezoidal position reconstruction in this ZOH model.',
                'Constant-bias observability conclusions cannot be reused as a certificate against arbitrary dynamic position spoofing.',
                'State-estimation error and true-state tracking/control cost must be reported separately.',
                'Same attack amplitude/rate bounds do not imply the same realized energy or equal attack strength.',
                'The paired constructions are existence/worst-world arguments, not typical-case performance predictions.',
                'A finite clean/ramp/sine suite is not a worst-case adversarial evaluation or robustness certificate.',
                'All controllers should share control limits, target, cost, noise realizations, horizons, and observer-accessible information.'
            ]}


if __name__=='__main__':
    print(json.dumps(run_theory_checks(),indent=2,allow_nan=False))
