"""Deterministic checks for the explicit structural-information learner.

No environment observations, random draws, or policy training. Perturbed row
means below are deterministic mathematical inputs, not simulated samples.
Analytic proofs are in the companion note; meshes do not replace them.
"""
from pathlib import Path
import hashlib
import itertools
import json
import math
import numpy as np
import mpmath as mp

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
COUNTS = {}
MAX_ERROR = 0.0
GAMMA = .8
ELL = 1 / np.sqrt(2)
HIGH = .9
Z = np.sqrt(3)
KCON = np.sqrt(160/61)
G = np.array([1., 1., -1., -1.])/2
B = np.array([1., -1., 1., -1.])/2
K = np.array([1., -1., -1., 1.])/2
N = (-17*G+4*B)/np.sqrt(305)
M = (4*G+17*B)/np.sqrt(305)
V = (N+M)/np.sqrt(2)
EAX = (M-N)/np.sqrt(2)
C = np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]])
PBASE = np.array([[.8, .6, .4, .2], [.2, .4, .6, .8]])
EBASE = C-GAMMA*PBASE


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, label):
    arr = np.asarray(ok)
    COUNTS[label] = COUNTS.get(label, 0)+int(arr.size)
    if not np.all(arr):
        raise AssertionError(label)


def close(a, b, label, tol=5e-12):
    global MAX_ERROR
    error = np.abs(np.asarray(a)-np.asarray(b))
    MAX_ERROR = max(MAX_ERROR, float(np.max(error)))
    check(error <= tol, label)


def model(theta, phi=0.):
    rot = np.eye(4)+(np.cos(theta)-1)*(np.outer(EAX, EAX)+np.outer(K, K))
    rot += np.sin(theta)*(np.outer(K, EAX)-np.outer(EAX, K))
    normal = np.eye(4)+(np.cos(phi)-1)*(np.outer(N, N)+np.outer(M, M))
    normal += np.sin(phi)*(np.outer(N, M)-np.outer(M, N))
    flow = EBASE@normal@rot
    transition = (C-flow)/GAMMA
    axis = rot.T@(np.cos(phi)*M-np.sin(phi)*N)
    perpendicular = rot.T@K
    return transition, flow, np.stack([axis, perpendicular], axis=1)


def estimate_critical(phat):
    sine = np.clip(-KCON*(K@phat), -np.sin(.08), np.sin(.08))
    return float(np.arcsin(sine))


def estimate_wide(phat):
    normal = (C[1]-.1-GAMMA*phat)/(np.sqrt(305)/25)
    sc = np.clip(V@normal, ELL, np.sin(np.pi/4+.01))
    phi = np.clip(np.arcsin(sc)-np.pi/4, 0., .01)
    theta = np.clip(np.arctan2(K@normal, -EAX@normal), -.08, .08)
    return float(theta), float(phi), normal


def utility(z, r):
    x = np.asarray(z)@V
    perp = np.asarray(z)-x[..., None]*V
    return r*x-np.sqrt(1-r*r)*np.linalg.norm(perp, axis=-1)


def deployed(P, policies):
    p = P[1].reshape(2, 2)
    a, b = policies[:, 0], policies[:, 1]
    t0 = p[0, 0]*(1-a)+p[0, 1]*a
    t1 = p[1, 0]*(1-b)+p[1, 1]*b
    d1 = (.1+.8*t0)/(1-.8*(t1-t0))
    mu = np.stack([(1-d1)*(1-a), (1-d1)*a, d1*(1-b), d1*b], axis=1)
    return mu, 2*(mu-.25)


def continuous_r_max(a, b):
    """Exact scalar maximum a*r+b*sqrt(1-r^2), by endpoints/stationary point."""
    a, b = np.broadcast_arrays(np.asarray(a), np.asarray(b))
    out = np.maximum(a*ELL+b*np.sqrt(1-ELL*ELL), a*HIGH+b*np.sqrt(1-HIGH*HIGH))
    radius = np.hypot(a, b)
    rr = np.divide(a, radius, out=np.zeros_like(radius), where=radius > 0)
    use = (a > 0) & (b > 0) & (rr >= ELL) & (rr <= HIGH)
    return np.where(use, np.maximum(out, radius), out)


def mp_lower_pair(eta, epsilon):
    mp.mp.dps = 90
    eta, epsilon = mp.mpf(eta), mp.mpf(epsilon)
    square2, square305 = mp.sqrt(2), mp.sqrt(305)
    gg = [mp.mpf(x)/2 for x in [1, 1, -1, -1]]
    bb = [mp.mpf(x)/2 for x in [1, -1, 1, -1]]
    nn = [(-17*g+4*b)/square305 for g, b in zip(gg, bb)]
    mm = [(4*g+17*b)/square305 for g, b in zip(gg, bb)]
    vv = [(n+m)/square2 for n, m in zip(nn, mm)]
    ee = [(m-n)/square2 for n, m in zip(nn, mm)]
    def context(phi):
        cc = (mp.cos(phi)-mp.sin(phi))/square2
        ss = (mp.cos(phi)+mp.sin(phi))/square2
        tau = square305/(21*mp.cos(phi)+13*mp.sin(phi))
        taup = -square305*(-21*mp.sin(phi)+13*mp.cos(phi))/(21*mp.cos(phi)+13*mp.sin(phi))**2
        sn = mp.sin(2*phi)
        aa = 1+sn*tau*tau
        bb_ = 2*sn*tau*tau-2*square2*cc*eta*tau
        zz = sn*tau*tau-2*square2*cc*eta*tau-2*eta*eta
        eroot = (-bb_+mp.sqrt(bb_*bb_-4*aa*zz))/(2*aa)
        he = 2*aa*eroot+bb_
        hp = 2*mp.cos(2*phi)*tau*tau*(1+eroot)**2
        hp += 2*sn*tau*taup*(1+eroot)**2
        hp -= 2*square2*eta*(-ss*tau+cc*taup)*(1+eroot)
        normal = [ss*v-cc*e for v, e in zip(vv, ee)]
        p = [(mp.mpf(state)-mp.mpf('.1')-square305*n/25)/mp.mpf('.8') for state, n in zip([0, 0, 1, 1], normal)]
        return eroot, he, hp, p
    phi1 = 100*epsilon*mp.sqrt(eta)
    low, high = context(mp.mpf(0)), context(phi1)
    for obj in [low, high]:
        root, he, hp, _ = obj
        check(mp.sqrt(eta) < root < 2*mp.sqrt(eta), 'closed-interval root bounds including phi zero')
        check(0 < he <= 5*mp.sqrt(eta), 'root derivative denominator bound')
        check(hp >= 1, 'root derivative normal numerator bound')
    check(low[0]-high[0] >= 20*epsilon, 'P0 alternative root separation at 90 digits')
    check(16*phi1 <= mp.mpf('1.6')*epsilon, 'actual policy transport small compared with success gap')
    divergences = []
    for p, q in zip(low[3], high[3]):
        for pp, qq in [(p, q), (q, p)]:
            divergence = pp*mp.log(pp/qq)+(1-pp)*mp.log((1-pp)/(1-qq))
            check(divergence <= 120000*eta*epsilon**2, 'ordered row KL at P0 narrow pair')
            divergences.append(divergence)
    return {'eta':str(eta), 'epsilon':str(epsilon), 'phi1':str(phi1),
            'separation_over_epsilon':str((low[0]-high[0])/epsilon),
            'largest_KL_over_eta_epsilon_squared':str(max(divergences)/(eta*epsilon**2))}


def main():
    inputs = [BASE/'geometry_certification_2026-10-14/geometry_safe_transfer.md',
              BASE/'eta_policy_learning_2026-10-13/orientation_policy_core.py',
              BASE/'novelty_generalization_2026-10-15/reduction_theorem.md',
              BASE/'novelty_generalization_2026-10-15/fixed_neighborhood_corollary.md',
              BASE/'joint_regime_varying_q_2026-10-14/anisotropic_transfer.md']
    before = {str(p):sha(p) for p in inputs}
    close(EBASE[0], .1-np.sqrt(305)/25*N, 'flow-row normal reconstruction')
    close(np.stack([N, M, K])@np.stack([N, M, K]).T, np.eye(3), 'basis orthonormality')
    check(np.sqrt(66/125)/GAMMA < 1, 'transition parameter derivative coefficient')
    sign_corners = np.array(list(itertools.product([-1., 1.], repeat=4)))
    for theta in np.linspace(-.08, .08, 9):
        p0, e0, basis0 = model(theta)
        close(-KCON*(K@p0[1]), np.sin(theta), 'exact contrast inverse')
        close(estimate_critical(p0[1]), theta, 'noiseless class estimator')
        for radius in [1e-7, 1e-5, .001, .01]:
            for corner in sign_corners:
                phat = p0[1]+radius*corner
                est = estimate_critical(phat)
                check(-.08-1e-14 <= est <= .08+1e-14, 'critical estimate class validity')
                check(abs(est-theta) <= 2*KCON*radius/np.cos(.08)+2e-14, 'clipped inverse deterministic contrast stability')
        for phi in [0., .002, .01]:
            p, flow, basis = model(theta, phi)
            check((p >= .1) & (p <= .9), 'all declared family transition rows interior')
            close(p.sum(axis=0), 1., 'stochastic rows')
            close(flow@np.full(4, .25), np.full(2, .1), 'reference occupancy constant throughout class')
            close(flow@basis, 0., 'two-dimensional exact flow kernel')
            close(basis.T@basis, np.eye(2), 'flow coordinates orthonormal')
            st = np.sin(np.pi/4+phi)
            ct = np.cos(np.pi/4+phi)
            normal = st*V-ct*np.cos(theta)*EAX+ct*np.sin(theta)*K
            close(flow[0], .1-np.sqrt(305)/25*normal, 'two-angle observation identity')
            et, ep, _ = estimate_wide(p[1])
            close([et, ep], [theta, phi], 'two-angle noiseless identifiability')
            for radius in [1e-6, .001, .01]:
                for corner in sign_corners:
                    et, ep, nhat = estimate_wide(p[1]+radius*corner)
                    check(abs(et-theta) <= 7*radius+2e-14, 'wide orientation CI bound')
                    check(abs(ep-phi) <= 4*radius+2e-14, 'wide normal CI bound')
                    pp, _, _ = model(et, ep)
                    check(np.max(np.sum(abs(pp-p), axis=0)) <= 22*radius+2e-14, 'wide actual model CI bound')
                    check(np.linalg.norm(nhat-normal) <= 40*radius/np.sqrt(305)+2e-14, 'linear normal vector error bound')
                    if theta == 0 and phi == 0:
                        kap = np.sin(np.pi/4+min(.01, ep+4*radius))-ELL
                        check(kap <= 8*radius+2e-14, 'P0 current-event calibration envelope')

    # Feasible occupancy cover and strict finite-arithmetic witnesses.
    policies = np.array(list(itertools.product(np.linspace(0, 1, 41), repeat=2)))
    grid_summaries = []
    for theta, phi in [(-.08, 0.), (0., 0.), (.08, 0.), (0., .01)]:
        p, flow, basis = model(theta, phi)
        mu, z = deployed(p, policies)
        coord = z@basis
        close(z, coord@basis.T, 'actual deployed occupancy in nominal kernel')
        for beta in [.08, .2]:
            w = beta/20
            benchmark_delta = 2*np.sqrt(2)*w
            rounded = np.round((1-benchmark_delta)*coord/w)*w
            zz = rounded@basis.T
            mm = .25+.5*zz
            check(mm >= w/(2*np.sqrt(2))-3e-14, 'strict benchmark rounding nonnegativity margin')
            cover = 2*np.sqrt(2)*Z*w+w/np.sqrt(2)
            check(np.linalg.norm(zz-z, axis=1) <= cover+3e-14, 'strict benchmark covering radius')
            check(abs(utility(zz, HIGH)-utility(z, HIGH)) <= cover+3e-14, 'benchmark utility covering certificate')
            feasible = (coord[:, 0] >= 0) & (utility(z, ELL) >= -beta)
            zz0 = z[feasible]
            cc0 = coord[feasible]
            candidate_delta = np.sqrt(2)*w/beta
            candidate = np.round((1-candidate_delta)*cc0/w)*w
            zround = candidate@basis.T
            mround = .25+.5*zround
            check(mround >= w/(2*np.sqrt(2))-3e-14, 'strict safe-witness occupancy margin')
            check(utility(zround, ELL) >= -beta+w/np.sqrt(2)-3e-14, 'strict safe-witness safety margin')
            check(candidate[:, 0] >= 0, 'rounded nonnegative axial coordinate')
            arithmetic_error = w/(16*np.sqrt(2))
            check(mround-arithmetic_error >= w/(4*np.sqrt(2))-3e-14, 'safe witness survives adverse arithmetic occupancy error')
            check(utility(zround, ELL)-arithmetic_error >= -beta+w/(8*np.sqrt(2))-3e-14, 'safe witness survives adverse arithmetic safety error')
            cg = Z/(np.sqrt(2)*beta)+np.sqrt(2)*(Z+1)
            error_sum = candidate_delta*Z+w/np.sqrt(2)+cover+4*arithmetic_error
            check(error_sum <= 2*w*cg+1e-14, 'finite arithmetic global error budget')
            grid_summaries.append({'theta':theta, 'phi':phi, 'beta':beta, 'mesh':w,
                                   'feasible_policy_witnesses':int(feasible.sum()),
                                   'strict_global_endpoint_error_bound':2*w*cg})

    # Scalar coefficient needed for endpoint-suboptimality -> continuum error.
    gains = np.array(list(itertools.product(np.linspace(0, 2, 101), repeat=2)))
    aa, bb = gains[:, 0], gains[:, 1]
    endpoint_min = np.minimum(ELL*aa+np.sqrt(1-ELL*ELL)*bb,
                              HIGH*aa+np.sqrt(1-HIGH*HIGH)*bb)
    kE = min(ELL, np.sqrt(1-HIGH*HIGH))
    check(endpoint_min >= kE*(aa+bb)-1e-14, 'domination endpoint gain lower bound')
    check(continuous_r_max(aa, bb) <= aa+bb+1e-14, 'domination continuum gain upper bound')

    # Sample-bound constants and exact dyadic tail accounting.
    la, le, lf = 16+Z, 16+2*Z, 16.
    ke = np.sqrt(2*Z+2)
    kd = 2*ELL/.25*(la+le/ELL)
    ac, dc = kd*ke, kd*le
    ah = (HIGH-np.sqrt(1-HIGH*HIGH))/np.sqrt(2)
    cgap = ah*ke/(.5/Z)
    k0 = min(1/(4*ac), 1/(2*np.sqrt(dc)))
    cperf = 4*lf+2*cgap*(ac+dc*k0)
    check(ac*k0+dc*k0*k0 <= .5, 'public safety-radius coefficient choice')
    sample_examples = []
    for eta, eps in [(1e-3, .02), (1e-4, .01), (1e-5, .005)]:
        target = min(.25/(2*la), k0*np.sqrt(eta), eps/(2*cperf))
        m = math.ceil(KCON*KCON*math.log(40)/(2*np.cos(.08)**2*target**2))
        radius = KCON/np.cos(.08)*np.sqrt(math.log(40)/(2*m))
        delta = ac*np.sqrt(eta)*radius+dc*radius*radius
        xi = min(eps/2, ah/4)
        check(delta <= eta/2+1e-18, 'explicit fixed-m sample budget supplies positive beta')
        check(4*lf*radius+2*cgap*delta/np.sqrt(eta+delta)+xi <= eps+1e-14, 'explicit same-eta full performance bound')
        sample_examples.append({'normalized_eta':eta, 'normalized_epsilon':eps,
                                'per_row_sufficient_samples':m, 'total_sufficient_samples':4*m,
                                'scope':'conservative theorem arithmetic, not generated observations'})
    for delta in [.01, .05, .25]:
        close(sum(3*delta/4**(j+1) for j in range(60)), delta, 'geometric anytime failure allocation')
        for j0 in range(20):
            tail = sum(4*2**(j+1)*3*delta/4**(j+1) for j in range(j0, 80))
            close(tail, 12*delta*2**(-j0), 'current-event expected-cost tail')
            check(tail <= 12*delta+1e-14, 'uniform expected-tail remainder')

    lower_pairs = []
    for eta_s in ['0.000001', '0.00000001', '0.0000000001']:
        for fraction in ['1', '.1', '.001']:
            eta = mp.mpf(eta_s)
            eps = mp.mpf(3)/40000*mp.sqrt(eta)*mp.mpf(fraction)
            lower_pairs.append(mp_lower_pair(eta_s, mp.nstr(eps, 85)))
    check({str(p):sha(p) for p in inputs} == before, 'all frozen input hashes unchanged')
    note = ROOT/'structural_information_gap.md'
    result = {'status':'passed', 'checks':sum(COUNTS.values()), 'checks_by_type':COUNTS,
              'maximum_float_identity_difference':MAX_ERROR, 'new_environment_observations':0,
              'new_training':False, 'population_mesh_does_not_replace_proof':True,
              'known_class_constants':{'Lalpha':la,'Le':le,'LF':lf,'A':ac,'D':dc,'Cgap':cgap,'k0':k0,'Cperf':cperf},
              'sample_bound_examples':sample_examples, 'grid_cover_examples':grid_summaries,
              'P0_narrow_lower_90_digit_checks':lower_pairs,
              'input_sha256':before, 'source_sha256':sha(Path(__file__)), 'note_sha256':sha(note),
              'scope':['No transition samples or optimizer-training runs.',
                       'The explicit learner is proved analytically; its conservative sample counts were not generated.',
                       'Fixed-model lattice cover and finite-arithmetic witnesses are checked on deterministic occupancies.',
                       'Expected honest-class rate is a theorem, not an empirical stopping-time claim.',
                       'No novelty or practical-runtime claim.']}
    path = ROOT/'structural_information_gap_checks.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status':result['status'],'checks':result['checks'],
                      'maximum_float_identity_difference':MAX_ERROR,
                      'source_sha256':result['source_sha256'],'note_sha256':result['note_sha256'],
                      'new_environment_observations':0}, indent=2))


if __name__ == '__main__':
    main()
