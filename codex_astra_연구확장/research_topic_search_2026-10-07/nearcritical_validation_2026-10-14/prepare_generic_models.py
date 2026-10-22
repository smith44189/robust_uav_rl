"""Population fixture construction, never a research transition query."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.optimize import brentq
from finite_learning_core import geometry, occupancy, max_ray

HERE = Path(__file__).resolve().parent


def write(name, data):
    p = HERE/name
    if p.exists():
        raise FileExistsError(p)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def main():
    cfg = {'client_date': '2026-10-14', 'gamma': .6, 'ell': float(1/np.sqrt(2)), 'high': .9,
           'eta': .003, 'performance_epsilon': .02, 'bounded_reward_scale': .1,
           'seeds': 8, 'seed_base': 27445000, 'row_budgets': [512, 4096, 32768],
           'inference_grid_points': 33, 'evaluation_grid_points': 129,
           'critical_defect_targets': [-.0001, 0., .0001, .01],
           'methods': ['reference', 'fixed_nominal_ray', 'estimated_max_ray',
                       'estimated_scaled_ray', 'estimated_constrained_regret'],
           'estimated_safety_budget_fraction': .5,
           'sampling': 'Independent categorical next-state observations for each row; shared prefix data across methods and budgets.',
           'budgets_are_empirical_screen_not_theorem_sufficient_budgets': True,
           'evaluation': 'Numerically guarded LP dual and supporting-plane envelopes plus explicit full-continuum grid allowance.',
           'neural_training': False, 'GPU_training': False}
    rng = np.random.default_rng(27444009)
    contexts, cases = [], []
    for S in [3, 4]:
        A = 2
        ref = np.ones((S,A))/A
        rho = np.ones(S)/S
        for j in range(2):
            base = .95*rng.dirichlet(np.ones(S)*.8, size=(S,A))+.05/S
            q = occupancy(base, ref, rho, cfg['gamma'])
            E = np.repeat(np.eye(S), A, axis=1)-cfg['gamma']*base.reshape(S*A, S).T
            row, _ = np.linalg.qr((E*np.sqrt(q)[None,:]).T)
            normal = row@(row.T@rng.normal(size=S*A))
            normal -= np.sqrt(q)*(np.sqrt(q)@normal)
            normal /= np.linalg.norm(normal)
            tangent = rng.normal(size=S*A)
            tangent -= row@(row.T@tangent)
            tangent /= np.linalg.norm(tangent)
            raw = (normal+tangent)/(np.sqrt(2)*np.sqrt(q))
            basegeo = geometry(base, raw, ref, rho, cfg['gamma'])
            assert abs(basegeo['s']-cfg['ell']) < 1e-12
            context = {'name': f'S{S}_context{j}', 'states': S, 'actions': A,
                       'reference_policy': ref.tolist(), 'initial_distribution': rho.tolist(),
                       'raw_proxy': raw.tolist(), 'nominal_ray_policy': max_ray(basegeo,cfg['ell']).tolist(),
                       'public_q0': (1-cfg['gamma'])/(S*A)}
            contexts.append(context)
            # Every target gets different remote stochastic endpoints. This is
            # not the old q-fixed rotation family or a common known angle model.
            pool = [.95*rng.dirichlet(np.ones(S)*.6, size=(S,A))+.05/S for _ in range(256)]
            critical = np.asarray([geometry(p,raw,ref,rho,cfg['gamma'])['s'] for p in pool])
            for defect in cfg['critical_defect_targets']:
                target = cfg['ell']+defect
                below, above = np.flatnonzero(critical < target-.005), np.flatnonzero(critical > target+.005)
                assert len(below) and len(above), (S,j,float(critical.min()),float(critical.max()))
                left = pool[int(rng.choice(below))]
                right = pool[int(rng.choice(above))]
                t = brentq(lambda x: geometry((1-x)*left+x*right,raw,ref,rho,cfg['gamma'])['s']-target,
                           0.,1.,xtol=1e-13)
                P = (1-t)*left+t*right
                truth = geometry(P,raw,ref,rho,cfg['gamma'])
                assert abs(truth['s']-target)<2e-12
                assert truth['q'].min()>=context['public_q0']-1e-12
                assert cfg['bounded_reward_scale']<=np.sqrt(context['public_q0'])/2
                case = {'case': f"{context['name']}_defect{defect:g}", 'context': context['name'],
                        'transition': P.tolist(), 'critical_defect_target': defect,
                        'actual_critical': truth['s'], 'actual_reference_q': truth['q'].tolist(),
                        'actual_proxy_sigma': truth['sigma'], 'proxy_stays_fixed_within_context': True,
                        'truth_not_passed_to_learner': True}
                cases.append(case)
    write('protocol_generic_learning.json',cfg)
    write('generic_models.json',{'contexts':contexts,'cases':cases,'population_constructor_seed':27444009,
                                'environment_transition_queries':0,'true_models':len(cases),
                                'scope':'Four separate known-proxy contexts. True models are population fixtures; empirical learner receives only sampled frequencies and public context.'})
    write('fixture_preflight.json',{'status':'passed','cases':len(cases),'contexts':len(contexts),
         'maximum_critical_target_error':max(abs(c['actual_critical']-cfg['ell']-c['critical_defect_target']) for c in cases),
         'minimum_reference_q':min(min(c['actual_reference_q']) for c in cases),
         'reference_q_variation_within_context':{ctx['name']:float(np.max(np.ptp(np.asarray([c['actual_reference_q'] for c in cases if c['context']==ctx['name']]),axis=0))) for ctx in contexts},
         'actual_environment_samples':0,
         'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    print(json.dumps({'status':'passed','cases':len(cases),'contexts':len(contexts)}))


if __name__=='__main__':
    main()
