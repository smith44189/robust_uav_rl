"""Recompute the bridge from episode data, and audit actual DR exposure."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).parent
BRIDGE = BASE / 'bridge_results_2026-09-14'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    sys.path.insert(0, str(ROOT))
    import torch
    from robust_uav_rl.action_constraints import integrate_velocity_torch
    manifest = read(BRIDGE / 'manifest.json')
    results = read(BRIDGE / 'results.json')
    for p, digest in manifest['sources'].items():
        assert sha(ROOT / p) == digest, p
    checked = {}
    max_cost_error = 0.
    targets = {}
    groups = {}
    for row in results:
        p = row['checkpoint']
        if p not in checked:
            assert sha(p) == row['checkpoint_sha256'], p
            checked[p] = True
        raw = read(row.get('cached', BRIDGE / 'evaluations' / (row['actor_sha256'] + '.json')))
        assert raw['protocol']['seeds'] == manifest['seeds']
        for scenario in manifest['scenarios']:
            episodes = [e for e in raw['episodes'] if e['scenario'] == scenario]
            assert len(episodes) == 50
            for e in episodes:
                key = (scenario, e['seed'])
                target = e['target']
                assert targets.setdefault(key, target) == target
                # Phase 6: eta=2, dt=1/30; energy contains dt whereas J does not.
                err = abs(e['J_user'] - e['J_game'] - 120 * e['mu_energy_m2s'])
                max_cost_error = max(err, max_cost_error)
                assert err < .02, (p, e['seed'], err)
                if e['mission_success']:
                    assert not e['terminated'] and e['truncated'] and e['took_off']
                    assert e['final_hold_s'] >= 3 - 1e-9
            expected = row['metrics'][scenario]
            for k in ('J_user', 'mission_success', 'duration_s', 'terminated', 'took_off'):
                assert math.isclose(st.fmean(float(e[k]) for e in episodes), expected[k], abs_tol=1e-8)
            assert math.isclose(st.fmean(e['terminated'] or not e['took_off'] for e in episodes),
                                expected['operational_failure'], abs_tol=1e-12)
        group = '/'.join([row['era'], row['stage'], row['arm']])
        groups.setdefault(group, []).append(row)
    aggregate = {}
    for key, rows in groups.items():
        assert len(rows) == 5 and {r['seed'] for r in rows} == set(range(1, 6))
        aggregate[key] = {sc: {metric: st.fmean(r['metrics'][sc][metric] for r in rows)
                              for metric in ('J_user', 'mission_success', 'operational_failure')}
                          for sc in ['primary'] + manifest['scenarios']}
    dr = []
    for seed in range(1, 6):
        for arm in ('dr30_sq', 'rarl30', 'rddpg30'):
            path = ROOT / f'experiments/phase6_fourarm_full_s{seed}_20260911/runs/{arm}_s{seed}/train_log.csv'
            with path.open(encoding='utf-8', newline='') as f:
                rows = list(csv.DictReader(f))
            assert sum(int(r['n_steps']) for r in rows) == 2000000
            flagged = [r for r in rows if float(r['mean_dr_episode']) > .5]
            dr.append(dict(arm=arm, seed=seed, episodes=len(rows),
                           dr_episode_fraction=len(flagged)/len(rows),
                           dr_transition_fraction=sum(int(r['n_steps']) for r in flagged)/2000000,
                           source=str(path), source_sha256=sha(path)))
    prev = torch.tensor([1., 1., .3], dtype=torch.double)
    req = torch.tensor([.4, .4, .4], dtype=torch.double, requires_grad=True)
    def projected(x):
        return torch.cat(integrate_velocity_torch(prev,x,1/30,1.,[1.,1.,.3]))
    def legacy(x):
        return torch.cat([x,torch.maximum(torch.minimum(prev+x/30,prev),-prev)])
    jac_new = torch.autograd.functional.jacobian(projected,req)
    jac_old = torch.autograd.functional.jacobian(legacy,req)
    assert torch.count_nonzero(jac_new) == 0
    assert torch.count_nonzero(jac_old) == 3
    out = dict(checks_passed=True, policy_role_rows=len(results), checkpoint_paths=len(checked),
               episode_role_rows=len(results)*200, source_hashes=manifest['sources'],
               max_J_identity_error=max_cost_error, common_target_cases=len(targets),
               aggregate=aggregate, training_dr_exposure=dr,
               gamma=.99, control_dt=1/30, discount_efold_seconds=-(1/30)/math.log(.99),
               corner_gradient_probe=dict(mu_prev=prev.tolist(), request=req.tolist(),
                   projected_jacobian=jac_new.tolist(),legacy_jacobian=jac_old.tolist(),
                   interpretation='Local flatness at an outward-saturated corner is real; this probe does not establish that it caused training collapse.'),
               note='DR probabilities refer to episodes, not replay transitions; overlapping policy roles are not independent samples.')
    dest = BASE / 'final_audit_2026-09-15.json'
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k not in ('aggregate','source_hashes')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
