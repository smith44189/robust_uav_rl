"""Deterministic independent calculations; no environment draws or training."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.stats import binom

sys.dont_write_bytecode = True
import exact_family_certificate as producer

ROOT = Path(__file__).resolve().parent
COUNT = 0
MAX_ERROR = 0.


def check(ok, message):
    global COUNT
    COUNT += 1
    if not bool(ok):
        raise AssertionError(message)


def close(a, b, message, tol=3e-11):
    global MAX_ERROR
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    MAX_ERROR = max(MAX_ERROR, err)
    check(err <= tol, f"{message}: {err}")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def actual_geometry(p, u):
    q = np.array([.2, .4*p, .4*p, .8*(1-p)])
    mu = np.array([.2, .4*p*(1-u), .4*p*(1+u), .8*(1-p)])
    proxy = np.array([0., -1., 1., 1.])
    proxy = (proxy - q @ proxy) / np.sqrt(q @ proxy**2 - (q @ proxy)**2)
    x = (mu-q) @ proxy
    radius2 = np.sum((mu-q)**2/q)
    return x, np.sqrt(max(0., radius2-x*x))


def coeff(p, scale=1.):
    x, y = actual_geometry(p, 1.)
    return scale*(np.sqrt(3/8)*x-np.sqrt(5/8)*y), scale*(.9*x-np.sqrt(.19)*y)


def direct_optimum(p, eta, scale=1.):
    a, b = coeff(p, scale)
    d = max(0., -a)
    cap = min(1., eta/d) if d else 1.
    candidates = [0., cap]
    if d+b > 0 and b/(d+b) <= cap:
        candidates.append(b/(d+b))
    return min(max(d*u, b*(1-u)) for u in candidates)


def main():
    old = ROOT.parent/'eta_policy_learning_2026-10-13'
    protected = [p for p in old.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    before = {str(p): sha(p) for p in protected}
    minimum_coverage = 1.
    coverage_cases = 0
    for n in [1, 2, 5, 10, 25, 100, 1000]:
        ks = np.arange(n+1)
        for delta in [.01, .05]:
            intervals = [producer.clopper_pearson_interval(int(k), n, delta) for k in ks]
            low = np.array([item['unrestricted_interval'][0] for item in intervals])
            high = np.array([item['unrestricted_interval'][1] for item in intervals])
            for k in ks:
                if k > 0:
                    # Lower endpoint solves P_endpoint(K >= observed K)=delta/2.
                    check(binom.sf(k-1, n, low[k]) <= delta/2+2e-10, 'CP lower binomial inversion')
                if k < n:
                    check(binom.cdf(k, n, high[k]) <= delta/2+2e-10, 'CP upper binomial inversion')
            for p in np.linspace(.4, .6, 201):
                covered = (low <= p) & (p <= high)
                coverage = float(binom.pmf(ks, n, p)[covered].sum())
                minimum_coverage = min(minimum_coverage, coverage)
                coverage_cases += 1
                check(coverage >= 1-delta-1e-12, 'finite-binomial coverage')

    ps = np.linspace(.4, .6, 201)
    a, b = producer.coefficients(ps)
    check(np.all(np.diff(a) > 0) and np.all(np.diff(b) > 0) and np.all(b > 0), 'coefficient monotonicity numerical support')
    for p in ps:
        close(producer.coefficients(p), coeff(p), 'actual occupancy / normalization coefficients')
        for u in np.linspace(-1, 1, 41):
            x, y = actual_geometry(p, u)
            rs = np.linspace(np.sqrt(3/8), .9, 301)
            vals = rs*x-np.sqrt(1-rs*rs)*y
            if u < 0:
                check(np.max(vals) <= 1e-14, 'negative action balance dominated by reference')
            else:
                aa, bb = coeff(p)
                close(vals.min(), u*aa, 'worst correlation safety')
                xp, yp = actual_geometry(p, 1.)
                comparator = np.maximum(0., rs*xp-np.sqrt(1-rs*rs)*yp)
                true_regret = float(np.max(comparator-vals))
                close(true_regret, max(max(0., -aa)*u, bb*(1-u)), 'full continuum comparator regret')

    interval_count = 0
    for lo in np.linspace(.4, .6, 9):
        for hi in np.linspace(lo, .6, 9):
            for eta in [0., .0005, .003, .03]:
                info = producer.interval_summary(float(lo), float(hi), eta)
                interval_count += 1
                for p in np.linspace(lo, hi, 9):
                    aa, bb = coeff(float(p))
                    optimum = direct_optimum(float(p), eta)
                    check(info['eta_safe_full_regret_optimum_lower'] <= optimum+2e-12, 'same eta full benchmark lower')
                    close(producer.optimal_value_from_coefficients(max(0., -aa), bb, eta), optimum, 'optimal regret formula vs direct breakpoint evaluation')
                    for u in np.linspace(0, 1, 9):
                        row = producer.candidate_bounds(float(u), info, eta)
                        actual_r = max(max(0., -aa)*u, bb*(1-u))
                        check(row['worst_improvement_lower'] <= u*aa+2e-12, 'uniform interval safety')
                        check(row['full_regret_upper'] >= actual_r-2e-12, 'uniform interval regret upper')
                        check(row['regret_excess_upper'] >= actual_r-optimum-2e-12, 'full optimum excess certificate')

    selected_examples = []
    for n in [100, 10000, 1000000]:
        for hypothetical_fraction in [.4, .47, .495, .5, .52, .6]:
            k = int(round(n*hypothetical_fraction))
            for eta in [0., .003, .03]:
                bank = [0., .1, .25, .5, .75, .9, 1.]
                row = producer.certify_bank(k, n, bank, eta, epsilon=.01)
                continuous = producer.certify_continuous(k, n, eta, epsilon=.01)
                check(not row['confidence']['empty'], 'central hypothetical counts have nonempty interval')
                choices = [r for r in row['candidates'] if r['safety_certified']]
                check(row['selected']['candidate_index'] == min(choices, key=lambda r: (r['full_regret_upper'], r['candidate_index']))['candidate_index'], 'bank selects minimum upper bound')
                info = row['interval_summary']
                target_u = min(info['robust_safety_cap'], info['robust_regret_breakpoint'])
                close(continuous['selected']['u'], target_u, 'existing interval optimizer formula')
                check(continuous['selected']['safety_certified'], 'continuous numeric guard preserves feasibility')
                bounded = producer.certify_bank(k, n, bank, .2*eta, epsilon=.002, reward_scale=.2)
                close(bounded['selected']['full_regret_upper'], .2*row['selected']['full_regret_upper'], 'bounded units')
                check(row['selected']['candidate_index'] == bounded['selected']['candidate_index'], 'scale invariant selection')
                if eta == .003 and hypothetical_fraction == .5:
                    selected_examples.append({'hypothetical_successes': k, 'n': n, 'not_generated_data': True,
                                              'bank_result': row['selected'], 'continuous_result': continuous['selected']})

    info = producer.interval_summary(.495, .495, .003)
    one = producer.candidate_bounds(1., info, .003)
    balanced = producer.candidate_bounds(info['robust_regret_breakpoint'], info, .003)
    check(one['safety_certified'], 'nontrivial example full action certified')
    check(balanced['full_regret_upper'] < one['full_regret_upper'], 'largest safe balance can have larger regret')
    for k in [0, 1000]:
        row = producer.certify_bank(k, 1000, [1.])
        check(row['status'] == 'empty_model_confidence_set', 'empty set status')
        check(row['selected']['u'] == 0. and not row['selected']['joint_epsilon_certified'], 'empty model set no performance claim')
    for args in [(-1, 3), (4, 3), (0, 0), (True, 3), (1, 3.5)]:
        try:
            producer.clopper_pearson_interval(*args)
        except ValueError:
            check(True, 'invalid inputs rejected')
        else:
            check(False, 'invalid inputs accepted')
    for p, digest in before.items():
        check(sha(Path(p)) == digest, 'frozen prior artifact immutable')
    output = {'status': 'passed', 'checks': COUNT, 'max_arithmetic_difference': MAX_ERROR,
              'environment_observations_generated': 0, 'training_runs': 0,
              'hypothetical_counts_are_not_data': True, 'coverage_grid_cases': coverage_cases,
              'minimum_coverage_over_checked_cases': minimum_coverage,
              'interval_cases': interval_count, 'protected_prior_files': len(before),
              'source_sha256': sha(Path(__file__)),
              'producer_sha256': sha(ROOT/'exact_family_certificate.py'),
              'proof_sha256': sha(ROOT/'exact_family_certificate.md'),
              'largest_safe_not_regret_optimal_example': {'p': .495, 'eta': .003, 'u_one': one, 'balanced': balanced},
              'examples': selected_examples,
              'scope': 'Numerical checks supplement the analytic proof; exact CP means non-asymptotic statistical coverage, not certified floating point. Existing interval optimizer, not a new method.'}
    (ROOT/'exact_family_certificate_verification.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({'status': output['status'], 'checks': COUNT, 'maximum_error': MAX_ERROR, 'new_observations': 0}))


if __name__ == '__main__':
    main()
