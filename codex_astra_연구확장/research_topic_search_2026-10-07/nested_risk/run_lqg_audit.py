import json
import time
from pathlib import Path
import numpy as np
from run_gradient_audit import estimators, tail_mask

HERE = Path(__file__).resolve().parent


def tasks(p):
    rng = np.random.default_rng(p['task_seed'])
    return tuple(rng.uniform(*p[key], p['task_count']) for key in
                 ['a_range', 'b_range', 'process_sigma_range'])


def exact(p, task, gain):
    a, b, sw = task
    h, q, r, su = p['horizon'], p['state_cost'], p['action_cost'], p['action_sigma']
    ac = a - b * gain
    var = np.full_like(a, p['initial_state_variance'])
    dv = np.zeros_like(a)
    total = np.zeros_like(a)
    derivative = np.zeros_like(a)
    for _ in range(h):
        total += (q + r * gain**2) * var + r * su**2
        derivative += (q + r * gain**2) * dv + 2 * r * gain * var
        dv = ac**2 * dv - 2 * b * ac * var
        var = ac**2 * var + b**2 * su**2 + sw**2
    pp = np.zeros((h + 1, len(a)))
    cc = np.zeros_like(pp)
    for t in range(h - 1, -1, -1):
        pp[t] = q + r * gain**2 + ac**2 * pp[t + 1]
        cc[t] = r * su**2 + pp[t + 1] * (b**2 * su**2 + sw**2) + cc[t + 1]
    assert np.max(np.abs(total - pp[0] * p['initial_state_variance'] - cc[0])) < 1e-9
    return -total/h, -derivative/h, pp, cc


def rollout(p, task, gain, m, batches, rng):
    a, b, sw = task
    mu, true_g, pp, cc = exact(p, task, gain)
    h, q, r, su = p['horizon'], p['state_cost'], p['action_cost'], p['action_sigma']
    shape = (batches, len(a), m)
    x = rng.normal(size=shape) * np.sqrt(p['initial_state_variance'])
    costs, scores, values = [], [], []
    for t in range(h):
        eps = rng.normal(size=shape)
        u = -gain*x + su*eps
        costs.append(q*x*x + r*u*u)
        scores.append(-x*eps/su)
        values.append(-(pp[t][None, :, None]*x*x + cc[t][None, :, None]))
        x = a[None, :, None]*x + b[None, :, None]*u + sw[None, :, None]*rng.normal(size=shape)
    costs, scores, values = map(np.stack, (costs, scores, values))
    rtg = -np.cumsum(costs[::-1], axis=0)[::-1]
    returns = rtg[0]/h
    g = {
        'zero': returns*scores.sum(0),
        'oracle_initial_value': (rtg[0]-values[0])*scores.sum(0)/h,
        'oracle_reward_to_go': ((rtg-values)*scores).sum(0)/h,
    }
    return returns, g, mu, true_g


def run():
    p = json.loads((HERE/'lqg_protocol_01.json').read_text())
    out = HERE/'lqg_audit_run_01'
    out.mkdir(exist_ok=False)
    task = tasks(p)
    arrays, rows = {}, []
    started = time.perf_counter()
    checks = []
    for case, (gain, m) in enumerate((k,m) for k in p['gains'] for m in p['replications']):
        mu, true_g, _, _ = exact(p, task, gain)
        fd = (exact(p, task, gain+1e-6)[0]-exact(p, task, gain-1e-6)[0])/2e-6
        checks.append(float(np.max(np.abs(fd-true_g))))
        true_tail = float((tail_mask(mu,p['tail_fraction'])*true_g).mean()/p['tail_fraction'])
        samples, selection = {}, {}
        rng = np.random.default_rng(p['seed_base']+case)
        for start in range(0,p['independent_batches'],p['batch_chunk']):
            batches = min(p['batch_chunk'],p['independent_batches']-start)
            rr, gg, mu, true_g = rollout(p,task,gain,m,batches,rng)
            mu_batch = np.broadcast_to(mu,(batches,len(mu)))
            true_rep = np.broadcast_to(true_g[None,:,None],rr.shape)
            for name,v in estimators(rr,true_rep,mu_batch,p['tail_fraction']).items():
                selection.setdefault(name,[]).append(v)
            for base,g in gg.items():
                for method,v in estimators(rr,g,mu_batch,p['tail_fraction']).items():
                    samples.setdefault((base,method),[]).append(v)
        for (base,method),parts in samples.items():
            g = np.concatenate(parts)
            sg = np.concatenate(selection[method])
            ident = f'k{gain:g}_m{m}_{base}_{method}'
            arrays[ident] = g
            arrays[ident+'_selected_true'] = sg
            rows.append(dict(id=ident,gain=gain,M=m,baseline=base,method=method,
                true_gradient=true_tail,mean=float(g.mean()),se=float(g.std(ddof=1)/np.sqrt(len(g))),
                bias=float(g.mean()-true_tail),ranking_bias=float(sg.mean()-true_tail),
                selection_covariance=float((g-sg).mean()),covariance_se=float((g-sg).std(ddof=1)/np.sqrt(len(g))),
                mse=float(np.mean((g-true_tail)**2)),variance=float(g.var(ddof=1))))
        print(json.dumps({'gain':gain,'M':m,'true_gradient':true_tail,'completed_cases':case+1}),flush=True)
    np.savez_compressed(out/'samples.npz',**arrays)
    result = dict(protocol=p,tasks=dict(a=task[0].tolist(),b=task[1].tolist(),process_sigma=task[2].tolist()),
                  max_finite_difference_error=max(checks),rows=rows,runtime_seconds=time.perf_counter()-started)
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'runtime_seconds':result['runtime_seconds'],'max_fd_error':max(checks)}))


if __name__ == '__main__':
    run()
