"""Execute the frozen protocol with genuine new simulated transition queries."""
from pathlib import Path
import hashlib
import json
import numpy as np
from family_core import learn,exact_optimum,regret,safety,P_MIN,P_MAX

ROOT=Path(__file__).resolve().parent
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    output=ROOT/'results.json'
    if output.exists(): raise FileExistsError('Recorded experiment is immutable')
    cfg=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    source=[ROOT/'protocol.json',ROOT/'family_core.py',Path(__file__).resolve()]
    source_hash={p.name:sha(p) for p in source}
    count_runs=len(cfg['true_p_values'])*len(cfg['safety_tolerances'])*cfg['seeds_per_case']
    allocation=cfg['total_failure_probability_all_runs_and_looks']/(count_runs*len(cfg['budgets']))
    artifacts=ROOT/'observations'; artifacts.mkdir(exist_ok=True)
    runs=[]
    for p in cfg['true_p_values']:
        for eta in cfg['safety_tolerances']:
            for repeat in range(cfg['seeds_per_case']):
                idx=len(runs); seed=cfg['seed_base']+idx
                rng=np.random.default_rng(seed)
                n=count=0; raw=[]; looks=[]
                for budget in cfg['budgets']:
                    draw=(rng.random(budget-n)<p).astype(np.uint8)
                    raw.append(draw); count+=int(draw.sum()); n=budget
                    row=learn(count,n,eta,allocation)
                    row.update(n=n,count=count)
                    # Truth is an audit channel; no value feeds the learner.
                    u=row['policy_u']; opt_u,opt=exact_optimum(p,eta)
                    plug_u,_=exact_optimum(float(np.clip(count/n,P_MIN,P_MAX)),eta)
                    row['truth_audit']=dict(covered=row['interval'] is not None and row['interval'][0]<=p<=row['interval'][1],
                        safety_loss=safety(p,u),regret=regret(p,u),same_eta_optimum=opt,
                        same_eta_optimal_policy_u=opt_u,actual_excess=regret(p,u)-opt,
                        plugin_policy_u=plug_u,plugin_safety_loss=safety(p,plug_u),
                        plugin_excess=regret(p,plug_u)-opt)
                    looks.append(row)
                    if row['certified_gap']<=cfg['target_same_eta_excess']: break
                bits=np.concatenate(raw)
                obs=artifacts/f'run_{idx:03d}.npz'
                np.savez_compressed(obs,packed=np.packbits(bits,bitorder='little'),n=np.array(n),count=np.array(count))
                final=looks[-1]
                runs.append(dict(id=idx,true_p=p,eta=eta,repeat=repeat,seed=seed,
                    observations_file=str(obs.relative_to(ROOT)),observations_sha256=sha(obs),
                    looks=looks,n=n,stopped_with_certificate=final['certified_gap']<=cfg['target_same_eta_excess']))
            group=runs[-cfg['seeds_per_case']:]
            print(json.dumps(dict(p=p,eta=eta,certified=sum(x['stopped_with_certificate'] for x in group),
                                  samples=[x['n'] for x in group])),flush=True)
    for path in source:
        assert sha(path)==source_hash[path.name]
    finals=[x['looks'][-1] for x in runs]
    out=dict(status='completed',protocol=cfg,source_hashes=source_hash,
        confidence_allocation_per_run_look=allocation,runs=runs,
        summary=dict(runs=len(runs),certified=sum(x['stopped_with_certificate'] for x in runs),
            actual_new_environment_observations=sum(x['n'] for x in runs),
            evaluated_observation_times=sum(len(x['looks']) for x in runs),
            coverage_failures=sum(not r['truth_audit']['covered'] for x in runs for r in x['looks']),
            safety_violations=sum(x['truth_audit']['safety_loss']>run['eta']+1e-9 for x,run in zip(finals,runs)),
            max_certified_gap=max(x['certified_gap'] for x in finals),
            max_actual_excess=max(x['truth_audit']['actual_excess'] for x in finals),
            plugin_safety_violations=sum(x['truth_audit']['plugin_safety_loss']>run['eta']+1e-9 for x,run in zip(finals,runs))))
    output.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(out['summary']),flush=True)


if __name__=='__main__': main()
