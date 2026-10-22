"""Common-evaluator bridge: historical selected/end policies and current arms.

No checkpoint selection or training is performed. Existing test seeds are used
for a descriptive bridge, not a fresh confirmatory test. Historical/current
end checkpoints provide a comparison without performance-based selection.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).with_name('bridge_results_2026-09-14')
SCENARIOS = ['clean', 'uniform', 'delayed', 'reverse']
SEEDS = list(range(1120000, 1120050))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['user_actor'] if 'user_actor' in ck else ck['actor']
    h = hashlib.sha256()
    for k, v in sorted(sd.items()):
        h.update(k.encode()); h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().numpy().tobytes())
    assert ck.get('actor_residual_scale', 1.) == 1., 'Direct actor evaluator requires scale=1'
    return dict(checkpoint=str(path.resolve()), checkpoint_sha256=sha(path),
                actor_sha256=h.hexdigest(), updates=int(ck['total_it']),
                critic_mode=ck.get('critic_mode', 'not_saved'),
                critic_input_dim=int(ck['critic']['q1.0.weight'].shape[1]),
                action_semantics=ck.get('action_semantics', 'not_saved'))


def prepare():
    rows = []
    for s in range(1, 6):
        for arm, name, prefix in [('clean', 'long5_td3' if s == 1 else f'long5_td3_s{s}', 'td3'),
                                  ('rddpg_dr', f'long5_druni_s{s}', 'rddpg_asym')]:
            ckdir = ROOT / 'robust_uav_rl/logs' / name / 'checkpoints'
            for stage, filename in [('selected', 'selected.pt'), ('end', prefix + '_final.pt')]:
                rows.append(dict(era='historical', arm=arm, seed=s, stage=stage,
                                 **policy(ckdir / filename)))
        exp = ROOT / f'experiments/phase6_fourarm_full_s{s}_20260911'
        selection = read(exp / 'evaluation_operational/selection.json')
        for r in selection['runs']:
            arm = {'clean_sq':'clean', 'dr30_sq':'dr_only', 'rarl30':'rarl_dr', 'rddpg30':'rddpg_dr'}[r['arm']]
            cached = exp / f"evaluation_operational/test/{r['run']}.json"
            d = read(cached)
            p = policy(Path(r['checkpoint']))
            assert d['checkpoint_sha256'] == p['checkpoint_sha256']
            assert d['protocol']['seeds'] == SEEDS
            rows.append(dict(era='current', arm=arm, seed=s, stage='selected', cached=str(cached), **p))
            if arm in ['clean', 'rddpg_dr']:
                prefix = 'td3' if arm == 'clean' else 'rddpg_asym'
                ck = exp / f"runs/{r['run']}/checkpoints/{prefix}_final.pt"
                rows.append(dict(era='current', arm=arm, seed=s, stage='end', **policy(ck)))
    source_files = ['robust_uav_rl/eval/mission_phase6.py', 'robust_uav_rl/envs/jamming_drone_env.py',
                    'robust_uav_rl/algos/networks.py', 'robust_uav_rl/action_constraints.py']
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), scenarios=SCENARIOS,
                    seeds=SEEDS, purpose=__doc__, sources={p:sha(ROOT/p) for p in source_files}, rows=rows)
    write(OUT / 'manifest.json', manifest)
    return manifest


def worker(row):
    import torch
    torch.set_num_threads(1)
    from robust_uav_rl.eval.mission_phase6 import evaluate_checkpoint
    dest = OUT / 'evaluations' / (row['actor_sha256'] + '.json')
    if dest.exists():
        d = read(dest)
        assert d['protocol']['seeds'] == SEEDS and d['protocol']['scenarios'] == SCENARIOS
        return row['actor_sha256']
    assert sha(row['checkpoint']) == row['checkpoint_sha256']
    d = evaluate_checkpoint(row['checkpoint'], SCENARIOS, SEEDS)
    write(dest, d)
    return row['actor_sha256']


def summarize(manifest):
    from robust_uav_rl.eval.mission_phase6 import BASE_ENV, MISSION
    output = []
    for row in manifest['rows']:
        d = read(row['cached']) if 'cached' in row else read(OUT/'evaluations'/(row['actor_sha256']+'.json'))
        # Direct equality of all recorded base environment/mission parameters.
        assert d['protocol']['env'] == dict(BASE_ENV, target_z_range=list(BASE_ENV['target_z_range']))
        assert d['protocol']['mission'] == MISSION
        ep = [e for e in d['episodes'] if e['scenario'] in SCENARIOS]
        assert len(ep) == len(SCENARIOS)*len(SEEDS)
        assert all({e['seed'] for e in ep if e['scenario']==sc} == set(SEEDS) for sc in SCENARIOS)
        metrics = {}
        for sc in ['primary'] + SCENARIOS:
            es = ep if sc == 'primary' else [e for e in ep if e['scenario'] == sc]
            metrics[sc] = {k:st.fmean(float(e[k]) for e in es) for k in
                           ['J_user','mission_success','mean_error_m','duration_s','terminated','took_off']}
            metrics[sc]['operational_failure'] = st.fmean(e['terminated'] or not e['took_off'] for e in es)
        output.append(dict(**row, metrics=metrics))
    groups = {}
    for r in output:
        key = '/'.join([r['era'],r['stage'],r['arm']])
        groups.setdefault(key, []).append(r)
    lines = ['# Common-evaluation bridge', '',
             'Descriptive comparison; historical/current selection rules differ. End policies have no performance-based selection.',
             'Five training seeds per group, 50 shared test targets per scenario. J_user is an unpadded episode sum.', '',
             '| Group | primary J mean ± seed SD | mission % | failure % | clean J | clean mission % |',
             '|---|---:|---:|---:|---:|---:|']
    for k, rr in sorted(groups.items()):
        j = [r['metrics']['primary']['J_user'] for r in rr]
        avg = lambda sc, met: st.fmean(r['metrics'][sc][met] for r in rr)
        lines.append(f"| {k} | {st.fmean(j):,.0f} ± {st.stdev(j):,.0f} | {100*avg('primary','mission_success'):.1f} | {100*avg('primary','operational_failure'):.1f} | {avg('clean','J_user'):,.0f} | {100*avg('clean','mission_success'):.1f} |")
    lines += ['', '## Per training seed', '', '| Group | seed | update | J | mission % | failure % | duration s |', '|---|---:|---:|---:|---:|---:|---:|']
    for k, rr in sorted(groups.items()):
        for r in rr:
            m=r['metrics']['primary']
            lines.append(f"| {k} | {r['seed']} | {r['updates']} | {m['J_user']:,.0f} | {100*m['mission_success']:.1f} | {100*m['operational_failure']:.1f} | {m['duration_s']:.2f} |")
    write(OUT/'results.json', output)
    (OUT/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    keys=['historical/selected/clean','historical/selected/rddpg_dr',
          'current/selected/clean','current/selected/rddpg_dr',
          'historical/end/clean','historical/end/rddpg_dr',
          'current/end/clean','current/end/rddpg_dr']
    labels=['Old clean','Old RDDPG+DR','New clean','New RDDPG+DR']*2
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for ax,metric,scale,title in zip(axes,['J_user','mission_success','operational_failure'],
                                   [1,100,100],['Episode cost (lower)','Mission success % (higher)','Failure % (lower)']):
        for i,key in enumerate(keys):
            ys=[scale*r['metrics']['primary'][metric] for r in groups[key]]
            ax.bar(i,st.fmean(ys),color='#4c78a8' if key.startswith('historical') else '#f58518',alpha=.6)
            ax.scatter(i+np.linspace(-.15,.15,5),ys,color='black',s=16,zorder=3)
        ax.axvline(3.5,color='gray',linestyle='--')
        ax.set_xticks(range(8),labels,rotation=65,ha='right',fontsize=8)
        ax.set_title(title, pad=22); ax.grid(axis='y',alpha=.2)
        ax.text(.23,1.01,'Selected',transform=ax.transAxes,ha='center',fontsize=8)
        ax.text(.77,1.01,'Training end',transform=ax.transAxes,ha='center',fontsize=8)
    fig.suptitle('Same test: four scenarios, 50 target seeds; black dots = five policy seeds')
    fig.tight_layout()
    fig.savefig(OUT/'comparison.png',dpi=170)
    plt.close(fig)
    print('\n'.join(lines[:18]), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--summarize-only',action='store_true')
    a=parser.parse_args()
    if a.summarize_only:
        summarize(read(OUT/'manifest.json')); return
    manifest = read(OUT/'manifest.json') if (OUT/'manifest.json').exists() else prepare()
    for p, digest in manifest['sources'].items():
        assert sha(ROOT/p) == digest, f'Evaluator source changed: {p}'
    jobs={r['actor_sha256']:r for r in manifest['rows'] if 'cached' not in r}
    print(f'{len(manifest["rows"])} policy rows; {len(jobs)} unique evaluation jobs',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        pending={pool.submit(worker,r):r for r in jobs.values()}
        for i,f in enumerate(as_completed(pending),1):
            r=pending[f]; f.result()
            print(f"DONE {i}/{len(jobs)} {r['era']} {r['stage']} {r['arm']} seed {r['seed']}",flush=True)
    summarize(manifest)


if __name__ == '__main__':
    main()
