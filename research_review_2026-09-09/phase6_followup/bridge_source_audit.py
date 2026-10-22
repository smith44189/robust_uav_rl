"""Save source differences and check the environment projection refactor."""
import ast
import difflib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))
from robust_uav_rl.action_constraints import integrate_velocity_numpy

HERE = Path(__file__).parent
OUT = HERE / 'bridge_results_2026-09-14'
SNAPSHOT = ROOT / 'experiments/phase6_fourarm_full_s1_20260911/source/robust_uav_rl'
FILES = {
    'train_phase2.py': 'train_phase2.py',
    'train_phase2_td3.py': 'train_phase2_td3.py',
    'rddpg_asym.py': 'algos/rddpg_asym.py',
    'td3_baseline.py': 'algos/td3_baseline.py',
    'jamming_drone_env.py': 'envs/jamming_drone_env.py',
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    evidence = {'caveat': 'before/ is the review backup, not a proven immutable snapshot of every historical training run.',
                'files': {}}
    for old, new in FILES.items():
        p0, p1 = HERE/'before'/old, SNAPSHOT/new
        a, b = p0.read_text(encoding='utf-8'), p1.read_text(encoding='utf-8')
        diff = ''.join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), fromfile=str(p0), tofile=str(p1)))
        (OUT/(old+'.diff')).write_text(diff, encoding='utf-8')
        evidence['files'][old] = {'before_sha256': hashlib.sha256(p0.read_bytes()).hexdigest(),
                                  'snapshot_sha256': hashlib.sha256(p1.read_bytes()).hexdigest()}

    source = (HERE/'before/jamming_drone_env.py').read_text(encoding='utf-8')
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name=='JammingDroneEnv')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name=='_integrate_mu')
    ns = {'np':np}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'<saved old integrate>', 'exec'),ns)
    rng=np.random.RandomState(77123)
    count=0; max_error=0.
    for bound in [[1,1,.3],[1,1,1],None]:
        previous=np.zeros(3,dtype=np.float32)
        for i in range(10000):
            req=rng.uniform(-3,3,3).astype(np.float32)
            stub=SimpleNamespace(_mu=previous,_pull_rate=1.,_ctrl_dt=1/30,
                                 _mu_clip=bound is not None,_mu_max_vec=np.array(bound,dtype=np.float32) if bound else None)
            old=ns['_integrate_mu'](stub,req)
            _,new=integrate_velocity_numpy(previous,req,1/30,1.,stub._mu_max_vec)
            err=float(np.max(np.abs(old-new)));max_error=max(max_error,err)
            np.testing.assert_array_equal(old,new)
            previous=old;count+=1
    evidence['environment_projection']={'transitions':count,'max_abs_error':max_error,'bitwise_equal':True,
                                         'scope':'saved pre-review NumPy integration vs current helper, with legacy/cube/no box'}
    # Identify semantic method edits, ignoring comments/formatting.
    newtree=ast.parse((SNAPSHOT/'envs/jamming_drone_env.py').read_text(encoding='utf-8'))
    clsnew=next(n for n in newtree.body if isinstance(n,ast.ClassDef) and n.name=='JammingDroneEnv')
    oldfunc={n.name:ast.dump(n,include_attributes=False) for n in cls.body if isinstance(n,ast.FunctionDef)}
    newfunc={n.name:ast.dump(n,include_attributes=False) for n in clsnew.body if isinstance(n,ast.FunctionDef)}
    evidence['environment_changed_methods']=[k for k in sorted(set(oldfunc)|set(newfunc)) if oldfunc.get(k)!=newfunc.get(k)]
    # A mathematically inactive residual wrapper can differ at float32 precision.
    import torch
    g=torch.Generator().manual_seed(551)
    raw=torch.randn(100000,generator=g).tanh();anchor=torch.randn(100000,generator=g).tanh()
    wrapped=(anchor+(raw-anchor)).clamp(-1,1)
    evidence['inactive_residual_wrapper']={'float32_max_error':float((raw-wrapped).abs().max()),
        'nonidentical_values':int((raw!=wrapped).sum()),'total_values':100000,
        'scope':'synthetic actor outputs; not evidence of a performance cause'}
    evidence['historical_final_update_ranges']={}
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    for era in ['historical','current']:
        vals=[r['updates'] for r in manifest['rows'] if r['era']==era and r['stage']=='end']
        evidence['historical_final_update_ranges'][era]=[min(vals),max(vals)]
    (OUT/'source_audit.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in evidence.items() if k!='files'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
