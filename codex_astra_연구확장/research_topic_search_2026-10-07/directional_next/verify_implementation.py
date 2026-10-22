"""Independent implementation checks for directional_next.

Only this verifier and its explicit JSON output are written. Original experiment
sources and run_02 artifacts are snapshotted before/after; bytecode writing is
disabled before any reference import. --independent-only exercises exact oracle
identities while the implementation interfaces are being prepared.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import hashlib
import importlib
import importlib.util
from itertools import combinations
import json
import math
from pathlib import Path
import random
import sys
import time
import traceback

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ORIGINAL = PROJECT/'nested_risk'/'directional_mdp'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def frozen_original_snapshot():
    paths = [ORIGINAL/'run_mdp.py', ORIGINAL/'protocol.json']
    paths.extend(sorted(p for p in (ORIGINAL/'run_02').rglob('*') if p.is_file()))
    return {str(p.relative_to(ORIGINAL)):digest(p) for p in paths}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def jsonable(value):
    if isinstance(value,F):
        return str(value)
    if isinstance(value,dict):
        return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value,'tolist'):
        return value.tolist()
    if hasattr(value,'item'):
        return value.item()
    return value


class Checks:
    def __init__(self):
        self.count = 0
        self.sections = {}
        self.max_errors = {}

    def check(self, condition, message):
        self.count += 1
        if not condition:
            raise AssertionError(message)

    def near(self, actual, expected, atol, label):
        import numpy as np
        a = np.asarray(actual,dtype=float)
        b = np.asarray(expected,dtype=float)
        self.check(a.shape==b.shape, f'{label}: shape {a.shape} vs {b.shape}')
        self.check(np.array_equal(np.isposinf(a),np.isposinf(b)) and
                   np.array_equal(np.isneginf(a),np.isneginf(b)) and
                   not np.isnan(a).any() and not np.isnan(b).any(),f'{label}: nonfinite mismatch')
        finite = np.isfinite(a)&np.isfinite(b)
        error = float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else 0.
        self.max_errors[label] = max(error,self.max_errors.get(label,0.))
        self.check(error<=atol,f'{label}: max error {error} exceeds declared atol {atol}')


def exhaustive_box(lm, um, lg, ug, k):
    """Definition-based independent optimizer over every weak bottom-k face."""
    n = len(lm)
    feasible=[]
    for selected in combinations(range(n),k):
        outside=set(range(n))-set(selected)
        if max(lm[i] for i in selected)<=min(um[j] for j in outside):
            feasible.append(selected)
    if not feasible:
        raise ValueError('No feasible weak bottom-k set in a valid product box')
    lower=min(sum(lg[i] for i in ss)/k for ss in feasible)
    upper=max(sum(ug[i] for i in ss)/k for ss in feasible)
    return lower,upper,feasible


def threshold_box(lm,um,lg,ug,k):
    """Separate exact threshold construction, used only to check the identity."""
    lows=[];highs=[]
    for t in sorted(set(lm)|set(um)):
        forced=[i for i in range(len(lm)) if um[i]<t]
        candidates=[i for i in range(len(lm)) if lm[i]<=t<=um[i]]
        slots=k-len(forced)
        if 0<=slots<=len(candidates):
            lows.append((sum(lg[i] for i in forced)+sum(sorted(lg[i] for i in candidates)[:slots]))/k)
            highs.append((sum(ug[i] for i in forced)+sum(sorted((ug[i] for i in candidates),reverse=True)[:slots]))/k)
    return min(lows),max(highs)


def oracle_cases():
    # Explicit ties, touching intervals, nested intervals, and negative gradients.
    cases=[([0,0],[0,0],[-1,1],[-1,1],1),
           ([0,1,1,3],[0,1,1,3],[-1,2,-2,-10],[-1,2,-2,-10],2),
           ([0,1,1],[1,1,2],[-2,3,-1],[1,4,2],2),
           ([-3,-2,-1,0],[3,2,1,0],[-4,-3,-2,-1],[4,3,2,1],2)]
    for lm,um,lg,ug,k in cases:
        yield tuple([list(map(F,arr)) for arr in [lm,um,lg,ug]]+[k])
    rng=random.Random(202610120071)
    for _ in range(1200):
        n=rng.randrange(2,9);k=rng.randrange(1,n)
        lm=[F(rng.randrange(-12,13),4) for _ in range(n)]
        um=[a+F(rng.randrange(0,9),4) for a in lm]
        lg=[F(rng.randrange(-12,13),4) for _ in range(n)]
        ug=[a+F(rng.randrange(0,9),4) for a in lg]
        yield lm,um,lg,ug,k


def exact_oracle_checks(checks, implementation=None):
    start=checks.count;n_cases=0;tie_cases=0
    for lm,um,lg,ug,k in oracle_cases():
        lower,upper,sets=exhaustive_box(lm,um,lg,ug,k)
        found=threshold_box(lm,um,lg,ug,k)
        checks.check(found==(lower,upper),'Fraction threshold/exhaustive oracle mismatch')
        checks.check(lower<=upper,'Fraction interval ordering')
        checks.check(all(len(s)==k for s in sets),'feasible subset cardinality')
        if implementation is not None:
            actual=implementation(lm,um,lg,ug,k)
            checks.near(actual,[float(lower),float(upper)],1e-12,'implementation_box')
        n_cases+=1;tie_cases+=len(sets)>1
    checks.sections['exact_oracle']=dict(cases=n_cases,ambiguous_or_tie_cases=tie_cases,
                                        checks=checks.count-start,
                                        implementation_compared=implementation is not None,
                                        weak_tie_semantics=True)


class ObservationOnly:
    """Runtime information barrier: methods receive only prefix observations."""
    __slots__=('__stream','calls')
    def __init__(self,stream):
        object.__setattr__(self,'_ObservationOnly__stream',stream)
        object.__setattr__(self,'calls',[])
    def observe(self,counts):
        self.calls.append(tuple(int(x) for x in counts))
        return object.__getattribute__(self,'_ObservationOnly__stream').observe(counts)
    def __getattr__(self,name):
        raise AssertionError(f'Method attempted a non-observation sampler access: {name}')


class ConstantStreams:
    """Deterministic bounded observation streams for budget edge cases."""
    def __init__(self,mr,mg):
        import numpy as np
        self.mr=np.asarray(mr,dtype=float);self.mg=np.asarray(mg,dtype=float)
        self.calls=[]
    def observe(self,counts):
        self.calls.append(tuple(int(x) for x in counts))
        return self.mr.copy(),self.mg.copy()


def independent_intervals(mr,mg,counts,bounds,delta):
    import numpy as np
    n=len(counts)
    rmu=[];rg=[]
    for i,ni in enumerate(counts):
        factor=math.sqrt(math.log(2*n*math.pi**2*int(ni)**2/(3*delta))/(2*int(ni)))
        rmu.append((bounds[1][i]-bounds[0][i])*factor)
        rg.append((bounds[3][i]-bounds[2][i])*factor)
    return (np.maximum(bounds[0],mr-np.asarray(rmu)),np.minimum(bounds[1],mr+np.asarray(rmu)),
            np.maximum(bounds[2],mg-np.asarray(rg)),np.minimum(bounds[3],mg+np.asarray(rg)))


def expected_decision(method,mr,mg,counts,bounds,k,delta,oracle_tail=None):
    import numpy as np
    lm,um,lg,ug=independent_intervals(mr,mg,counts,bounds,delta)
    inside=np.argsort(mr)[:k];outside=np.argsort(mr)[k:]
    tail=bool(max(um[inside])<min(lm[outside]))
    if method=='uniform_subset_sum':
        if len(set(counts))!=1:raise AssertionError('Unequal-count direct subset inference')
        low,high,_=exhaustive_box(lm,um,mg,mg,k)
        radius=(bounds[3][0]-bounds[2][0])*math.sqrt(math.log(2*math.comb(len(counts),k)*math.pi**2*int(counts[0])**2/(3*delta))/(2*k*int(counts[0])))
        low-=radius;high+=radius
    elif method=='oracle_tail_known':
        low=sum(lg[i] for i in oracle_tail)/k;high=sum(ug[i] for i in oracle_tail)/k
    elif method=='tail_identification_first':
        low,high=(sum(lg[i] for i in inside)/k,sum(ug[i] for i in inside)/k) if tail else (-math.inf,math.inf)
    else:
        low,high,_=exhaustive_box(lm,um,lg,ug,k)
    return float(low),float(high),tail


def confidence_checks(checks,confidence,risk):
    import numpy as np
    start=checks.count
    bounds=(np.array([0.,.1,.2,.3]),np.array([.225,.4,.55,.7]),np.full(4,-.225),np.full(4,.225))
    mr=(bounds[0]+bounds[1])/2;mg=np.array([-.02,.04,.1,-.1])
    for delta in [.05,.025,.001]:
        for counts in [np.array([1,2,7,256]),np.array([16]*4),np.array([1000000]*4)]:
            got=confidence.coordinate_intervals(mr,mg,counts,bounds,delta)
            wanted=independent_intervals(mr,mg,counts,bounds,delta)
            for key,value in zip(['mean_lower','mean_upper','gradient_lower','gradient_upper'],wanted):
                checks.near(got[key],value,1e-14,'coordinate_interval_'+key)
        for n in [1,16,256,1000000]:
            expected=.45*math.sqrt(math.log(2*6*math.pi**2*n*n/(3*delta))/(4*n))
            checks.near(confidence.direct_subset_radius(np.array([n]*4),.45,2,6,delta),expected,1e-14,'direct_subset_radius')
            # Each family sums to delta/2 across its streams and all integer n.
            exponent=2*2*n*(expected/.45)**2
            failure=2*math.exp(-exponent)
            checks.near(6*failure,3*delta/(math.pi**2*n*n),1e-14,'subset_delta_allocation')
            meanrad=float(confidence.coordinate_radius(np.array([n]*4),1.,delta)[0])
            meanfail=2*math.exp(-2*n*meanrad**2)
            checks.near(4*meanfail,3*delta/(math.pi**2*n*n),1e-14,'mean_delta_allocation')
    for counts in [np.array([16,16,16,17]),np.array([256,512,256,512])]:
        try:confidence.direct_subset_radius(counts,.45,2,6,.05)
        except ValueError:checks.check(True,'unequal subset counts rejected')
        else:checks.check(False,'unequal subset counts were silently accepted')
    for lm,um,lg,ug,k in oracle_cases():
        _,_,feasible=exhaustive_box(lm,um,lg,ug,k)
        subsets,mask=risk.possible_tail_subsets(np.asarray(lm,dtype=float),np.asarray(um,dtype=float),k)
        actual=[tuple(int(x) for x in s) for s in subsets[mask]]
        checks.check(actual==feasible,'possible-subset mask differs from exhaustive definition')
    checks.sections['confidence']=dict(checks=checks.count-start,
                                       equal_count_only=True,mean_failure_budget='delta/2',
                                       direct_subset_failure_budget='delta/2',
                                       paired_coordinate_independence_not_required=True,
                                       different_task_stream_independence_required=True)


def audit_history(checks,history,method,bounds,k,delta,oracle_tail=None):
    import numpy as np
    n=len(bounds[0]);history=np.asarray(history)
    checks.check(history.ndim==2 and history.shape[1]==3*n+3,'history schema')
    for j,h in enumerate(history):
        counts=h[:n].astype(np.int64);mr=h[n:2*n];mg=h[2*n:3*n]
        checks.check(np.array_equal(h[:n],counts) and np.all(counts>0),'history counts integer/positive')
        low,high,tail=expected_decision(method,mr,mg,counts,bounds,k,delta,oracle_tail)
        checks.near(h[-3:-1],[low,high],1e-14,'independent_history_interval')
        checks.check(bool(h[-1])==tail,'independent history tail ID')
        if j<len(history)-1:
            checks.check(not (low>0 or high<0),'method continued after a certificate')


def parity_checks(checks,original,model,sampler,methods,cfg):
    import numpy as np
    start=checks.count;records=[]
    games=original.create_games(cfg)
    pools=model.build_pools(cfg['conditions'],cfg['epsilons'])
    settings={key:cfg[key] for key in ['initial_samples_per_task','maximum_batch','max_total_samples','delta']}
    seed=cfg['seed_base']
    for name,game in games.items():
        pool=pools[name];bounds=model.bounds(pool)
        old_stream=original.Streams(game,seed,cfg)
        new_stream=sampler.TrajectoryStreams(pool,seed,settings['max_total_samples'],namespace=0)
        observed=ObservationOnly(new_stream)
        artifact=ORIGINAL/'run_02'/'cases'/name/f'seed_{seed}_histories.npz'
        with np.load(artifact,allow_pickle=False) as saved:
            for method in cfg['methods']:
                oracle=np.argsort([t['mean'] for t in game['tasks']])[:cfg['tail_count']] if method=='oracle_tail_known' else None
                old_row,old_hist=original.run_method(cfg,game,old_stream,method,seed)
                new_row,new_hist=methods.run_single(method,observed,bounds,cfg['tail_count'],settings,oracle_tail=oracle)
                checks.near(old_hist,saved[method],1e-14,'original_source_vs_frozen_history')
                checks.near(new_hist,old_hist,1e-14,'refactor_vs_original_history')
                checks.check(np.array_equal(new_hist[:,:cfg['tasks']],old_hist[:,:cfg['tasks']]),'exact history count schedule')
                for key in ['sign','samples','tail_identified','counts','iterations','censored','gradient_intervals_are_used_for_stopping']:
                    checks.check(new_row[key]==old_row[key],f'exact legacy {key} parity')
                for key in ['lower','upper','direct_subset_gradient_radius']:
                    if old_row[key] is None:checks.check(new_row[key] is None,f'{key} null parity')
                    else:checks.near(new_row[key],old_row[key],1e-14,'legacy_row_'+key)
                for key in ['return_estimates','gradient_estimates']:
                    checks.near(new_row[key],old_row[key],1e-14,'legacy_row_'+key)
                for key in old_row['intervals']:
                    checks.near(new_row['intervals'][key],old_row['intervals'][key],1e-14,'legacy_ci_'+key)
                audit_history(checks,new_hist,method,bounds,cfg['tail_count'],settings['delta'],oracle)
                checks.check(np.array_equal(old_stream.count,new_stream.generated_counts),'legacy generated-count parity')
                checks.check(old_stream.actual_action_transitions==new_stream.actual_generated_action_transitions,'legacy generated-transition parity')
                checks.check('true_gradient' not in new_row and 'false_certificate' not in new_row,'truth absent from algorithm result')
                records.append(dict(case=name,method=method,seed=seed,samples=new_row['samples'],
                                    sign=new_row['sign'],history_rows=len(new_hist),exact_count_stop_parity=True))
        print(json.dumps(dict(section='legacy_parity',case=name,completed=len(records))),flush=True)
    checks.sections['legacy_parity']=dict(checks=checks.count-start,runs=records,
                                          history_float_atol=1e-14,counts_and_stop_exact=True,
                                          original_artifact_comparison=True,
                                          observation_only_proxy=True)
    return pools,settings


def check_portfolio_result(checks,row,histories,trace,bounds,k,settings):
    import numpy as np
    names=('uniform_subset_sum','tail_identification_first')
    last={name:np.zeros(len(bounds[0]),dtype=int) for name in names}
    total=0;turncost={};turnbranch={};seen_hist={name:0 for name in names}
    checks.check(len(trace)>=2,'both portfolio initializations recorded')
    for j,event in enumerate(trace):
        name=event['branch'];before=np.asarray(event['task_counts_before']);after=np.asarray(event['task_counts_after'])
        checks.check(name in names,'known portfolio branch')
        checks.check(np.array_equal(before,last[name]),'trace branch prefix continuity')
        checks.check(np.all(after>=before),'no negative or refunded observations')
        used=int((after-before).sum());total+=used;last[name]=after
        checks.check(used>0 and used==event['charged_increment'],'trace actual increment')
        checks.check(total==event['total_charged'] and total<=settings['max_total_samples'],'trace total and hard cap')
        checks.check(event['delta']==settings['delta']/2,'per-event delta split')
        hi=seen_hist[name];seen_hist[name]+=1
        checks.check(np.array_equal(histories[name][hi,:len(bounds[0])],after),'trace/history count match')
        low,high=histories[name][hi,-3:-1]
        sign=1 if low>0 else -1 if high<0 else 0
        checks.check(event['sign']==sign,'trace sign matches evaluated history')
        if j<2:
            checks.check(event['phase']=='initialization' and event['turn']==-1,'both initial samples before winner selection')
            checks.check(name==names[j] and used==len(bounds[0])*settings['initial_samples_per_task'],'initial branch and actual cost')
        else:
            turn=event['turn'];turncost[turn]=turncost.get(turn,0)+used
            turnbranch.setdefault(turn,name)
            checks.check(event['phase']=='alternating' and name==names[turn%2],'round-robin turn identity')
            checks.check(turnbranch[turn]==name,'single branch per turn')
            checks.check(turncost[turn]<=settings.get('portfolio_quantum',4096),'turn quantum budget')
            if sign:checks.check(j==len(trace)-1,'no post-certificate portfolio samples')
    checks.check(total==row['samples']==sum(r['samples'] for r in row['branches'].values()),'all branch costs charged')
    for name in names:
        branch=row['branches'][name]
        checks.check(branch['delta']==settings['delta']/2,'branch delta half')
        checks.check(branch['samples']==int(last[name].sum()) and np.array_equal(branch['counts'],last[name]),'branch final cost')
        checks.check(seen_hist[name]==len(histories[name]),'all branch observations in trace')
        audit_history(checks,histories[name],name,bounds,k,settings['delta']/2)
    if row['winner'] is None:
        checks.check(row['sign']==0 and row['censored'],'uncertified portfolio status')
        checks.check(row['samples']==settings['max_total_samples'] or row['stop_reason']=='insufficient_round_budget','honest incomplete budget status')
    else:
        branch=row['branches'][row['winner']]
        checks.check(branch['sign']==row['sign']!=0 and not row['censored'],'winner sign and status')
        checks.check(row['lower']==branch['lower'] and row['upper']==branch['upper'],'winner interval')


def portfolio_checks(checks,model,sampler,methods,pools,settings,cfg):
    import numpy as np
    start=checks.count;records=[]
    for name,pool in pools.items():
        bounds=model.bounds(pool);seed=cfg['seed_base']
        su=sampler.TrajectoryStreams(pool,seed,settings['max_total_samples'],namespace=1)
        st=sampler.TrajectoryStreams(pool,seed,settings['max_total_samples'],namespace=2)
        row,histories,trace=methods.run_portfolio(ObservationOnly(su),ObservationOnly(st),bounds,pool.tail_count,settings)
        check_portfolio_result(checks,row,histories,trace,bounds,pool.tail_count,settings)
        first=np.full(len(pool.tasks),settings['initial_samples_per_task'],dtype=int)
        su2=sampler.TrajectoryStreams(pool,seed,8192,namespace=1)
        st2=sampler.TrajectoryStreams(pool,seed,8192,namespace=2)
        checks.near(su.observe(first)[0],su2.observe(first)[0],0,'namespace1_reproducibility')
        checks.near(st.observe(first)[0],st2.observe(first)[0],0,'namespace2_reproducibility')
        checks.check(not np.array_equal(su.observe(first)[0],st.observe(first)[0]),'different namespace trajectories')
        records.append(dict(case=name,samples=row['samples'],winner=row['winner'],sign=row['sign'],
                            branch_samples={n:r['samples'] for n,r in row['branches'].items()},
                            trace_events=len(trace),stop_reason=row['stop_reason']))
        print(json.dumps(dict(section='portfolio',case=name,samples=row['samples'],winner=row['winner'])),flush=True)
    bounds=(np.zeros(4),np.ones(4),np.full(4,-.225),np.full(4,.225))
    means=[.1,.35,.65,.9]
    edge_settings=dict(settings)
    edge_cases=[('initial_certificate',1000000,[.2]*4,[.2]*4),
                ('exact_initial_budget',2048,[0.]*4,[0.]*4),
                ('three_remaining_observations',2051,[0.]*4,[0.]*4),
                ('odd_cap_no_certificate',8193,[0.]*4,[0.]*4),
                ('second_branch_after_both_spend',65536,[0.]*4,[.2]*4)]
    edges=[]
    for label,cap,gu,gt in edge_cases:
        edge_settings=dict(settings,max_total_samples=cap)
        row,hh,trace=methods.run_portfolio(ObservationOnly(ConstantStreams(means,gu)),
                                         ObservationOnly(ConstantStreams(means,gt)),bounds,2,edge_settings)
        check_portfolio_result(checks,row,hh,trace,bounds,2,edge_settings)
        if label=='initial_certificate':checks.check(row['samples']==2048 and row['winner']=='uniform_subset_sum','both initial batches charged despite immediate certificate')
        elif label=='second_branch_after_both_spend':
            checks.check(row['winner']=='tail_identification_first','second branch can win')
            checks.check(all(r['samples']>1024 for r in row['branches'].values()),'both spent beyond initialization')
        else:checks.check(row['samples']==cap and row['sign']==0,'leftover cap consumed without certificate')
        edges.append(dict(name=label,samples=row['samples'],winner=row['winner'],stop_reason=row['stop_reason']))
    try:methods.run_portfolio(ConstantStreams(means,[0]*4),ConstantStreams(means,[0]*4),bounds,2,dict(settings,max_total_samples=2047))
    except ValueError:checks.check(True,'insufficient double initialization rejected')
    else:checks.check(False,'portfolio accepted an impossible initial budget')
    checks.sections['portfolio']=dict(checks=checks.count-start,runs=records,edge_cases=edges,
                                     independent_namespace_ids=[1,2],quantum=4096,
                                     initial_and_losing_branch_costs_included=True)


def run_full(checks):
    import numpy as np
    sys.path.insert(0,str(PROJECT))
    package=HERE.name
    modules={name:importlib.import_module(package+'.'+name) for name in
             ['model','sampler','reference','confidence','risk','methods']}
    codepaths=[HERE/(name+'.py') for name in modules]
    hashes={p.name:digest(p) for p in codepaths}
    original=load_module('immutable_directional_mdp_reference',ORIGINAL/'run_mdp.py')
    cfg=json.loads((ORIGINAL/'protocol.json').read_text(encoding='utf8'))
    exact_oracle_checks(checks,lambda lm,um,lg,ug,k:modules['risk'].box_bounds(
        *[np.asarray(v,dtype=float) for v in [lm,um,lg,ug]],k))
    confidence_checks(checks,modules['confidence'],modules['risk'])
    pools,settings=parity_checks(checks,original,modules['model'],modules['sampler'],modules['methods'],cfg)
    portfolio_checks(checks,modules['model'],modules['sampler'],modules['methods'],pools,settings,cfg)
    checks.check(all(digest(p)==hashes[p.name] for p in codepaths),'implementation sources unchanged during verification')
    checks.sections['implementation_source_sha256']=hashes


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--independent-only',action='store_true')
    parser.add_argument('--output',type=Path,default=HERE/'verification_results.json')
    args=parser.parse_args()
    checks=Checks();started=time.perf_counter();before=frozen_original_snapshot()
    result={}
    try:
        if args.independent_only:
            exact_oracle_checks(checks)
        else:
            run_full(checks)
        result['status']='passed'
    except Exception:
        result['status']='failed'
        result['traceback']=traceback.format_exc()
    finally:
        after=frozen_original_snapshot()
        immutable=before==after
        if not immutable:
            result['status']='failed'
            result['original_mutations']=[p for p in set(before)|set(after) if before.get(p)!=after.get(p)]
        result.update(mode='independent_only' if args.independent_only else 'full',
                      checks=checks.count,sections=checks.sections,max_errors=checks.max_errors,
                      elapsed_seconds=time.perf_counter()-started,
                      verifier_sha256=digest(Path(__file__)),
                      original_input_sha256=before,originals_unchanged=immutable,
                      bytecode_writes_disabled=sys.dont_write_bytecode)
        args.output.write_text(json.dumps(jsonable(result),indent=2),encoding='utf8')
        print(json.dumps({k:result[k] for k in ['status','mode','checks','elapsed_seconds','originals_unchanged']},indent=2))
    if result['status']!='passed':
        print(result.get('traceback','Original-file integrity failure'),file=sys.stderr)
        raise SystemExit(1)


if __name__=='__main__':main()
