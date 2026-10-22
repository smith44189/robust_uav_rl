"""Independent stage2 conditional-schedule and allocation engineering audit.

This file owns only its optional JSON output. No training or statistical claim
beyond the frozen finite-pool bounded observation experiment is introduced.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import hashlib
import importlib
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).resolve().parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def snapshot_stage1():
    run=HERE/'run_stage1_01'
    provenance=json.loads((run/'provenance.json').read_text(encoding='utf8'))
    paths=[HERE/name for name in provenance['source_hashes']]
    paths.extend(sorted(p for p in run.rglob('*') if p.is_file()))
    return {str(p.relative_to(HERE)):sha(p) for p in paths}


class Checks:
    def __init__(self):self.n=0;self.max_errors={};self.sections={}
    def check(self,yes,message):
        self.n+=1
        if not yes:raise AssertionError(message)
    def near(self,a,b,label,tol=2e-13):
        a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
        self.check(a.shape==b.shape,label+' shape')
        self.check(not np.isnan(a).any() and not np.isnan(b).any(),label+' NaN')
        self.check(np.array_equal(np.isposinf(a),np.isposinf(b)) and np.array_equal(np.isneginf(a),np.isneginf(b)),label+' infinity')
        mask=np.isfinite(a)&np.isfinite(b)
        error=float(np.max(np.abs(a[mask]-b[mask]))) if mask.any() else 0.
        self.max_errors[label]=max(error,self.max_errors.get(label,0.))
        self.check(error<=tol,f'{label}: {error} > {tol}')


def schedule_reference(pooled_mr,fresh_mg,total_counts,fresh_counts,bounds,k,delta,m):
    """Direct subset formula; no imports from the new confidence implementation."""
    n=len(pooled_mr)
    if not isinstance(m,(int,np.integer)) or m<1:raise ValueError('round index starts at one')
    if any(int(x)!=x or x<1 for x in fresh_counts):raise ValueError('positive fresh counts required')
    rmu=np.array([(bounds[1][i]-bounds[0][i])*math.sqrt(math.log(2*n*math.pi**2*int(total_counts[i])**2/(3*delta))/(2*int(total_counts[i]))) for i in range(n)])
    lm=np.maximum(bounds[0],pooled_mr-rmu);um=np.minimum(bounds[1],pooled_mr+rmu)
    subsets=list(combinations(range(n),k));points=[];radii=[];feasible=[];variance_proxies=[]
    for ss in subsets:
        outside=set(range(n))-set(ss)
        feasible.append(max(lm[i] for i in ss)<=min(um[j] for j in outside))
        points.append(sum(fresh_mg[i] for i in ss)/k)
        v=sum((bounds[3][i]-bounds[2][i])**2/int(fresh_counts[i]) for i in ss)/(k*k)
        variance_proxies.append(v)
        radii.append(math.sqrt(.5*v*math.log(2*len(subsets)*math.pi**2*m*m/(3*delta))))
    lo=np.asarray(points)-np.asarray(radii);hi=np.asarray(points)+np.asarray(radii)
    return dict(mean_lower=lm,mean_upper=um,subsets=np.asarray(subsets,dtype=int),
                feasible=np.asarray(feasible),score_points=np.asarray(points),subset_radii=np.asarray(radii),
                subset_lower=lo,subset_upper=hi,lower=float(min(lo[np.asarray(feasible)])),
                upper=float(max(hi[np.asarray(feasible)])),variance_proxies=variance_proxies)


def confidence_tests(checks,module):
    start=checks.n;rng=np.random.default_rng(202610120212)
    for case in range(160):
        n=int(rng.integers(2,9));k=int(rng.integers(1,n));m=int(rng.integers(1,244))
        pilot=int(rng.integers(16,257));batch=rng.integers(1,200,size=n)
        fresh=m*batch;total=fresh+pilot
        rl=rng.uniform(0,.4,n);ru=rl+rng.uniform(.1,.6,n)
        grange=rng.uniform(.1,.9,n);gl=-grange/2;gu=grange/2
        mr=rng.uniform(rl,ru);mg=rng.uniform(gl,gu)
        delta=[.05,.025,.005][case%3];bounds=(rl,ru,gl,gu)
        expected=schedule_reference(mr,mg,total,fresh,bounds,k,delta,m)
        got=module.scheduled_bounds(mr,mg,total,fresh,bounds,k,delta,m)
        for key in ['mean_lower','mean_upper','score_points','subset_radii','subset_lower','subset_upper','lower','upper']:
            checks.near(got[key],expected[key],'scheduled_'+key)
        checks.check(np.array_equal(got['subsets'],expected['subsets']),'subset enumeration order')
        checks.check(np.array_equal(got['feasible'],expected['feasible']),'subset feasibility')
        for radius,proxy in zip(expected['subset_radii'],expected['variance_proxies']):
            failure=2*math.exp(-2*radius*radius/proxy)
            checks.near(failure,3*delta/(len(expected['subsets'])*math.pi**2*m*m),'conditional_round_failure',1e-14)
    # Explicit unequal counts must work here; they were invalid for the old
    # equal-count direct-subset rule. Round index replaces sample count only
    # because the whole future count sequence is frozen after the pilot.
    bounds=(np.zeros(4),np.ones(4),np.full(4,-.225),np.full(4,.225))
    mr=np.array([.1,.4,.401,.9]);mg=np.array([.02,.1,-.1,-.02]);fresh=np.array([3,11,27,99])
    expected=schedule_reference(mr,mg,fresh+256,fresh,bounds,2,.05,1)
    got=module.scheduled_bounds(mr,mg,fresh+256,fresh,bounds,2,.05,1)
    checks.near(got['subset_radii'],expected['subset_radii'],'unequal_schedule_subset_radii')
    checks.check(len(set(np.round(got['subset_radii'],12)))>1,'heterogeneous subset radii retained')
    # Exact confidence-budget summation coefficient: C * 3 delta/(C pi²)
    # times sum_m 1/m² = delta/2; the other half is pooled means/all counts.
    checks.check(F(3,1)*F(1,6)==F(1,2),'gradient failure-budget half')
    for bad in [0,-1]:
        try:module.scheduled_bounds(mr,mg,fresh+256,fresh,bounds,2,.05,bad)
        except ValueError:checks.check(True,'nonpositive round rejected')
        else:checks.check(False,'nonpositive round accepted')
    checks.sections['conditional_confidence']=dict(checks=checks.n-start,random_cases=160,
        unequal_counts_valid_only_for_precommitted_schedule=True,
        paired_return_score_correlation_allowed=True,
        independent_fresh_task_streams_required=True,
        mean_family_delta='delta/2 via all-count intervals',
        gradient_family_delta='delta/2 conditional on pilot via all-round/subset union')


def allocate_reference(weights,total,minimum=0):
    weights=np.asarray(weights,dtype=float)
    remaining=int(total)-minimum*len(weights)
    raw=remaining*weights/sum(weights)
    result=np.array([minimum+math.floor(x) for x in raw],dtype=int)
    order=sorted(range(len(weights)),key=lambda i:(-(raw[i]-math.floor(raw[i])),i))
    for i in order[:int(total)-int(result.sum())]:result[i]+=1
    return result


def diagonal_projection(means,covariance,weights,subset,target):
    """Independent closed-form gradient projection and 1-D rank projection."""
    n=len(means);outside=set(range(n))-set(subset)
    mu=means[:,0];g=means[:,1]
    precision=weights/covariance[:,0,0]
    breakpoints=sorted(set(mu));candidates=list(breakpoints)
    edges=[-math.inf]+breakpoints+[math.inf]
    for left,right in zip(edges[:-1],edges[1:]):
        probe=(left+right)/2 if math.isfinite(left) and math.isfinite(right) else right-1 if math.isinf(left) else left+1
        active=[i for i in subset if mu[i]>probe]+[i for i in outside if mu[i]<probe]
        if active:
            stationary=sum(precision[i]*mu[i] for i in active)/sum(precision[i] for i in active)
            if left<=stationary<=right:candidates.append(stationary)
    def rank_value(c):
        return .5*(sum(precision[i]*max(mu[i]-c,0)**2 for i in subset)+sum(precision[i]*max(c-mu[i],0)**2 for i in outside))
    c=min(candidates,key=rank_value)
    alt=means.copy()
    for i in subset:alt[i,0]=min(mu[i],c)
    for i in outside:alt[i,0]=max(mu[i],c)
    bad=max(0.,target*sum(g[i] for i in subset))
    denom=sum(covariance[i,1,1]/weights[i] for i in subset)
    for i in subset:alt[i,1]=g[i]-target*bad*(covariance[i,1,1]/weights[i])/denom
    kl=.5*np.sum((alt-means)**2/np.diagonal(covariance,axis1=1,axis2=2),axis=1)
    return float(weights@kl),kl


def check_pilot_allocation(checks,allocation,mr,mg,bounds,k,settings):
    weights=np.asarray(allocation['weights']);batch=np.asarray(allocation['batch_allocation'])
    checks.check(np.all(weights>0),'positive fixed weights')
    checks.near(weights.sum(),1.,'weight_simplex',1e-12)
    checks.check(np.array_equal(batch,allocate_reference(weights,settings['block_budget'],1)),'integer batch allocation')
    checks.check(batch.sum()==settings['block_budget'] and np.all(batch>=1),'positive fixed batch sums to budget')
    if not allocation['trace']:return
    n=len(mr);cov=np.asarray(allocation['covariance_surrogate']);expected_cov=np.zeros((n,2,2))
    expected_cov[:,0,0]=((bounds[1]-bounds[0])/2)**2;expected_cov[:,1,1]=((bounds[3]-bounds[2])/2)**2
    checks.near(cov,expected_cov,'range_surrogate_covariance')
    means=np.column_stack((mr,mg));target=1 if mg[np.argsort(mr)[:k]].mean()>=0 else -1
    checks.check(allocation['target_sign']==target,'target chosen from pilot only')
    z=np.ones(n)/n;floor=settings['allocation_floor'];best=-math.inf;bestw=np.ones(n)/n
    for index,record in enumerate(allocation['trace']):
        w=np.asarray(record['weights'])
        checks.near(w,floor+(1-n*floor)*z,'pilot_vertex_weight_recurrence',1e-12)
        checks.check(record['iteration']==index and np.all(w>=floor-1e-14),'pilot iteration/floor')
        value,kl=diagonal_projection(means,cov,w,record['alternative_subset'],target)
        values=[diagonal_projection(means,cov,w,ss,target)[0] for ss in combinations(range(n),k)]
        checks.near(record['distance'],min(values),'independent_diagonal_closest_distance',2e-8)
        checks.near(record['distance'],value,'independent_diagonal_selected_distance',2e-8)
        checks.near(record['per_task_kl'],kl,'independent_diagonal_per_task_kl',2e-7)
        if not record['numerically_verified'] or record['distance']<=1e-16:break
        if record['distance']>best:best=record['distance'];bestw=w.copy()
        vertex=np.zeros(n);vertex[int(np.argmax(record['per_task_kl']))]=1.
        step=2/(index+2);z=(1-step)*z+step*vertex
    if allocation['fallback'] is not None:checks.near(weights,np.ones(n)/n,'explicit_uniform_fallback')
    else:checks.near(weights,bestw,'best_visited_weights_selected')


class ObservationOnly:
    def __init__(self,stream):self._stream=stream;self.calls=[]
    def observe(self,counts):
        self.calls.append(np.asarray(counts).copy())
        return self._stream.observe(counts)
    def __getattr__(self,name):raise AssertionError('Non-observation method access: '+name)


class SplitFixture:
    """Identical pilot, configurable future; no true MDP/reference interface."""
    def __init__(self,initial,fresh_g):
        self.initial=initial;self.fresh_g=fresh_g
    def observe(self,counts):
        counts=np.asarray(counts)
        if np.any(counts<self.initial):raise AssertionError('Unexpected pre-pilot prefix')
        mr=np.array([.1,.4,.401,.9])
        mg=(self.initial*.2+(counts-self.initial)*self.fresh_g)/counts
        return mr,mg


def check_scheduled_run(checks,row,history,details,proxy,bounds,k,settings):
    n=len(bounds[0]);pilot=np.asarray(details['pilot_counts']);allocation=details['allocation']
    pilot_mr=np.asarray(details['pilot_return_means']);pilot_mg=np.asarray(details['pilot_gradient_means'])
    checks.check(np.array_equal(pilot,np.full(n,settings['initial_samples_per_task'])),'fixed pilot counts')
    check_pilot_allocation(checks,allocation,pilot_mr,pilot_mg,bounds,k,settings)
    batch=np.asarray(allocation['batch_allocation']);counts=pilot.copy();planned=[]
    while int(counts.sum())<settings['max_total_samples']:
        remaining=settings['max_total_samples']-int(counts.sum())
        inc=batch if remaining>=int(batch.sum()) else allocate_reference(batch,remaining,1 if not planned else 0)
        counts=counts+inc;planned.append(counts.copy())
    checks.check(np.array_equal(details['planned_counts'],planned),'entire pilot-fixed schedule including partial final')
    checks.check(int(planned[-1].sum())==settings['max_total_samples'],'planned final total cap')
    checks.check(len(history)==len(details['checkpoints'])==row['checkpoint'],'checkpoint accounting')
    checks.check(len(proxy.calls)==1+len(history),'exactly pilot plus requested fresh checkpoints')
    checks.check(np.array_equal(proxy.calls[0],pilot),'first observation is pilot')
    for j,(h,cp) in enumerate(zip(history,details['checkpoints'])):
        total=h[:n].astype(int);mr=h[n:2*n];pooled_g=h[2*n:3*n]
        fresh=total-pilot;fresh_g=(pooled_g*total-pilot_mg*pilot)/fresh
        checks.check(np.array_equal(total,planned[j]) and np.array_equal(proxy.calls[j+1],total),'only predetermined count checkpoints observed')
        checks.check(np.all(fresh>0),'all tasks have fresh data')
        checks.check(cp['round']==j+1 and cp['total_charged']==int(total.sum()),'round index and charged count')
        checks.check(np.array_equal(cp['fresh_counts'],fresh),'fresh counts exclude pilot')
        checks.near(cp['fresh_gradient_means'],fresh_g,'pilot_gradient_removed')
        expected=schedule_reference(mr,fresh_g,total,fresh,bounds,k,settings['delta'],j+1)
        checks.near(h[-3:-1],[expected['lower'],expected['upper']],'scheduled_history_certificate')
        checks.near(cp['subset_radii'],expected['subset_radii'],'checkpoint_subset_radii')
        checks.check(np.array_equal(cp['feasible'],expected['feasible']),'checkpoint subset feasibility')
        inside=np.argsort(mr)[:k];outside=np.argsort(mr)[k:]
        tail=max(expected['mean_upper'][inside])<min(expected['mean_lower'][outside])
        checks.check(bool(h[-1])==bool(tail),'scheduled tail-ID diagnostic')
        if j<len(history)-1:checks.check(expected['lower']<=0<=expected['upper'],'continued only while uncertified')
    final=history[-1]
    expected_sign=1 if final[-3]>0 else -1 if final[-2]<0 else 0
    checks.check(row['sign']==expected_sign,'scheduled final sign')
    checks.check(row['pilot_cost']==int(pilot.sum()) and row['fresh_cost']==row['samples']-int(pilot.sum()),'pilot plus fresh costs')
    checks.check(row['samples']==int(final[:n].sum())<=settings['max_total_samples'],'scheduled actual budget')
    checks.check(row['planned_rounds']==len(planned),'full predetermined rounds stored')
    checks.check(row['sign']!=0 or row['samples']==settings['max_total_samples'],'honest certification/censoring stop')
    checks.check(row['delta']==settings['delta'],'total delta unchanged')


def coordinate_box(mr,mg,counts,bounds,k,delta):
    n=len(counts)
    factor=np.array([math.sqrt(math.log(2*n*math.pi**2*int(x)**2/(3*delta))/(2*int(x))) for x in counts])
    lm=np.maximum(bounds[0],mr-(bounds[1]-bounds[0])*factor);um=np.minimum(bounds[1],mr+(bounds[1]-bounds[0])*factor)
    lg=np.maximum(bounds[2],mg-(bounds[3]-bounds[2])*factor);ug=np.minimum(bounds[3],mg+(bounds[3]-bounds[2])*factor)
    feasible=[ss for ss in combinations(range(n),k) if max(lm[i] for i in ss)<=min(um[i] for i in set(range(n))-set(ss))]
    return min(sum(lg[i] for i in ss)/k for ss in feasible),max(sum(ug[i] for i in ss)/k for ss in feasible)


def check_block_run(checks,row,history,trace,proxy,bounds,k,settings):
    n=len(bounds[0]);groups=[ss for size in range(1,n+1) for ss in combinations(range(n),size)]
    checks.check(len(history)==len(trace)==len(proxy.calls),'block trace/evaluation/sample-call one-to-one')
    last=np.zeros(n,dtype=int)
    for j,(h,event) in enumerate(zip(history,trace)):
        counts=h[:n].astype(int)
        checks.check(np.array_equal(event['counts_before'],last) and np.array_equal(event['counts_after'],counts),'block count continuity')
        checks.check(np.array_equal(proxy.calls[j],counts),'block observes charged prefix only')
        checks.check(int((counts-last).sum())==event['charged_increment']>0,'block actual charge')
        checks.check(int(counts.sum())<=settings['max_total_samples'],'block hard budget cap')
        checks.near(h[-3:-1],coordinate_box(h[n:2*n],h[2*n:3*n],counts,bounds,k,settings['delta']),'block_bounded_interval')
        if j==0:
            checks.check(event['reason']=='initialization' and np.array_equal(counts,np.full(n,settings['initial_samples_per_task'])),'block initial observation')
        else:
            prior=history[j-1];mr=prior[n:2*n];mg=prior[2*n:3*n]
            budget=min(settings['block_budget'],settings['max_total_samples']-int(last.sum()))
            threshold=math.ceil(math.sqrt(int(last.sum())));forced=int(np.argmin(last))
            checks.check(event['forced_threshold']==threshold,'forced exploration threshold')
            if last[forced]<threshold:
                expected=np.zeros(n,dtype=int);expected[forced]=min(budget,threshold-int(last[forced]))
                checks.check(event['reason']=='forced_exploration','forced exploration takes precedence')
            else:
                gains=[];increments=[]
                for ss in groups:
                    inc=np.zeros(n,dtype=int);inc[list(ss)]=allocate_reference(np.ones(len(ss)),budget)
                    lo,hi=coordinate_box(mr,mg,last+inc,bounds,k,settings['delta'])
                    gains.append(((prior[-2]-prior[-3])-(hi-lo))/budget);increments.append(inc)
                checks.near(event['all_group_gains'],gains,'all_15_block_gain_predictions',1e-13)
                chosen=int(np.argmax(event['all_group_gains']))
                checks.near(event['width_gain_prediction'],max(gains),'maximum_block_gain',1e-13)
                if event['width_gain_prediction']<=1e-15:
                    expected=np.zeros(n,dtype=int);expected[forced]=budget
                    checks.check(event['reason']=='least_sampled_fallback' and event['chosen_group']==[forced],'no-gain fallback')
                else:
                    expected=increments[chosen]
                    checks.check(event['reason']=='joint_width_prediction' and tuple(event['chosen_group'])==groups[chosen],'chosen maximizing group')
            checks.check(np.array_equal(counts-last,expected),'actual block count increment')
        if j<len(history)-1:checks.check(h[-3]<=0<=h[-2],'block did not continue after certificate')
        last=counts
    checks.check(row['samples']==int(last.sum()),'block final logical cost')
    checks.check(row['sign']!=0 or row['samples']==settings['max_total_samples'],'block stop is certificate or cap')


def run(checks):
    sys.path.insert(0,str(HERE.parent))
    confidence=importlib.import_module(HERE.name+'.schedule_confidence')
    allocation=importlib.import_module(HERE.name+'.allocation_stage2')
    model=importlib.import_module(HERE.name+'.model');sampler=importlib.import_module(HERE.name+'.sampler')
    sources=[HERE/name for name in ['schedule_confidence.py','allocation_stage2.py','alternatives.py']]
    before={p.name:sha(p) for p in sources}
    confidence_tests(checks,confidence)
    settings=dict(initial_samples_per_task=256,maximum_batch=1024,max_total_samples=1000000,
                  delta=.05,block_budget=4096,allocation_floor=.0625,allocation_iterations=8)
    pools=model.build_pools(['positive_boundary','conflicting_boundary'],[.03,.01,.003]);records=[]
    for name,pool in pools.items():
        bounds=model.bounds(pool)
        for method in ['uniform_pilot_schedule','gaussian_pilot_schedule','block_functional']:
            stream=sampler.TrajectoryStreams(pool,26101201,settings['max_total_samples'],namespace=0)
            proxy=ObservationOnly(stream)
            if method=='block_functional':
                row,hist,detail=allocation.run_block(proxy,bounds,2,settings)
                check_block_run(checks,row,hist,detail,proxy,bounds,2,settings)
            else:
                row,hist,detail=allocation.run_scheduled(method,proxy,bounds,2,settings)
                check_scheduled_run(checks,row,hist,detail,proxy,bounds,2,settings)
            checks.check('true_gradient' not in row and 'false_certificate' not in row,'algorithm returns no population truth')
            records.append(dict(case=name,method=method,samples=row['samples'],sign=row['sign'],history_rows=len(hist)))
        print(json.dumps(dict(section='module_runs',case=name,completed=len(records))),flush=True)
    checks.sections['module_runs']=records
    # Identical pilots and adversarially opposite future observations: plans
    # must remain identical, and score estimates must exclude positive pilot G.
    fixture_settings=dict(settings,block_budget=16,max_total_samples=8192)
    bounds=(np.zeros(4),np.ones(4),np.full(4,-.225),np.full(4,.225));fixtures=[]
    for method in ['uniform_pilot_schedule','gaussian_pilot_schedule']:
        plans=[]
        for future in [-.2,.2]:
            proxy=ObservationOnly(SplitFixture(256,future))
            row,hist,detail=allocation.run_scheduled(method,proxy,bounds,2,fixture_settings)
            check_scheduled_run(checks,row,hist,detail,proxy,bounds,2,fixture_settings)
            checks.near(row['fresh_gradient_estimates'],np.full(4,future),'fixture_fresh_score_expectation')
            checks.check(row['sign']==int(np.sign(future)),'pilot sign cannot replace fresh certification')
            if future<0:checks.check(np.mean(row['gradient_estimates'])>0,'positive pooled score contrasts with negative valid fresh certificate')
            plans.append(detail['planned_counts']);fixtures.append(dict(method=method,future_score=future,samples=row['samples'],sign=row['sign']))
        checks.check(plans[0]==plans[1],'identical pilot implies identical entire schedule despite different fresh observations')
    checks.sections['pilot_separation_fixtures']=fixtures
    checks.check(all(sha(p)==before[p.name] for p in sources),'stage2 implementation unchanged during audit')
    checks.sections['stage2_source_sha256']=before


def jsonable(x):
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return x


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=HERE/'verification_stage2.json')
    args=parser.parse_args();before=snapshot_stage1();checks=Checks();started=time.perf_counter();result={}
    try:
        run(checks);result['status']='passed'
    except Exception:
        result['status']='failed';result['traceback']=traceback.format_exc()
    finally:
        after=snapshot_stage1();unchanged=before==after
        if not unchanged:
            result['status']='failed';result['changed_stage1_files']=[k for k in set(before)|set(after) if before.get(k)!=after.get(k)]
        result.update(checks=checks.n,max_errors=checks.max_errors,sections=checks.sections,
                      source_sha256=sha(Path(__file__)),frozen_stage1_sha256=before,
                      stage1_unchanged=unchanged,elapsed_seconds=time.perf_counter()-started,
                      scope='Independent finite-pool conditional confidence, schedule, sample splitting and budget engineering audit. No training or broader inference claim.')
        args.output.write_text(json.dumps(jsonable(result),indent=2),encoding='utf8')
        print(json.dumps({k:result[k] for k in ['status','checks','elapsed_seconds','stage1_unchanged']},indent=2))
    if result['status']!='passed':
        print(result.get('traceback','Stage1 integrity failure'),file=sys.stderr);raise SystemExit(1)


if __name__=='__main__':main()
