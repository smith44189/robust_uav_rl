"""Actual one-row sampling, changing-normalization and full-LP audit.

Never imports the root learner or runner. The separately reviewed interval
helper is shared and is not called a second independently implemented interval
algorithm. Actual occupancies, geometry, CI tails, supports and LP algebra use
independent functions from earlier immutable auditors.
"""
from __future__ import annotations
import concurrent.futures
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import beta,binom
from interval_utilities import utility_bounds,normalization_remainder,critical_bounds

HERE=Path(__file__).resolve().parent;RUN=HERE/'run_01'
PRIOR=HERE.parent/'geometry_certification_2026-10-14'
spec=importlib.util.spec_from_file_location('independent_geometry_auditor',PRIOR/'audit_structured_learning.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
independent=previous.independent
RAW=2*previous.v;REF=np.full((2,2),.5);RHO=np.full(2,.5);GAMMA=.8
ELL=1/np.sqrt(2);HIGH=.9;GUARD=2e-8
C=np.zeros((2,2,2,2));C[0,:,:,1]=np.asarray([[.2,.4],[.6,.8]]);C[0,:,:,0]=1-C[0,:,:,1]
C[1,0,0,1]=1.;C[1,0,0,0]=-1.
public=dict(reference_policy=REF.tolist(),initial_distribution=RHO.tolist(),raw_proxy=RAW.tolist())
checks=0;maxima={}


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(value,message):
    global checks
    checks+=1
    if not bool(value):raise AssertionError(message)
def close(a,b,name,tol=2e-10):
    error=float(np.max(abs(np.asarray(a)-np.asarray(b))))
    maxima[name]=max(maxima.get(name,0.),error)
    require(error<=tol,f'{name}: {error} > {tol}')
def model(t):return C[0]+t*C[1]
def context(t):return independent.geom(model(t),public,GAMMA)
def bounds(pi,interval,grid):return utility_bounds(C,RAW,REF,RHO,GAMMA,pi,interval,grid)
def support(ctx,mu,r):return independent.support(ctx,np.asarray(mu),r)


def score(ctx,pi,ref,lc):
    mu=independent.occup(ctx['P'],np.asarray(pi),RHO,GAMMA)
    worst,r=independent.full_min(ctx,mu,ELL,HIGH)
    f=independent.utility(ctx,mu,ref['grid'])
    lower=float(max(np.asarray(ref['V_lower'])-f))-ref['optimum_upper']
    upper=float(max(np.asarray(ref['V_upper'])-f))+ref['angle_grid_continuum_allowance']-ref['optimum_lower']
    safe=bool(worst>=-lc['eta']-GUARD)
    return dict(actual_occupancy=mu.tolist(),actual_worst_utility=worst,minimum_r=r,actual_safe=safe,
                regret_excess_lower=lower,regret_excess_upper=upper,
                population_joint_sufficient_success=bool(safe and upper<=lc['performance_epsilon']),
                definite_performance_failure=bool(lower>lc['performance_epsilon']),population_optima_are_enclosures=True)
def compare_score(expected,record):
    for key,value in expected.items():
        if isinstance(value,bool):require(record[key]==value,'population label '+key)
        else:close(value,record[key],'population '+key)
def compare_bound(expected,record):
    for key in ['utility_lower','utility_upper','full_safety_lower','full_safety_upper','q_lower','q_upper','sigma_lower','sigma_upper','x_lower','x_upper','y_lower','y_upper','chi_lower','chi_upper','candidate_norm_upper']:
        close(expected[key],record[key],'shared continuous helper '+key)


def confidence(counts,lc):
    n0,n1=map(int,counts);total=n0+n1;alpha=lc['alpha_per_checkpoint']
    pl=0. if n1==0 else float(beta.ppf(alpha/2,n1,n0+1))
    pu=1. if n0==0 else float(beta.ppf(1-alpha/2,n1+1,n0))
    pl=max(0.,float(np.nextafter(pl-1e-12,-np.inf)));pu=min(1.,float(np.nextafter(pu+1e-12,np.inf)))
    if n1>0:require(binom.sf(n1-1,total,pl)<=alpha/2+2e-9,'CP lower binomial-tail inversion')
    if n0>0:require(binom.cdf(n1,total,pu)<=alpha/2+2e-9,'CP upper binomial-tail inversion')
    lower=max(lc['parameter_lower'],pl-.2);upper=min(lc['parameter_upper'],pu-.2)
    empty=lower>upper
    if empty:lower,upper=lc['parameter_lower'],lc['parameter_upper']
    point=float(np.clip(n1/total-.2,lower,upper))
    return dict(point=point,interval=[lower,upper],unintersected_probability_interval=[pl,pu],
                alpha=alpha,row_samples=total,empty_intersection_fallback_to_prior=empty)


def verify_cell(cell,grid,witnesses,bank,anchor_policies,lc):
    interval=cell['interval'];center=float(np.mean(interval));ctx=context(center)
    close(center,cell['nominal_t'],'cell nominal parameter');close(ctx['q'],cell['nominal_q'],'cell nominal q')
    transitions=np.asarray([model(t) for t in interval]);pmin=transitions.min(0)[:,:,1].ravel();pmax=transitions.max(0)[:,:,1].ravel()
    indicator=np.asarray([0.,0.,1.,1.]);A=np.vstack([indicator-GAMMA*pmax,-(indicator-GAMMA*pmin)]);rhs=np.asarray([.1,-.1])
    close(A,cell['outer_A'],'outer flow relaxation');close(rhs,cell['outer_b'],'outer flow rhs')
    rem=normalization_remainder(C,RAW,REF,RHO,GAMMA,interval,grid,nominal_t=center)
    for key in ['remainder','nominal_q','nominal_sigma','nominal_w','nominal_B','w_difference_max','B_column_difference_norm_upper']:
        close(rem[key],cell['normalization_remainder'][key],'all-simplex normalization '+key)
    critical=critical_bounds(C,RAW,REF,RHO,GAMMA,interval)
    for key in ['s_lower','s_upper','c_lower','c_upper','normal_raw_moment_lower','normal_raw_moment_upper','normal_power_lower','normal_power_upper']:
        close(critical[key],cell['critical_bounds'][key],'weighted normal critical '+key)
    for t in [interval[0],center,interval[1]]:
        actual=context(t)
        require(critical['s_lower']-2e-10<=actual['s']<=critical['s_upper']+2e-10,'critical scalar versus independent weighted flow QR')
        require(np.min(actual['q']-np.asarray(rem['q_lower']))>=-2e-10 and np.min(np.asarray(rem['q_upper'])-actual['q'])>=-2e-10,'varying true reference q cell enclosure')
    Z=float(np.sqrt(1/min(rem['q_lower'])-1))+GUARD;close(Z,cell['outer_norm_upper'],'all-simplex varying-q norm')
    remainders=np.asarray(rem['remainder']);vl,vu=np.asarray(cell['V_lower']),np.asarray(cell['V_upper'])
    for j,r in enumerate(grid):
        witness=witnesses[j];wb=bounds(witness['policy'],interval,[r]);compare_bound(wb,cell['V_lower_witness_bounds'][j])
        lower=max(0.,float(wb['utility_lower'][0]));close(lower,vl[j],'uniform true-model V lower')
        mu=independent.occup(ctx['P'],np.asarray(witness['policy']),RHO,GAMMA)
        gradient,offset=support(ctx,mu,r)
        cert=cell['V_upper_duals'][j];weights=np.asarray(cert['weights']);potential=cert['potential']
        require(weights.min()>=-2e-14,'uniform V upper dual signs')
        require(max(gradient-A.T@weights-potential)<=2e-10,'uniform V upper dual feasibility')
        linear_bound=float(potential+rhs@weights)+GUARD
        close(linear_bound,cert['bound'],'V max LP bound')
        close(offset,cert['plane_offset'],'normalization-dependent support offset')
        close(remainders[j],cert['normalization_remainder'],'V upper normalization addition')
        cone=max(0.,r*critical['c_upper']-np.sqrt(1-r*r)*critical['s_lower'])*Z+GUARD
        close(cone,cert['cone_bound'],'varying critical geometry cone bound')
        close(max(min(linear_bound+offset+remainders[j]+GUARD,cone),lower),vu[j],'correct true V upper')
    candidates=[];angle_step=max(np.diff(np.arcsin(grid)))
    for item,record in zip(bank,cell['candidate_cell_scores']):
        cb=bounds(item['policy'],interval,grid);compare_bound(cb,record['candidate_bounds'])
        Zcand=np.sqrt(max(0.,cb['chi_upper']))+GUARD
        allowance=.5*angle_step*(Z+Zcand)
        upper=float(max(vu-np.asarray(cb['utility_lower'])))+allowance
        close(cb['full_safety_lower'],record['safety_lower'],'uniform-safe witness actual q-dependent safety')
        close(allowance,record['angle_allowance'],'full-r angle allowance')
        close(upper,record['regret_upper'],'uniform-safe witness full regret upper')
        candidates.append((cb['full_safety_lower'],upper))
    safe=[i for i,(lower,_) in enumerate(candidates) if lower>=-lc['eta']]
    best=min(safe,key=lambda i:(candidates[i][1],i));require(best==cell['safe_witness_index'],'true eta-safe optimum witness')
    upper=candidates[best][1];floor=vl[-1]-upper
    close(upper,cell['optimum_upper'],'same full eta-safe optimum uniform upper')
    close(floor,cell['high_utility_optimum_floor'],'safe-witness high-utility necessary floor')
    anchors=[independent.occup(ctx['P'],np.asarray(pi),RHO,GAMMA) for pi in anchor_policies]
    close(anchors,cell['support_anchors'],'actual cell-center support anchor occupancies')
    rows=[np.r_[row,0.] for row in A];b=list(rhs);rows.append(np.r_[np.zeros(4),1.]);b.append(upper)
    for anchor in anchors:
        for j,r in enumerate(grid):
            gradient,offset=support(ctx,anchor,r);rows.append(np.r_[-gradient,-1.]);b.append(offset+remainders[j]-vl[j])
        gradient,offset=support(ctx,anchor,ELL);rows.append(np.r_[-gradient,0.]);b.append(lc['eta']+offset+remainders[0])
        if floor>0:
            gradient,offset=support(ctx,anchor,HIGH);rows.append(np.r_[-gradient,0.]);b.append(offset+remainders[-1]-floor)
    AA,bb=np.asarray(rows),np.asarray(b)
    close(AA,cell['epigraph_A'],'all full-optimum relaxed cuts')
    close(bb,cell['epigraph_b'],'all full-optimum corrected rhs')
    require(not cell['exact_critical_cuts_used'],'no exact-critical optimum restriction')
    cert=cell['optimum_lower_certificate'];weights=np.asarray(cert['weights']);potential=cert['potential']
    require(weights.max()<=2e-14,'minimum LP dual signs')
    require(max(potential+AA[:,:4].T@weights)<=2e-10,'full-optimum occupancy dual feasibility')
    require(AA[:,4]@weights<=1+2e-12,'full-optimum epigraph dual feasibility')
    lower=max(0.,float(potential+bb@weights)-GUARD)
    close(lower,cert['bound'],'full-optimum repaired lower dual')
    close(lower,cell['optimum_lower'],'same full eta-safe lower')
    for record in cell['candidate_cell_scores']:close(record['regret_upper']-lower,record['excess_upper'],'candidate excess against full optimum')


def audit_run(payload):
    global checks,maxima
    checks=0;maxima={}
    cfg,ci,t,seed,ref,toprows=payload;lc=cfg['learner'];start=time.perf_counter()
    ctx=context(t);stem=f'case_{ci}_seed_{seed}'
    with gzip.open(RUN/'cases'/f'{stem}.json.gz','rt',encoding='utf-8') as stream:stored=json.load(stream)
    with np.load(RUN/'observations'/f'{stem}.npz') as data:
        valid=int(data['valid_bits']);packed=data['packed_bits'];require(set(data.files)=={'valid_bits','packed_bits'},'single-row packed raw inventory')
    require(packed.shape==((valid+7)//8,) and valid==stored['final_row_budget'],'actual sampled prefix only')
    raw=np.unpackbits(packed,bitorder='little')[:valid]
    rng=np.random.default_rng(np.random.SeedSequence([seed,ci,0]));expected=(rng.random(valid)<.2+t).astype(np.uint8)
    require(np.array_equal(raw,expected),'all informative-row raw RNG replay')
    require(stored['actual_generated_transitions']==valid,'one unknown row actual cost')
    require([cp['row_budget'] for cp in stored['checkpoints']]==cfg['row_budgets'][:len(stored['checkpoints'])],'fixed checkpoint prefixes')
    index_top={(r['row_budget'],r['method']):r for r in toprows};local={(r['row_budget'],r['method']):r for r in stored['rows']}
    first=None;coverage=True;cells=policies=candidates=0
    for cp in stored['checkpoints']:
        budget=cp['row_budget'];success=int(raw[:budget].sum());counts=[budget-success,success]
        require(cp['observed_counts']==counts,'actual prefix counts')
        ci_expected=confidence(counts,lc);info=cp['info']
        for key,value in ci_expected.items():
            if isinstance(value,bool):require(info['confidence'][key]==value,'CP prior fallback')
            else:close(value,info['confidence'][key],'CP confidence '+key)
        require(info['confidence']['probability_interval_float64_guard']==1e-12 and not info['confidence']['true_reference_occupancy_input'],'guarded CP without q oracle')
        interval=ci_expected['interval'];covered=bool(interval[0]<=t<=interval[1]);coverage &= covered
        require(cp['evaluation_only_confidence_covered']==covered,'CP coverage diagnostic')
        nominal=context(ci_expected['point'])
        close(nominal['q'],info['estimated_q'],'data-derived estimated q')
        close(nominal['sigma'],info['estimated_sigma'],'data-derived proxy variance')
        close(nominal['s'],info['estimated_critical'],'data-derived critical scalar')
        require(info['q_is_not_fixed'] and info['actual_reference_q_not_given_to_learner'],'unknown-q inference promise')
        require(not info['nominal_or_scenario_global_optimizer_claimed'],'no global scenario optimizer claim')
        grid=np.asarray(info['grid']);angles=np.linspace(np.arcsin(ELL),np.arcsin(HIGH),lc['correlation_grid_points'])
        close(grid,np.sin(angles),'continuous-correlation angle grid')
        bank=info['bank'];require(len(bank)==2+len(lc['candidate_budget_fractions'])+1,'fixed candidate bank size')
        witnesses=info['V_lower_witnesses'];require(len(witnesses)==len(grid),'V witness count')
        for witness in witnesses:
            mu=independent.occup(nominal['P'],np.asarray(witness['policy']),RHO,GAMMA)
            close(mu,witness['nominal_occupancy'],'nominal witness occupancy with changing q')
        robust=next(item for item in bank if item['name']=='scenario_robust')
        solver=robust['solver'];require(not solver['exact_global_robust_optimization_claimed'] and solver['scenario_grid_not_a_continuum_guarantee'],'scenario baseline approximation labels')
        close(solver['scenarios'],np.linspace(*interval,lc['scenario_models']),'scenario model grid')
        close(solver['grid'],np.sin(np.linspace(np.arcsin(ELL),np.arcsin(HIGH),lc['scenario_correlation_points'])),'scenario correlation grid')
        require(solver['scenario_safety_fraction']==lc['scenario_safety_fraction'],'same reserved scenario safety target')
        for st in solver['scenarios']:
            sc=context(st);mu=independent.occup(sc['P'],np.asarray(robust['policy']),RHO,GAMMA)
            require(independent.full_min(sc,mu,ELL,HIGH)[0]>=-lc['eta']*lc['scenario_safety_fraction']-4e-8,'returned scenario policy constraint feasibility')
        anchors=[bank[3]['policy'],bank[5]['policy'],bank[7]['policy'],robust['policy']]
        edges=np.linspace(*interval,lc['model_cells']+1)
        require(len(info['cells'])==lc['model_cells'],'continuous partition count')
        for j,cell in enumerate(info['cells']):
            close(cell['interval'],edges[j:j+2],'complete interval partition');verify_cell(cell,grid,witnesses,bank,anchors,lc);cells+=1
        for bi,item in enumerate(bank):
            pi=np.asarray(item['policy']);require(pi.min()>=0,'candidate nonnegative');close(pi.sum(1),[1.,1.],'candidate stochastic')
            cert=item['certificate'];whole=bounds(pi,interval,grid);compare_bound(whole,cert['whole_confidence_bounds'])
            partition=min(cell['candidate_cell_scores'][bi]['safety_lower'] for cell in info['cells'])
            safety=max(whole['full_safety_lower'],partition);gap=max(cell['candidate_cell_scores'][bi]['excess_upper'] for cell in info['cells'])
            close(partition,cert['partition_safety_lower'],'whole partition safety minimum')
            close(safety,cert['safety_lower'],'better sound whole/partition safety')
            close(gap,cert['regret_excess_upper'],'whole-model full-optimum gap')
            safe=bool(safety>=-lc['eta']);joint=bool(safe and gap<=lc['performance_epsilon'])
            require(cert['safety_certified']==safe and cert['joint_certified']==joint,'candidate finite certificate labels')
            require(cert['same_full_eta_safe_optimum'],'true full eta-safe policy comparator')
            actual=score(ctx,pi,ref,lc);compare_score(actual,item['evaluation_only_score'])
            if covered:
                require(safety<=actual['actual_worst_utility']+2e-10,'covered actual utility above certificate lower')
                require(gap>=actual['regret_excess_lower']-2e-10,'covered excess upper versus population lower')
                if joint:require(actual['actual_safe'],'no false covered safety certificate')
            candidates+=1
        selected=min((i for i,item in enumerate(bank) if item['certificate']['safety_certified']),key=lambda i:(bank[i]['certificate']['regret_excess_upper'],i))
        require(selected==info['selected_index'],'data-only certified selection')
        stop=bool(bank[selected]['certificate']['joint_certified']);require(stop==cp['joint_certificate_stop'],'certificate-only stopping')
        if stop and first is None:first=budget
        names=dict(reference='reference',nominal_max_ray='max_ray',nominal_half='budget_0.5',nominal_full='budget_1',scenario_robust='scenario_robust',certified_selection=bank[selected]['name'])
        for method in cfg['methods']:
            row=local[(budget,method)];require(row==index_top[(budget,method)],'case/top result equality')
            item=next(x for x in bank if x['name']==names[method]);cert=item['certificate']
            close(row['policy'],item['policy'],'output bank policy')
            require(row['selected_candidate']==item['name'],'output candidate identity')
            require(row['finite_safety_certified']==cert['safety_certified'] and row['finite_joint_certified']==cert['joint_certified'],'output certificate flags')
            close(row['certificate_safety_lower'],cert['safety_lower'],'output safety lower')
            close(row['certificate_regret_excess_upper'],cert['regret_excess_upper'],'output excess upper')
            require(row['observed_model_confidence_covered']==covered,'output CP coverage')
            compare_score(score(ctx,np.asarray(row['policy']),ref,lc),row);policies+=1
    expected_final=first if first is not None else max(cfg['row_budgets'])
    require(valid==expected_final and stored['stopped_from_joint_certificate']==(first is not None),'first certificate stop without extra unknown-row queries')
    stop=dict(case_index=ci,t=t,seed=seed,final_row_budget=valid,first_joint_stop=first is not None,all_observed_CPs_covered=coverage)
    print(json.dumps({'case':ci,'seed':seed,'checkpoints':len(stored['checkpoints']),'checks':checks,'elapsed_seconds':time.perf_counter()-start}),flush=True)
    return dict(queries=valid,checkpoints=len(stored['checkpoints']),cells=cells,candidates=candidates,policies=policies,checks=checks,maxima=maxima,stop=stop)


def main():
    global checks,maxima
    started=time.perf_counter();cfg=read(HERE/'protocol_varying_q_learning.json');lc=cfg['learner']
    result=read(RUN/'results.json');status=read(RUN/'status.json');prov=read(RUN/'provenance.json')
    require(result['status']==status['status']=='completed','completed immutable run')
    require(result['protocol']==cfg,'protocol identity');require(status['completed']==status['total']==24,'24 completed runs')
    require(result['source_sha256']==prov['source_sha256_before_first_draw'],'source before/after hashes')
    for name,digest in result['source_sha256'].items():require(sha(HERE/name)==digest,'frozen source '+name)
    require(len(result['source_sha256'])==10,'ten frozen sources')
    require(sha(HERE/'population_preflight.json')==prov['population_preflight_sha256'],'predata expected-count preflight immutable')
    manifest=read(RUN/'artifact_manifest.json')['sha256']
    files={p.relative_to(RUN).as_posix() for p in RUN.rglob('*') if p.is_file() and p.name!='artifact_manifest.json'}
    require(set(manifest)==files,'complete raw/case inventory')
    for name,digest in manifest.items():require(sha(RUN/name)==digest,'frozen artifact '+name)
    old=[]
    for directory in [PRIOR,HERE.parent/'calibration_robustness_2026-10-14',HERE.parent/'nearcritical_validation_2026-10-14',HERE.parent/'adaptive_safety_validation_2026-10-14']:
        mm=read(directory/'artifact_manifest.json')['sha256'];old.append((directory,mm));require(all(sha(directory/name)==digest for name,digest in mm.items()),'past frozen stage unchanged')
    require(read(HERE/'interval_utilities_selftest.json')['status']=='passed','shared interval/critical helper preflight')
    require(lc['alpha_per_checkpoint']*len(cfg['row_budgets'])<=.05+1e-14,'planned CP checkpoint error allocation')
    source=(HERE/'run_varying_q_learning.py').read_text(encoding='utf-8')
    require(source.index("stop=bool(selected['certificate']['joint_certified'])")<source.index("**score(ctx"),'population score excluded from stopping')
    require(not cfg['q_fixed'] and not cfg['exact_critical_model_assumed'],'varying-q class without critical identity')
    refs=read(RUN/'population_comparator_enclosures.json')
    for t in cfg['private_parameters_sampling_evaluation_only']:
        ctx=context(t);close(ctx['q'],result['true_q_evaluation_only'][str(t)],'true q posthoc evaluation')
        independent.audit_comparator(ctx,dict(refs[str(t)],case=str(t)),dict(ell=ELL,high=HIGH,eta=lc['eta'],evaluation_grid_points=129))
    all_q=np.asarray([context(t)['q'] for t in cfg['private_parameters_sampling_evaluation_only']])
    require(np.max(np.ptp(all_q,axis=0))>.005,'q actually varies across evaluation models')
    payloads=[(cfg,i,t,cfg['seed_base']+j,refs[str(t)],
               [r for r in result['rows'] if r['case_index']==i and r['seed']==cfg['seed_base']+j])
              for i,t in enumerate(cfg['private_parameters_sampling_evaluation_only']) for j in range(cfg['seeds'])]
    total=checkpoints=cells=candidates=policies=0;stops=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        for part in pool.map(audit_run,payloads):
            total+=part['queries'];checkpoints+=part['checkpoints'];cells+=part['cells'];candidates+=part['candidates'];policies+=part['policies'];stops.append(part['stop']);checks+=part['checks']
            for key,value in part['maxima'].items():maxima[key]=max(maxima.get(key,0.),value)
    require(total==result['actual_unique_transitions'],'actual informative-row queries')
    require(result['full_maximum_budget_counterfactual_transitions']==max(cfg['row_budgets'])*24,'counterfactual single-row budget')
    require(policies==len(result['rows']),'all output policies audited')
    budget={(s['case_index'],s['seed']):s['final_row_budget'] for s in stops}
    finalrows=[r for r in result['rows'] if r['row_budget']==budget[r['case_index'],r['seed']]]
    require(finalrows==result['final_rows'],'final rows at actual stopping')
    for group in result['final_groups']:
        rr=[r for r in finalrows if r['method']==group['method']]
        expected=dict(runs=len(rr),actual_safe=sum(r['actual_safe'] for r in rr),finite_joint_certified=sum(r['finite_joint_certified'] for r in rr),population_joint_sufficient_success=sum(r['population_joint_sufficient_success'] for r in rr),definite_performance_failure=sum(r['definite_performance_failure'] for r in rr))
        for key,value in expected.items():require(group[key]==value,'final aggregate '+key)
    require(all(sha(HERE/name)==digest for name,digest in result['source_sha256'].items()),'sources unchanged after audit')
    require(all(sha(RUN/name)==digest for name,digest in manifest.items()),'run unchanged after audit')
    for directory,mm in old:require(all(sha(directory/name)==digest for name,digest in mm.items()),'past frozen stages unchanged after audit')
    output=dict(status='passed',audit_source_sha256=sha(__file__),root_core_runner_not_imported=True,
        shared_interval_helper_source_sha256=sha(HERE/'interval_utilities.py'),
        shared_helper_not_claimed_as_second_independent_interval_algorithm=True,
        recorded_checks=checks+independent.checks,local_checks=checks,parallel_run_workers=8,
        raw_informative_row_observations_fully_RNG_replayed=total,known_other_rows_not_charged=True,
        runs=24,checkpoints=checkpoints,model_cells=cells,candidate_certificates=candidates,output_policy_rows=policies,
        all_observed_CP_coverage_runs=sum(s['all_observed_CPs_covered'] for s in stops),
        first_joint_certificate_stops=sum(s['first_joint_stop'] for s in stops),
        CP_binomial_tail_inversion_checked=True,unknown_q_sigma_and_critical_independently_reconstructed=True,
        critical_bounds_checked_against_weighted_flow_QR=True,
        normalization_remainder_in_every_value_and_full_optimum_cut_checked=True,
        population_full_eta_comparators_recertified=3,full_policy_comparator_not_candidate_bank=True,
        scenario_returned_policy_feasibility_checked=True,scenario_optimizer_trajectory_not_bitwise_regenerated=True,
        scenario_method_not_exact_global_oracle=True,numerical_float64_not_formal_directed_rounding=True,
        not_joint95percent_over_all24runs=True,additional_environment_queries=0,
        frozen_source_sha256=result['source_sha256'],manifest_entries=len(manifest),maximum_absolute_errors=maxima,
        stops=stops,final_groups=result['final_groups'],elapsed_seconds=time.perf_counter()-started,
        limitations=['The deterministic interval/normalization/critical helper is shared, separately reviewed and tested; its replay is not a second independently implemented interval algorithm.',
                     'Scenario/nominal optimizer trajectories were not regenerated. Scenario feasibility, all candidate policies and full continuous certificates were checked.',
                     'Only one affine transition parameter is unknown and one row is observed. This is a known structured model class, not unrestricted unknown transitions.',
                     'Every method receives the selected method acquired prefix; independent first-stopping-time comparisons were not made.',
                     'Non-asymptotic model confidence, guarded numerical enclosures, and exact numerical optima are distinct. No formal directed-rounding proof or global scenario optimizer claim.'])
    (HERE/'audit_varying_q_learning.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k not in ['stops','limitations']},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
