"""Independent Stage6 rule, information-use and finite-game certificate audit.

The frozen Stage5 verifier supplies physical-tree enumeration and recursive
attacker best responses. No Stage6 policy producer is used for reconstruction.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parent
STAGE5=HERE.parent/'stage5_exact_query_game'
sys.path.insert(0,str(STAGE5))
import game
import verify_game as reference
import argparse
from datetime import datetime,timezone
from functools import lru_cache
from itertools import combinations,product
import hashlib
import json
import time
import numpy as np
from scipy import sparse

TOL=1e-7
RULES=('alarm','late_alarm','alarm_stop_certified')
CONTROLS=('optimal_control','simple_certificate_control','simple_drop_certificate')
read=reference.read
sha=reference.sha
Audit=reference.Audit


def certified(spec,history):
    # Only a past actually queried exact answer can certify a consumed flip.
    return sum(1 for y,q,answer,u in history if q and answer!=y)>=spec.attack_budget


def query_action(spec,info,rule):
    remaining=spec.query_budget-sum(row[1] for row in info['history'])
    if remaining==0:return 0
    if rule=='alarm_stop_certified' and certified(spec,info['history']):return 0
    if remaining>=spec.horizon-info['t']:return 1
    if rule=='late_alarm' and info['t']==0:return 0
    return int(info['current_y']==1)


def control_action(spec,info,use_certificate):
    if info['query_action']:return int(info['query_result'])
    if use_certificate and certified(spec,info['history']):return int(info['current_y'])
    return 0


def query_equalities(g,rule):
    rr=[];cc=[];vv=[];row=0
    for info in g.defender_infos:
        if info['phase']!='query' or 1 not in info['actions']:continue
        action=query_action(g.spec,info,rule)
        rr.extend([row,row]);cc.extend([info['actions'][1],info['parent_sequence']]);vv.extend([1.,-float(action)]);row+=1
    return sparse.coo_matrix((vv,(rr,cc)),shape=(row,g.A.shape[0])).tocsr(),np.zeros(row)


def explicit_realization(g,rule,use_certificate):
    """Construct from own sequence ancestry, independently of infoset order."""
    actions={}
    for info in g.defender_infos:
        action=query_action(g.spec,info,rule) if info['phase']=='query' else control_action(g.spec,info,use_certificate)
        if action not in info['actions']:raise AssertionError('Independent rule chose an illegal action')
        actions[info['id']]=action
    @lru_cache(None)
    def realization(sequence):
        if sequence==0:return 1.
        item=g.defender_sequences[sequence]
        return realization(item['parent_sequence'])*float(item['action']==actions[item['info_id']])
    return np.array([realization(s) for s in range(len(g.defender_sequences))])


def load_policy(folder,record):
    path=(folder/record['policy_file']).resolve()
    if not path.is_relative_to(folder.resolve()):raise AssertionError('Policy path outside its case directory')
    with np.load(path,allow_pickle=False) as contents:
        return dict(record,**{key:contents[key].copy() for key in contents.files})


def verify_information(g,audit):
    construction=reference.audit_construction(g,audit)
    support_cache={}
    counts=dict(queried_certificate_infos=0,uncertified_infos=0)
    for info in g.defender_infos:
        key=(info['history'],info['current_y'])
        if key not in support_cache:
            support_cache[key]=reference.support_reference(g.spec,*key)
        support=support_cache[key]
        audit.check(bool(support),'Every generated information history has feasible hidden states')
        certificate=certified(g.spec,info['history'])
        if certificate:
            audit.check(all(c==0 and x==info['current_y'] for x,c in support),'Past queried discrepancy certifies future cheap sensor correctness')
            counts['queried_certificate_infos']+=1
        else:counts['uncertified_infos']+=1
        # Query decisions are reconstructed once and kept identical across the
        # two control ablations. Stop-certified still uses its query certificate.
        if info['phase']=='query':
            for rule in RULES:
                q=query_action(g.spec,info,rule)
                audit.check(q in info['actions'],'Hard query budget respected at every information set')
            if g.spec.query_budget==1:
                audit.check(query_action(g.spec,info,'alarm')==query_action(g.spec,info,'alarm_stop_certified'),'B1 certificate cannot change subsequent query allocation')
    return dict(construction=construction,certificate_information_audit=counts)


def mixture_certificate(g,result,audit):
    """Convex hull of private schedules, independently rebuilt from blocks."""
    schedules=list(combinations(range(g.spec.horizon),g.spec.query_budget));ns=len(schedules);nd,na=g.A.shape
    blocks=np.asarray(result['weighted_blocks']);lambdas=np.asarray(result['lambdas'])
    aggregate=np.asarray(result['aggregate_defender_realization'])
    audit.check(blocks.shape==(ns,nd) and lambdas.shape==(ns,),'Private-mixture dimensions')
    audit.check(min(blocks.min(),lambdas.min())>=-TOL,'Private-mixture nonnegative weights/blocks')
    audit.close(lambdas.sum(),1.,'Private-mixture weights sum to one')
    audit.close(blocks.sum(axis=0),aggregate,'Private-mixture aggregate realization')
    matrices=[];columns=[]
    for i,schedule in enumerate(schedules):
        constraint,rhs=reference.query_constraints(g,'fixed',schedule)
        audit.close(g.E@blocks[i],g.e*lambdas[i],'Private-mixture weighted flow')
        audit.close(constraint@blocks[i],rhs,'Private-mixture schedule restrictions')
        matrices.append(sparse.vstack([g.E,constraint],format='csr'))
        columns.append(sparse.csr_matrix(np.r_[-g.e,np.zeros(constraint.shape[0])][:,None]))
    E=sparse.vstack([sparse.hstack([sparse.block_diag(matrices),sparse.block_diag(columns)]),
        sparse.csr_matrix(np.r_[np.zeros(ns*nd),np.ones(ns)][None,:])],format='csr')
    e=np.zeros(E.shape[0]);e[-1]=1.
    A=sparse.vstack([g.A]*ns+[sparse.csr_matrix((ns,na))],format='csr')
    vector=np.r_[blocks.reshape(-1),lambdas]
    audit.close(vector,result['expanded_defender_realization'],'Expanded mixture ordering')
    attacker=result['attacker_realization'];v=result['primal_attacker_flow_potentials'];w=result['dual_defender_flow_potentials']
    audit.close(E@vector,e,'Independent mixture primal flow')
    audit.close(g.F@attacker,g.f,'Shared original attacker flow')
    audit.check(attacker.min()>=-TOL,'Mixture attacker realization nonnegative')
    audit.close(max(0.,float(np.max(A.T@vector-g.F.T@v))),0.,'Independent mixture primal inequality')
    audit.close(max(0.,float(np.max(E.T@w-A@attacker))),0.,'Independent mixture dual inequality')
    upper=float(g.f@v);lower=float(e@w)
    audit.close(upper,lower,'Independent mixture saddle gap')
    audit.close(result['value'],upper,'Saved private-mixture value')
    audit.close(float(aggregate@(g.A@attacker)),upper,'Original-game aggregate payoff')
    audit.close(g.E@aggregate,g.e,'Original-game aggregate flow')
    behavior=reference.behavior_from_plan(g,aggregate,audit)
    value,stats=reference.recursive_best_response(g.spec,behavior)
    audit.close(value,upper,'Private-mixture independent recursive best response')
    return dict(independent_best_response=value,recursive_stats=stats,mixture_weights=lambdas.tolist())


def expected_specifications():
    expected=[]
    for p,task,b in product([.1,.25],['uniform','delayed'],[1,2]):
        expected.append(dict(horizon=3,p=p,weights=[1.]*3 if task=='uniform' else [.2,.2,1.],attack_budget=1,query_budget=b,control_cost=.05,initial_support=None,initial_observation=None))
    for p,w in product([.05,.15,.35],[.1,.2,.5]):
        expected.append(dict(horizon=3,p=p,weights=[w,w,1.],attack_budget=1,query_budget=1,control_cost=.05,initial_support=None,initial_observation=None))
    return expected


def frozen_reference_checks(audit):
    prior=read(STAGE5/'verify_game_results.json')
    audit.check(prior['status']=='passed' and sha(STAGE5/'verify_game.py')==prior['verifier_sha256'],'Independent Stage5 evaluator remains frozen and verified')
    for filename,digest in prior['primary']['source_hashes'].items():
        audit.check(sha(STAGE5/filename)==digest,'Original Stage5 scientific source unchanged')
    primary_files=reference.check_manifest(STAGE5/'run_02','manifest.json',audit)
    mixture_files=reference.check_manifest(STAGE5/'mixed_schedule_run_01','artifact_manifest.json',audit)
    return dict(verifier_sha256=sha(STAGE5/'verify_game.py'),prior_report_sha256=sha(STAGE5/'verify_game_results.json'),game_sha256=sha(STAGE5/'game.py'),
        stage5_primary_artifacts=primary_files,stage5_mixture_artifacts=mixture_files)


def verify_case(folder,audit):
    row=read(folder/'result.json');spec=game.GameSpec(**row['spec']);g=game.build_game(spec)
    audit.check(row['status']=='completed','Stage6 case is completed')
    construction=verify_information(g,audit);references=row['references'];reference_checks={}
    if row['split']=='existing':
        main_path=STAGE5/'run_02'/'cases'/row['case_id']/'result.json'
        mixed_path=STAGE5/'mixed_schedule_run_01'/'cases'/row['case_id']/'result.json'
        original=read(main_path);mixed=read(mixed_path)
        audit.check(original['spec']==mixed['spec']==row['spec'],'Stage6 existing case retains original model')
        for name,path,expected_value in [('full_history_optimal',main_path,original['methods']['full_history_optimal']['value']),
            ('private_fixed_mixture',mixed_path,mixed['value'])]:
            saved=references[name]
            audit.check(Path(saved['source']).resolve()==path.resolve(),'Existing reference uses the declared original file')
            audit.check(saved['source_sha256']==sha(path),'Existing reference hash')
            audit.close(saved['value'],expected_value,'Existing reference value unchanged')
            reference_checks[name]=dict(value=expected_value,source_sha256=sha(path),previously_verified=True)
        audit.close(references['best_fixed_schedule']['value'],original['methods']['best_fixed_schedule']['value'],'Original deterministic schedule reference')
    else:
        audit.check(row['split']=='new_parameters','Case split is declared')
        reference_checks['full_history_optimal']=reference.certificate(g,load_policy(folder,references['full_history_optimal']),audit)
        reference_checks['private_fixed_mixture']=mixture_certificate(g,load_policy(folder,references['private_fixed_mixture']),audit)
    full=references['full_history_optimal']['value'];mix=references['private_fixed_mixture']['value']
    audit.check(full<=mix+TOL,'Full policy class dominates private fixed-schedule mixture')
    audit.check(set(row['rules'])==set(RULES),'Exactly the three frozen query rules')
    methods={};plans={}
    for rule in RULES:
        records=row['rules'][rule]
        audit.check(set(records)==set(CONTROLS),'Exactly the three declared control comparisons')
        equality=query_equalities(g,rule)
        optimal=load_policy(folder,records['optimal_control'])
        methods[rule]={'optimal_control':reference.certificate(g,optimal,audit,equality)}
        audit.check(optimal['value']>=full-TOL,'Fixed-query optimum no better than full optimum')
        for control,use_certificate in [('simple_certificate_control',True),('simple_drop_certificate',False)]:
            result=load_policy(folder,records[control]);expected=explicit_realization(g,rule,use_certificate)
            audit.check(np.array_equal(result['defender_realization'],expected),'Explicit entire realization vector exactly matches independent causal rule')
            audit.close(equality[0]@result['defender_realization'],equality[1],'Explicit controller retains its declared query module')
            cert,behavior=reference.fixed_policy_certificate(g,result,audit)
            methods[rule][control]=cert;plans[(rule,control)]=expected
            audit.check(result['value']>=optimal['value']-TOL,'Reoptimized full-history control dominates explicit control under same queries')
        for control in CONTROLS:
            record=records[control]
            audit.close(record['excess_over_full_optimum'],record['value']-full,'Reported full-optimum excess')
            stats=methods[rule][control]['recursive_stats']
            expected_queries=stats['expected_queries_under_chosen_worst_response']
            expected_attacks=stats['expected_attacks_under_chosen_worst_response']
            audit.check(-TOL<=expected_queries<=spec.query_budget+TOL and -TOL<=expected_attacks<=spec.attack_budget+TOL,'Expected query/attack counts respect hard bounds')
            if rule!='alarm_stop_certified' or spec.query_budget==1:
                audit.close(expected_queries,float(spec.query_budget),'Non-stopping alarm rules spend exactly B queries')
    if spec.query_budget==1:
        alarm=query_equalities(g,'alarm');stop=query_equalities(g,'alarm_stop_certified')
        audit.close(alarm[0],stop[0],'B1 alarm and stop query constraints identical',0.)
        for control in CONTROLS:
            audit.close(row['rules']['alarm'][control]['value'],row['rules']['alarm_stop_certified'][control]['value'],'B1 alarm and stop policy values coincide')
        for control in CONTROLS[1:]:
            audit.check(np.array_equal(plans[('alarm',control)],plans[('alarm_stop_certified',control)]),'B1 explicit alarm and stop are the same whole policy')
        audit.check(row['rules']['alarm_stop_certified']['optimal_control'].get('reused_identical_query_rule')=='alarm','Identical LP reuse transparently recorded')
    else:
        fixed=reference.query_constraints(g,'fixed',(1,2));late=query_equalities(g,'late_alarm')
        # The two formulations may assign arbitrary different q choices only on
        # impossible own-reach histories. Verify the saved reachable policy and
        # its minimax value against the separately optimized fixed schedule.
        late_plan=load_policy(folder,row['rules']['late_alarm']['optimal_control'])['defender_realization']
        audit.close(fixed[0]@late_plan,fixed[1],'B2 late alarm is fixed schedule [1,2] on every own-reachable history')
        primary=read(STAGE5/'run_02'/'cases'/row['case_id']/'result.json')
        fixed_record=[x for x in primary['fixed_schedules'] if x['fixed_schedule']==[1,2]]
        audit.check(len(fixed_record)==1,'Original [1,2] reference exists')
        audit.close(row['rules']['late_alarm']['optimal_control']['value'],fixed_record[0]['value'],'B2 late-alarm optimized value equals fixed [1,2]')
    values={rule:{name:rec['value'] for name,rec in controls.items()} for rule,controls in row['rules'].items()}
    gap=mix-full
    recovery={rule:((mix-values[rule]['simple_certificate_control'])/gap if gap>TOL else None) for rule in RULES}
    return dict(case_id=row['case_id'],split=row['split'],spec=row['spec'],information=construction,
        reference_checks=reference_checks,full_history_optimum=full,private_fixed_mixture=mix,
        methods=methods,values=values,simple_certificate_fraction_of_mixture_gap_closed=recovery,
        diagnostic_caveat='Within-case posthoc mechanism decomposition; a negative recovered fraction is retained, and a zero reference gap has no defined recovery fraction.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=HERE/'run_01')
    parser.add_argument('--output',type=Path,default=HERE/'verify_mechanism_results.json')
    args=parser.parse_args();run=args.run.resolve();out=args.output.resolve()
    if out.exists():raise FileExistsError(out)
    audit=Audit();started=time.perf_counter();status=read(run/'status.json')
    audit.check(status['status']=='completed' and status['cases']==17,'All 17 frozen cases completed before final verification')
    before={str(p.resolve()):sha(p) for folder in [run,STAGE5/'run_02',STAGE5/'mixed_schedule_run_01'] for p in folder.rglob('*') if p.is_file()}
    sources=read(run/'source_manifest.json')
    for filename,digest in sources.items():
        path=Path(filename);audit.check(sha(path)==digest,'Stage6 producer and Stage5 dependencies frozen')
        before[str(path.resolve())]=digest
    audit.check(sha(run/'protocol.json')==sha(HERE/'protocol.json'),'Copied Stage6 protocol unchanged')
    manifest_count=reference.check_manifest(run,'manifest.json',audit)
    frozen=frozen_reference_checks(audit)
    before[str((STAGE5/'verify_game.py').resolve())]=sha(STAGE5/'verify_game.py')
    rows=read(run/'results.json');expected=expected_specifications()
    audit.check(len(rows)==len(expected)==17,'Exactly 17 main and neighboring cases')
    normalized=lambda obj:json.dumps(obj,sort_keys=True)
    audit.check(sorted(map(normalized,[r['spec'] for r in rows]))==sorted(map(normalized,expected)),'Grid matches independent frozen parameter enumeration')
    audit.check(len({r['case_id'] for r in rows})==17,'No duplicated case identifiers')
    cases=[]
    for row in rows:
        folder=run/'cases'/row['case_id'];audit.check(read(folder/'result.json')==row,'Combined index equals immutable case record')
        cases.append(verify_case(folder,audit))
        print(json.dumps(dict(verified_case=row['case_id'])),flush=True)
    audit.check(sum(c['split']=='existing' for c in cases)==8 and sum(c['split']=='new_parameters' for c in cases)==9,'Eight prior cases and nine new parameter cases')
    for path,digest in before.items():audit.check(sha(Path(path))==digest,'Audit leaves all original sources and artifacts unchanged')
    report=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),absolute_tolerance=TOL,
        checks=audit.count,maximum_observed_numerical_difference=max(audit.maximum.values(),default=0.),maximum_errors_by_check=audit.maximum,
        elapsed_seconds=time.perf_counter()-started,manifest_files=manifest_count,frozen_stage5_reference=frozen,
        stage6_source_hashes=sources,cases=cases,verifier_sha256=sha(Path(__file__)),
        numerical_scope='Finite stochastic expectations and floating-point LP certificates, no sampling or rational-arithmetic claim for main-grid optima.',
        independent_scope='Full physical-tree/flow/payoff reconstruction; deterministic policies and query constraints independently reconstructed; fixed-policy recursive attacker best responses use no LP payoff matrix.',
        causal_scope='B1 permits no future query allocation after its only trusted result. Certificate use can affect subsequent control. Drop-certificate changes the explicit control rule only; stop-certified query logic is retained.',
        query_usage_caveat='Expected query counts are conditional on the verifier-selected loss-maximizing attack response; tied responses can yield different counts.',
        theory_extension_scope='Separate one-coin analytical extension is not part of this 17-case main-grid verification.')
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status='passed',checks=audit.count,maximum_error=report['maximum_observed_numerical_difference'],elapsed_seconds=report['elapsed_seconds'],output=str(out)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
