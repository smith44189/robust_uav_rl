"""Independent reconstruction and original-game evaluation of Stage7 mixtures."""
from __future__ import annotations
import sys
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parent
STAGE5=HERE.parent/'stage5_exact_query_game'
STAGE6=HERE.parent/'stage6_policy_mechanism'
sys.path.insert(0,str(STAGE5))
import game
import verify_game as reference
import argparse
from datetime import datetime,timezone
from itertools import product
import json
import time
import numpy as np
from scipy import sparse

TOL=1e-7
TRIGGERS=list(product((0,1),repeat=4))


def restrictions(g,bits):
    rows=[];cols=[];values=[];row=0
    for info in g.defender_infos:
        if info['phase']!='query' or 1 not in info['actions']:continue
        remaining=g.spec.query_budget-sum(item[1] for item in info['history'])
        if remaining==0:probability=0
        elif info['t']==2:probability=1
        else:probability=bits[2*info['t']+info['current_y']]
        rows.extend([row,row]);cols.extend([info['actions'][1],info['parent_sequence']]);values.extend([1.,-float(probability)]);row+=1
    return sparse.coo_matrix((values,(rows,cols)),shape=(row,g.A.shape[0])).tocsr()


def load_arrays(folder,record):
    path=(folder/record['policy_file']).resolve()
    if not path.is_relative_to(folder.resolve()):raise AssertionError('Policy escaped its case directory')
    with np.load(path,allow_pickle=False) as saved:return {k:saved[k].copy() for k in saved.files}


def inclusion_witnesses(g,parent_folder,parent,audit):
    """Construct actual feasible class members from existing reference plans."""
    r=parent['references']['private_fixed_mixture']
    if 'source' in r:
        path=Path(r['source']);audit.check(reference.sha(path)==r['source_sha256'],'Private fixed-mixture original artifact hash')
        source=reference.read(path);arrays=load_arrays(path.parent,source)
    else:arrays=load_arrays(parent_folder,r)
    # Schedule t0 => f0=(1,1); t1 => f0=(0,0),f1=(1,1);
    # schedule t2 => all nonfinal bits0. Irrelevant off-path bits may differ.
    type_ids=[15,3,0];schedule_embeddings=[]
    for k,type_id in enumerate(type_ids):
        vector=arrays['weighted_blocks'][k];weight=arrays['lambdas'][k]
        audit.close(g.E@vector,g.e*weight,'Fixed-schedule branch weighted flow')
        audit.close(restrictions(g,TRIGGERS[type_id])@vector,np.zeros(restrictions(g,TRIGGERS[type_id]).shape[0]),'Fixed-schedule branch embeds into a trigger type')
        schedule_embeddings.append(dict(schedule=[k],type_id=type_id,weight=float(weight)))
    audit.close(arrays['weighted_blocks'].sum(axis=0),arrays['aggregate_defender_realization'],'Embedding preserves entire fixed-mixture realization')
    for rule,type_id in [('alarm',5),('late_alarm',1),('alarm_stop_certified',5)]:
        arrays_rule=load_arrays(parent_folder,parent['rules'][rule]['optimal_control']);vector=arrays_rule['defender_realization']
        constraint=restrictions(g,TRIGGERS[type_id])
        audit.close(g.E@vector,g.e,'Simple-query optimized control keeps full-game flow')
        audit.close(constraint@vector,np.zeros(constraint.shape[0]),'Stage6 query rule embeds into a single trigger type')
    return dict(private_fixed_schedule_embedding=schedule_embeddings,alarm_type=5,late_alarm_type=1,
        note='All controls are preserved; only zero-reach query choices can differ. No memoryless restriction was imposed on control.')


def verify_case(folder,parent_folder,audit):
    row=reference.read(folder/'result.json');parent=reference.read(parent_folder/'result.json')
    audit.check(row['status']=='completed','Only completed mixtures receive numerical certificates')
    audit.check(row['spec']==parent['spec'],'Original Stage6 physical game unchanged')
    audit.check(Path(row['source_reference_path']).resolve()==(parent_folder/'result.json').resolve(),'Correct Stage6 reference path')
    audit.check(row['source_reference_sha256']==reference.sha(parent_folder/'result.json'),'Stage6 reference hash unchanged')
    spec=game.GameSpec(**row['spec']);g=game.build_game(spec)
    audit.check(spec.horizon==3 and spec.query_budget==1 and spec.attack_budget==1 and spec.initial_support is None,'Declared H3 C1 B1 full game')
    construction=reference.audit_construction(g,audit)
    arrays=load_arrays(folder,row);weighted=arrays['weighted_blocks'];lambdas=arrays['lambdas'];aggregate=arrays['aggregate_defender_realization']
    nd,na=g.A.shape;nt=len(TRIGGERS)
    audit.check(weighted.shape==(nt,nd) and lambdas.shape==(nt,),'All sixteen weighted strategy blocks')
    audit.close(max(0.,-float(min(weighted.min(),lambdas.min()))),0.,'Weighted strategy and latent probability nonnegativity')
    audit.close(lambdas.sum(),1.,'Latent type probability simplex')
    audit.close(weighted.sum(axis=0),aggregate,'Aggregate original realization')
    audit.close(lambdas,row['mixture_weights'],'Saved latent type probabilities')
    metadata=row['metadata']
    audit.check(metadata['bit_order']==[[0,0],[0,1],[1,0],[1,1]] and metadata['triggers']==[list(bits) for bits in TRIGGERS],'Recorded type encoding exactly enumerates all binary maps')
    audit.check(metadata['type_count']==16 and metadata['original_defender_sequences']==nd and metadata['original_attacker_sequences']==na,'Original attacker and defender dimensions')
    flow_blocks=[];lambda_columns=[];offset=0
    for k,bits in enumerate(TRIGGERS):
        constraint=restrictions(g,bits)
        audit.close(g.E@weighted[k],g.e*lambdas[k],'Independent per-type weighted flow')
        audit.close(constraint@weighted[k],np.zeros(constraint.shape[0]),'Independent per-type current-observation query restriction')
        flow=sparse.vstack([g.E,constraint],format='csr');flow_blocks.append(flow)
        lambda_columns.append(sparse.csr_matrix(np.r_[-g.e,np.zeros(constraint.shape[0])][:,None]))
        declared=metadata['blocks'][k]
        expected=dict(type_id=k,bits=list(bits),sequence_start=k*nd,sequence_stop=(k+1)*nd,lambda_index=nt*nd+k,
            constraint_start=offset,constraint_stop=offset+flow.shape[0],trigger_constraint_count=constraint.shape[0])
        audit.check(declared==expected,'Expanded block offsets and query row counts')
        offset+=flow.shape[0]
    E=sparse.vstack([sparse.hstack([sparse.block_diag(flow_blocks),sparse.block_diag(lambda_columns)]),
        sparse.csr_matrix(np.r_[np.zeros(nt*nd),np.ones(nt)][None,:])],format='csr')
    e=np.zeros(E.shape[0]);e[-1]=1.
    A=sparse.vstack([g.A]*nt+[sparse.csr_matrix((nt,na))],format='csr')
    vector=np.r_[weighted.reshape(-1),lambdas]
    audit.close(vector,arrays['expanded_defender_realization'],'Expanded ordering includes separate type weights')
    audit.check(metadata['expanded_defender_variables']==A.shape[0] and metadata['expanded_defender_constraints']==E.shape[0],'Expanded LP dimensions independently reconstructed')
    audit.check(metadata['expanded_A_nonzeros']==A.nnz and metadata['expanded_E_nonzeros']==E.nnz,'Independent expanded matrix sparsity')
    attacker=arrays['attacker_realization'];v=arrays['primal_attacker_flow_potentials'];w=arrays['dual_defender_flow_potentials']
    audit.check(attacker.shape==(na,) and v.shape==(g.F.shape[0],) and w.shape==(E.shape[0],),'One original attacker, no latent-type-specific responses')
    audit.close(E@vector,e,'Independent primal weighted flow')
    audit.close(g.F@attacker,g.f,'Independent shared attacker flow')
    audit.close(max(0.,-float(attacker.min())),0.,'Shared attacker nonnegativity')
    audit.close(float(np.max(A.T@vector-g.F.T@v,initial=0.)),0.,'Independent primal inequality violation')
    audit.close(float(np.max(E.T@w-A@attacker,initial=0.)),0.,'Independent dual inequality violation')
    upper=float(g.f@v);lower=float(e@w);paired=float(vector@(A@attacker))
    audit.close(upper,lower,'Independent trigger-class saddle gap')
    audit.close(row['value'],upper,'Saved trigger-class optimum')
    audit.close(row['value_lower'],lower,'Saved trigger-class lower certificate')
    audit.close(paired,upper,'Expanded saddle payoff')
    audit.close(float(aggregate@(g.A@attacker)),paired,'Original-game payoff preserves private-mixture aggregate')
    audit.close(g.E@aggregate,g.e,'Aggregate original-game feasibility')
    behavior=reference.behavior_from_plan(g,aggregate,audit)
    br,stats=reference.recursive_best_response(spec,behavior)
    audit.close(br,upper,'Matrix-free original-game full-state attacker best response')
    audit.close(stats['expected_queries_under_chosen_worst_response'],1.,'Every latent trigger spends its one query by the final stage')
    saved_br=arrays['independent_br_attacker_realization']
    audit.close(g.F@saved_br,g.f,'Producer aggregate BR feasibility')
    audit.close(float(aggregate@(g.A@saved_br)),br,'Producer aggregate BR is independently optimal')
    audit.close(row['independent_br_value'],br,'Reported aggregate BR value')
    inclusion=inclusion_witnesses(g,parent_folder,parent,audit)
    full=parent['references']['full_history_optimal']['value'];fixed=parent['references']['private_fixed_mixture']['value']
    rule_values={rule:{name:item['value'] for name,item in controls.items()} for rule,controls in parent['rules'].items()}
    audit.check(row['references']['all_stage6_rule_values']==rule_values,'All Stage6 rule references preserved')
    audit.close(row['references']['full_history_optimal'],full,'Full-game reference preserved')
    audit.close(row['references']['private_fixed_mixture'],fixed,'Private fixed-mixture reference preserved')
    audit.check(full<=upper+TOL and upper<=min([fixed]+[r['optimal_control'] for r in rule_values.values()])+TOL,'All declared policy-class containment value bounds')
    audit.close(row['excess_over_full'],upper-full,'Reported restricted-class excess')
    audit.close(row['relative_excess_over_full'],(upper-full)/full,'Reported relative restricted-class excess')
    audit.check(row['equal_full_within_tolerance']==(abs(upper-full)<=TOL),'Equality classification uses frozen tolerance')
    # Independently derived global separation inequalities must also hold at
    # each optimized aggregate. They do not certify a game-value gap.
    infos={info['key']:info for info in g.defender_infos};witnesses=[]
    for y1 in (0,1):
        r={};q={}
        for y0 in (0,1):
            r[y0]=float(aggregate[infos[('control',0,(),y0,0,None)]['actions'][0]])
            q[y0]=float(aggregate[infos[('query',1,((y0,0,None,0),),y1)]['actions'][1]])
        lefts=[q[1]-q[0]+r[0],q[0]-q[1]+r[1]]
        audit.check(max(lefts)<=1.+TOL,'Optimized aggregate obeys independent structural separating inequalities')
        witnesses.append(dict(current_y1=y1,R0=r[0],R1=r[1],Q0=q[0],Q1=q[1],inequality_left_sides=lefts))
    audit.check(row['worker_seconds']<=180.+TOL,'Completed scientific computation stayed inside case limit')
    return dict(case_id=row['case_id'],spec=row['spec'],construction=construction,value=upper,lower=lower,
        full_history_optimum=full,private_fixed_mixture=fixed,excess_over_full=upper-full,equal_full=abs(upper-full)<=TOL,
        independent_best_response=br,recursive_stats=stats,containment_witnesses=inclusion,structural_inequality_checks=witnesses,
        interpretation='Type-conditioned control retains full history. Aggregate behavior can depend on observable history through type posteriors. Equality here is not general representational equivalence.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=HERE/'run_01')
    parser.add_argument('--output',type=Path,default=HERE/'verify_trigger_audit_results.json')
    args=parser.parse_args();run=args.run.resolve();output=args.output.resolve()
    if output.exists():raise FileExistsError(output)
    audit=reference.Audit();started=time.perf_counter()
    state=reference.read(run/'status.json')
    audit.check(state['status'] in {'completed','completed_with_censoring','completed_with_failures'},'All bounded case attempts finalized')
    before={str(p):reference.sha(p) for folder in [run,STAGE6/'run_01'] for p in folder.rglob('*') if p.is_file()}
    sources=reference.read(run/'source_manifest.json')
    for path,digest in sources.items():
        audit.check(reference.sha(Path(path))==digest,'Frozen producer and original references unchanged')
        before[path]=digest
    audit.check(reference.sha(run/'protocol.json')==reference.sha(HERE/'protocol.json'),'Copied protocol matches frozen declaration')
    files=reference.check_manifest(run,'artifact_manifest.json',audit)
    parent_files=reference.check_manifest(STAGE6/'run_01','manifest.json',audit)
    previous=reference.read(STAGE6/'verify_mechanism_results.json')
    audit.check(previous['status']=='passed' and previous['verifier_sha256']==reference.sha(STAGE6/'verify_mechanism.py'),'Stage6 reference audit remains frozen')
    stage5=reference.read(STAGE5/'verify_game_results.json')
    audit.check(stage5['status']=='passed' and stage5['verifier_sha256']==reference.sha(STAGE5/'verify_game.py'),'Frozen independent best-response and tree audit code')
    structural=reference.read(HERE/'structural_checks_results.json')
    audit.check(structural['status']=='passed' and structural['verifier_sha256']==reference.sha(HERE/'structural_checks.py'),'Structural certificate reproducible source hash')
    parent_rows=reference.read(STAGE6/'run_01'/'results.json');selected={r['case_id']:r for r in parent_rows if r['spec']['query_budget']==1}
    alarm_equal={name for name,r in selected.items() if abs(r['rules']['alarm']['optimal_control']['value']-r['references']['full_history_optimal']['value'])<=TOL}
    fixed_equal={name for name,r in selected.items() if abs(r['references']['private_fixed_mixture']['value']-r['references']['full_history_optimal']['value'])<=TOL}
    prior_implications=dict(alarm_optimal_equals_full=sorted(alarm_equal),private_fixed_mixture_equals_full=sorted(fixed_equal),
        intersection=sorted(alarm_equal&fixed_equal),union=sorted(alarm_equal|fixed_equal),
        not_already_value_matched_by_these_two_subclasses=sorted(set(selected)-(alarm_equal|fixed_equal)),
        source='Already verified Stage6 values, with the same absolute1e-7 tolerance. Both subclasses embed into the declared trigger mixture, so their matched values already bracket the larger class. These are not thirteen independent discoveries from Stage7.')
    rows=reference.read(run/'results.json')
    audit.check(len(rows)==len(selected)==13 and {r['case_id'] for r in rows}==set(selected),'All and only thirteen pre-existing B1 cases attempted')
    audit.check(sum(r['split']=='existing' for r in selected.values())==4 and sum(r['split']=='new_parameters' for r in selected.values())==9,'Four old plus nine already-created neighboring cases; no new grid')
    certificates=[];censored=[];failed=[]
    for row in rows:
        folder=run/'cases'/row['case_id'];audit.check(reference.read(folder/'result.json')==row,'Main index equals finalized case record')
        original=selected[row['case_id']]
        if row['status']=='completed':
            audit.check(row['spec']==original['spec'],'Completed case parameter selection unchanged')
            certificates.append(verify_case(folder,STAGE6/'run_01'/'cases'/row['case_id'],audit))
        else:
            audit.check(row['status'] in {'censored','failed'} and row.get('partial_solution_used_as_value') is False,'Partial result explicitly excluded from value inference')
            audit.check('value' not in row and bool(row.get('reason')),'No numerical value inferred for unfinished case')
            (censored if row['status']=='censored' else failed).append(row)
        print(json.dumps(dict(verified_case=row['case_id'],status=row['status'])),flush=True)
    expected_counts=dict(completed=len(certificates),censored=len(censored),failed=len(failed))
    audit.check(state['counts']==expected_counts,'Final run counts include all attempts')
    for path,digest in before.items():audit.check(reference.sha(Path(path))==digest,'Independent verification leaves original files unchanged')
    report=dict(status='passed' if not failed else 'passed_for_available_evidence_with_producer_failures',
        created_utc=datetime.now(timezone.utc).isoformat(),absolute_tolerance=TOL,checks=audit.count,
        maximum_observed_numerical_difference=max(audit.maximum.values(),default=0.),maximum_errors_by_check=audit.maximum,
        elapsed_seconds=time.perf_counter()-started,run_status=state,counts=expected_counts,artifact_files=files,parent_artifact_files=parent_files,
        completed_case_certificates=certificates,censored_cases=censored,failed_cases=failed,
        completed_cases_equal_to_full=sum(row['equal_full'] for row in certificates),
        deductions_from_existing_stage6_subclasses=prior_implications,
        structural_certificate_sha256=reference.sha(HERE/'structural_checks_results.json'),
        frozen_source_hashes=sources,verifier_sha256=reference.sha(Path(__file__)),
        scope='Original full-history stochastic game, independently rebuilt sixteen-trigger convex-hull constraints, shared uninformed attacker, full-history type-conditioned controls. No producer mixture-construction function called.',
        interpretation='Representational strictness is separately certified; neither equality nor a gap on this finite cost grid proves a general minimal sufficient statistic or learning necessity.',
        query_usage_caveat='Expected counts are conditional on the verifier-selected maximizing attacker; tied maximizing responses can differ.')
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(dict(status=report['status'],checks=audit.count,counts=expected_counts,equal_full=report['completed_cases_equal_to_full'],maximum_error=report['maximum_observed_numerical_difference'],output=str(output)),ensure_ascii=False))


if __name__=='__main__':main()
