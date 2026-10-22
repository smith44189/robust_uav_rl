"""Independent construction, information, strategy and LP certificate audit.

The recursive best response below does not use payoff/flow matrices or the
runner's policy evaluator. H=1 also has a separately enumerated normal form.
Absolute numerical tolerance was fixed at 1e-7 before seeing grid results.
"""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from itertools import product, combinations
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
import game

HERE=Path(__file__).resolve().parent
TOL=1e-7


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Audit:
    def __init__(self):
        self.count=0;self.maximum={}

    def check(self,condition,label):
        self.count+=1
        if not bool(condition):raise AssertionError(label)

    def close(self,actual,expected,label,tolerance=TOL):
        if sparse.issparse(actual) or sparse.issparse(expected):
            delta=(sparse.csr_matrix(actual)-sparse.csr_matrix(expected)).data
        else:
            a,b=np.asarray(actual),np.asarray(expected)
            self.check(a.shape==b.shape,label+':shape')
            delta=a.astype(float)-b.astype(float)
        error=float(np.max(np.abs(delta),initial=0.))
        self.maximum[label]=max(self.maximum.get(label,0.),error)
        self.check(np.isfinite(error) and error<=tolerance,f'{label}: {error} > {tolerance}')


def flow_reference(infos,sequences,audit,label):
    rows=[0];cols=[0];data=[1.]
    audit.check(sequences[0]['id']==0 and sequences[0]['parent_sequence'] is None,label+':empty sequence')
    audit.check([i['id'] for i in infos]==list(range(len(infos))),label+':contiguous infos')
    seen={0}
    for info in infos:
        row=info['id']+1;parent=info['parent_sequence']
        rows.append(row);cols.append(parent);data.append(-1.)
        audit.check(parent<len(sequences),label+':valid parent')
        for action,child in info['actions'].items():
            audit.check(child not in seen,label+':unique child sequence');seen.add(child)
            sequence=sequences[child]
            audit.check(sequence['id']==child and sequence['info_id']==info['id'] and sequence['parent_sequence']==parent and sequence['action']==action,label+':sequence metadata')
            rows.append(row);cols.append(child);data.append(1.)
    audit.check(seen==set(range(len(sequences))),label+':all sequences accounted')
    matrix=sparse.coo_matrix((data,(rows,cols)),shape=(len(infos)+1,len(sequences))).tocsr()
    rhs=np.zeros(len(infos)+1);rhs[0]=1.
    return matrix,rhs


def audit_construction(g,audit):
    """Independently enumerate physical x/messages, rather than chance/flip nodes."""
    s=g.spec
    audit.check(getattr(s,'initial_support',None) is None,'Main game must start from known post-state 0')
    defender={info['key']:info for info in g.defender_infos}
    attacker={info['key']:info for info in g.attacker_infos}
    audit.check(len(defender)==len(g.defender_infos) and len(attacker)==len(g.attacker_infos),'No duplicate information keys')
    dcounts=Counter();acounts=Counter();rr=[];cc=[];vv=[];leaves=0;chance_nodes=0

    def visit(t,last_state,remaining_attack,remaining_query,history,hidden_history,dseq,aseq,chance,cost):
        nonlocal leaves,chance_nodes
        if t==s.horizon:
            leaves+=1
            if cost:rr.append(dseq);cc.append(aseq);vv.append(chance*cost)
            return
        chance_nodes+=1
        # Distribution over current state from the preceding controlled state.
        for current in (0,1):
            probability=s.p if current!=last_state else 1.-s.p
            if probability==0:continue
            attack_key=('attack',t,hidden_history,current)
            audit.check(attack_key in attacker,'Attacker complete causal information present')
            ai=attacker[attack_key];acounts[ai['id']]+=1
            audit.check(ai['parent_sequence']==aseq and ai['current_state']==current and ai['remaining_attack_budget']==remaining_attack and ai['remaining_queries']==remaining_query and ai['public_history']==history,'Attacker information and own perfect recall')
            audit.check(set(ai['actions'])==({0,1} if remaining_attack else {0}),'Hard attack budget legal actions')
            # Directly enumerate reported bit. A lie spends one attack unit.
            for reported in (0,1):
                lie=int(reported!=current)
                if lie>remaining_attack:continue
                attack_child=ai['actions'][lie]
                query_key=('query',t,history,reported)
                audit.check(query_key in defender,'Defender query key contains only observable history')
                qi=defender[query_key];dcounts[qi['id']]+=1
                audit.check(qi['parent_sequence']==dseq and qi['history']==history and qi['current_y']==reported and qi['remaining_queries']==remaining_query and qi['query_result'] is None and qi['query_action'] is None,'Query information/perfect recall')
                audit.check(set(qi['actions'])==({0,1} if remaining_query else {0}),'Hard query budget legal actions')
                for query in (0,1):
                    if query>remaining_query:continue
                    answer=current if query else None
                    control_key=('control',t,history,reported,query,answer)
                    audit.check(control_key in defender,'Control key reveals true state only after query')
                    ci=defender[control_key];dcounts[ci['id']]+=1
                    audit.check(ci['parent_sequence']==qi['actions'][query] and ci['history']==history and ci['query_action']==query and ci['query_result']==answer and ci['remaining_queries']==remaining_query-query,'Control information/perfect recall')
                    audit.check(set(ci['actions'])=={0,1},'Both controls retained after query')
                    for control in (0,1):
                        post=int(current!=control)
                        next_public=history+((reported,query,answer,control),)
                        next_hidden=hidden_history+((current,lie,reported,query,answer,control,post),)
                        visit(t+1,post,remaining_attack-lie,remaining_query-query,next_public,next_hidden,
                            ci['actions'][control],attack_child,chance*probability,cost+s.weights[t]*post+s.control_cost*control)
    visit(0,0,s.attack_budget,s.query_budget,(),(),0,0,1.,0.)
    for infos,counts,label in [(g.defender_infos,dcounts,'defender'),(g.attacker_infos,acounts,'attacker')]:
        audit.check(set(counts)==set(range(len(infos))),label+':all infos independently reached')
        for info in infos:audit.check(counts[info['id']]==info['node_count'],label+':hidden nodes correctly merged')
    expected=sparse.coo_matrix((vv,(rr,cc)),shape=g.A.shape).tocsr();expected.sum_duplicates();expected.eliminate_zeros()
    audit.close(g.A,expected,'Independent chance-weighted terminal payoff matrix')
    e,erhs=flow_reference(g.defender_infos,g.defender_sequences,audit,'defender')
    f,frhs=flow_reference(g.attacker_infos,g.attacker_sequences,audit,'attacker')
    audit.close(g.E,e,'Defender realization constraints',0.);audit.close(g.e,erhs,'Defender root flow',0.)
    audit.close(g.F,f,'Attacker realization constraints',0.);audit.close(g.f,frhs,'Attacker root flow',0.)
    audit.check(leaves==g.stats['terminal_nodes'] and chance_nodes==g.stats['chance_nodes'],'Independently counted finite tree sizes')
    return dict(terminal_paths=leaves,chance_nodes=chance_nodes,defender_infos=len(defender),attacker_infos=len(attacker),payoff_nonzeros=g.A.nnz)


def behavior_from_plan(g,plan,audit):
    plan=np.asarray(plan,dtype=float);behavior={}
    for info in g.defender_infos:
        denominator=float(plan[info['parent_sequence']])
        if denominator>1e-12:
            probabilities={action:float(plan[child]/denominator) for action,child in info['actions'].items()}
            audit.close(sum(probabilities.values()),1.,'Behavioral probability normalization')
            audit.check(min(probabilities.values())>=-TOL,'Behavioral probability nonnegativity')
            probabilities={a:max(0.,p) for a,p in probabilities.items()}
            norm=sum(probabilities.values());probabilities={a:p/norm for a,p in probabilities.items()}
        else:
            audit.check(abs(denominator)<=TOL,'Unreachable parent nonnegative')
            probabilities={a:float(a==0) for a in info['actions']}
        behavior[info['key']]=probabilities
    return behavior


def recursive_best_response(spec,behavior):
    """Exact expectation; attacker cannot see the current private query draw."""
    node_visits=0
    @lru_cache(None)
    def next_stage(t,previous_post,remaining_attack,history):
        nonlocal node_visits
        node_visits+=1
        if t==spec.horizon:return np.zeros(3)
        b_left=spec.query_budget-sum(record[1] for record in history)
        expected=np.zeros(3)
        for current in (0,1):
            chance=spec.p if current!=previous_post else 1.-spec.p
            if chance==0:continue
            candidate_values=[]
            for flip in range(min(1,remaining_attack)+1):
                reported=current^flip;total=np.zeros(3)
                qprobs=behavior[('query',t,history,reported)]
                for q,qprob in qprobs.items():
                    if qprob==0:continue
                    if q>b_left:raise AssertionError('Recursive policy exceeds query budget')
                    answer=current if q else None
                    uprobs=behavior[('control',t,history,reported,q,answer)]
                    for u,uprob in uprobs.items():
                        if uprob==0:continue
                        post=current^u
                        immediate=spec.weights[t]*post+spec.control_cost*u
                        h=history+((reported,q,answer,u),)
                        total+=qprob*uprob*(np.array([immediate,q,flip])+next_stage(t+1,post,remaining_attack-flip,h))
                candidate_values.append(total)
            # Maximize loss only. Query/attack counts describe this particular
            # maximizing response; equal-loss ties choose the first flip.
            expected+=chance*max(candidate_values,key=lambda z:z[0])
        return expected
    value=next_stage(0,0,spec.attack_budget,())
    return float(value[0]),dict(cached_subproblems=next_stage.cache_info().currsize,node_visits=node_visits,
        expected_queries_under_chosen_worst_response=float(value[1]),
        expected_attacks_under_chosen_worst_response=float(value[2]),
        count_interpretation='Conditional on this deterministic maximizing response; tied best responses can have different query/attack usage')


def certificate(g,result,audit,extra=None):
    e=g.E;erhs=g.e
    if extra is not None:
        e=sparse.vstack([e,sparse.csr_matrix(extra[0])],format='csr');erhs=np.r_[erhs,extra[1]]
    d=np.asarray(result['defender_realization']);a=np.asarray(result['attacker_realization'])
    v=np.asarray(result['primal_attacker_flow_potentials']);w=np.asarray(result['dual_defender_flow_potentials'])
    audit.close(e@d,erhs,'Primal realization feasibility');audit.close(g.F@a,g.f,'Dual realization feasibility')
    audit.check(min(d.min(),a.min())>=-TOL,'Primal/dual realization nonnegativity')
    pviol=float(np.max(g.A.T@d-g.F.T@v,initial=0.));dviol=float(np.max(e.T@w-g.A@a,initial=0.))
    audit.close(pviol,0.,'Independent primal inequality violation')
    audit.close(dviol,0.,'Independent dual inequality violation')
    audit.close(max(0.,-float(min(d.min(),a.min()))),0.,'Primal/dual nonnegativity violation')
    upper=float(g.f@v);lower=float(erhs@w);paired=float(d@(g.A@a))
    audit.close(upper,lower,'Independent saddle gap');audit.close(paired,upper,'Independent realization-plan payoff')
    audit.close(result['value'],upper,'Saved solver value')
    behavior=behavior_from_plan(g,d,audit);independent,stats=recursive_best_response(g.spec,behavior)
    audit.close(independent,upper,'Independent recursive full-state attacker best response')
    return dict(upper=upper,lower=lower,independent_best_response=independent,primal_inequality_violation=pviol,dual_inequality_violation=dviol,recursive_stats=stats)


def normal_form_h1(p,weight,attack_budget,query_budget,control_cost=.05):
    # Effective pure local plans: no-query/u0, no-query/u1, or query with one
    # control for each possible exact answer. Every observable y gets a plan.
    local=[(0,(u,u)) for u in (0,1)]
    if query_budget:local += [(1,(u0,u1)) for u0,u1 in product((0,1),repeat=2)]
    defenders=list(product(local,repeat=2))
    attackers=list(product((0,1),repeat=2)) if attack_budget else [(0,0)]
    matrix=np.zeros((len(defenders),len(attackers)))
    for i,policy in enumerate(defenders):
        for j,opponent in enumerate(attackers):
            for current,chance in [(0,1.-p),(1,p)]:
                reported=current^opponent[current];q,controls=policy[reported]
                u=controls[current] if q else controls[0]
                matrix[i,j]+=chance*(weight*(current^u)+control_cost*u)
    count=len(defenders)
    solution=linprog(np.r_[np.zeros(count),1.],A_ub=np.c_[matrix.T,-np.ones(len(attackers))],b_ub=np.zeros(len(attackers)),
        A_eq=np.r_[np.ones(count),0.][None,:],b_eq=[1.],bounds=[(0.,None)]*count+[(None,None)],method='highs',
        options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    if not solution.success:raise AssertionError(solution.message)
    return float(solution.fun),matrix.shape


def analytic_checks(audit):
    checks=[]
    for p,weight,c,b in product([0.,.1,.5,.8,1.],[.02,1.,4.],[0,1],[0,1]):
        spec=game.GameSpec(1,p,[weight],c,b)
        g=game.build_game(spec);result=game.solve_game(g)
        normal,shape=normal_form_h1(p,weight,c,b)
        expected=p*min(weight,.05) if c==0 or b>=1 else min(p*weight,(1-p)*weight+.05)
        audit.close(normal,expected,'H1 independent pure-plan matrix versus analytic value')
        audit.close(result['value'],normal,'H1 sequence form versus independent normal form')
        audit_construction(g,audit);certificate(g,result,audit)
        checks.append(dict(horizon=1,p=p,weight=weight,C=c,B=b,normal_form_shape=shape,value=normal,analytic_value=expected))
    for horizon,p,kind in product([2,3],[.1,.25],['clean','full_query','fully_corrupted_no_query']):
        weights=tuple([.2]*(horizon-1)+[1.])
        c=0 if kind=='clean' else horizon;b=horizon if kind=='full_query' else 0
        spec=game.GameSpec(horizon,p,weights,c,b);g=game.build_game(spec);result=game.solve_game(g)
        expected=.05*p*horizon if kind!='fully_corrupted_no_query' else sum(weights[t]*(1-(1-2*p)**(t+1))/2 for t in range(horizon))
        audit.close(result['value'],expected,'H2/H3 analytic boundary cases')
        audit_construction(g,audit);certificate(g,result,audit)
        checks.append(dict(horizon=horizon,p=p,weights=weights,C=c,B=b,kind=kind,value=result['value'],analytic_value=expected))
    return checks


def query_constraints(g,kind,schedule=()):
    """Reconstruct constraints without importing the baseline helper."""
    rows=[];cols=[];data=[];n=0
    for info in g.defender_infos:
        if info['phase']!='query' or 1 not in info['actions']:continue
        if kind=='fixed':probability=float(info['t'] in schedule)
        elif kind=='online':
            remaining=g.spec.query_budget-sum(item[1] for item in info['history'])
            probability=min(1.,remaining/(g.spec.horizon-info['t']))
        else:raise ValueError(kind)
        rows.extend([n,n]);cols.extend([info['actions'][1],info['parent_sequence']]);data.extend([1.,-probability]);n+=1
    return sparse.coo_matrix((data,(rows,cols)),shape=(n,g.A.shape[0])).tocsr(),np.zeros(n)


def query_only_reference(spec):
    """Separate rational Bayesian DP; messages and actual C are never inputs."""
    p=Fraction(str(spec.p));cost=Fraction(str(spec.control_cost));weights=tuple(map(lambda w:Fraction(str(w)),spec.weights))
    @lru_cache(None)
    def no_information(t,belief,budget):
        choices=[]
        for u in (0,1):
            post=belief if u==0 else 1-belief
            prediction=p+(1-2*p)*post
            choices.append(weights[t]*post+cost*u+optimal(t+1,prediction,budget)[0])
        action=int(choices[1]<choices[0])
        return choices[action],action
    @lru_cache(None)
    def optimal(t,belief,budget):
        if t==spec.horizon:return Fraction(0),0
        without=no_information(t,belief,budget)[0]
        if budget==0:return without,0
        with_query=(1-belief)*no_information(t,Fraction(0),budget-1)[0]+belief*no_information(t,Fraction(1),budget-1)[0]
        return (with_query,1) if with_query<without else (without,0)
    def expected_action(info):
        belief=p
        for reported,q,answer,u in info['history']:
            if q:belief=Fraction(answer)
            if u:belief=1-belief
            belief=p+(1-2*p)*belief
        if info['phase']=='query':return optimal(info['t'],belief,info['remaining_queries'])[1]
        if info['query_action']:belief=Fraction(info['query_result'])
        return no_information(info['t'],belief,info['remaining_queries'])[1]
    return optimal(0,p,spec.query_budget)[0],expected_action


def support_reference(spec,history,current_y):
    """Enumerate latent physical-state strings; reported bits fix the lies."""
    support=set();length=len(history)+1
    messages=[row[0] for row in history]+[current_y]
    for physical in product((0,1),repeat=length):
        previous=0;spent=0;possible=True
        for t,x in enumerate(physical):
            probability=spec.p if x!=previous else 1.-spec.p
            if probability==0:possible=False;break
            spent+=int(x!=messages[t])
            if spent>spec.attack_budget:possible=False;break
            if t<len(history):
                _,q,answer,u=history[t]
                if q and answer!=x:possible=False;break
                previous=x^u
        if possible:support.add((physical[-1],spec.attack_budget-spent))
    return tuple(sorted(support))


def load_policy(folder,record):
    path=(folder/record['policy_file']).resolve()
    if path.parent!=folder.resolve():raise AssertionError('Unexpected policy path')
    with np.load(path,allow_pickle=False) as contents:
        return dict(record,**{key:contents[key].copy() for key in contents.files})


def fixed_policy_certificate(g,result,audit):
    d=result['defender_realization'];a=result['attacker_realization']
    audit.close(g.E@d,g.e,'Fixed-policy defender flow')
    audit.close(g.F@a,g.f,'Fixed-policy saved response flow')
    audit.check(min(d.min(),a.min())>=-TOL,'Fixed-policy realization nonnegativity')
    paired=float(d@(g.A@a));audit.close(paired,result['value'],'Fixed-policy saved response payoff')
    behavior=behavior_from_plan(g,d,audit);value,stats=recursive_best_response(g.spec,behavior)
    audit.close(value,result['value'],'Fixed-policy independent recursive best response')
    return dict(independent_best_response=value,recursive_stats=stats),behavior


def verify_case(folder,audit):
    folder=Path(folder);record=read(folder/'result.json')
    audit.check(record['status'] in {'completed','computationally_censored'},'Only completed raw policies receive certificates')
    spec=game.GameSpec(**record['spec']);g=game.build_game(spec)
    construction=audit_construction(g,audit)
    # Check the baseline's set-valued filter against a separate latent-string
    # enumeration. This imported helper is not used by the independent BR.
    from baselines import compatible_support
    for info in g.defender_infos:
        if info['phase']=='query':
            expected=support_reference(spec,info['history'],info['current_y'])
            audit.check(compatible_support(spec,info['history'],info['current_y'])==expected,'Support filter equals independent latent-state enumeration')
    for key,value in construction.items():
        if key in record['game_stats']:audit.check(value==record['game_stats'][key],'Saved game sizes')
    audit.check(record['game_stats']['initial_known_post_state']==0 and record['game_stats']['initial_support_mode'] is False,'Original model retained')
    methods=record['methods'];names={'full_history_optimal','best_fixed_schedule','online_uniform_schedule','query_only_dp','support_lookahead_1','support_lookahead_2'}
    audit.check(set(methods)==names,'All six predeclared policies evaluated')
    records={};method_values={k:float(v['value']) for k,v in methods.items()}
    optimal=method_values['full_history_optimal']
    records['full_history_optimal']=certificate(g,load_policy(folder,methods['full_history_optimal']),audit)
    expected_schedules=set(combinations(range(spec.horizon),spec.query_budget))
    fixed=record['fixed_schedules']
    audit.check(len(fixed)==len(expected_schedules) and {tuple(item['fixed_schedule']) for item in fixed}==expected_schedules,'All exactly-B fixed schedules enumerated')
    fixed_certs={}
    for item in fixed:
        schedule=tuple(item['fixed_schedule']);solution=load_policy(folder,item)
        cert=certificate(g,solution,audit,query_constraints(g,'fixed',schedule))
        audit.close(cert['recursive_stats']['expected_queries_under_chosen_worst_response'],float(spec.query_budget),'Fixed schedule uses exactly B queries')
        fixed_certs[item['policy_file']]=cert
    best=methods['best_fixed_schedule'];selected=[item for item in fixed if item['policy_file']==best['policy_file']]
    audit.check(len(selected)==1 and selected[0]['fixed_schedule']==best['fixed_schedule'],'Selected fixed schedule metadata consistent')
    audit.close(best['value'],min(item['value'] for item in fixed),'Best fixed schedule exhaustively selected')
    audit.close(best['value'],selected[0]['value'],'Selected policy has selected value')
    records['best_fixed_schedule']=fixed_certs[best['policy_file']]
    records['online_uniform_schedule']=certificate(g,load_policy(folder,methods['online_uniform_schedule']),audit,query_constraints(g,'online'))
    audit.close(records['online_uniform_schedule']['recursive_stats']['expected_queries_under_chosen_worst_response'],float(spec.query_budget),'Sequential uniform schedule uses exactly B queries')
    reference_value,reference_action=query_only_reference(spec)
    for name in ['query_only_dp','support_lookahead_1','support_lookahead_2']:
        solution=load_policy(folder,methods[name]);cert,behavior=fixed_policy_certificate(g,solution,audit);records[name]=cert
        if name=='query_only_dp':
            audit.close(methods[name]['value'],float(reference_value),'Independent query-only Bayesian optimal value')
            audit.check(Fraction(methods[name]['query_only_bayes_dp_value'])==reference_value,'Query-only rational value preserved')
            for info in g.defender_infos:
                if solution['defender_realization'][info['parent_sequence']]<=1e-12:continue
                action=reference_action(info)
                audit.close(behavior[info['key']].get(action,0.),1.,'Query-only policy ignores cheap observations and uses only authorized data')
    for name,value in method_values.items():
        audit.check(value>=optimal-TOL,'Unconstrained optimum dominates each policy class')
        audit.close(methods[name]['excess_over_optimum'],value-optimal,'Saved absolute excess')
        audit.close(methods[name]['relative_excess'],(value-optimal)/max(abs(optimal),1e-12),'Saved relative excess')
        stats=records[name]['recursive_stats']
        audit.check(-TOL<=stats['expected_queries_under_chosen_worst_response']<=spec.query_budget+TOL,'Expected queries within hard path budget')
        audit.check(-TOL<=stats['expected_attacks_under_chosen_worst_response']<=spec.attack_budget+TOL,'Expected attacks within hard path budget')
    if spec.attack_budget==0:
        audit.close(optimal,spec.control_cost*spec.p*spec.horizon,'Clean-sensor grid closed form')
    # The predeclared resource rule is a case wall-clock rule. Completed raw
    # computations remain numerically checkable even when comparisons censored.
    exceeded=record['case_seconds']>180. or record['game_stats']['terminal_nodes']>2000000
    audit.check(bool(record['resource_limit_exceeded'])==(record['case_seconds']>180.),'Runner timing flag reconciled')
    return dict(case_id=record['case_id'],spec=record['spec'],task=record['task'],construction=construction,
        method_values=method_values,methods=records,all_fixed_schedule_certificates=fixed_certs,
        raw_status='completed_and_verified',case_seconds=record['case_seconds'],resource_limit_exceeded=exceeded,
        predeclared_comparison_eligible=not exceeded,
        classification='raw computed but resource-censored' if exceeded else 'computed within predeclared resource rule')


def expected_grid():
    grid={}
    for h,ps,cs,bs in [(3,[.1,.25],[0,1,2],[0,1,2]),(4,[.25],[1,2],[1,2])]:
        for p,task,c,b in product(ps,['uniform','delayed'],cs,bs):
            key=f'h{h}_p{int(100*p):02d}_{task}_c{c}_b{b}'
            grid[key]=dict(horizon=h,p=p,weights=[1.]*h if task=='uniform' else [.2]*(h-1)+[1.],attack_budget=c,query_budget=b,control_cost=.05,initial_support=None,initial_observation=None)
    return grid


def grid_checks(cases,audit):
    by_id={row['case_id']:row for row in cases};monotonic=[]
    for first in cases:
        s=first['spec'];v=first['method_values']['full_history_optimal']
        for parameter,sign in [('query_budget',-1),('attack_budget',1)]:
            other=dict(s);other[parameter]+=1
            matches=[row for row in cases if row['spec']==other]
            if not matches:continue
            second=matches[0];difference=second['method_values']['full_history_optimal']-v
            audit.check(sign*difference>=-TOL,'Independent grid budget monotonicity')
            monotonic.append(dict(first=first['case_id'],second=second['case_id'],parameter=parameter,value_change=difference))
        same_query_info=[row for row in cases if all(row['spec'][k]==s[k] for k in s if k!='attack_budget')]
        for other in same_query_info:
            audit.close(first['method_values']['query_only_dp'],other['method_values']['query_only_dp'],'Query-only policy immunity to all C values')
    return monotonic


def check_manifest(folder,filename,audit):
    manifest=read(folder/filename)
    listed=set()
    for relative,digest in manifest.items():
        path=(folder/relative).resolve()
        listed.add(path)
        audit.check(path.is_relative_to(folder.resolve()),'Manifest path stays within run directory')
        audit.check(path.is_file() and sha(path)==digest,'Artifact manifest hash: '+relative)
    actual={p.resolve() for p in folder.rglob('*') if p.is_file() and p.resolve()!=(folder/filename).resolve()}
    audit.check(listed==actual,'Artifact manifest covers every run artifact other than itself')
    return len(manifest)


def verify_primary(run,audit):
    status=read(run/'status.json')
    audit.check(status.get('status') in {'completed','completed_with_censoring'},'Primary combined run finalized before final verification')
    rows=read(run/'results.json');expected=expected_grid()
    audit.check(len(rows)==44 and {r['case_id'] for r in rows}==set(expected),'All 44 predeclared cases indexed, including any censoring')
    sources=read(run/'source_manifest.json')
    for name,digest in sources.items():audit.check(sha(HERE/name)==digest,'Frozen primary source '+name)
    audit.check(sha(run/'protocol.json')==sources['protocol.json'],'Copied protocol matches predeclared source')
    manifest_name='manifest.json' if (run/'manifest.json').is_file() else 'artifact_manifest.json'
    manifest_count=check_manifest(run,manifest_name,audit)
    continuation_path=run/'continuation_metadata.json'
    if continuation_path.is_file():
        continuation=read(continuation_path)
        audit.check(continuation['original_source_hashes']==sources,'Guarded continuation preserves original scientific sources')
        audit.check(continuation['total_case_wall_timeout_seconds']==180.,'Guarded continuation enforces frozen case limit')
        audit.check(sha(HERE/'continue_guarded.py')==continuation['helper_sha256'],'Guarded continuation helper hash')
        for relative,digest in continuation['preserved_completed_case_hashes'].items():
            audit.check(sha(run/relative)==digest,'Pre-continuation completed case preserved')
    cases=[];censored=[]
    for row in rows:
        audit.check(row['spec']==expected[row['case_id']],'Case equals frozen independent grid definition')
        folder=run/'cases'/row['case_id']
        has_all_raw_policies=set(row.get('methods',{}))=={'full_history_optimal','best_fixed_schedule','online_uniform_schedule','query_only_dp','support_lookahead_1','support_lookahead_2'}
        if row['status']=='completed' or has_all_raw_policies:
            audit.check(read(folder/'result.json')==row,'Combined index equals immutable case record')
            cases.append(verify_case(folder,audit))
        else:
            audit.check('censor' in row['status'],'Uncomputed case has explicit censored status')
            audit.check(read(folder/'result.json')==row,'Censored index agrees with case metadata')
            audit.check(row.get('resource_limit_exceeded') is True and bool(row.get('reason')),'Censoring has explicit resource flag and reason')
            censored.append(row)
        print(json.dumps(dict(verified_case=row['case_id'],status=row['status'])),flush=True)
    monotonic=grid_checks(cases,audit)
    return dict(run=str(run),source_hashes=sources,manifest_files=manifest_count,status=status,
        raw_completed_cases=len(cases),numerically_verified_cases=cases,not_computed_resource_censored=censored,
        predeclared_comparison_eligible_cases=[c['case_id'] for c in cases if c['predeclared_comparison_eligible']],
        raw_computed_but_resource_censored=[c['case_id'] for c in cases if not c['predeclared_comparison_eligible']],
        budget_monotonicity=monotonic)


def verify_mixture(run,audit):
    """Independently reconstruct the convex-hull polytope, not its producer."""
    audit.check(read(run/'status.json')['status']=='completed','Supplemental mixture finalized')
    sources=read(run/'source_manifest.json')
    for name,digest in sources.items():audit.check(sha(HERE/name)==digest,'Frozen mixture source '+name)
    manifest_count=check_manifest(run,'artifact_manifest.json',audit)
    provenance=read(run/'primary_provenance.json');primary=Path(provenance['main_run'])
    for relative,digest in provenance['artifacts_sha256'].items():
        audit.check(sha(primary/relative)==digest,'Supplement primary reference immutable')
    if (primary/'provenance.json').is_file():
        copied=read(primary/'provenance.json');origin=Path(copied['origin'])
        for relative,digest in copied['copied_case_hashes'].items():
            audit.check(sha(primary/relative)==digest and sha(origin/relative)==digest,'Supplement snapshot equals original H3 result, not a rerun')
    expected={f'h3_p{int(p*100):02d}_{task}_c1_b{b}' for p,task,b in product([.1,.25],['uniform','delayed'],[1,2])}
    rows=read(run/'results.json')
    audit.check(len(rows)==8 and {r['case_id'] for r in rows}==expected,'Eight declared posthoc private-mixture cases')
    records=[]
    for row in rows:
        folder=run/'cases'/row['case_id'];audit.check(read(folder/'result.json')==row,'Mixture aggregate index matches case')
        original=read(primary/'cases'/row['case_id']/'result.json')
        audit.check(row['spec']==original['spec'],'Mixture and primary use identical games')
        g=game.build_game(game.GameSpec(**row['spec']));audit_construction(g,audit)
        solution=load_policy(folder,row);nd,na=g.A.shape
        schedules=list(combinations(range(g.spec.horizon),g.spec.query_budget));ns=len(schedules)
        audit.check(row['schedules']==[list(s) for s in schedules],'All fixed schedules included in mixture')
        blocks=solution['weighted_blocks'];lambdas=solution['lambdas'];aggregate=solution['aggregate_defender_realization']
        audit.check(blocks.shape==(ns,nd) and lambdas.shape==(ns,),'Mixture block dimensions')
        audit.check(min(blocks.min(),lambdas.min())>=-TOL,'Mixture block and probability nonnegativity')
        audit.close(sum(lambdas),1.,'Mixture probability simplex')
        audit.close(row['mixture_weights'],lambdas,'Saved mixture probabilities')
        audit.close(blocks.sum(axis=0),aggregate,'Mixture aggregate original realization')
        audit.close(solution['expanded_defender_realization'],np.r_[blocks.reshape(-1),lambdas],'Expanded block ordering')
        # Each schedule is an ex-ante private draw. The shared original attacker
        # cannot choose separate responses indexed by the latent schedule.
        flow_blocks=[];root_columns=[]
        for index,schedule in enumerate(schedules):
            fixed,rhs=query_constraints(g,'fixed',schedule)
            audit.close(g.E@blocks[index],g.e*lambdas[index],'Weighted realization flow')
            audit.close(fixed@blocks[index],rhs,'Schedule restriction inside weighted block')
            flow_blocks.append(sparse.vstack([g.E,fixed],format='csr'))
            column=np.zeros(flow_blocks[-1].shape[0]);column[:g.e.size]=-g.e;root_columns.append(column)
        block_diag=sparse.block_diag(flow_blocks,format='csr')
        lambda_columns=sparse.block_diag([sparse.csr_matrix(c[:,None]) for c in root_columns],format='csr')
        E=sparse.vstack([sparse.hstack([block_diag,lambda_columns],format='csr'),sparse.csr_matrix(np.r_[np.zeros(ns*nd),np.ones(ns)][None,:])],format='csr')
        erhs=np.zeros(E.shape[0]);erhs[-1]=1.
        A=sparse.vstack([g.A for _ in schedules]+[sparse.csr_matrix((ns,na))],format='csr')
        vector=solution['expanded_defender_realization'];attacker=solution['attacker_realization']
        v=solution['primal_attacker_flow_potentials'];w=solution['dual_defender_flow_potentials']
        audit.close(E@vector,erhs,'Independent expanded-mixture primal flow')
        audit.close(g.F@attacker,g.f,'Mixture shared original attacker flow')
        audit.check(attacker.min()>=-TOL,'Mixture attacker nonnegative')
        primal_violation=float(np.max(A.T@vector-g.F.T@v,initial=0.))
        dual_violation=float(np.max(E.T@w-A@attacker,initial=0.))
        audit.close(primal_violation,0.,'Independent mixture primal inequality violation')
        audit.close(dual_violation,0.,'Independent mixture dual inequality violation')
        upper=float(g.f@v);lower=float(erhs@w);paired=float(vector@(A@attacker))
        audit.close(upper,lower,'Independent mixture saddle certificate gap')
        audit.close(upper,row['value'],'Mixture saved value')
        audit.close(upper,paired,'Mixture expanded payoff')
        audit.close(paired,float(aggregate@(g.A@attacker)),'Expanded versus aggregate payoff')
        audit.close(g.E@aggregate,g.e,'Aggregate original-game realization feasibility')
        behavior=behavior_from_plan(g,aggregate,audit);br,stats=recursive_best_response(g.spec,behavior)
        audit.close(br,upper,'Mixture independent original-game recursive best response')
        audit.close(stats['expected_queries_under_chosen_worst_response'],float(g.spec.query_budget),'Private mixture spends exactly B queries')
        optimum=original['methods']['full_history_optimal']['value']
        fixed=original['methods']['best_fixed_schedule']['value']
        uniform=original['methods']['online_uniform_schedule']['value']
        audit.check(optimum<=upper+TOL and upper<=min(fixed,uniform)+TOL,'Mixture policy-class containment bounds')
        audit.close(row['full_history_optimum'],optimum,'Supplement references correct primary optimum')
        audit.close(row['best_deterministic_fixed'],fixed,'Supplement references correct fixed optimum')
        audit.close(row['original_deterministic_gap'],fixed-optimum,'Original deterministic gap')
        audit.close(row['remaining_mixture_gap'],upper-optimum,'Private-mixture matched remaining gap')
        audit.close(row['private_mixture_improvement'],fixed-upper,'Private random timing improvement')
        records.append(dict(case_id=row['case_id'],full_history_optimum=optimum,best_fixed_schedule=fixed,
            optimal_private_mixture=upper,remaining_mixture_gap=upper-optimum,private_mixture_improvement=fixed-upper,
            independent_recursive_best_response=br,recursive_stats=stats,mixture_weights=lambdas.tolist(),
            primal_inequality_violation=primal_violation,dual_inequality_violation=dual_violation))
        print(json.dumps(dict(verified_mixture=row['case_id'])),flush=True)
    return dict(status='passed',run=str(run),source_hashes=sources,artifact_files=manifest_count,cases=records,
        scope='Posthoc mechanism diagnostic; optimized ex-ante private fixed-schedule distribution and schedule-conditioned controls, one shared uninformed attacker. No learned policies.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=HERE/'run_02')
    parser.add_argument('--output',type=Path,default=HERE/'verify_game_results.json')
    parser.add_argument('--mixture-run',type=Path)
    args=parser.parse_args();run=args.run.resolve();out=args.output.resolve()
    if out.exists():raise FileExistsError(out)
    before={str(p.resolve()):sha(p) for p in [HERE/'game.py',HERE/'baselines.py',HERE/'run_grid.py',HERE/'protocol.json']}
    for p in run.rglob('*'):
        if p.is_file():before[str(p.resolve())]=sha(p)
    if args.mixture_run:
        for p in args.mixture_run.resolve().rglob('*'):
            if p.is_file():before[str(p.resolve())]=sha(p)
    started=time.perf_counter();audit=Audit()
    analytic=analytic_checks(audit);primary=verify_primary(run,audit)
    mixture=verify_mixture(args.mixture_run.resolve(),audit) if args.mixture_run else None
    for path,digest in before.items():audit.check(sha(Path(path))==digest,'Scientific sources and primary artifacts unchanged by audit')
    report=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),absolute_tolerance=TOL,
        tolerance_predeclared_before_outcomes=True,checks=audit.count,elapsed_seconds=time.perf_counter()-started,
        maximum_observed_numerical_difference=max(audit.maximum.values(),default=0.),maximum_errors_by_check=audit.maximum,
        engineering_analytic_cases=analytic,primary=primary,supplemental_private_schedule_mixture=mixture,verifier_sha256=sha(Path(__file__)),
        scientific_scope='Full finite stochastic-game representation and numerical certificates; not rational-arithmetic proof or learned-policy evaluation',
        independent_evaluator='Recursion over physical states, public messages, defender private actions, and full-state attacker choices; no payoff/flow matrices used for best response',
        query_usage_caveat='Expected counts refer to the verifier-selected deterministic loss-maximizing attacker. Other tied best responses can induce different counts.',
        randomization_caveat='A gap against the best deterministic fixed schedule combines private timing randomization and possible observation adaptation. It is not by itself an adaptive-information gain.')
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status=report['status'],checks=audit.count,elapsed_seconds=report['elapsed_seconds'],output=str(out)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
