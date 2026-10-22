"""Structural engineering checks, separate from the thirteen-case value audit.

No scientific source or earlier result is changed. The separating inequality
uses realization values, not conditional-probability ratios.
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
from datetime import datetime,timezone
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
import numpy as np
from scipy.optimize import linprog


def realization_exact(g,probability):
    @lru_cache(None)
    def own(sequence):
        if sequence==0:return F(1)
        item=g.defender_sequences[sequence];info=g.defender_infos[item['info_id']]
        return own(item['parent_sequence'])*probability(info,item['action'])
    return [own(i) for i in range(len(g.defender_sequences))]


def memory_counterexample(g):
    def probability(info,action):
        if info['phase']=='control':chosen=0
        else:
            b=g.spec.query_budget-sum(row[1] for row in info['history'])
            if b==0 or info['t']==0:chosen=0
            elif info['t']==1:chosen=info['history'][0][0]
            else:chosen=int(info['t']==g.spec.horizon-1)
        return F(action==chosen)
    return realization_exact(g,probability)


def witness_sequences(g,current_y=0):
    info={item['key']:item for item in g.defender_infos}
    sequences={}
    for y0 in (0,1):
        sequences['R'+str(y0)]=info[('control',0,(),y0,0,None)]['actions'][0]
        sequences['Q'+str(y0)]=info[('query',1,((y0,0,None,0),),current_y)]['actions'][1]
    return sequences


def h2_representation_checks(audit):
    """Exact representation after final-query normalization, arbitrary controls."""
    g=game.build_game(game.GameSpec(2,.1,[.2,1.],1,1));types=list(product((0,1),repeat=2))
    examples=0
    for p0,p1,control_table in product([F(0),F(1,10),F(1,2),F(9,10),F(1)],[F(0),F(1,10),F(1,2),F(9,10),F(1)],range(3)):
        probabilities=(p0,p1)
        def policy(info,action,trigger=None):
            if info['phase']=='control':
                one=F((info['id']+control_table)%5,4)
            elif info['t']==0:
                one=probabilities[info['current_y']] if trigger is None else F(trigger[info['current_y']])
            else:
                one=F(int(not any(h[1] for h in info['history'])))
            return one if action==1 else 1-one
        target=realization_exact(g,lambda info,a:policy(info,a))
        mixed=[F(0)]*len(target);weight_sum=F(0)
        for trigger in types:
            weight=F(1)
            for y in (0,1):weight*=probabilities[y] if trigger[y] else 1-probabilities[y]
            weight_sum+=weight
            branch=realization_exact(g,lambda info,a:policy(info,a,trigger))
            mixed=[old+weight*item for old,item in zip(mixed,branch)]
        audit.check(weight_sum==1,'H2 private trigger probabilities normalize exactly')
        audit.check(mixed==target,'H2 four-trigger mixture exactly matches full normalized realization')
        examples+=1
    return dict(exact_realization_examples=examples,trigger_types=4,
        general_representation='For any two first-query probabilities p0,p1 choose lambda(b0,b1)=product_y p_y^b_y*(1-p_y)^(1-b_y). In every type copy the original full-history conditional control policy. Only one nonfinal query occurs, so the aggregate realization equals the original policy.',
        normalization_caveat='This is an exact behavior representation only after forcing an unused query at the final stage. Before normalization, the original game also permits omitting that query.',
        value_preserving_normalization='At the final stage with remaining budget, replace original query probability beta by q=1 and use beta*pi(u|queried answer x)+(1-beta)*pi(u|no query). This preserves conditional control and loss against every attacker, because the attacker already committed, information is free, and there is no future action.')


def main():
    output=HERE/'structural_checks_results.json'
    if output.exists():raise FileExistsError(output)
    audit=reference.Audit();before={str(p):reference.sha(p) for p in [STAGE5/'game.py',STAGE5/'verify_game.py',HERE/'protocol.json']}
    # All projected deterministic joint types: sixteen query triggers and four
    # first no-query control maps. Later/full queried controls cannot change
    # these eight features. Random controls give convex combinations of them.
    names=['query0_y0','query0_y1','R0','R1','Q00','Q01','Q10','Q11']
    columns=[];types=[]
    for trigger,controls in product(product((0,1),repeat=4),product((0,1),repeat=2)):
        f00,f01,f10,f11=trigger
        r0=(1-f00)*int(controls[0]==0);r1=(1-f01)*int(controls[1]==0)
        signature=[f00,f01,r0,r1,r0*f10,r0*f11,r1*f10,r1*f11]
        columns.append(signature);types.append(dict(trigger=list(trigger),no_query_controls=list(controls),signature=signature))
    projected=np.array(columns,dtype=int).T
    target=np.array([0,0,1,1,0,0,1,1],dtype=int)
    equalities=np.vstack([np.ones(projected.shape[1],dtype=int),projected]);rhs=np.r_[1,target]
    # 1-R0+Q00-Q10 >= 0 is valid for every projected joint pure type.
    separator=np.array([1,0,0,-1,0,1,0,-1,0],dtype=int)
    column_slacks=separator@equalities;target_slack=int(separator@rhs)
    audit.check(np.all(column_slacks>=0),'Exact integer separating inequality holds for every joint pure type')
    audit.check(target_slack==-1,'Memory counterexample violates separating inequality by exactly one')
    feasibility=linprog(np.zeros(projected.shape[1]),A_eq=equalities,b_eq=rhs,bounds=(0,None),method='highs')
    audit.check(feasibility.status==2 and not feasibility.success,'Independent normal-form convex hull is infeasible')
    # On the target face q0=0,u0=0, the only four signatures repeat the same
    # f1(y1) in both y0 groups. This gives an equality certificate as well.
    face=np.array([[b0,b1,b0,b1] for b0,b1 in product((0,1),repeat=2)],dtype=int).T
    face_target=np.array([0,0,1,1],dtype=int)
    equality_separator=np.array([-1,0,1,0],dtype=int)
    audit.check(np.all(equality_separator@face==0) and equality_separator@face_target==1,'Analytical same-current-observation equality certificate')
    physical=[]
    for horizon in (3,):
        g=game.build_game(game.GameSpec(horizon,.1,[1.]*horizon,1,1));plan=memory_counterexample(g)
        numeric=np.array(list(map(float,plan)));audit.close(g.E@numeric,g.e,'Counterexample is a legal full-game realization',0.)
        for y1 in (0,1):
            indexes=witness_sequences(g,y1);values={name:plan[index] for name,index in indexes.items()}
            lhs=values['Q1']-values['Q0']+values['R0']
            audit.check(values=={'R0':F(1),'Q0':F(0),'R1':F(1),'Q1':F(1)} and lhs==2,'General-horizon embedded separating witness')
            physical.append(dict(horizon=horizon,current_y1=y1,realization_values={k:str(v) for k,v in values.items()},inequality_left=str(lhs),allowed_upper_bound='1'))
    p=F(1,10)
    probabilities={}
    for y0,y1 in product((0,1),repeat=2):
        chance0=p if y0 else 1-p
        chance1=p if y1!=y0 else 1-p
        mass=chance0*chance1
        audit.check(mass>0,'Both remembered-history alternatives have positive no-attack chance probability')
        probabilities[f'y0={y0},y1={y1}']=str(mass)
    h2=h2_representation_checks(audit)
    for path,digest in before.items():audit.check(reference.sha(Path(path))==digest,'Structural checks preserve frozen scientific sources/protocol')
    result=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),checks=audit.count,
        model_scope='Structural engineering only, no extra benchmark case or game optimal-value solve. H3 supplies the witness and H2 checks the requested boundary; general H>=3 is an analytical prefix argument. No H4 game is built or optimized.',
        counterexample='B=1; t0: q=0,u=0 for both y0. At t1: q=y0, independent of y1. At intermediate later stages do not query; query at the final stage if budget remains. All controls are zero.',
        bit_order=['f(0,0)','f(0,1)','f(1,0)','f(1,1)'],signature_features=names,
        independent_normal_form=dict(projected_joint_pure_types=64,query_types=16,first_noquery_control_maps=4,types=types,
            target_signature=target.tolist(),solver_status=int(feasibility.status),solver_message=feasibility.message,
            exact_integer_farkas_vector=separator.tolist(),all_column_slacks=column_slacks.tolist(),target_slack=target_slack),
        analytical_certificate=dict(inequalities=['Q1-Q0+R0<=1','Q0-Q1+R1<=1'],
            definitions='For one fixed current y1, Rh is the own realization of q0=0,u0=0 after y0=h; Qh is its child realization for q1=1.',
            proof='In type k, 0<=Rh_k<=lambda_k and Qh_k=f_k(1,y1)*Rh_k. Therefore Q1-Q0 <= sum_k f_k(1,y1)*(lambda_k-R0_k) <= 1-R0. Swap labels for the second inequality.',
            target_face_equality='When R0=R1=1, nonnegativity forces Rh_k=lambda_k in every positive-mass type. Hence Q0=Q1 for the same current y1. The counterexample has Q0=0,Q1=1.',
            equality_face_signatures=face.T.tolist(),equality_farkas_vector=equality_separator.tolist()),
        no_attack_history_probabilities_at_p_point_one=probabilities,finite_embedding_checks=physical,
        general_horizon_statement='For every H>=3, embed the same t0/t1 choices and postpone any unused single query until the final stage. Any mixture of f(t,y) triggers obeys the same inequality on this prefix, irrespective of its later trigger bits. The witness therefore remains outside the restricted class.',
        h2_boundary=h2,
        conclusion='The private-trigger/full-history-control mixture is representationally strict for H>=3. This does not prove a positive optimal-value gap for the specified physical loss, nor necessity of a particular memory representation or a new research contribution.',
        original_source_hashes=before,verifier_sha256=reference.sha(Path(__file__)))
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(dict(status='passed',checks=audit.count,normal_form_status=int(feasibility.status),h2_examples=h2['exact_realization_examples'],output=str(output)),ensure_ascii=False))


if __name__=='__main__':main()
