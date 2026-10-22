"""Independent exact-rational verification of the declared one-coin family."""
import sys
sys.dont_write_bytecode=True
from fractions import Fraction as F
from functools import lru_cache
from datetime import datetime,timezone
from pathlib import Path
import json
import verify_mechanism as audit_main

HERE=Path(__file__).resolve().parent


def future_query(t,history,message):
    if sum(row[1] for row in history):return 0
    return int(t==2 or (t==1 and history[0][0]==0 and message==1))


def exact_branch_cost(current,message,query):
    """Forced first physical state/message/query, full public history thereafter."""
    p=F(1,10);weights=[F(1,5),F(1,5),F(1)];fee=F(1,20)
    @lru_cache(None)
    def recurse(t,last_post,c,history):
        if t==3:return F(0)
        expected=F(0)
        for x in (0,1):
            probability=p if x!=last_post else 1-p
            candidates=[]
            for y in (0,1):
                spent=int(x!=y)
                if spent>c:continue
                q=future_query(t,history,y)
                exhausted=any(oldq and answer!=oldy for oldy,oldq,answer,oldu in history)
                u=x if q else (y if exhausted else 0)
                post=x^u;next_history=history+((y,q,x if q else None,u),)
                candidates.append(weights[t]*post+fee*u+recurse(t+1,post,c-spent,next_history))
            expected+=probability*max(candidates)
        return expected
    action=current if query else 0
    history=((message,query,current if query else None,action),)
    return weights[0]*(current^action)+fee*action+recurse(1,current^action,1-int(current!=message),history)


def main():
    output=HERE/'verify_theory_extension_results.json'
    if output.exists():raise FileExistsError(output)
    audit=audit_main.Audit();saved=audit_main.read(HERE/'theory_probe_results.json')
    inputs=[HERE/'theory_probe.py',HERE/'theory_probe_protocol.json',HERE/'theory_probe_results.json',HERE/'verify_mechanism.py']
    before={str(p):audit_main.sha(p) for p in inputs}
    for name,digest in saved['source_hashes'].items():audit.check(audit_main.sha(HERE/name)==digest,'Theory producer source/protocol unchanged')
    lines={};branches={}
    for current in (0,1):
        lines[current]=[]
        for message in (0,1):
            c0=exact_branch_cost(current,message,0);c1=exact_branch_cost(current,message,1)
            attack=current^message;slope=c1-c0 if message else F(0)
            original=next(row for row in saved['initial_state_affine_lines'][str(current)] if row['attack']==attack)
            for key,value in [('noquery_branch',c0),('query_branch',c1),('intercept',c0),('slope',slope)]:
                audit.check(F(original[key])==value,'Independent exact public-history branch value: '+key)
            lines[current].append((c0,slope));branches[f'x{current}_a{attack}']={'no_query':str(c0),'query':str(c1),'intercept':str(c0),'slope':str(slope)}
    points={F(0),F(1)}
    for pair in lines.values():
        (a,b),(c,d)=pair
        if b!=d:
            point=(c-a)/(b-d)
            if 0<=point<=1:points.add(point)
    points=sorted(points)
    audit.check(points==[F(0),F(1,2),F(1)],'All exact upper-envelope breakpoints')
    envelope=lambda theta:sum(weight*max(a+b*theta for a,b in lines[x]) for x,weight in [(0,F(9,10)),(1,F(1,10))])
    segments=[]
    for lower,upper in zip(points,points[1:]):
        middle=(lower+upper)/2;active=[max(lines[x],key=lambda line:line[0]+line[1]*middle) for x in (0,1)]
        intercept=F(9,10)*active[0][0]+F(1,10)*active[1][0]
        slope=F(9,10)*active[0][1]+F(1,10)*active[1][1]
        # No other action-line intersection lies in this interval, so the
        # computed affine expression holds for its entire closed interval.
        for endpoint in (lower,upper):audit.check(intercept+slope*endpoint==envelope(endpoint),'Envelope segment endpoints agree exactly')
        segments.append(dict(lower=str(lower),upper=str(upper),intercept=str(intercept),slope=str(slope)))
    for ours,theirs in zip(segments,saved['exact_optimization']['segments']):
        audit.check(all(F(ours[k])==F(theirs[k]) for k in ours),'Reported exact piecewise formula')
    minimum=min(envelope(t) for t in points)
    audit.check(minimum==F(1193,20000)==F(saved['exact_optimization']['minimum']),'Exact family minimum')
    audit.check(saved['exact_optimization']['minimizing_intervals']==[{'lower':'1/2','upper':'1'}],'Full minimizing interval retained')
    g=audit_main.game.build_game(audit_main.game.GameSpec(3,.1,[.2,.2,1.],1,1))
    numerical=[]
    for theta in (F(0),F(1,4),F(1,2),F(3,4),F(1)):
        behavior={}
        for info in g.defender_infos:
            if info['phase']=='query':
                if info['t']==0:probability=theta if info['current_y'] else F(0)
                else:probability=F(future_query(info['t'],info['history'],info['current_y']))
                probabilities={a:float(probability if a==1 else 1-probability) for a in info['actions']}
            else:
                chosen=audit_main.control_action(g.spec,info,True)
                probabilities={a:float(a==chosen) for a in info['actions']}
            behavior[info['key']]=probabilities
        br,stats=audit_main.reference.recursive_best_response(g.spec,behavior)
        audit.close(br,float(envelope(theta)),'Separate Stage5 recursive BR versus rational envelope')
        numerical.append(dict(theta=str(theta),independent_best_response=br,exact_value=str(envelope(theta))))
    source=(HERE/'theory_probe.py').read_text(encoding='utf8')
    audit.check('np.load' not in source and 'numpy' not in source and 'defender_realization' not in source,'Theory source does not load saved LP policy arrays')
    audit.check(source.index('solution = exact_envelope_optimization(lines)')<source.index('reference = json.loads'),'Reference value loaded only after family optimization')
    for path,digest in before.items():audit.check(audit_main.sha(Path(path))==digest,'Supplement audit does not modify original evidence')
    report=dict(status='passed',created_utc=datetime.now(timezone.utc).isoformat(),checks=audit.count,
        exact_rational_branch_costs=branches,exact_segments=segments,exact_minimum=str(minimum),minimizing_interval=['1/2','1'],
        separate_original_game_br_checks=numerical,input_hashes=before,verifier_sha256=audit_main.sha(Path(__file__)),
        single_coin_check='Only t=0 and y=1 has a nontrivial query probability. Every continuation query is deterministic from full observable history.',
        scope='Separate analytical verification of the declared restricted family, not a proof of full-game optimality or a new contribution.')
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps(dict(status='passed',checks=audit.count,exact_minimum=str(minimum),minimizing_interval=['1/2','1'],output=str(output)),ensure_ascii=False))


if __name__=='__main__':main()
