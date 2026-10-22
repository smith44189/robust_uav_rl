"""Independent exact finite-MDP audit; no main-source imports or simulations."""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def frac(x):return F(str(x))


def add(x,y):
    z=[F(0)]*max(len(x),len(y))
    for i,a in enumerate(x):z[i]+=a
    for i,a in enumerate(y):z[i]+=a
    return z


def multiply(x,y):
    z=[F(0)]*(len(x)+len(y)-1)
    for i,a in enumerate(x):
        for j,b in enumerate(y):z[i+j]+=a*b
    return z


def poly_eval(coef,p):return sum(c*p**i for i,c in enumerate(coef))


def polynomial_reference(base,delta):
    z=[F(0)];total=[F(0)]
    intercept=[base[0],delta[0]]
    contrast=[base[1]-base[0],delta[1]-delta[0]]
    for _ in range(3):
        z=add(intercept,multiply(contrast,z))
        total=add(total,[F(3,40)*a for a in z])
    derivative=[i*c for i,c in enumerate(total)][1:]
    return total,poly_eval(total,F(1,2)),poly_eval(derivative,F(1,2))/4


def count_distribution(base,delta):
    distribution={(0,0,0):F(1)}
    for _ in range(3):
        nxt=defaultdict(F)
        for (state,state_sum,action_count),mass in distribution.items():
            for action in [0,1]:
                transition=base[state]+action*delta[state]
                for successor in [0,1]:
                    prob=transition if successor else 1-transition
                    nxt[(successor,state_sum+successor,action_count+action)]+=mass*prob/2
        distribution=dict(nxt)
    return distribution


def exact_moments(base,delta,offset):
    dist=count_distribution(base,delta)
    triples=[]
    for (_,state_sum,action_count),mass in dist.items():
        ret=offset+F(3,40)*state_sum
        grad=(F(3,40)*state_sum-F(3,20))*(action_count-F(3,2))
        if mass:triples.append((mass,ret,grad))
    mr=sum(w*r for w,r,g in triples);mg=sum(w*g for w,r,g in triples)
    return dict(mass=sum(w for w,r,g in triples),mean=mr,gradient=mg,
                return_variance=sum(w*(r-mr)**2 for w,r,g in triples),
                gradient_variance=sum(w*(g-mg)**2 for w,r,g in triples),
                return_gradient_covariance=sum(w*(r-mr)*(g-mg) for w,r,g in triples),
                support_return=[min(r for w,r,g in triples),max(r for w,r,g in triples)],
                support_gradient=[min(g for w,r,g in triples),max(g for w,r,g in triples)])


def coupled_return_difference(t2,t3):
    b2,d2,o2=t2;b3,d3,o3=t3
    dist={(0,0,0):F(1)}
    for _ in range(3):
        nxt=defaultdict(F)
        for (s2,s3,diff),mass in dist.items():
            for a in [0,1]:
                x=b2[s2]+a*d2[s2];y=b3[s3]+a*d3[s3]
                for n2,n3,prob in [(1,1,min(x,y)),(1,0,max(F(0),x-y)),
                                    (0,1,max(F(0),y-x)),(0,0,1-max(x,y))]:
                    if prob:nxt[(n2,n3,diff+n2-n3)]+=mass*prob/2
        dist=dict(nxt)
    values=[(mass,o2-o3+F(3,40)*diff) for (_,_,diff),mass in dist.items()]
    mean=sum(m*x for m,x in values)
    return dict(mean=mean,variance=sum(m*(x-mean)**2 for m,x in values),mass=sum(m for m,x in values))


def encode(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {k:encode(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [encode(v) for v in x]
    return x


def main():
    inputs=[HERE/'run_mdp.py',HERE/'protocol.json',HERE/'run_02'/'references.json',
            HERE/'run_02'/'provenance.json',HERE/'run_02'/'results.json']
    hashes={str(p):sha(p) for p in inputs}
    cfg=json.loads(inputs[1].read_text(encoding='utf8'))
    refs=json.loads(inputs[2].read_text(encoding='utf8'))
    prov=json.loads(inputs[3].read_text(encoding='utf8'))
    raw=json.loads(inputs[4].read_text(encoding='utf8'))
    checks=0;maxerror=0.;records={}
    def check(c,msg):
        nonlocal checks
        assert c,msg
        checks+=1
    def near(a,b,msg):
        nonlocal maxerror
        error=abs(float(a)-float(b));maxerror=max(maxerror,error)
        check(error<2e-13,msg)
    check(prov['source_hashes']['run_mdp.py']==hashes[str(inputs[0])],'executed source hash')
    check(prov['source_hashes']['protocol.json']==hashes[str(inputs[1])],'executed protocol hash')
    env=cfg['environment']
    for name,ref in refs.items():
        epsilon=frac(ref['epsilon'])
        specs=[env['task_1'],env['task_2'],
               env['task_3_positive'] if ref['condition']=='positive_boundary' else env['task_4_and_task_3_conflicting'],
               env['task_4_and_task_3_conflicting']]
        targets=[F(1,4),F(1,2),F(1,2)+epsilon,F(3,4)]
        computed=[];params=[]
        for i,(task_spec,target) in enumerate(zip(specs,targets)):
            base=list(map(frac,task_spec['base']));delta=list(map(frac,task_spec['delta']))
            check(all(0<=b+d*a<=1 for b,d in zip(base,delta) for a in [0,1]),'valid transition probabilities')
            coef,value,derivative=polynomial_reference(base,delta)
            offset=target-value
            moments=exact_moments(base,delta,offset)
            task=ref['tasks'][i];stored=task['exact_path_reference']
            check(moments['mass']==1,'exact total mass')
            check(moments['mean']==target,'exact target mean')
            check(moments['gradient']==derivative,'count-DP LR equals polynomial analytic derivative')
            check(moments['support_return'][0]>=offset and moments['support_return'][1]<=offset+F(9,40),'known return support')
            check(moments['support_gradient'][0]>=F(-9,40) and moments['support_gradient'][1]<=F(9,40),'known LR support')
            near(offset,task['offset'],'offset reference')
            near(target,task['mean'],'mean reference')
            near(derivative,task['gradient'],'gradient reference')
            for field in ['mean','gradient','mass','return_variance','gradient_variance']:
                near(moments[field],stored[field],field+' reference')
            for field in ['support_return','support_gradient']:
                for a,b in zip(moments[field],stored[field]):near(a,b,field+' reference')
            computed.append(dict(expected_return_polynomial_in_action_probability=coef,
                                 offset=offset,moments=moments))
            params.append((base,delta,offset))
        target_grad=sum(c['moments']['gradient'] for c in computed[:2])/2
        near(target_grad,ref['true_directional_derivative'],'true tail derivative')
        coupled=coupled_return_difference(params[1],params[2])
        check(coupled['mass']==1 and coupled['variance']>0,'CRN difference nondegenerate')
        near(coupled['variance'],ref['CRN_boundary_difference_diagnostic']['variance'],'exact CRN variance')
        near(coupled['mean'],ref['CRN_boundary_difference_diagnostic']['mean_return2_minus_return3'],'exact CRN mean')
        records[name]=dict(tasks=computed,true_gradient=target_grad,crn=coupled)
    check(len(raw['rows'])==len(refs)*cfg['seeds']*len(cfg['methods']),'all 960 arm results present')
    for row in raw['rows']:
        target=records[row['case']]['true_gradient']
        near(row['true_gradient'],target,'per-row exact true gradient')
        check(row['false_certificate']==bool(row['sign'] and row['sign']*target<=0),'per-row false-sign flag')
        check(sum(row['counts'])==row['samples'],'logical trajectory accounting')
        if row['method']=='uniform_subset_sum':check(len(set(row['counts']))==1,'aggregate equal counts')
    for p in inputs:check(sha(p)==hashes[str(p)],'input immutable')
    result=dict(status='passed',checks=checks,max_reference_error=maxerror,
                source_sha256=sha(Path(__file__)),input_sha256=hashes,
                exact_references=encode(records),
                confidence_review='R has known width9/40 and LR G width9/20. Individual Hoeffding CS union over2K/alln has delta. Aggregate baseline uses independent task streams: k-task mean has proxy width/(2 sqrt(k)); delta/2 means and delta/2 over all6 subsets/alln. Within-task R/G correlation does not affect union coverage.',
                information_review='Estimator uses known reward offset for baseline/support. True means, gradients, finite-step risk, and coverage flags enter evaluation only; privileged oracle-tail method explicitly separate.',
                caveats=['Finite constructed4-task/fixed-policy mechanism, no learned-policy or population guarantee.',
                         'Shared cache is only a paired experiment device; reported logical per-arm counts differ from unique generated trajectories.',
                         'Oracle-tail comparator uses coordinate intervals and is not a statistically optimal oracle.',
                         'No main sampler or main DP imported. Saved-history stopping checks are handled by a separate verifier; no resampling performed here.'])
    (HERE/'reviewer_mdp_math_results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:result[k] for k in ['status','checks','max_reference_error']},indent=2))


if __name__=='__main__':main()
