"""Independent arithmetic, subset, optimization and autograd audit.

Producer functions are imported only as objects under test. References use
actual reward vectors, explicit subsets, Bernoulli convolution, a subset-count
dynamic program and numerical optimization on all water-filling intervals.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
from scipy.optimize import minimize_scalar
import torch

HERE = Path(__file__).resolve().parent
FILES = ['structure_probe.py', 'protocol_structure.json', 'subgroup_loss.py',
         'run_structure_01/results.json', 'score_noise_probe.py',
         'protocol_score_noise.json', 'run_score_noise_01/results.json']


class Checks:
    def __init__(self):
        self.count = 0
        self.maximum_error = 0.
    def close(self, a, b, tol=2e-11, label=''):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        error = float(np.max(np.abs(a-b))) if a.size else 0.
        self.count += 1
        self.maximum_error = max(self.maximum_error, error)
        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)) or error > tol:
            raise AssertionError((label, error, tol, a, b))
    def yes(self, value, label=''):
        self.count += 1
        if not value:
            raise AssertionError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE/filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bernoulli_counts(n, p):
    out = np.array([1.])
    for _ in range(n):
        out = np.convolve(out, [1-p, p])
    return out


def advantages(rewards, ddof, eps=0.):
    r = np.asarray(rewards, dtype=float)
    centered = r-r.mean()
    std = math.sqrt(float(centered@centered)/(len(r)-ddof))
    return np.zeros_like(r) if std == 0 else centered/(std+eps)


def vector_kernel(rewards, ddof):
    r = np.asarray(rewards, dtype=float)
    # A frozen arbitrary sampling probability is legitimate because sum A=0.
    return float(np.mean(advantages(r, ddof)*(r-.371)))


def kernels(k, ddof):
    return np.array([vector_kernel([1]*s+[0]*(k-s), ddof) for s in range(k+1)])


def subset_dp(n, k, ddof):
    """Count actual subsets by including/excluding each labeled response."""
    hk = kernels(k, ddof)
    results = []
    for s in range(n+1):
        ways = [[0]*(k+1) for _ in range(k+1)]
        ways[0][0] = 1
        used = 0
        for bit in [1]*s+[0]*(n-s):
            for chosen in range(min(k, used+1), 0, -1):
                for successes in range(k-bit+1):
                    ways[chosen][successes+bit] += ways[chosen-1][successes]
            used += 1
        assert sum(ways[k]) == math.comb(n,k)
        results.append(sum(ways[k][j]*hk[j] for j in range(k+1))/sum(ways[k]))
    return np.array(results)


def independent_oracle(v0, m, probabilities, residuals, k):
    """All water-filling intervals, minimized numerically (no face formula)."""
    roots = np.sqrt(residuals)
    edges = np.unique(1/roots)
    left = edges[0]*1e-10
    def q_of(t):
        return np.minimum(1., t*roots)
    def objective(t):
        q = q_of(t)
        v = v0+float(probabilities@((1/q-1)*residuals))
        cost = m+(k-m)*float(probabilities@q)
        return v*cost/(k*v0)
    candidates = [(objective(t), t) for t in edges]
    numerical_intervals = []
    for right in edges:
        # log coordinates avoid badly scaled intervals from rare events.
        fit = minimize_scalar(lambda x: objective(math.exp(x)),
                              bounds=(math.log(left), math.log(right)),
                              method='bounded', options={'xatol': 1e-12, 'maxiter': 500})
        candidates.append((float(fit.fun), math.exp(fit.x)))
        numerical_intervals.append(bool(fit.success))
        left = right
    value, t = min(candidates)
    return value, q_of(t), numerical_intervals


def audit_structure(ch, producer, raw):
    cfg = raw['protocol']; k = cfg['reference_k']
    ch.yes(len(raw['oracle_rows']) == 54, 'oracle row coverage')
    ch.yes(len(raw['subgroup_rows']) == 72, 'subgroup row coverage')
    ch.yes(raw['actual_rollouts_generated'] == 0, 'analytical rows not rollouts')
    negative_A = 0; max_kkt = 0.; oracle_max_gap = 0.
    for row in raw['oracle_rows']:
        p, m, ddof = row['p'], row['prefix'], row['ddof']
        hk, hm = kernels(k,ddof), kernels(m,ddof)
        pk, pm, suffix = bernoulli_counts(k,p), bernoulli_counts(m,p), bernoulli_counts(k-m,p)
        mu = pk@hk; var = pk@((hk-mu)**2)
        d = np.array([sum(suffix[j]*(hk[c+j]-hm[c])**2 for j in range(k-m+1)) for c in range(m+1)])
        ch.close(row['fixed_mean'],mu,label='fixed mean')
        ch.close(row['fixed_variance'],var,label='fixed variance')
        ch.close(row['prefix_count_probabilities'],pm)
        ch.close(row['conditional_residual_second_moments'],d)
        q = np.asarray(row['oracle']['q_by_count'])
        ch.yes(np.all((q>0)&(q<=1)), 'q feasibility')
        v = var+pm@((1/q-1)*d); cost=m+(k-m)*(pm@q)
        ch.close(row['oracle']['variance'],v)
        ch.close(row['oracle']['cost'],cost)
        ch.close(row['oracle']['cost_variance'],v*cost)
        A = var-pm@d
        negative_A += int(A<0)
        ch.close(row['oracle']['A'],A)
        # Divide out positive prefix probabilities; rare counts remain checked.
        derivative = -cost*d/q**2+(k-m)*v
        free = q < 1-1e-8
        violation = max(float(np.max(np.abs(derivative[free]))) if np.any(free) else 0.,
                        float(np.max(np.maximum(derivative[~free],0))) if np.any(~free) else 0.)
        max_kkt=max(max_kkt,violation)
        ch.close(violation,0,tol=2e-10,label='oracle KKT')
        numerical,qnum,success = independent_oracle(var,m,pm,d,k)
        ch.yes(all(success),'waterfilling intervals solved')
        ratio = v*cost/(k*var)
        oracle_max_gap=max(oracle_max_gap,abs(ratio-numerical))
        ch.close(ratio,numerical,tol=2e-9,label='independent oracle optimum')
        ch.close(row['oracle']['ratio_to_fixed8'],ratio)
        ch.yes(ratio<=1+1e-10,'q1 baseline')
    all_subset_paths=0
    # Explicitly enumerate every binary path and every subset in small problems.
    for n,k_small in [(4,2),(6,3),(8,4),(8,8),(9,8),(10,8)]:
        paths=np.array(list(itertools.product([0,1],repeat=n)),dtype=np.int8)
        subsets=list(itertools.combinations(range(n),k_small))
        for ddof in [0,1]:
            hk=kernels(k_small,ddof)
            explicit=np.zeros(len(paths))
            for subset in subsets:
                explicit += hk[paths[:,subset].sum(axis=1)]/len(subsets)
            bycount=subset_dp(n,k_small,ddof)
            ch.close(explicit,bycount[paths.sum(axis=1)],label='actual subset average')
            ch.close(producer.u_values(n,k_small,ddof),bycount,label='producer U values')
            for p in [.01,.1,.5,.9]:
                weights=np.prod(np.where(paths,p,1-p),axis=1)
                mu=float(weights@explicit)
                var=float(weights@((explicit-mu)**2))
                pn=bernoulli_counts(n,p)
                ch.close(mu,pn@bycount,label='subset path mean')
                ch.close(var,pn@((bycount-mu)**2),label='subset path variance')
            all_subset_paths += len(paths)
    for row in raw['subgroup_rows']:
        p,n,ddof=row['p'],row['n'],row['ddof']
        u=subset_dp(n,k,ddof); pn=bernoulli_counts(n,p)
        hk=kernels(k,ddof);pk=bernoulli_counts(k,p)
        mean=pn@u; reference=pk@hk
        variance=pn@((u-mean)**2)
        disjoint=(pk@((hk-reference)**2))*k/n
        for name,value in [('mean',mean),('reference_mean',reference),('variance',variance),
                           ('matched_disjoint_variance',disjoint),('cost_variance_ratio',variance/disjoint)]:
            ch.close(row[name],value,label=name)
        ch.close(row['hypergeometric_values'],u)
        ch.yes(row['generation_cost_both']==n,'matched sample cost')
        ch.yes(row['number_of_subgroups']==math.comb(n,k),'subset count')
        ch.yes(variance<=disjoint+2e-13,'Rao Blackwell variance')
    opt=raw['optimizer_counterexample']
    z=np.asarray(opt['Z_values']);w=np.asarray(opt['probabilities'])
    ch.close(w@z,opt['E_Z'])
    ch.close(w@np.clip(z,-1,1),opt['E_clip1_Z'])
    ch.close(w@(z/(np.abs(z)+1e-8)),opt['E_first_adam_Z'])
    return {'oracle_rows':54,'subgroup_rows':72,'negative_A_rows':negative_A,
            'maximum_oracle_KKT_violation':max_kkt,'maximum_numerical_oracle_ratio_gap':oracle_max_gap,
            'explicit_binary_path_cases':all_subset_paths,
            'oracle_scope':'restricted single-prefix roulette family, not an implementable true-p method'}


def explicit_coefficients(rewards,k,ddof,eps):
    n=len(rewards); pos=np.zeros(n);neg=np.zeros(n)
    subsets=list(itertools.combinations(range(n),k))
    for subset in subsets:
        idx=np.asarray(subset);adv=advantages(np.asarray(rewards)[idx],ddof,eps)
        pos[idx] += (n/k)*np.maximum(adv,0)/len(subsets)
        neg[idx] += (n/k)*np.minimum(adv,0)/len(subsets)
    return pos,neg,subsets


def audit_clipping(ch, subgroup):
    cases=[([0,1,0,1],2),([0,1,0,1],3),([0,1,2,2],2),([0,1,2,2],3),
           ([0,0,1,1,2,2],3),([0,0,1,1,2,2],4),([0]*6,4),
           ([0,1,0,1,0,1,0,1,0,1],8)]
    tested=0; max_loss=0.;max_grad=0.;naive=None
    for rewards,k in cases:
        r=np.array(rewards,dtype=float);n=len(r)
        for ddof in [0,1]:
            for eps in [0.,1e-6]:
                co=subgroup.signed_coefficients(r,k,ddof,eps)
                pos,neg,subsets=explicit_coefficients(r,k,ddof,eps)
                ch.close(co['positive'],pos,label='positive subset coefficient')
                ch.close(co['negative'],neg,label='negative subset coefficient')
                ch.close(co['mean'],pos+neg)
                for token_mode in ['one_per_response','variable_token_mean']:
                    lengths=np.ones(n,dtype=int) if token_mode=='one_per_response' else np.array([1+(i*3)%5 for i in range(n)])
                    cuts=np.r_[0,np.cumsum(lengths)]
                    # Genuine Bernoulli token probability ratios to a .5 old policy.
                    initial_ratio=np.resize(np.array([.55,.91,1.09,1.57,1.39,.68]),int(lengths.sum()))
                    theta=torch.tensor(np.log((initial_ratio/2)/(1-initial_ratio/2)),dtype=torch.float64,requires_grad=True)
                    ratios=2*torch.sigmoid(theta)
                    terms=[]
                    for subset in subsets:
                        adv=advantages(r[list(subset)],ddof,eps)
                        response_terms=[]
                        for j,i in enumerate(subset):
                            rr=ratios[cuts[i]:cuts[i+1]]
                            clipped=torch.clamp(rr,.8,1.2)
                            response_terms.append(torch.minimum(rr*float(adv[j]),clipped*float(adv[j])).mean())
                        terms.append(torch.stack(response_terms).mean())
                    explicit=torch.stack(terms).mean()
                    compressed=[]; naive_terms=[]
                    for i in range(n):
                        rr=ratios[cuts[i]:cuts[i+1]];clipped=torch.clamp(rr,.8,1.2)
                        compressed.append(float(co['positive'][i])*torch.minimum(rr,clipped).mean()+float(co['negative'][i])*torch.maximum(rr,clipped).mean())
                        aa=float(co['mean'][i])
                        naive_terms.append(torch.minimum(rr*aa,clipped*aa).mean())
                    packed=torch.stack(compressed).mean()
                    gx=torch.autograd.grad(explicit,theta,retain_graph=True)[0]
                    gp=torch.autograd.grad(packed,theta,retain_graph=True)[0]
                    max_loss=max(max_loss,abs(float((explicit-packed).detach())))
                    max_grad=max(max_grad,float(torch.max(torch.abs(gx-gp))))
                    ch.close(explicit.detach().numpy(),packed.detach().numpy(),label='clipped loss')
                    ch.close(gx.numpy(),gp.numpy(),label='clipped autograd')
                    if token_mode=='one_per_response':
                        ch.close(subgroup.compressed_objective(ratios.detach().numpy(),co),float(explicit.detach()))
                    tested+=1
    # Middle reward has both signs, a negative average advantage and active clip.
    r=np.array([0.,1.,2.,2.]);co=subgroup.signed_coefficients(r,2,0,0.)
    ratio=torch.tensor([1.,1.5,1.,1.],dtype=torch.float64,requires_grad=True)
    pos,neg,subsets=explicit_coefficients(r,2,0,0.)
    explicit=sum(torch.minimum(ratio[list(s)]*torch.tensor(advantages(r[list(s)],0)),
                               torch.clamp(ratio[list(s)],.8,1.2)*torch.tensor(advantages(r[list(s)],0))).mean()
                 for s in subsets)/len(subsets)
    aa=torch.tensor(co['mean'])
    naive_loss=torch.minimum(ratio*aa,torch.clamp(ratio,.8,1.2)*aa).mean()
    ge=torch.autograd.grad(explicit,ratio,retain_graph=True)[0]
    gn=torch.autograd.grad(naive_loss,ratio)[0]
    ch.yes(pos[1]>0 and neg[1]<0 and pos[1]+neg[1]<0,'negative average middle reward')
    ch.yes(abs(float((explicit-naive_loss).detach()))>1e-4,'naive scalar compression fails')
    ch.yes(float(torch.max(torch.abs(ge-gn)))>1e-4,'naive gradient fails')
    naive={'rewards':r.tolist(),'k':2,'ratios':ratio.detach().tolist(),'middle_positive':float(pos[1]),
           'middle_negative':float(neg[1]),'middle_mean':float(pos[1]+neg[1]),
           'explicit_objective':float(explicit.detach()),'naive_objective':float(naive_loss.detach()),
           'explicit_gradient':ge.tolist(),'naive_gradient':gn.tolist()}
    return {'torch_objective_and_gradient_cases':tested,'max_loss_error':max_loss,'max_gradient_error':max_grad,
            'naive_averaged_advantage_counterexample':naive,
            'token_contract':'Per-response token means, then equal response average; no subgroup-dependent random token denominator'}


def audit_score_noise(ch, raw, subgroup):
    cfg=raw['protocol']; k=cfg['reference_k'];a=cfg['reward_score_scale']
    ch.yes(len(raw['rows'])==288,'score-noise coverage')
    ch.yes(raw['actual_generated_responses']==0,'producer analytical moments only')
    # Real Gaussian score is verified by differentiating a normalized log density.
    for p in [.01,.25,.5,.9]:
        for c in cfg['score_noise_scales']:
            for r,y in [(0,-1.7),(1,.4)]:
                theta=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
                logit=math.log(p/(1-p))+a*theta
                logp=r*torch.nn.functional.logsigmoid(logit)+(1-r)*torch.nn.functional.logsigmoid(-logit)
                logp=logp-.5*(y-c*theta)**2
                score=torch.autograd.grad(logp,theta)[0].item()
                ch.close(score,a*(r-p)+c*y,label='valid joint-policy score')
    # Explicit subset-averaged coefficient vector: conditional Y variance is its norm squared.
    coefficient_cases=0
    for n,ks in [(4,2),(6,3),(8,8),(10,8)]:
        for ddof in [0,1]:
            u=subset_dp(n,ks,ddof)
            for s in range(n+1):
                rr=np.array([1]*s+[0]*(n-s),dtype=float)
                pos,neg,_=explicit_coefficients(rr,ks,ddof,0.)
                actual=float(np.sum(((pos+neg)/n)**2))
                expected=0. if s in [0,n] else float(u[s]**2*(1/s+1/(n-s)))
                ch.close(actual,expected,label='noise variance from actual subgroup coefficients')
                coefficient_cases+=1
    balanced=[]
    for row in raw['rows']:
        p,n,ddof,c=row['p'],row['n'],row['ddof'],row['c']
        pk,pn=bernoulli_counts(k,p),bernoulli_counts(n,p)
        hk,u=kernels(k,ddof),subset_dp(n,k,ddof)
        mean=pk@hk
        fs=a*a*(pk@((hk-mean)**2));us=a*a*(pn@((u-mean)**2))
        # Sum actual standardized advantages squared, not the closed-form producer identity.
        fixed_coeff_norm=[]
        for s in range(k+1):
            adv=advantages([1]*s+[0]*(k-s),ddof)
            fixed_coeff_norm.append(float(np.sum((adv/k)**2)))
        fn=float(pk@fixed_coeff_norm)
        unit=[]
        for s in range(n+1):
            if s in [0,n]: unit.append(0.)
            else:
                coefficients=np.r_[np.full(s,u[s]/s),np.full(n-s,-u[s]/(n-s))]
                unit.append(float(coefficients@coefficients))
        un=float(pn@unit);total=us+c*c*un;disjoint=(fs+c*c*fn)*k/n
        for name,val in [('mean',a*mean),('fixed8_mean',a*mean),('fixed8_signal_variance',fs),
                         ('fixed8_noise_unit_variance',fn),('subgroup_signal_variance',us),
                         ('subgroup_noise_unit_variance',un),('subgroup_total_variance',total),
                         ('matched_disjoint_variance',disjoint),('variance_ratio',total/disjoint)]:
            ch.close(row[name],val,label=name)
        ch.yes(row['generation_cost_both']==n)
        if p==.5 and n==64 and ddof==0:
            balanced.append({'c':c,'variance_ratio':total/disjoint})
    return {'rows':288,'explicit_coefficient_cases':coefficient_cases,'balanced_n64_ddof0':balanced,
            'interpretation':'Independent reward-irrelevant score noise reduces the binary count-only variance advantage; no learning or token claim.'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='structure_verification.json')
    args=parser.parse_args();output=HERE/args.output
    if output.parent.resolve()!=HERE.resolve() or output.exists(): raise ValueError('new same-directory output required')
    start=time.perf_counter(); before={f:digest(HERE/f) for f in FILES}
    raw=json.loads((HERE/'run_structure_01/results.json').read_text(encoding='utf-8'))
    noise=json.loads((HERE/'run_score_noise_01/results.json').read_text(encoding='utf-8'))
    ch=Checks()
    for data in [raw,noise]:
        for name,expected in data['source_hashes'].items():
            ch.yes(digest(HERE/name)==expected,'producer stored source hash')
    ch.yes(raw['protocol']==json.loads((HERE/'protocol_structure.json').read_text(encoding='utf-8')))
    ch.yes(noise['protocol']==json.loads((HERE/'protocol_score_noise.json').read_text(encoding='utf-8')))
    producer=load_module('structure_under_test','structure_probe.py')
    subgroup=load_module('subgroup_under_test','subgroup_loss.py')
    structure=audit_structure(ch,producer,raw)
    clipping=audit_clipping(ch,subgroup)
    noise_results=audit_score_noise(ch,noise,subgroup)
    for name,expected in before.items():ch.yes(digest(HERE/name)==expected,'immutable input '+name)
    result={'status':'passed','date':'2026-10-12','checks':ch.count,'maximum_absolute_comparison_error':ch.maximum_error,
            'elapsed_seconds':time.perf_counter()-start,'structure':structure,'clipping':clipping,
            'score_noise':noise_results,'input_hashes_before_and_after':before,'inputs_unchanged':True,
            'verifier_sha256':digest(Path(__file__)),
            'scope':'Exact/statistical reference and objective/gradient identities only. No learning benefit, novelty, GPU, token or wall-clock throughput conclusion.'}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','checks','maximum_absolute_comparison_error','elapsed_seconds']}))


if __name__=='__main__':main()
