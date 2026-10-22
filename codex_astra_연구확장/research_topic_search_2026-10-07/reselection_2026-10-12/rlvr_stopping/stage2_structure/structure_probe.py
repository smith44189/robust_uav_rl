"""Existing-estimator cost frontiers and an exact subgroup reference."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def h(s,n,ddof):
    x=np.asarray(s,dtype=float)/n
    return np.sqrt(x*(1-x))*np.sqrt((n-ddof)/n)


def binomial(n,p):
    return np.asarray([math.comb(n,s)*p**s*(1-p)**(n-s) for s in range(n+1)])


def count_oracle(v0,m,probabilities,residual_moments,k):
    """Enumerate all possible capped stationary faces via sorted a_i/d_i.

    A can be negative. At a global minimum, positive free coordinates satisfy
    q=t*sqrt(a/d), capped coordinates are the larger ratios. The objective
    diverges as q_i->0 when a_i>0 and m>0. All admissible stationary/boundary
    candidates, including q=1, are compared. This solves only this family.
    """
    a=probabilities*residual_moments
    d=probabilities*(k-m)
    order=np.argsort(a/d)[::-1]
    A=v0-float(a.sum())
    candidates=[]
    for capped in range(len(a)+1):
        upper,free=order[:capped],order[capped:]
        q=np.ones(len(a))
        if len(free):
            adjusted_A=A+float(a[upper].sum())
            adjusted_cost=m+float(d[upper].sum())
            if adjusted_A<=0:continue
            t=np.sqrt(adjusted_cost/adjusted_A)
            free_q=t*np.sqrt(a[free]/d[free])
            if np.any(free_q>1+1e-10):continue
            if len(upper) and np.any(t*np.sqrt(a[upper]/d[upper])<1-1e-10):continue
            q[free]=np.minimum(1,free_q)
        v=A+float((a/q).sum())
        cost=m+float(d@q)
        candidates.append({"q_by_count":q.tolist(),"variance":v,"cost":cost,"cost_variance":v*cost,
                           "capped_counts":upper.tolist()})
    if not candidates:raise AssertionError("missing full-cost candidate")
    best=min(candidates,key=lambda x:x["cost_variance"])
    best.update(admissible_faces=len(candidates),A=A,ratio_to_fixed8=best["cost_variance"]/(k*v0))
    return best


def u_values(n,k,ddof):
    """Average all size-k kernels conditional on the n-sample success count."""
    values=[]
    denominator=math.comb(n,k)
    for successes in range(n+1):
        values.append(sum(math.comb(successes,s)*math.comb(n-successes,k-s)*float(h(s,k,ddof))/denominator
                          for s in range(max(0,k-(n-successes)),min(k,successes)+1)))
    return np.asarray(values)


def main():
    cfg=json.loads((HERE/"protocol_structure.json").read_text(encoding="utf-8"))
    sources={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ["structure_probe.py","protocol_structure.json"]}
    out=HERE/"run_structure_01";out.mkdir(exist_ok=False)
    k=cfg["reference_k"]
    oracle_rows,subgroup_rows=[],[]
    for ddof in cfg["ddofs"]:
        target=h(np.arange(k+1),k,ddof)
        for p in cfg["probabilities"]:
            pk=binomial(k,p)
            mean=float(pk@target);v0=float(pk@(target-mean)**2)
            for m in cfg["prefix_sizes"]:
                pm,pr=binomial(m,p),binomial(k-m,p)
                residuals=np.asarray([float(pr@(h(s+np.arange(k-m+1),k,ddof)-h(s,m,ddof))**2) for s in range(m+1)])
                best=count_oracle(v0,m,pm,residuals,k)
                oracle_rows.append({"p":p,"ddof":ddof,"prefix":m,"fixed_mean":mean,"fixed_variance":v0,
                                    "prefix_count_probabilities":pm.tolist(),"conditional_residual_second_moments":residuals.tolist(),
                                    "oracle":best,"privileged":True,"single_prompt_family_only":True})
            for n in cfg["supergroup_sizes"]:
                values=u_values(n,k,ddof);pn=binomial(n,p)
                mu=float(pn@values);var=float(pn@(values-mu)**2)
                baseline_variance=v0/(n/k)
                assert abs(mu-mean)<2e-13
                assert var<=baseline_variance+1e-13
                subgroup_rows.append({"p":p,"ddof":ddof,"n":n,"reference_k":k,"mean":mu,"reference_mean":mean,
                                      "variance":var,"matched_disjoint_variance":baseline_variance,
                                      "generation_cost_both":n,"cost_variance_ratio":var/baseline_variance,
                                      "number_of_subgroups":math.comb(n,k),"hypergeometric_values":values.tolist(),
                                      "target_preserved":True,"classical_statistical_reference":True})
    optimizer={"G":.25,"prefix_H":-1.,"q":.25,"Z_values":[-1.,4.],"probabilities":[.75,.25],
               "E_G":.25,"E_Z":.25,"E_clip1_G":.25,"E_clip1_Z":-.5,
               "E_first_adam_G":.25/(.25+1e-8),"E_first_adam_Z":.75*(-1/(1+1e-8))+.25*(4/(4+1e-8)),
               "scope":"Generic roulette counterexample, not an actual GRPO group or training result"}
    result={"status":"completed","protocol":cfg,"oracle_rows":oracle_rows,"subgroup_rows":subgroup_rows,
            "optimizer_counterexample":optimizer,"source_hashes":sources,"actual_rollouts_generated":0,
            "numerical_enumeration_only":True,"new_algorithm_claim":False}
    assert all(hashlib.sha256((HERE/f).read_bytes()).hexdigest()==v for f,v in sources.items())
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"oracle_min_ratio":min(r["oracle"]["ratio_to_fixed8"] for r in oracle_rows),
                      "subgroup_min_ratio":min(r["cost_variance_ratio"] for r in subgroup_rows),
                      "oracle_rows":len(oracle_rows),"subgroup_rows":len(subgroup_rows)}))


if __name__=="__main__":main()
