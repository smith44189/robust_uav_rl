"""Exact binary-group target screen and existing roulette reference."""
from __future__ import annotations
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def h(count, size, ddof=0):
    proportion = np.asarray(count,dtype=float)/size
    return np.sqrt(proportion*(1-proportion))*np.sqrt((size-ddof)/size)


def hard(path, method, ddof):
    size = len(path)
    for m in range(2,size+1):
        successes = int(sum(path[:m]))
        mixed = 0 < successes < m
        if method == "first_mixed_min2" and mixed:
            return float(h(successes,m,ddof)),m
        if method == "first_mixed_min4" and m>=4 and mixed:
            return float(h(successes,m,ddof)),m
        if method == "fixed8_abandon_homogeneous4" and m==4 and not mixed:
            return 0.,m
    return float(h(sum(path),size,ddof)),size


def main():
    cfg = json.loads((HERE/"protocol.json").read_text(encoding="utf-8"))
    source_hashes = {f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ["protocol.json","stopping_probe.py"]}
    out = HERE/"run_01"
    out.mkdir(exist_ok=False)
    paths = np.asarray(list(itertools.product([0,1],repeat=cfg["group_size"])),dtype=int)
    counts = paths.sum(axis=1)
    rows = []
    checks = 0
    for ddof in cfg["ddofs"]:
        target = h(counts,cfg["group_size"],ddof)
        prefix = h(paths[:,:cfg["prefix"]].sum(axis=1),cfg["prefix"],ddof)
        homogeneous = (paths[:,:cfg["prefix"]].sum(axis=1) == 0)|(paths[:,:cfg["prefix"]].sum(axis=1) == cfg["prefix"])
        for p in cfg["probabilities"]:
            probabilities = p**counts*(1-p)**(cfg["group_size"]-counts)
            assert abs(probabilities.sum()-1)<1e-13
            checks+=1
            mean = float(probabilities@target)
            variance = float(probabilities@(target-mean)**2)
            rows.append({"p":p,"ddof":ddof,"method":"fixed8","mean":mean,"variance":variance,
                         "expected_cost":8.,"cost_variance":8*variance,"target_bias":0.})
            for method in cfg["hard_methods"]:
                outcomes = [hard(path,method,ddof) for path in paths]
                values,costs = map(np.asarray,zip(*outcomes))
                method_mean = float(probabilities@values)
                method_variance = float(probabilities@(values-method_mean)**2)
                cost = float(probabilities@costs)
                rows.append({"p":p,"ddof":ddof,"method":method,"mean":method_mean,"variance":method_variance,
                             "expected_cost":cost,"cost_variance":cost*method_variance,
                             "target_bias":method_mean-mean,"mean_ratio_to_fixed8":method_mean/mean,
                             "target_preserving":False})
            for mode in cfg["coin_modes"]:
                for prob in cfg["continuations"]:
                    q = np.where(homogeneous if mode == "homogeneous" else ~homogeneous,prob,1.)
                    # Ecoin[Z|fullpath]=h8; extra conditional variance is
                    # (1/q-1)*(h8-h4)^2. Coin precedes all suffix generation.
                    extra = float(probabilities@((1/q-1)*(target-prefix)**2))
                    cost = float(cfg["prefix"]+(cfg["group_size"]-cfg["prefix"])*(probabilities@q))
                    rr_variance = variance+extra
                    checks+=1
                    rows.append({"p":p,"ddof":ddof,"method":f"roulette_{mode}_q{prob:g}","mean":mean,
                                 "variance":rr_variance,"expected_cost":cost,"cost_variance":cost*rr_variance,
                                 "cost_variance_ratio_to_fixed8":cost*rr_variance/(8*variance),
                                 "target_bias":0.,"extra_randomization_variance":extra,"target_preserving":True,
                                 "continuation_mode":mode,"continuation":prob})
    counterexamples = []
    for ddof in cfg["ddofs"]:
        for method in cfg["hard_methods"]:
            rr = [r for r in rows if r["method"]==method and r["ddof"]==ddof]
            high,low = max(rr,key=lambda r:r["mean_ratio_to_fixed8"]),min(rr,key=lambda r:r["mean_ratio_to_fixed8"])
            fx = {r["p"]:r for r in rows if r["method"]=="fixed8" and r["ddof"]==ddof}
            ratio_fixed = fx[high["p"]]["mean"]/fx[low["p"]]["mean"]
            ratio_hard = high["mean"]/low["mean"]
            slope = .5*(ratio_fixed+ratio_hard)
            fixed_gradient = .5*(-fx[high["p"]]["mean"]+slope*fx[low["p"]]["mean"])
            hard_gradient = .5*(-high["mean"]+slope*low["mean"])
            reward_gradient = .5*(-high["p"]*(1-high["p"])+slope*low["p"]*(1-low["p"]))
            assert fixed_gradient>0 and hard_gradient<0
            checks+=1
            counterexamples.append({"method":method,"ddof":ddof,"prompts":[{"p":high["p"],"slope":-1.},
                                                                                  {"p":low["p"],"slope":slope}],
                                    "prompt_probabilities":[.5,.5],"fixed8_expected_update":fixed_gradient,
                                    "hard_expected_update":hard_gradient,"true_reward_gradient":reward_gradient,
                                    "scope":"Constructed from exact enumerated moments, not an independently discovered training outcome"})
    mc = []
    rng = np.random.default_rng(cfg["seed"])
    for p in cfg["mc_probabilities"]:
        for q0 in cfg["mc_continuations"]:
            n = cfg["mc_groups"]
            before = (rng.random((n,4))<p).astype(int)
            before_count = before.sum(axis=1)
            homogeneous = (before_count==0)|(before_count==4)
            q = np.where(homogeneous,q0,1.)
            survives = rng.random(n)<q
            after = (rng.random((int(survives.sum()),4))<p).sum(axis=1)
            values = h(before_count,4)
            values[survives]+=(h(before_count[survives]+after,8)-values[survives])/q[survives]
            exact = next(r for r in rows if r["p"]==p and r["ddof"]==0 and r["method"]==f"roulette_homogeneous_q{q0:g}")
            standard_error = np.sqrt(exact["variance"]/n)
            observed = float(values.mean())
            assert abs(observed-exact["mean"])<6*standard_error
            checks+=1
            mc.append({"p":p,"q":q0,"groups":n,"observed_mean":observed,"exact_mean":exact["mean"],
                       "exact_standard_error":standard_error,"actual_binary_actions":int(4*n+4*survives.sum()),
                       "observed_mean_cost":float(4+4*survives.mean()),"expected_cost":exact["expected_cost"],
                       "coin_decided_before_suffix_generation":True})
    assert all(hashlib.sha256((HERE/f).read_bytes()).hexdigest()==digest for f,digest in source_hashes.items())
    result = {"status":"completed","protocol":cfg,"rows":rows,"constructed_counterexamples":counterexamples,
              "monte_carlo_checks":mc,"checks":checks,"source_hashes":source_hashes,
              "actual_binary_action_samples":sum(r["actual_binary_actions"] for r in mc),
              "enumeration_is_not_charged_as_simulation":True,"novelty_or_llm_performance_claim":False}
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"rows":len(rows),"counterexamples":counterexamples,"actual_samples":result["actual_binary_action_samples"]},indent=2))


if __name__=="__main__":main()
