"""Exact four-state audit of local versus whole-window importance weighting.

This verifies standard change-of-measure identities, not a new RL algorithm.
No learning, simulation sampling, or access to old result files is performed.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
import json
import math
from pathlib import Path


def pack(x):
    return {"fraction": str(x), "float": float(x)}


def initial(kind, s, e):
    if kind == "independent":
        return F(1, 4)
    same = F(9, 20) if kind == "correlated" else F(1, 20)
    other = F(1, 20) if kind == "correlated" else F(9, 20)
    return same if s == e else other


def behavior(a, e):
    return F(9, 10) if a == e else F(1, 10)


def exo(enext, e):
    return F(3, 4) if enext == e else F(1, 4)


def enumerate_paths(kind):
    rows = []
    for s0, e0, a0, e1, a1, e2 in product(range(2), repeat=6):
        s1, s2 = s0 ^ a0, s0 ^ a0 ^ a1
        env = initial(kind, s0, e0) * exo(e1, e0) * exo(e2, e1)
        b0, b1 = behavior(a0, e0), behavior(a1, e1)
        pb, pu = env * b0 * b1, env * F(1, 4)
        rows.append({
            "path": (s0, e0, a0, s1, e1, a1, s2, e2),
            "tuple": (s0, e0, a0, s2, e2),
            "b": pb, "u": pu,
            "local": pb * F(1, 2) / b0,
            "full": pb * F(1, 2) / b0 * F(1, 2) / b1,
            "w": F(1, 4) / (b0 * b1)
        })
    return rows


def posterior(rows, measure, s0, e0, s2, e2):
    selected = [r for r in rows if (r["path"][0], r["path"][1],
                r["path"][6], r["path"][7]) == (s0, e0, s2, e2)]
    den = sum(r[measure] for r in selected)
    return sum(r[measure] for r in selected if r["path"][2] == 0) / den


def aggregate(rows, measure):
    out = defaultdict(F)
    for r in rows:
        out[r["tuple"]] += r[measure]
    return dict(out)


def run():
    checks = 0
    cases = []
    for kind in ("independent", "correlated", "anticorrelated"):
        rows = enumerate_paths(kind)
        for measure in ("b", "u", "local", "full"):
            assert sum(r[measure] for r in rows) == 1
            checks += 1
        for r in rows:
            assert r["full"] == r["u"]
            checks += 1
        jb, ju, jl, jf = [aggregate(rows, m) for m in ("b", "u", "local", "full")]
        # Exact endpoint-conditioned IS (an evaluation-only oracle here).
        wc = {k: ju[k] / jb[k] for k in jb}
        for k in jb:
            assert jb[k] * wc[k] == ju[k] == jf[k]
            checks += 1
        full_second = sum(r["b"] * r["w"] ** 2 for r in rows)
        cond_second = sum(jb[k] * wc[k] ** 2 for k in jb)
        assert full_second == F(625, 81)
        assert cond_second <= full_second
        checks += 2
        post = []
        for s0, e0, s2, e2 in product(range(2), repeat=4):
            pf = posterior(rows, "full", s0, e0, s2, e2)
            pu = posterior(rows, "u", s0, e0, s2, e2)
            pl = posterior(rows, "local", s0, e0, s2, e2)
            assert pf == pu == F(1, 2)
            expected_local = F(1, 2) if e0 != e2 else (
                F(41, 50) if s0 ^ s2 == e0 else F(9, 50))
            assert pl == expected_local
            checks += 2
            post.append({"condition": {"s0": s0, "e0": e0, "s2": s2, "e2": e2},
                         "P_a0_eq_0_local": pack(pl), "P_a0_eq_0_full": pack(pf)})
        # The target inverse predictor is 1/2 for every endpoint pair.
        # Under local weighting, access to nuisance endpoints yields lower Bayes
        # log loss than endogenous endpoints alone. Correlated starts may also
        # induce a local-weighting shortcut through the initial endogenous state.
        local_conditional_entropy = 0.0
        for s0, e0, s2, e2 in product(range(2), repeat=4):
            p = posterior(rows, "local", s0, e0, s2, e2)
            mass = sum(r["local"] for r in rows if
                       (r["path"][0], r["path"][1], r["path"][6], r["path"][7])
                       == (s0, e0, s2, e2))
            entropy = -float(p) * math.log(float(p)) - float(1-p) * math.log(float(1-p))
            local_conditional_entropy += float(mass) * entropy
        # With correlated starts, endogenous-only prediction can retain a shortcut
        # via s0. Compute its actual Bayes entropy rather than assume 1/2.
        endogenous_entropy = 0.0
        for s0, s2 in product(range(2), repeat=2):
            selected = [r for r in rows if (r["path"][0], r["path"][6]) == (s0, s2)]
            mass = sum(r["local"] for r in selected)
            p = sum(r["local"] for r in selected if r["path"][2] == 0) / mass
            entropy = -float(p)*math.log(float(p))-float(1-p)*math.log(float(1-p))
            endogenous_entropy += float(mass) * entropy
        assert endogenous_entropy > local_conditional_entropy
        checks += 1
        tv = sum(abs(jl[k] - ju[k]) for k in ju) / 2
        cases.append({
            "initial_distribution": kind,
            "number_of_paths": len(rows),
            "full_window_exactly_matches_target_every_path": True,
            "first_action_only_tuple_total_variation_from_target": pack(tv),
            "full_window_weight_second_moment": pack(full_second),
            "oracle_endpoint_conditional_weight_second_moment": pack(cond_second),
            "local_weighting_Bayes_log_loss_full_observations": local_conditional_entropy,
            "local_weighting_Bayes_log_loss_endogenous_only": endogenous_entropy,
            "local_weighting_nuisance_prediction_gain_nats": endogenous_entropy-local_conditional_entropy,
            "posterior_checks": post
        })
    output = {
        "purpose": "Exact standard-IPW scope audit; not a new representation method or learning experiment",
        "model": {"state": "x=(s,e), s,e in {0,1}", "endogenous": "s_next=s XOR a",
                  "exogenous_flip_probability": "1/4", "behavior_P_a_eq_e": "9/10",
                  "target": "two independent uniform actions from the same initial distribution"},
        "checks": checks, "all_checks_passed": True, "arithmetic": "Fraction except descriptive log-loss values",
        "cases": cases,
        "scope": [
            "Every endogenous state is reachable and all behavior action probabilities are positive.",
            "Exogenous dynamics are irreducible and aperiodic; the example does not rely on constant noise.",
            "Exact factor labels and model probabilities are used only to audit identities, not as inputs to a proposed learner.",
            "The target retains the observed starting distribution, including any s,e correlation.",
            "No representation recovery, adaptive intervention advantage, new theorem, or sample-efficiency result is established.",
            "Oracle conditional weights are unavailable to a practical learner unless separately estimated; they illustrate why raw trajectory-weight variance is an incomplete baseline."
        ]
    }
    dest = Path(__file__).with_name("observation_ipw_probe_results.json")
    dest.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_checks_passed": True, "checks": checks, "output": str(dest),
                      "first_case": {k:v for k,v in cases[0].items() if k != "posterior_checks"}}, indent=2))


if __name__ == "__main__":
    run()
