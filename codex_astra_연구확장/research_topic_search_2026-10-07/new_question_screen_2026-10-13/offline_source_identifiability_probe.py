"""Exact source-coverage counterexample; no sampled trajectories or new theorem claim.

The target is the stagewise mean MDP, NOT the episode-level source mixture.
Source Z is observed and persistent. Reward is known and common to all models.
This violates the stage-independent source-perturbation assumption of HetPEVI.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import math


def source_model(z, sign, gap):
    assert z in (0, 1) and sign in (-1, 1) and F(0) < gap < F(1, 2)
    risky = F(1, 2) if z == 0 else F(1, 2) + sign * gap
    return {
        0: {("start", 0): {"A": F(1-z), "B": F(z)}},
        1: {
            ("A", 0): {"good": F(1, 2), "bad": F(1, 2)},
            ("A", 1): {"good": risky, "bad": 1-risky},
            ("B", 0): {"good": F(0), "bad": F(1)},
            ("B", 1): {"good": F(0), "bad": F(1)},
        },
    }


def mean_model(sign, gap):
    models = [source_model(z, sign, gap) for z in (0, 1)]
    return {
        h: {sa: {s: sum(m[h][sa][s] for m in models)/2 for s in models[0][h][sa]}
            for sa in models[0][h]}
        for h in (0, 1)
    }


def value(model, risky_probability):
    """Two transitions then known terminal reward 1{good}; total horizon H=3."""
    return sum(ps * sum(pa * model[1][(s, a)]["good"]
                       for a, pa in ((0, 1-risky_probability), (1, risky_probability)))
               for s, ps in model[0][("start", 0)].items())


def logged_law(sign, gap, reset=F(0)):
    """One source episode; Z observed, actions at A/B uniformly random.

    Optional reset is NEW intervention access: source1 reaches A with reset
    probability, independently of unobserved terminal transition noise.
    It is not available in the original offline problem.
    """
    law = {}
    for z in (0, 1):
        model = source_model(z, sign, gap)
        first = {"A": F(1), "B": F(0)} if z == 0 else {"A": reset, "B": 1-reset}
        for state, ps in first.items():
            for action in (0, 1):
                for terminal, pt in model[1][(state, action)].items():
                    law[(z, state, action, terminal)] = F(1, 2) * ps * F(1, 2) * pt
    return law


def main():
    checks = 0
    def check(condition):
        nonlocal checks
        checks += 1
        assert condition

    results = []
    repair = []
    for gap in (F(1, 8), F(1, 4), F(3, 8)):
        minus, plus = logged_law(-1, gap), logged_law(1, gap)
        check(sum(minus.values()) == sum(plus.values()) == 1)
        check(minus == plus)
        support = sorted({(s, a) for (_, s, a, _), p in minus.items() if p > 0})
        check(support == [("A", 0), ("A", 1), ("B", 0), ("B", 1)])
        vals = {}
        for sign in (-1, 1):
            model = mean_model(sign, gap)
            safe, risky = value(model, F(0)), value(model, F(1))
            check(safe == F(1, 4))
            check(risky-safe == sign*gap/4)
            episode_mixture = sum(value(source_model(z, sign, gap), F(1)) for z in (0, 1))/2
            check(episode_mixture == F(1, 4))
            vals[str(sign)] = {"target_mean_mdp_safe": str(safe), "target_mean_mdp_risky": str(risky),
                              "risky_minus_safe": str(risky-safe), "episode_mixture_risky": str(episode_mixture)}
        grid = [F(i, 16) for i in range(17)]
        worst_values = [min(value(mean_model(s, gap), p) for s in (-1, 1)) for p in grid]
        worst_regrets = [max(max(value(mean_model(s, gap), F(a)) for a in (0, 1))
                             - value(mean_model(s, gap), p) for s in (-1, 1)) for p in grid]
        check(grid[worst_values.index(max(worst_values))] == 0)
        check(grid[worst_regrets.index(min(worst_regrets))] == F(1, 2))
        check(min(worst_regrets) == gap/8)
        results.append({"gap": str(gap), "equal_full_logged_laws": True,
                        "collectively_covered_rows": support, "world_values": vals,
                        "ordinary_maximin_safe_policy_value": str(max(worst_values)),
                        "minimax_regret_randomized_policy_probability": "1/2",
                        "minimax_regret": str(min(worst_regrets))})
        for reset in (F(0), F(1, 16), F(1, 4), F(1)):
            p, q = logged_law(-1, gap, reset), logged_law(1, gap, reset)
            tv = sum(abs(p[k]-q[k]) for k in p)/2
            check(tv == reset*gap/2)
            kl = sum(float(p[k])*math.log(float(p[k]/q[k])) for k in p if p[k] > 0)
            formula = float(reset*gap/2)*math.log(float((F(1, 2)+gap)/(F(1, 2)-gap)))
            check(abs(kl-formula) < 1e-14)
            check((p == q) == (reset == 0))
            repair.append({"gap": str(gap), "reset_probability": str(reset),
                           "joint_trajectory_tv": str(tv), "joint_trajectory_kl": kl,
                           "kl_formula": "reset*gap/2 * log((1/2+gap)/(1/2-gap))"})

    source = Path(__file__).resolve()
    out = {
        "date": "2026-10-13", "status": "passed", "checks": checks,
        "scientific_status": "Elementary identification/coverage kill test, not a novel result or a refutation of a cited theorem.",
        "model": {
            "horizon": 3, "observed_source": "Z uniform on {0,1}, persistent within a source",
            "logging": "At stage1 source0 goes to A and source1 to B; stage2 logs both actions uniformly; stage3 reward is known 1{good}.",
            "missing_row": "Source1 A/risky transition is never observed. It is 1/2-gap or 1/2+gap in two worlds; every observed row is identical.",
            "target": "The stagewise mean MDP, with P_h=E_Z P_h^Z. This allows source0's first-stage route and source1's second-stage row to combine.",
            "not_target": "An episode drawn from the unchanged latent-source mixture has risky value1/4 in BOTH worlds. Confusing this with the stagewise mean MDP creates a false deployment claim.",
            "independence": "The source model components at different stages are correlated. This is outside Shi et al.2023 Assumption2.1, which samples source reward/transition components independently over source and stage.",
        },
        "exact_results": results,
        "reset_access_diagnostic": repair,
        "interpretation": [
            "Infinite samples and source IDs do not identify target policy order when a relevant source-specific row has zero coverage. Collective unconditioned row coverage is insufficient without another source-transport assumption.",
            "Known random resets restore the missing row but change data access. The KL scales as 2*reset*gap^2 for small gap, giving the familiar inverse-overlap testing cost rather than a new RL rate.",
            "Ordinary model-set maximin already chooses the safe action; minimax regret randomization is another standard decision objective. Neither is a proposed novel algorithm.",
        ],
        "random_draws": 0, "generated_policy_responses": 0, "training_updates": 0,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    destination = source.with_name("offline_source_identifiability_results.json")
    if destination.exists():
        raise FileExistsError("Preserve the frozen existing result")
    destination.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"status": out["status"], "checks": checks, "random_draws": 0,
                      "example_gap1over4": results[1], "source_sha256": out["source_sha256"]}))


if __name__ == "__main__":
    main()
