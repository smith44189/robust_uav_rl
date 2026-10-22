"""Audit saved Stage 4 episodes and describe conditional sensitivity results.

No simulation or training. Goal bootstrap intervals condition on frozen policies;
they do not quantify training-seed uncertainty.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def bootstrap_difference(left, right, key="J_user"):
    a, b = {r["seed"]: r for r in left}, {r["seed"]: r for r in right}
    assert a.keys() == b.keys()
    for seed in a:
        assert a[seed]["target"] == b[seed]["target"]
    diffs = [a[s][key] - b[s][key] for s in sorted(a)]
    rng = random.Random(20260916)
    samples = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
    return dict(mean_difference=mean(diffs), goal_bootstrap_95=[samples[49], samples[1949]],
                goals=len(diffs), scope="Conditional on frozen policies; not training-seed uncertainty")


def analyze(output):
    plan, summary = read(output / "plan.json"), read(output / "summary.json")
    saved, counts = {}, {}
    max_identity = 0.
    jobs_by_stage = {"budget": plan["budget_jobs"], "eta_validation": plan["eta_validation_jobs"]}
    # Test job definitions are derived from validation-selected unique groups.
    selected = {s["group"] for s in read(output / "eta_selection.json")}
    for stage in ("budget", "eta_validation", "eta_test"):
        groups = defaultdict(list)
        paths = sorted((output / stage / "chunks").glob("*.json"))
        expected = {j["id"]: j for j in jobs_by_stage.get(stage, [])}
        if expected:
            assert {p.stem for p in paths} == expected.keys()
        for path in paths:
            chunk = read(path)
            group = path.stem.rsplit("__", 1)[0]
            if expected:
                job = expected[path.stem]
                assert chunk["seeds"] == job["seeds"]
                assert chunk["environment"] == job["env"]
                assert chunk["attack"] == job["attack"]
                assert chunk["checkpoint_sha256"] == job["policy"]["checkpoint_sha256"]
            assert [r["seed"] for r in chunk["episodes"]] == chunk["seeds"]
            for row in chunk["episodes"]:
                assert all(math.isfinite(row[k]) for k in ("J_user", "J_game", "sum_mu2", "discounted_sum_mu2"))
                delta = abs(row["J_user"] - row["J_game"] - chunk["environment"]["eta"] ** 2 * row["sum_mu2"])
                max_identity = max(max_identity, delta)
                assert delta < .02
                assert abs(row["mu_energy_m2s"] - row["sum_mu2"] / 30.) < 1e-5
            groups[group].extend(chunk["episodes"])
        for rows in groups.values():
            assert len(rows) == len({r["seed"] for r in rows})
        if stage == "eta_test":
            assert groups.keys() == selected
        goal_seeds = plan["attack_validation_seeds"] if stage == "eta_validation" else plan["attack_test_seeds"]
        for rows in groups.values():
            assert {r["seed"] for r in rows} == set(goal_seeds)
        saved[stage] = groups
        counts[stage] = dict(chunks=len(paths), episodes=sum(map(len, groups.values())))
    assert set(plan["attack_validation_seeds"]).isdisjoint(plan["attack_test_seeds"])
    budget = {(r["policy"], r["config"], r["attack"]): r for r in summary["budget"]}
    comparisons = []
    for policy in ("rarl30_s1", "rddpg30_s1"):
        for attack in ("uniform", "fixed_corner", "fixed_up", "shared_BR_rddpg30_s1"):
            base = f"{policy}__baseline__{attack}"
            for config in ("box_half", "box_double", "box_isotropic", "rate025"):
                other = f"{policy}__{config}__{attack}"
                comparisons.append(dict(policy=policy, attack=attack, config=config,
                    **bootstrap_difference(saved["budget"][other], saved["budget"][base])))
    model_pairs = [dict(attack=a, **bootstrap_difference(
        saved["budget"][f"rddpg30_s1__baseline__{a}"],
        saved["budget"][f"rarl30_s1__baseline__{a}"]))
        for a in ("clean", "uniform", "fixed_corner", "shared_BR_rarl30_s1", "shared_BR_rddpg30_s1")]
    eta_diagnostics = []
    for policy in ("rarl30_s1", "rddpg30_s1"):
        metas = [m for m in plan["eta_meta"] if m["policy"]["id"] == policy]
        previous_score, previous_energy = float("inf"), float("inf")
        clean = saved["eta_validation"][policy + "__clean"]
        for result in [r for r in summary["eta"] if r["policy"] == policy]:
            eta = result["eta"]
            def score(meta, seeds=None):
                rows = saved["eta_validation"][meta["group"]]
                if seeds is not None:
                    rows = [r for r in rows if r["seed"] in seeds]
                return mean(r["discounted_J_user"] - eta ** 2 * r["discounted_sum_mu2"] for r in rows)
            ranked = sorted(metas, key=lambda m: (-score(m), m["attack"]["id"]))
            assert ranked[0]["group"] == result["group"]
            best = score(ranked[0])
            rows = saved["eta_validation"][ranked[0]["group"]]
            energy = mean(r["discounted_sum_mu2"] for r in rows)
            assert best <= previous_score + 1e-8 and energy <= previous_energy + 1e-8
            previous_score, previous_energy = best, energy
            block_winners = []
            for i in range(0, len(plan["attack_validation_seeds"]), 10):
                seeds = set(plan["attack_validation_seeds"][i:i+10])
                winner = sorted(metas, key=lambda m: (-score(m, seeds), m["attack"]["id"]))[0]
                block_winners.append(winner["attack"]["id"])
            full_eta0 = mean(r["discounted_J_user"] for r in rows)
            test_rows = saved["eta_test"][result["group"]]
            test_clean = saved["budget"][policy + "__baseline__clean"]
            clean_index = {r["seed"]: r for r in test_clean}
            test_index = {r["seed"]: r for r in test_rows}
            assert clean_index.keys() == test_index.keys()
            test_gain = mean(test_index[s]["discounted_J_user"]
                             - eta**2 * test_index[s]["discounted_sum_mu2"]
                             - clean_index[s]["discounted_J_user"] for s in clean_index)
            eta_diagnostics.append(dict(policy=policy, eta=eta, winner=ranked[0]["attack"],
                validation_score=best, runner_up=ranked[1]["attack"]["id"],
                runner_up_gap=best-score(ranked[1]),
                gain_over_clean=best-mean(r["discounted_J_user"] for r in clean),
                discounted_energy=energy, energy_penalty_share=eta**2*energy/full_eta0,
                test_game_gain_over_clean=test_gain,
                validation_block_winners=block_winners))
    data = dict(created_utc=datetime.now(timezone.utc).isoformat(), audit=dict(
        counts=counts, maximum_game_identity_error=max_identity,
        validation_test_disjoint=True, selected_validation_score_and_energy_monotone=True),
        budget_paired_comparisons=comparisons, baseline_rddpg_minus_rarl=model_pairs,
        eta_selection_diagnostics=eta_diagnostics)
    (output / "interpretation_audit.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(dict(audit=data["audit"], eta_selection_diagnostics=eta_diagnostics), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    analyze(parser.parse_args().output.resolve())
