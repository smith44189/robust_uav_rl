"""Frozen 44-case finite-game screening; every attack value is optimized, not sampled."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import shutil
from time import perf_counter

import numpy as np
import scipy

from game import GameSpec, build_game, solve_game
from baselines import (QueryOnlyDP, SupportLookahead, query_equalities,
                       realization_from_behavior, evaluate_policy)

ROOT = Path(__file__).resolve().parent


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def cases():
    for horizon, probabilities, cs, bs in [(3, [.1, .25], [0, 1, 2], [0, 1, 2]),
                                          (4, [.25], [1, 2], [1, 2])]:
        for p in probabilities:
            for task in ["uniform", "delayed"]:
                weights = [1.] * horizon if task == "uniform" else [.2] * (horizon - 1) + [1.]
                for c in cs:
                    for b in bs:
                        name = f"h{horizon}_p{int(p * 100):02d}_{task}_c{c}_b{b}"
                        yield name, task, GameSpec(horizon, p, weights, c, b)


def save_solution(folder, label, solution):
    vectors = {k: v for k, v in solution.items() if isinstance(v, np.ndarray)
               and k not in ("defenderrealization", "attackerrealization")}
    filename = label + ".npz"
    np.savez_compressed(folder / filename, **vectors)
    record = {k: v for k, v in solution.items() if not isinstance(v, np.ndarray)}
    record["policy_file"] = filename
    return record


def run_case(name, task, spec, folder, cache):
    folder.mkdir()
    started = perf_counter()
    game = build_game(spec)
    if game.stats["terminal_nodes"] > 2_000_000:
        raise RuntimeError("Predeclared game size limit")
    methods = {}
    full = solve_game(game, options={"time_limit": 180.})
    methods["full_history_optimal"] = save_solution(folder, "full_history_optimal", full)
    fixed = []
    for times in combinations(range(spec.horizon), spec.query_budget):
        restriction = query_equalities(game, lambda info: float(info["t"] in times))
        solution = solve_game(game, defender_equalities=restriction, options={"time_limit": 180.})
        record = save_solution(folder, "fixed_" + "_".join(map(str, times)), solution)
        record["fixed_schedule"] = list(times)
        fixed.append(record)
    methods["best_fixed_schedule"] = min(fixed, key=lambda r: r["value"]).copy()
    methods["best_fixed_schedule"]["selection_scope"] = "All fixed schedules at this same known game; no held-out generalization claim"
    # Histories inconsistent with the forced schedule may have b > stages left.
    # Their parent realization is zero; define a legal off-path action as well.
    restriction = query_equalities(game, lambda info: min(1., info["remaining_queries"] / (spec.horizon - info["t"])))
    online = solve_game(game, defender_equalities=restriction, options={"time_limit": 180.})
    methods["online_uniform_schedule"] = save_solution(folder, "online_uniform_schedule", online)
    # Build the classical controllers on the SAME observable-history infosets.
    for label, policy in [("query_only_dp", QueryOnlyDP(spec)),
                          ("support_lookahead_1", SupportLookahead(spec, 1, cache)),
                          ("support_lookahead_2", SupportLookahead(spec, 2, cache))]:
        construction_start = perf_counter()
        x = realization_from_behavior(game, policy)
        construction_seconds = perf_counter() - construction_start
        evaluated = evaluate_policy(game, x)
        evaluated["defender_realization"] = x
        evaluated["construction_seconds"] = construction_seconds
        if isinstance(policy, QueryOnlyDP):
            analytic = policy.value(0, policy.p, spec.query_budget)[0]
            assert abs(float(analytic) - evaluated["value"]) < 1e-7
            evaluated["query_only_bayes_dp_value"] = str(analytic)
            evaluated["dp_cache_states"] = policy.value.cache_info().currsize
        else:
            evaluated["new_local_lp_count"] = policy.new_solve_count
            evaluated["new_local_lp_seconds"] = policy.new_solve_seconds
            evaluated["information_set_calls"] = policy.calls
        methods[label] = save_solution(folder, label, evaluated)
    optimum = methods["full_history_optimal"]["value"]
    for label, row in methods.items():
        row["excess_over_optimum"] = row["value"] - optimum
        row["relative_excess"] = (row["value"] - optimum) / optimum if optimum > 1e-10 else None
        assert row["excess_over_optimum"] >= -1e-7, (name, label, optimum, row["value"])
    total = perf_counter() - started
    result = {"case_id": name, "task": task, "spec": asdict(spec), "game_stats": game.stats,
              "methods": methods, "fixed_schedules": fixed, "case_seconds": total,
              "resource_limit_exceeded": total > 180., "status": "completed"}
    save(folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "run_01")
    parser.add_argument("--case-limit", type=int, default=None,
                        help="Engineering subset only; omitted for the frozen main grid")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "cases").mkdir()
    shutil.copy2(ROOT / "protocol.json", out / "protocol.json")
    sources = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
               for name in ["game.py", "baselines.py", "run_grid.py", "protocol.json"]}
    save(out / "source_manifest.json", sources)
    save(out / "environment.json", {"python": platform.python_version(), "numpy": np.__version__,
                                     "scipy": scipy.__version__, "platform": platform.platform()})
    grid = list(cases())
    if args.case_limit is not None:
        grid = grid[:args.case_limit]
    save(out / "case_manifest.json", [{"case_id": n, "task": t, "spec": asdict(s)} for n, t, s in grid])
    start = perf_counter()
    results, cache = [], {}
    for index, (name, task, spec) in enumerate(grid):
        save(out / "status.json", {"status": "running", "completed": index, "total": len(grid), "current_case": name})
        result = run_case(name, task, spec, out / "cases" / name, cache)
        results.append(result)
        print(json.dumps({"case": name, "seconds": round(result["case_seconds"], 3),
                          "values": {k: round(v["value"], 7) for k, v in result["methods"].items()}}), flush=True)
    # Retain local planner behavior and certificates' residual summaries for audit.
    local_records = []
    for key, entry in cache.items():
        local_records.append({"key": repr(key), "seconds": entry["seconds"], "value": entry["value"],
                              "maximum_residual": entry["maximum_residual"], "stats": entry["stats"],
                              "policy": [{"slot": list(slot), "probabilities": probs} for slot, probs in entry["policy"].items()]})
    save(out / "local_planner_cache.json", local_records)
    save(out / "results.json", results)
    for name, expected in sources.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, "Source changed during run"
    save(out / "status.json", {"status": "completed", "cases": len(results), "main_grid": args.case_limit is None,
                               "elapsed_seconds": perf_counter() - start, "completed_utc": datetime.now(timezone.utc).isoformat(),
                               "local_planner_games": len(cache), "local_planner_total_seconds": sum(v["seconds"] for v in cache.values())})
    save(out / "manifest.json", {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(out.rglob("*")) if p.is_file()})
    print((out / "status.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
