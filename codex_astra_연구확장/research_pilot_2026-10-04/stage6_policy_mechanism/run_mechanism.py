"""Classical policy mechanism screen with exact known-game adversaries."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
STAGE5 = ROOT.parent / "stage5_exact_query_game"
sys.path.insert(1, str(STAGE5))
import numpy as np
import scipy
from game import GameSpec, build_game, solve_game
from baselines import query_equalities, realization_from_behavior, evaluate_policy
from mixed_schedule import solve_mixed_schedule
from rules import RULES, policy, query_action


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def save_solution(folder, label, solution):
    vectors = {k: v for k, v in solution.items() if isinstance(v, np.ndarray)
               and k not in ("defenderrealization", "attackerrealization")}
    filename = label + ".npz"
    np.savez_compressed(folder / filename, **vectors)
    record = {k: v for k, v in solution.items() if not isinstance(v, np.ndarray)}
    record["policy_file"] = filename
    return record


def grid():
    for p in (.1, .25):
        for task, weights in (("uniform", (1., 1., 1.)), ("delayed", (.2, .2, 1.))):
            for b in (1, 2):
                name = f"h3_p{int(p*100):02d}_{task}_c1_b{b}"
                yield name, "existing", task, GameSpec(3, p, weights, 1, b)
    for p in (.05, .15, .35):
        for early in (.1, .2, .5):
            name = f"h3_p{int(p*100):02d}_early{int(early*100):02d}_c1_b1"
            yield name, "new_parameters", f"early_weight_{early}", GameSpec(3, p, (early, early, 1.), 1, 1)


def run_case(name, split, task, spec, out):
    started = perf_counter()
    folder = Path(out) / "cases" / name
    folder.mkdir()
    game = build_game(spec)
    if split == "existing":
        base_path = STAGE5 / "run_02/cases" / name / "result.json"
        mix_path = STAGE5 / "mixed_schedule_run_01/cases" / name / "result.json"
        base = json.loads(base_path.read_text())
        mix = json.loads(mix_path.read_text())
        references = {"full_history_optimal": {"value": base["methods"]["full_history_optimal"]["value"],
                                              "source": str(base_path), "source_sha256": sha(base_path)},
                      "private_fixed_mixture": {"value": mix["value"], "source": str(mix_path),
                                                "source_sha256": sha(mix_path)},
                      "best_fixed_schedule": {"value": base["methods"]["best_fixed_schedule"]["value"]}}
    else:
        full = solve_game(game, options={"time_limit": 90.})
        mixed = solve_mixed_schedule(game, options={"time_limit": 90.})
        references = {"full_history_optimal": save_solution(folder, "full_history_optimal", full),
                      "private_fixed_mixture": save_solution(folder, "private_fixed_mixture", mixed)}
    optimum = references["full_history_optimal"]["value"]
    results = {}
    for rule in RULES:
        # For B1 these query rules are identical on every legal history.
        # Reuse the identical LP result explicitly, not as an independent run.
        if rule == "alarm_stop_certified" and spec.query_budget == 1:
            optimized = dict(results["alarm"]["optimal_control"], reused_identical_query_rule="alarm")
        else:
            constraint = query_equalities(game, lambda info: query_action(spec, info, rule))
            optimized = save_solution(folder, rule + "__optimal_control",
                                      solve_game(game, defender_equalities=constraint, options={"time_limit": 90.}))
        results[rule] = {"optimal_control": optimized}
        for control_name, use_certificate in (("simple_certificate_control", True),
                                               ("simple_drop_certificate", False)):
            construction_start = perf_counter()
            x = realization_from_behavior(game, policy(spec, rule, use_certificate))
            evaluated = evaluate_policy(game, x)
            evaluated["defender_realization"] = x
            evaluated["construction_and_evaluation_seconds"] = perf_counter() - construction_start
            record = save_solution(folder, rule + "__" + control_name, evaluated)
            assert record["value"] >= optimized["value"] - 1e-7
            results[rule][control_name] = record
        assert optimized["value"] >= optimum - 1e-7
        for row in results[rule].values():
            row["excess_over_full_optimum"] = row["value"] - optimum
    result = {"case_id": name, "split": split, "task": task, "spec": asdict(spec),
              "references": references, "rules": results, "game_stats": game.stats,
              "seconds": perf_counter() - started, "status": "completed"}
    save(folder / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "run_01")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "cases").mkdir()
    shutil.copy2(ROOT / "protocol.json", out / "protocol.json")
    sources = {str(p): sha(p) for p in [ROOT / "rules.py", ROOT / "run_mechanism.py", ROOT / "protocol.json",
                                       STAGE5 / "game.py", STAGE5 / "baselines.py", STAGE5 / "mixed_schedule.py"]}
    save(out / "source_manifest.json", sources)
    entries = list(grid())
    save(out / "case_manifest.json", [{"case_id": n, "split": sp, "task": t, "spec": asdict(s)} for n, sp, t, s in entries])
    save(out / "environment.json", {"python": platform.python_version(), "numpy": np.__version__,
                                     "scipy": scipy.__version__, "workers": args.workers,
                                     "threads_env": {k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]}})
    start = perf_counter()
    completed = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        tasks = {executor.submit(run_case, name, split, task, spec, out): name for name, split, task, spec in entries}
        save(out / "status.json", {"status": "running", "completed": 0, "total": len(entries)})
        for future in as_completed(tasks):
            result = future.result()
            completed[result["case_id"]] = result
            save(out / "status.json", {"status": "running", "completed": len(completed), "total": len(entries)})
            print(json.dumps({"case": result["case_id"], "seconds": result["seconds"],
                              "full": result["references"]["full_history_optimal"]["value"],
                              "alarm_values": {k: v["value"] for k, v in result["rules"]["alarm"].items()}}), flush=True)
    records = [completed[n] for n, _, _, _ in entries]
    save(out / "results.json", records)
    for filename, digest in sources.items():
        assert sha(Path(filename)) == digest, filename
    save(out / "status.json", {"status": "completed", "cases": len(records), "elapsed_seconds": perf_counter() - start,
                               "completed_utc": datetime.now(timezone.utc).isoformat()})
    save(out / "manifest.json", {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()})
    print((out / "status.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
