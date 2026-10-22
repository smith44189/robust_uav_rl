"""Run the post-confirmation support-only comparator on the same frozen seeds.

Writes a new directory and never changes previous sources/results. The output
explicitly distinguishes this stronger-baseline audit from an independently
held-out claim for a newly designed method.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parent))
from directional_next.evaluation import summarize
from directional_next.model import bounds, build_pools
from directional_next.reference import evaluate_pool
from directional_next.run_stage1 import SCIENTIFIC_SOURCES, protected_hashes
from directional_next.run_stage2 import NEW_SOURCES
from directional_next.sampler import TrajectoryStreams
from directional_next.stage2_evaluation import attach_scheduled_evaluation
from directional_next.support_pruned_schedule import METHOD, run_support_pruned, static_support_allocation


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def previous_run_hashes():
    files = []
    for directory in ("run_stage1_01", "run_stage2_01", "run_stage2_confirmation_01"):
        files.extend(path for path in (HERE / directory).rglob("*") if path.is_file())
    for filename in SCIENTIFIC_SOURCES + NEW_SOURCES:
        files.append(HERE / filename)
    files.extend(sorted(HERE.glob("protocol_stage*.json")))
    return {str(path.relative_to(HERE)): sha(path) for path in sorted(set(files))}


def job(payload):
    cfg, pool, seed, output = payload
    start = time.perf_counter()
    streams = TrajectoryStreams(pool, seed, cfg["max_total_samples"], namespace=0)
    public_bounds = bounds(pool)
    row, history, details = run_support_pruned(streams, public_bounds, pool.tail_count, cfg)
    # Population references enter only the post-run evaluation record.
    truth = evaluate_pool(pool)
    row = attach_scheduled_evaluation(row, history, details, public_bounds, pool.tail_count, truth)
    row.update(case=pool.name, seed=seed, elapsed_seconds=time.perf_counter() - start)
    folder = Path(output) / "cases" / pool.name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"seed_{seed}_histories.npz", **{METHOD: history})
    record = {"rows": [row], "details": {METHOD: details},
              "cache_generation": {"shared": streams.cost_snapshot()},
              "elapsed_seconds": time.perf_counter() - start}
    write(folder / f"seed_{seed}.json", record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmation-protocol", type=Path, default=HERE / "protocol_stage2_confirmation_2026-10-12.json")
    parser.add_argument("--output", type=Path, default=HERE / "run_support_pruned_01")
    args = parser.parse_args()
    source_protocol = args.confirmation_protocol.resolve()
    output = args.output.resolve()
    if source_protocol.parent != HERE or output.parent != HERE:
        raise ValueError("The protocol and new output must be direct children of directional_next")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run: {output}")
    base = json.loads(source_protocol.read_text(encoding="utf-8"))
    if base["seeds"] != 64 or base["seed_base"] != 261012101 or len(base["conditions"]) != 2 or len(base["epsilons"]) != 3:
        raise ValueError("This additional comparator is scoped to the frozen 64-seed six-condition confirmation set")
    numerical_keys = ("conditions", "epsilons", "tasks", "tail_count", "seeds", "seed_base", "initial_samples_per_task",
                      "max_total_samples", "delta", "block_budget", "workers")
    cfg = {key: base[key] for key in numerical_keys}
    cfg.update({
        "date": "2026-10-12", "stage": "Post-confirmation additional stronger-baseline audit on the same 64 seeds",
        "frozen_before_sampling": True, "post_confirmation_additional_comparator": True,
        "methods": [METHOD], "source_confirmation_protocol": source_protocol.name,
        "source_confirmation_protocol_sha256": sha(source_protocol),
        "selection_rule": "Before any observation, enumerate every weak tail subset compatible with public return supports. Assign equal weight to its union and zero weight outside, then integer-allocate a4096block with minimum1/task.",
        "inference": "Same scheduled bounded-confidence construction as both Stage2 scheduled comparators: pilot256/task paid and excluded from score inference; pooled all-count meansdelta/2; all6fresh-score subsets/allprecommittedcheckpointsdelta/2. Full schedule including final partial round fixed before pilot.",
        "sampling": "Same namespace0 SeedSequence([seed,task]) genuine3-transition streams. Logical sample costs include pilot and inactive-task minima. Actual unique generation records4096read-ahead separately.",
        "comparison_scope": "Same64seed identities as the completed confirmation run. This comparator was requested after those results and is not independently held-out validation of a new algorithm. No hyperparameter or seed selection.",
        "limitations": "Known support pruning is a classical structural baseline. Fixedtheta0/direction and the same six constructed environments. No finite-step or learned-policy benefit claim.",
    })
    output.mkdir(exist_ok=False)
    originals_before, previous_before = protected_hashes(), previous_run_hashes()
    source_names = SCIENTIFIC_SOURCES + NEW_SOURCES + ("support_pruned_schedule.py", "run_support_pruned.py")
    source_hashes = {name: sha(HERE / name) for name in source_names}
    source_hashes[source_protocol.name] = sha(source_protocol)
    write(output / "protocol.json", cfg)
    write(output / "source_confirmation_protocol.json", base)
    protocol_sha = sha(output / "protocol.json")
    write(output / "protected_inputs.json", {"original": originals_before, "previous": previous_before})
    pools = build_pools(cfg["conditions"], cfg["epsilons"])
    write(output / "references.json", {name: evaluate_pool(pool) for name, pool in pools.items()})
    static = {name: static_support_allocation(bounds(pool), pool.tail_count, cfg["block_budget"]) for name, pool in pools.items()}
    write(output / "static_support_allocations.json", static)
    write(output / "provenance.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
                                       "source_hashes": source_hashes, "run_protocol_sha256": protocol_sha,
                                       "post_confirmation_additional_comparator": True,
                                       "protocol": cfg, "python": sys.version, "numpy": np.__version__})
    started = time.perf_counter()
    payloads = [(cfg, pool, cfg["seed_base"] + j, str(output)) for pool in pools.values() for j in range(cfg["seeds"])]
    records = []
    write(output / "status.json", {"status": "running", "completed": 0, "total": len(payloads)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg["workers"]) as executor:
        for future in concurrent.futures.as_completed([executor.submit(job, payload) for payload in payloads]):
            records.append(future.result())
            if len(records) % 64 == 0:
                status = {"status": "running", "completed": len(records), "total": len(payloads), "elapsed_seconds": time.perf_counter() - started}
                write(output / "status.json", status)
                print(json.dumps(status), flush=True)
    rows = sorted((record["rows"][0] for record in records), key=lambda row: (row["case"], row["method"], row["seed"]))
    if protected_hashes() != originals_before or previous_run_hashes() != previous_before:
        raise AssertionError("A protected source or previous run changed")
    if any(sha(HERE / name) != digest for name, digest in source_hashes.items()) or sha(output / "protocol.json") != protocol_sha:
        raise AssertionError("A frozen source/protocol changed during execution")
    caches = [record["cache_generation"]["shared"] for record in records]
    result = {
        "status": "completed", "protocol": cfg, "post_confirmation_additional_comparator": True,
        "rows": rows, "groups": summarize(rows),
        "unique_generated_trajectories": sum(c["unique_generated_trajectories"] for c in caches),
        "actual_generated_action_transitions": sum(c["actual_generated_action_transitions"] for c in caches),
        "charged_logical_trajectories_all_arms": sum(row["samples"] for row in rows),
        "runtime_seconds": time.perf_counter() - started,
        "scientific_sources_unchanged": True, "originals_unchanged": True, "previous_runs_unchanged": True,
        "protected_original_files": len(originals_before), "protected_previous_files": len(previous_before),
    }
    write(output / "results.json", result)
    write(output / "status.json", {"status": "completed", "completed": len(records), "total": len(payloads), "elapsed_seconds": result["runtime_seconds"]})
    write(output / "artifact_manifest.json", {"sha256": {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*")) if path.is_file()}})
    print(json.dumps({"status": "completed", "arms": len(rows), "runtime_seconds": result["runtime_seconds"], "groups": result["groups"]}), flush=True)


if __name__ == "__main__":
    main()
