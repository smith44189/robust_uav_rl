"""Run the frozen eight-seed development experiment in a new output directory."""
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
from directional_next.evaluation import attach_evaluation, attach_portfolio_evaluation, summarize
from directional_next.methods import run_portfolio, run_single
from directional_next.model import bounds, build_pools
from directional_next.reference import evaluate_pool
from directional_next.sampler import TrajectoryStreams

SCIENTIFIC_SOURCES = ("model.py", "sampler.py", "reference.py", "risk.py", "confidence.py", "methods.py", "evaluation.py", "run_stage1.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def protected_hashes():
    original = HERE.parent / "nested_risk" / "directional_mdp"
    files = [original / "run_mdp.py", original / "protocol.json"] + sorted((original / "run_02").rglob("*"))
    return {str(path.relative_to(HERE.parent)): sha(path) for path in files if path.is_file()}


def job(payload):
    cfg, pool, seed, output = payload
    started = time.perf_counter()
    reference = evaluate_pool(pool)  # evaluation only; not an allocation/stopping argument
    public_bounds = bounds(pool)
    cap = cfg["max_total_samples"]
    shared = TrajectoryStreams(pool, seed, cap, namespace=0)
    rows, histories, trace = [], {}, []
    caches = {"single_method_shared": shared}
    for method in cfg["methods"]:
        t0 = time.perf_counter()
        if method == "portfolio_independent":
            uniform = TrajectoryStreams(pool, seed, cap, namespace=1)
            tail = TrajectoryStreams(pool, seed, cap, namespace=2)
            raw, branch_histories, trace = run_portfolio(uniform, tail, public_bounds, pool.tail_count, cfg)
            row = attach_portfolio_evaluation(raw, branch_histories, public_bounds, pool.tail_count, reference)
            for name, history in branch_histories.items():
                histories[f"portfolio_independent__{name}"] = history
            caches.update(portfolio_uniform=uniform, portfolio_tail=tail)
        else:
            oracle_tail = reference["true_tail"] if method == "oracle_tail_known" else None
            raw, history = run_single(method, shared, public_bounds, pool.tail_count, cfg, oracle_tail)
            row = attach_evaluation(raw, history, public_bounds, pool.tail_count, reference)
            histories[method] = history
        row.update(case=pool.name, seed=seed, elapsed_seconds=time.perf_counter()-t0)
        rows.append(row)
    folder = Path(output) / "cases" / pool.name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"seed_{seed}_histories.npz", **histories)
    record = {"rows": rows, "portfolio_trace": trace,
              "cache_generation": {name: cache.cost_snapshot() for name, cache in caches.items()},
              "elapsed_seconds": time.perf_counter()-started}
    write(folder / f"seed_{seed}.json", record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol_stage1_2026-10-12.json")
    parser.add_argument("--output", type=Path, default=HERE / "run_stage1_01")
    args = parser.parse_args()
    cfg = json.loads(args.protocol.read_text(encoding="utf-8"))
    output = args.output.resolve()
    if output.parent != HERE:
        raise ValueError("the output must be a new direct child of directional_next")
    output.mkdir(exist_ok=False)
    before = protected_hashes()
    source_hashes = {name: sha(HERE / name) for name in SCIENTIFIC_SOURCES}
    source_hashes[args.protocol.name] = sha(args.protocol)
    started = time.perf_counter()
    pools = build_pools(cfg["conditions"], cfg["epsilons"])
    if cfg["tasks"] != 4 or cfg["tail_count"] != 2:
        raise ValueError("this frozen environment builder covers four tasks and tail count two")
    references = {name: evaluate_pool(pool) for name, pool in pools.items()}
    write(output / "references.json", references)
    write(output / "protected_artifacts_before.json", before)
    write(output / "provenance.json", {"started_utc": datetime.now(timezone.utc).isoformat(),
                                     "source_hashes": source_hashes, "protocol": cfg})
    payloads = [(cfg, pool, cfg["seed_base"]+j, str(output)) for pool in pools.values() for j in range(cfg["seeds"])]
    records = []
    write(output / "status.json", {"status": "running", "completed": 0, "total": len(payloads)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg["workers"]) as executor:
        futures = [executor.submit(job, payload) for payload in payloads]
        for future in concurrent.futures.as_completed(futures):
            records.append(future.result())
            if len(records) % 8 == 0:
                status = {"status": "running", "completed": len(records), "total": len(payloads), "elapsed_seconds": time.perf_counter()-started}
                write(output / "status.json", status)
                print(json.dumps(status), flush=True)
    rows = sorted([row for record in records for row in record["rows"]], key=lambda row: (row["case"], row["method"], row["seed"]))
    after = protected_hashes()
    if before != after:
        raise AssertionError("protected original scientific artifacts changed")
    if any(sha(HERE / name) != digest for name, digest in source_hashes.items()):
        raise AssertionError("scientific source changed during sampling")
    snapshots = [snapshot for record in records for snapshot in record["cache_generation"].values()]
    result = {"status": "completed", "protocol": cfg, "rows": rows, "groups": summarize(rows),
              "unique_generated_trajectories": sum(x["unique_generated_trajectories"] for x in snapshots),
              "actual_generated_action_transitions": sum(x["actual_generated_action_transitions"] for x in snapshots),
              "charged_logical_trajectories_all_arms": sum(row["samples"] for row in rows),
              "runtime_seconds": time.perf_counter()-started, "protected_original_files": len(before),
              "protected_original_artifacts_unchanged": before == after, "scientific_sources_unchanged": True}
    write(output / "results.json", result)
    write(output / "status.json", {"status": "completed", "completed": len(records), "total": len(payloads), "elapsed_seconds": result["runtime_seconds"]})
    write(output / "artifact_manifest.json", {"sha256": {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*")) if path.is_file()}})
    print(json.dumps({"status": "completed", "arms": len(rows), "groups": result["groups"]}), flush=True)


if __name__ == "__main__":
    main()
