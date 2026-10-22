"""Frozen stage-two development experiment; stage-one files remain immutable."""
from __future__ import annotations
import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(HERE.parent))
from directional_next.allocation_stage2 import run_block, run_scheduled
from directional_next.evaluation import attach_evaluation, attach_portfolio_evaluation, summarize
from directional_next.methods import run_portfolio, run_single
from directional_next.model import bounds, build_pools
from directional_next.reference import evaluate_pool
from directional_next.run_stage1 import protected_hashes, sha, write, SCIENTIFIC_SOURCES
from directional_next.sampler import TrajectoryStreams
from directional_next.stage2_evaluation import attach_scheduled_evaluation

NEW_SOURCES = ("alternatives.py", "schedule_confidence.py", "allocation_stage2.py", "stage2_evaluation.py", "run_stage2.py")


def stage_one_hashes():
    files = [HERE/name for name in SCIENTIFIC_SOURCES] + [HERE/"protocol_stage1_2026-10-12.json"]
    files += [x for x in sorted((HERE/"run_stage1_01").rglob("*")) if x.is_file()]
    return {str(path.relative_to(HERE)): sha(path) for path in files}


def job(payload):
    cfg, pool, seed, output = payload
    t0 = time.perf_counter()
    truth, public_bounds = evaluate_pool(pool), bounds(pool)
    shared = TrajectoryStreams(pool, seed, cfg["max_total_samples"])
    caches = {"shared": shared}
    rows, histories, details = [], {}, {}
    for method in cfg["methods"]:
        start = time.perf_counter()
        if method == "portfolio_independent":
            uniform = TrajectoryStreams(pool, seed, cfg["max_total_samples"], namespace=1)
            tail = TrajectoryStreams(pool, seed, cfg["max_total_samples"], namespace=2)
            row, branch_histories, trace = run_portfolio(uniform, tail, public_bounds, pool.tail_count, cfg)
            row = attach_portfolio_evaluation(row, branch_histories, public_bounds, pool.tail_count, truth)
            histories.update({f"portfolio_independent__{name}": h for name, h in branch_histories.items()})
            details[method] = {"trace": trace}
            caches.update(portfolio_uniform=uniform, portfolio_tail=tail)
        elif method == "block_functional":
            row, history, trace = run_block(shared, public_bounds, pool.tail_count, cfg)
            row = attach_evaluation(row, history, public_bounds, pool.tail_count, truth)
            histories[method], details[method] = history, {"trace": trace}
        elif method in ("uniform_pilot_schedule", "gaussian_pilot_schedule"):
            row, history, meta = run_scheduled(method, shared, public_bounds, pool.tail_count, cfg)
            row = attach_scheduled_evaluation(row, history, meta, public_bounds, pool.tail_count, truth)
            histories[method], details[method] = history, meta
        else:
            oracle_tail = truth["true_tail"] if method == "oracle_tail_known" else None
            row, history = run_single(method, shared, public_bounds, pool.tail_count, cfg, oracle_tail)
            row = attach_evaluation(row, history, public_bounds, pool.tail_count, truth)
            histories[method] = history
        row.update(case=pool.name, seed=seed, elapsed_seconds=time.perf_counter()-start)
        rows.append(row)
    folder = Path(output)/"cases"/pool.name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder/f"seed_{seed}_histories.npz", **histories)
    result = {"rows": rows, "details": details, "cache_generation": {name: stream.cost_snapshot() for name, stream in caches.items()},
              "elapsed_seconds": time.perf_counter()-t0}
    write(folder/f"seed_{seed}.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=HERE/"protocol_stage2_2026-10-12.json")
    parser.add_argument("--output", type=Path, default=HERE/"run_stage2_01")
    args = parser.parse_args()
    cfg = json.loads(args.protocol.read_text(encoding="utf-8"))
    if args.protocol.resolve().parent != HERE or args.output.resolve().parent != HERE:
        raise ValueError("protocol and new output must be direct children of directional_next")
    args.output.mkdir(exist_ok=False)
    original_before, stage1_before = protected_hashes(), stage_one_hashes()
    sources = {name: sha(HERE/name) for name in SCIENTIFIC_SOURCES+NEW_SOURCES}
    sources[args.protocol.name] = sha(args.protocol)
    started = time.perf_counter()
    pools = build_pools(cfg["conditions"], cfg["epsilons"])
    write(args.output/"references.json", {name: evaluate_pool(pool) for name,pool in pools.items()})
    write(args.output/"protected_inputs.json", {"original": original_before, "stage1": stage1_before})
    write(args.output/"provenance.json", {"started_utc": datetime.now(timezone.utc).isoformat(), "source_hashes": sources,
                                        "protocol": cfg, "numpy": np.__version__, "python": sys.version})
    payloads = [(cfg,pool,cfg["seed_base"]+j,str(args.output.resolve())) for pool in pools.values() for j in range(cfg["seeds"])]
    records = []
    write(args.output/"status.json", {"status": "running", "completed": 0, "total": len(payloads)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        for future in concurrent.futures.as_completed([pool.submit(job,payload) for payload in payloads]):
            records.append(future.result())
            if len(records)%8 == 0:
                status = {"status": "running", "completed": len(records), "total": len(payloads), "elapsed_seconds": time.perf_counter()-started}
                write(args.output/"status.json", status)
                print(json.dumps(status), flush=True)
    rows = sorted([row for record in records for row in record["rows"]], key=lambda r:(r["case"],r["method"],r["seed"]))
    if protected_hashes() != original_before or stage_one_hashes() != stage1_before:
        raise AssertionError("protected previous artifacts changed")
    if any(sha(HERE/name) != digest for name,digest in sources.items()):
        raise AssertionError("scientific sources changed while sampling")
    caches = [snapshot for record in records for snapshot in record["cache_generation"].values()]
    result = {"status": "completed", "protocol": cfg, "rows": rows, "groups": summarize(rows),
              "unique_generated_trajectories": sum(x["unique_generated_trajectories"] for x in caches),
              "charged_logical_trajectories_all_arms": sum(r["samples"] for r in rows),
              "runtime_seconds": time.perf_counter()-started, "originals_unchanged": True, "stage1_unchanged": True,
              "scientific_sources_unchanged": True, "protected_original_files": len(original_before), "protected_stage1_files": len(stage1_before)}
    write(args.output/"results.json", result)
    write(args.output/"status.json", {"status": "completed", "completed": len(records), "total": len(payloads), "elapsed_seconds": result["runtime_seconds"]})
    write(args.output/"artifact_manifest.json", {"sha256": {str(p.relative_to(args.output)): sha(p) for p in sorted(args.output.rglob("*")) if p.is_file()}})
    print(json.dumps({"status":"completed","arms":len(rows),"runtime_seconds":result["runtime_seconds"]}),flush=True)


if __name__ == "__main__":
    main()
