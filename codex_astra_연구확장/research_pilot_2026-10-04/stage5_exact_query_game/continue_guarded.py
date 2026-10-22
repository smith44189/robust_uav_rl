"""Enforce the already declared total-case timeout in isolated owned processes.

Does not change game.py, baselines.py, run_grid.py, solver method, or tolerance.
Completed H3 outputs are preserved. Partial H4 outputs are never treated as values.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time
import traceback

import run_grid as runner

ROOT = Path(__file__).resolve().parent


def work(name, task, spec, folder):
    try:
        runner.run_case(name, task, spec, folder, {})
    except Exception:
        folder.mkdir(exist_ok=True)
        runner.save(folder / "worker_error.json", {"error": traceback.format_exc()})
        raise


def censored(name, task, spec, seconds, reason):
    return {"case_id": name, "task": task, "spec": asdict(spec),
            "status": "computationally_censored", "resource_limit_exceeded": True,
            "case_seconds": seconds, "time_limit_seconds": 180., "reason": reason,
            "interpretation": "Partial numeric artifacts retained only for engineering audit; no task-value inference"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=ROOT / "run_02")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = args.run.resolve()
    assert args.workers in (1, 2, 3)
    metadata_path = out / "continuation_metadata.json"
    assert not metadata_path.exists()
    existing = sorted((out / "cases").glob("*/result.json"))
    assert len(existing) == 36
    old_hashes = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for p in existing}
    source_hashes = json.loads((out / "source_manifest.json").read_text())
    for filename, digest in source_hashes.items():
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == digest
    # Immutable H3 reference for concurrent supplementary analysis. This is a
    # copied subset of completed original results, not a rerun or new dataset.
    snapshot = ROOT / "h3_reference"
    snapshot.mkdir(exist_ok=False)
    (snapshot / "cases").mkdir()
    h3 = [json.loads(p.read_text()) for p in existing]
    for row in h3:
        d = snapshot / "cases" / row["case_id"]
        d.mkdir()
        shutil.copy2(out / "cases" / row["case_id"] / "result.json", d / "result.json")
    for filename in ("source_manifest.json", "protocol.json"):
        shutil.copy2(out / filename, snapshot / filename)
    runner.save(snapshot / "results.json", h3)
    runner.save(snapshot / "status.json", {"status": "completed", "cases": 36,
                                          "role": "Immutable completed H3 subset copied from run_02; no new run"})
    runner.save(snapshot / "provenance.json", {"origin": str(out), "copied_case_hashes": old_hashes})
    grid = list(runner.cases())
    first_name, first_task, first_spec = grid[36]
    first_dir = out / "cases" / first_name
    assert first_dir.exists() and not (first_dir / "result.json").exists()
    runner.save(first_dir / "result.json", censored(first_name, first_task, first_spec, None,
        "Original serial case was externally interrupted after exceeding 180 s; first timeout is right-censored at 180 s, exact external-stop latency not measured"))
    metadata = {"started_utc": datetime.now(timezone.utc).isoformat(), "workers": args.workers,
                "total_case_wall_timeout_seconds": 180., "original_source_hashes": source_hashes,
                "preserved_completed_case_hashes": old_hashes,
                "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scientific_changes": "None; enforcing the predeclared per-case resource rule, original solver method retained",
                "timing_limit": "Remaining H4 cases run concurrently; wall times are engineering measurements, not serial scaling or algorithm speed comparisons",
                "cache_difference": "Fresh local-planner cache per guarded case; does not alter resulting policies, only construction time"}
    runner.save(metadata_path, metadata)
    context = mp.get_context("spawn")
    pending = list(grid[37:])
    active = []
    start = time.perf_counter()
    while pending or active:
        while pending and len(active) < args.workers:
            name, task, spec = pending.pop(0)
            folder = out / "cases" / name
            assert not folder.exists()
            process = context.Process(target=work, args=(name, task, spec, folder))
            process.start()
            active.append((process, time.perf_counter(), name, task, spec, folder))
            print(json.dumps({"started": name, "pid": process.pid}), flush=True)
        for entry in list(active):
            process, begun, name, task, spec, folder = entry
            elapsed = time.perf_counter() - begun
            if process.is_alive() and elapsed <= 180.:
                continue
            if process.is_alive():
                process.terminate()  # Only the exact child handle created above.
                process.join(10.)
                reason = "Owned worker terminated at the predeclared total-case wall timeout"
                folder.mkdir(exist_ok=True)
                runner.save(folder / "result.json", censored(name, task, spec, elapsed, reason))
            else:
                process.join()
                if process.exitcode != 0:
                    folder.mkdir(exist_ok=True)
                    reason = "Worker solver/resource failure; inspect worker_error.json"
                    runner.save(folder / "result.json", censored(name, task, spec, elapsed, reason))
                else:
                    result = json.loads((folder / "result.json").read_text())
                    if result.get("resource_limit_exceeded"):
                        result["status"] = "computationally_censored"
                        result["interpretation"] = "Computed raw values exceeded predeclared limit; exclude from performance inference"
                        runner.save(folder / "result.json", result)
            active.remove(entry)
            print(json.dumps({"resolved": name, "seconds": elapsed,
                              "status": json.loads((folder / "result.json").read_text())["status"]}), flush=True)
        runner.save(out / "status.json", {"status": "running_guarded_continuation", "active": [e[2] for e in active],
                                           "remaining_to_start": len(pending), "original_H3_completed": 36})
        if pending or active:
            time.sleep(.2)
    results = [json.loads((out / "cases" / name / "result.json").read_text()) for name, _, _ in grid]
    for name, digest in old_hashes.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    for name, digest in source_hashes.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    runner.save(out / "results.json", results)
    runner.save(out / "status.json", {"status": "completed_with_censoring", "cases_attempted": len(results),
                                      "cases_solved_within_limit": sum(r["status"] == "completed" for r in results),
                                      "censored_case_ids": [r["case_id"] for r in results if r["status"] != "completed"],
                                      "continuation_seconds": time.perf_counter() - start,
                                      "completed_utc": datetime.now(timezone.utc).isoformat()})
    runner.save(out / "manifest.json", {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"})
    print((out / "status.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
