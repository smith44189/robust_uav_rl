"""Select on validation seeds, test on disjoint seeds, retain all training runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from robust_uav_rl.eval.mission_phase6 import (
    BASE_SCENARIOS, SENSITIVITY_SCENARIOS, evaluate_checkpoint, sha256)


def write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def operational_failure_rate(result):
    """Count both unsafe termination and failure to take off as failures."""
    episodes = result.get("episodes", [])
    if episodes:
        return float(np.mean([
            bool(e["terminated"]) or not bool(e["took_off"])
            for e in episodes
        ]))
    groups = list(result["summary"].values())
    return float(np.mean([
        max(float(g["terminated"]), 1.0 - float(g.get("took_off", 1.0)))
        for g in groups
    ]))


def select(experiment, output, episodes, seed_start=620000):
    plan = json.loads((experiment / "experiment.json").read_text(encoding="utf-8"))
    if any(r["status"] in ("pending", "running") for r in plan["runs"]):
        raise ValueError("Finish the scheduled training before checkpoint selection")
    scenarios = ["clean", "uniform", "delayed", "reverse"]
    env_overrides = plan.get("protocol", {}).get("evaluation_env_overrides", {})
    selected = []
    for run in plan["runs"]:
        print(f"SELECT {run['name']}", flush=True)
        entry = dict(run=run["name"], arm=run["arm"], seed=run["seed"],
                     training_status=run["status"])
        if run["status"] != "completed":
            entry.update(checkpoint=None, reason="training did not complete")
            selected.append(entry)
            continue
        directory = experiment / "runs" / run["name"] / "checkpoints"
        candidates, seen_steps = [], set()
        for ckpt in sorted(directory.glob("*.pt")):
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            step = int(ck["total_it"])
            if step in seen_steps:
                continue
            seen_steps.add(step)
            result = evaluate_checkpoint(ckpt, scenarios, range(seed_start, seed_start + episodes),
                                         env_overrides=env_overrides)
            write_new(output / "validation" / f"{run['name']}_{step}.json", result)
            groups = list(result["summary"].values())
            operational_failure = operational_failure_rate(result)
            score = (-float(np.mean([g["mission_success"] for g in groups])),
                     operational_failure,
                     float(np.mean([g["J_user"] for g in groups])), step)
            candidates.append((score, result))
        if not candidates:
            entry.update(checkpoint=None, reason="no checkpoints")
        else:
            score, result = min(candidates, key=lambda c: c[0])
            entry.update(checkpoint=result["checkpoint"], checkpoint_sha256=result["checkpoint_sha256"],
                         score=score, candidate_count=len(candidates),
                         validation_operational_failure=score[1],
                         validation_clean_success=result["summary"]["clean"]["mission_success"])
        selected.append(entry)
    result = dict(experiment=str(experiment),
                  evaluation_env_overrides=env_overrides,
                  validation_seeds=list(range(seed_start, seed_start + episodes)),
                  selection_rule="highest mean mission success, lowest (termination OR no-takeoff) rate, lowest J_user, earliest update",
                  runs=selected)
    write_new(output / "selection.json", result)
    return result


def test(selection_file, output, episodes, sensitivity, seed_start=720000):
    selection = json.loads(selection_file.read_text(encoding="utf-8"))
    if set(selection["validation_seeds"]) & set(range(seed_start, seed_start + episodes)):
        raise ValueError("validation and test seeds overlap")
    rows = []
    for run in selection["runs"]:
        print(f"TEST {run['run']}", flush=True)
        if not run["checkpoint"]:
            rows.append(dict(run=run["run"], arm=run["arm"], status="training_failed", summary=None))
            continue
        if sha256(run["checkpoint"]) != run["checkpoint_sha256"]:
            raise ValueError("selected checkpoint changed after validation")
        scenarios = BASE_SCENARIOS + (SENSITIVITY_SCENARIOS if sensitivity else ())
        result = evaluate_checkpoint(
            run["checkpoint"], scenarios, range(seed_start, seed_start + episodes),
            env_overrides=selection.get("evaluation_env_overrides", {}))
        write_new(output / "test" / f"{run['run']}.json", result)
        rows.append(dict(run=run["run"], arm=run["arm"], status="evaluated", summary=result["summary"]))
    aggregate = {}
    for arm in sorted({r["arm"] for r in rows}):
        all_runs = [r for r in rows if r["arm"] == arm]
        completed = [r for r in all_runs if r["summary"] is not None]
        stats = {}
        if completed:
            for scenario in completed[0]["summary"]:
                costs = [r["summary"][scenario]["J_user"] for r in completed]
                successes = [r["summary"][scenario]["mission_success"] for r in completed]
                stats[scenario] = dict(
                    J_user_mean=float(np.mean(costs)), J_user_median=float(np.median(costs)),
                    J_user_sem=float(np.std(costs, ddof=1)/np.sqrt(len(costs))) if len(costs)>1 else None,
                    mission_success_conditional=float(np.mean(successes)),
                    mission_success_all_attempts=float(sum(successes)/len(all_runs)))
        aggregate[arm] = dict(attempted_runs=len(all_runs), evaluated_runs=len(completed), scenarios=stats)
    write_new(output / "summary.json", dict(runs=rows, aggregate=aggregate,
              note="Cost is conditional on an available policy; failed runs stay in the mission denominator. "
                   "Script results do not include independently trained BR attacks."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["select", "test"])
    p.add_argument("--experiment", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--episodes", type=int)
    p.add_argument("--sensitivity", action="store_true")
    p.add_argument("--seed-start", type=int)
    a = p.parse_args()
    torch.set_num_threads(1)
    n = a.episodes if a.episodes is not None else (10 if a.stage == "select" else 50)
    if not 1 <= n <= 10000:
        p.error("episodes must be between 1 and 10000")
    output = Path(a.output).resolve()
    if a.stage == "select":
        select(Path(a.experiment).resolve(), output, n,
               620000 if a.seed_start is None else a.seed_start)
    else:
        test(output / "selection.json", output, n, a.sensitivity,
             720000 if a.seed_start is None else a.seed_start)


if __name__ == "__main__":
    main()
