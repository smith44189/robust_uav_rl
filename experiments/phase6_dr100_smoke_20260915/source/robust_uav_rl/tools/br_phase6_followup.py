"""Independent BR training and validation/test evaluation for selected victims.

train: three fresh attack seeds per victim, frozen victim, equal update budgets.
evaluate: choose the strongest candidate on validation, report disjoint test.
Use this module from the experiment's frozen source directory.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from robust_uav_rl.tools.run_phase6_followup import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "evaluate"])
    p.add_argument("--selection", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--warmup", type=int, default=10000)
    p.add_argument("--attack-seeds", nargs="+", type=int, default=[300001, 300002, 300003])
    p.add_argument("--validation-episodes", type=int, default=20)
    p.add_argument("--test-episodes", type=int, default=50)
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    if a.steps < 1 or a.warmup < 256 or not 1 <= a.validation_episodes <= 10000 or not 1 <= a.test_episodes <= 10000:
        p.error("positive budgets and at least 256 warmup transitions are required")
    selection = json.loads(Path(a.selection).read_text(encoding="utf-8"))
    output = Path(a.output).resolve()
    source = Path(__file__).resolve().parents[2]
    if a.stage == "train":
        output.mkdir(parents=True, exist_ok=False)
        runs = []
        for victim in selection["runs"]:
            if not victim["checkpoint"]:
                continue
            for seed in a.attack_seeds:
                name = f"{victim['run']}_br{seed}"
                command = [sys.executable, "-u", "-m", "robust_uav_rl.train_best_response",
                           "--victim", victim["checkpoint"], "--run_name", name,
                           "--log_dir", str(output / "runs"), "--objective", "track",
                           "--device", "cpu", "--max_steps", str(a.steps),
                           "--warmup_steps", str(a.warmup), "--max_episodes", "300000",
                           "--save_freq", str(max(a.steps//2, 1)), "--actor_delay", "5000",
                           "--eval_freq", "1000000000", "--episode_len", "20",
                           "--adv_action_mode", "velocity", "--mu_max_xy", "1",
                           "--mu_max_z", ".3", "--target_xy_range", "6",
                           "--target_z_range", "1", "3", "--fail_radius", "14",
                           "--zeta", "28000", "--eta", "2", "--seed", str(seed)]
                runs.append(dict(name=name, victim=victim["run"], seed=seed,
                                 checkpoint=victim["checkpoint"],
                                 victim_sha256=victim["checkpoint_sha256"], command=command, status="pending"))
        plan = dict(selection=selection, source=str(source), steps=a.steps, runs=runs)
        write_json(output / "br_plan.json", plan)
        if a.plan_only:
            return
        from robust_uav_rl.eval.mission_phase6 import sha256
        env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=str(source))
        for run in runs:
            if sha256(run["checkpoint"]) != run["victim_sha256"]:
                raise ValueError("victim changed after selection")
            start = time.time()
            run["status"] = "running"
            write_json(output / "br_plan.json", plan)
            print(f"BR {run['name']}", flush=True)
            with (output / (run["name"] + ".out")).open("w", encoding="utf-8") as log:
                process = subprocess.Popen(run["command"], cwd=source, env=env, stdout=log,
                                           stderr=subprocess.STDOUT)
                run["pid"] = process.pid
                write_json(output / "br_plan.json", plan)
                try:
                    code = process.wait()
                except BaseException:
                    process.terminate()
                    process.wait()
                    run["status"] = "interrupted"
                    write_json(output / "br_plan.json", plan)
                    raise
            run.update(status="completed" if code == 0 else "failed", exit_code=code,
                       elapsed_seconds=time.time()-start)
            write_json(output / "br_plan.json", plan)
        return

    import torch
    from robust_uav_rl.eval.mission_phase6 import evaluate_checkpoint, sha256
    from robust_uav_rl.eval.followup_pipeline import write_new
    torch.set_num_threads(1)
    plan = json.loads((output / "br_plan.json").read_text(encoding="utf-8"))
    if plan["selection"] != selection:
        raise ValueError("selection differs from the BR training plan")
    if any(r["status"] in ("running", "pending") for r in plan["runs"]):
        raise ValueError("BR training is not finished")
    reports = []
    for victim in selection["runs"]:
        candidates = []
        attempts = [r for r in plan["runs"] if r["victim"] == victim["run"]]
        if victim["checkpoint"] and sha256(victim["checkpoint"]) != victim["checkpoint_sha256"]:
            raise ValueError("victim changed after selection")
        for run in attempts:
            if run["status"] != "completed":
                continue
            seen = set()
            for ckpt in sorted((output / "runs" / run["name"] / "checkpoints").glob("*.pt")):
                step = int(torch.load(ckpt, map_location="cpu", weights_only=False)["total_it"])
                if step in seen:
                    continue
                seen.add(step)
                result = evaluate_checkpoint(victim["checkpoint"], ["br"],
                    range(630000, 630000+a.validation_episodes), str(ckpt))
                write_new(output / "validation" / f"{run['name']}_{step}.json", result)
                candidates.append((result["summary"]["br"]["J_user"], str(ckpt), sha256(ckpt)))
        if not candidates:
            reports.append(dict(victim=victim["run"], status="no_successful_BR", attempted=len(attempts)))
            continue
        _, strongest, digest = max(candidates, key=lambda c: (c[0], c[1]))
        result = evaluate_checkpoint(victim["checkpoint"], ["br"],
                    range(730000, 730000+a.test_episodes), strongest)
        write_new(output / "test" / f"{victim['run']}.json", result)
        reports.append(dict(victim=victim["run"], status="evaluated", attempted=len(attempts),
                            candidate_count=len(candidates), attacker=strongest,
                            attacker_sha256=digest, summary=result["summary"]))
    write_new(output / "summary.json", dict(reports=reports,
        note="Empirical best response from finite training/search; no worst-case certificate"))


if __name__ == "__main__":
    main()
