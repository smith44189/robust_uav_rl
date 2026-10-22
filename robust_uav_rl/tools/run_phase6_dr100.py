"""Run the gated Phase 6 DR100 control with frozen source and parallel seeds.

The pilot keeps the matched Phase 6 training budget (2M updates) but initially
uses only seeds 1 and 2.  It is a gate for deciding whether seeds 3--5 are
worth the compute, not by itself a final multi-seed algorithm ranking.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


PROFILES = {
    "smoke": dict(steps=512, warmup=256, save=512, buffer=8192,
                  seeds=[1, 2], validation_episodes=2, test_episodes=4),
    "pilot": dict(steps=2_000_000, warmup=25_000, save=100_000,
                  buffer=1_000_000, seeds=[1, 2],
                  validation_episodes=10, test_episodes=50),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def prepare(output, profile, workers, threads):
    if output.exists():
        raise FileExistsError(f"Refusing to reuse {output}")
    output.mkdir(parents=True)
    package = Path(__file__).resolve().parents[1]
    source = output / "source"
    hashes = {}
    for path in sorted(package.rglob("*.py")):
        rel = Path("robust_uav_rl") / path.relative_to(package)
        target = source / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(rel)] = sha256(target)

    spec = PROFILES[profile]
    runs = []
    for seed in spec["seeds"]:
        name = f"dr100_sq_s{seed}"
        command = [
            sys.executable, "-X", "utf8", "-u", "-m",
            "robust_uav_rl.train_phase2_td3",
            "--run_name", name, "--log_dir", str(output / "runs"),
            "--seed", str(seed), "--device", "cpu",
            "--buffer_size", str(spec["buffer"]),
            "--max_steps", str(spec["steps"]), "--max_episodes", "300000",
            "--warmup_steps", str(spec["warmup"]),
            "--save_freq", str(spec["save"]),
            "--eval_freq", "1000000000", "--log_freq", "100",
            "--actor_delay", "0", "--episode_len", "20", "--zeta", "28000",
            "--target_xy_range", "6", "--target_z_range", "1", "3",
            "--fail_radius", "14", "--mu_max_xy", "1", "--mu_max_z", ".3",
            "--pull_rate", "1", "--critic", "true", "--twin_reduce", "none",
            "--dr_corner_prob", "1.0", "--dr_uniform",
            "--adv_action_mode", "velocity", "--spoof", "none",
            "--lr_actor", ".0001", "--policy_freq", "2",
            "--actor_anchor_coef", "0", "--actor_grad_clip", "0",
            "--actor_residual_scale", "1",
        ]
        runs.append(dict(name=name, arm="dr100_sq", seed=seed,
                         command=command, status="pending"))

    plan = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        profile=profile,
        profile_spec=spec,
        workers=workers,
        threads_per_run=threads,
        source_sha256=hashes,
        cwd=str(source.resolve()),
        runs=runs,
        pid=os.getpid(),
        interpretation=(
            "Two-seed full-budget gate for the DR100 exposure control; "
            "not a final multi-seed ranking"
        ),
        primary_endpoint="2,000,000 updates; all attempted seeds retained",
        protocol=dict(
            training_match="Phase 6 matched four-arm settings; only DR episode probability changes from 0.3 to 1.0",
            initialization="from scratch; same architecture and training seed convention",
            box=[1.0, 1.0, 0.3],
            pull_rate=1.0,
            dr_distribution="uniform sphere",
            dr_episode_probability=1.0,
            critic="true state, single Q",
            selection_seed_start=1_220_000,
            selection_episodes=spec["validation_episodes"],
            test_seed_start=1_320_000,
            test_episodes=spec["test_episodes"],
            selection_scenarios=["clean", "uniform", "delayed", "reverse"],
            selection_rule="highest mission success, then lowest failure/no-takeoff, lowest mission cost, earliest update",
            extension_rule="Run seeds 3-5 only if the two-seed gate shows a credible benefit or is too heterogeneous to decide",
        ),
    )
    write_json(output / "experiment.json", plan)
    write_json(output / "status.json", dict(status="prepared", completed=0,
                                              total=len(runs), failures=[]))
    print(f"Prepared {len(runs)} runs: {output}")


def process_env(plan):
    return dict(
        os.environ,
        PYTHONUTF8="1",
        OMP_NUM_THREADS=str(plan["threads_per_run"]),
        MKL_NUM_THREADS=str(plan["threads_per_run"]),
        OPENBLAS_NUM_THREADS=str(plan["threads_per_run"]),
        CUDA_VISIBLE_DEVICES="-1",
        PYTHONPATH=plan["cwd"],
    )


def run_one(output_string, name):
    output = Path(output_string)
    plan = read_json(output / "experiment.json")
    run = next(item for item in plan["runs"] if item["name"] == name)
    if run["status"] == "completed":
        return name, 0, run.get("elapsed_seconds", 0.0)
    started = time.time()
    with (output / f"{name}.out").open("w", encoding="utf-8") as stdout, \
            (output / f"{name}.err").open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(run["command"], cwd=plan["cwd"],
                                   env=process_env(plan), stdout=stdout,
                                   stderr=stderr)
        write_json(output / "processes" / f"{name}.json", dict(
            pid=process.pid, status="running",
            started_utc=datetime.now(timezone.utc).isoformat()))
        code = process.wait()
    elapsed = time.time() - started
    write_json(output / "processes" / f"{name}.json", dict(
        pid=process.pid, status="completed" if code == 0 else "failed",
        exit_code=code, elapsed_seconds=elapsed))
    return name, code, elapsed


def verify_frozen_source(plan):
    source = Path(__file__).resolve().parents[2]
    if source != Path(plan["cwd"]):
        raise RuntimeError("Execute this module from the experiment's frozen source")
    for relative, digest in plan["source_sha256"].items():
        if sha256(source / relative) != digest:
            raise RuntimeError(f"Frozen source changed: {relative}")


def run_evaluation(output, plan):
    evaluation = plan.setdefault("evaluation", {})
    for stage, episodes, seed_start in (
        ("select", plan["protocol"]["selection_episodes"],
         plan["protocol"]["selection_seed_start"]),
        ("test", plan["protocol"]["test_episodes"],
         plan["protocol"]["test_seed_start"]),
    ):
        evaluation.update(status="running", stage=stage)
        write_json(output / "experiment.json", plan)
        command = [
            sys.executable, "-X", "utf8", "-u", "-m",
            "robust_uav_rl.eval.followup_pipeline", stage,
            "--experiment", str(output), "--output", str(output / "evaluation"),
            "--episodes", str(episodes), "--seed-start", str(seed_start),
        ]
        if stage == "test":
            command.append("--sensitivity")
        with (output / f"evaluation_{stage}.out").open("w", encoding="utf-8") as stdout, \
                (output / f"evaluation_{stage}.err").open("w", encoding="utf-8") as stderr:
            code = subprocess.call(command, cwd=plan["cwd"], env=process_env(plan),
                                   stdout=stdout, stderr=stderr)
        if code:
            evaluation.update(status="failed", stage=stage, exit_code=code)
            write_json(output / "experiment.json", plan)
            raise RuntimeError(f"Evaluation {stage} failed with exit code {code}")
    evaluation.update(status="completed", stage="test")
    write_json(output / "experiment.json", plan)


def execute(output):
    plan = read_json(output / "experiment.json")
    verify_frozen_source(plan)
    write_json(output / "runner.pid", dict(pid=os.getpid(),
                                             started_utc=datetime.now(timezone.utc).isoformat()))
    pending = [run["name"] for run in plan["runs"]
               if run["status"] != "completed"]
    failures = []
    write_json(output / "status.json", dict(status="training", completed=(
        len(plan["runs"]) - len(pending)), total=len(plan["runs"]), failures=[]))
    with ThreadPoolExecutor(max_workers=plan["workers"]) as pool:
        futures = {pool.submit(run_one, str(output), name): name for name in pending}
        for future in as_completed(futures):
            name, code, elapsed = future.result()
            run = next(item for item in plan["runs"] if item["name"] == name)
            run.update(status="completed" if code == 0 else "failed",
                       exit_code=code, elapsed_seconds=elapsed)
            if code:
                failures.append(name)
            write_json(output / "experiment.json", plan)
            write_json(output / "status.json", dict(
                status="training", completed=sum(item["status"] == "completed"
                                                   for item in plan["runs"]),
                total=len(plan["runs"]), failures=failures))
            print(f"{name}: {'completed' if code == 0 else 'failed'} "
                  f"({elapsed:.1f}s)", flush=True)
    if failures:
        write_json(output / "status.json", dict(status="failed", completed=sum(
            item["status"] == "completed" for item in plan["runs"]),
            total=len(plan["runs"]), failures=failures))
        raise SystemExit(f"Failed runs: {failures}")
    write_json(output / "status.json", dict(status="evaluating", completed=len(
        plan["runs"]), total=len(plan["runs"]), failures=[]))
    run_evaluation(output, plan)
    write_json(output / "status.json", dict(status="completed", completed=len(
        plan["runs"]), total=len(plan["runs"]), failures=[]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "execute"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 2 or not 1 <= args.threads <= 8:
        parser.error("workers must be 1..2 and threads must be 1..8")
    output = Path(args.output).resolve()
    if args.stage == "prepare":
        prepare(output, args.profile, args.workers, args.threads)
    else:
        execute(output)


if __name__ == "__main__":
    main()
