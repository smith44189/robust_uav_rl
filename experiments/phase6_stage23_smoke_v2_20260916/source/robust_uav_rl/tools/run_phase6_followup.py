"""Freeze source and run the Phase 6 ablations sequentially, with bounded CPU use.

Examples (from repository root):
  python -m robust_uav_rl.tools.run_phase6_followup --profile smoke --output experiments/p6_smoke
  python -m robust_uav_rl.tools.run_phase6_followup --profile pilot --output experiments/p6_pilot
  python -m robust_uav_rl.tools.run_phase6_followup --profile full --output experiments/p6_full --plan-only

An existing output directory is refused. Status/commands/logs stay in the output.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ARMS = {
    "clean_sq": dict(trainer="td3", dr=0., critic="true", twin="none"),
    "dr30_sq": dict(trainer="td3", dr=.3, critic="true", twin="none"),
    "dr100_sq": dict(trainer="td3", dr=1., critic="true", twin="none"),
    "rarl30": dict(trainer="rddpg", dr=.3, critic="true", twin="none", eta=0.),
    "rddpg30": dict(trainer="rddpg", dr=.3, critic="true", twin="none", eta=2.),
    "td3_clean": dict(trainer="td3", dr=0., critic="obs", twin="max"),
    "td3_dr30": dict(trainer="td3", dr=.3, critic="obs", twin="max"),
}
PROFILES = {
    "smoke": dict(steps=512, warmup=256, save=512, buffer=8192, seeds=[1], arms=list(ARMS)),
    "pilot": dict(steps=100_000, warmup=25_000, save=50_000, buffer=1_000_000,
                  seeds=[1], arms=["dr30_sq", "rarl30", "rddpg30"]),
    "full": dict(steps=2_000_000, warmup=25_000, save=100_000, buffer=1_000_000,
                 seeds=[1, 2, 3, 4, 5], arms=list(ARMS)),
}


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def create_plan(output, profile, arms, seeds, threads):
    if output.exists():
        raise FileExistsError(f"Refusing to reuse an experiment directory: {output}")
    output.mkdir(parents=True)
    package = Path(__file__).resolve().parents[1]
    source = output / "source"
    hashes = {}
    for p in sorted(package.rglob("*.py")):
        rel = Path("robust_uav_rl") / p.relative_to(package)
        dest = source / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        hashes[str(rel)] = hashlib.sha256(dest.read_bytes()).hexdigest()
    spec = PROFILES[profile]
    runs = []
    for seed in seeds:
        for arm in arms:
            cfg = ARMS[arm]
            trainer = "train_phase2" if cfg["trainer"] == "rddpg" else "train_phase2_td3"
            name = f"{arm}_s{seed}"
            cli = ["--run_name", name, "--log_dir", str(output / "runs"),
                   "--seed", str(seed), "--device", "cpu", "--buffer_size", str(spec["buffer"]),
                   "--max_steps", str(spec["steps"]), "--max_episodes", "300000",
                   "--warmup_steps", str(spec["warmup"]), "--save_freq", str(spec["save"]),
                   "--eval_freq", "1000000000", "--log_freq", "100", "--actor_delay", "0",
                   "--episode_len", "20", "--zeta", "28000", "--target_xy_range", "6",
                   "--target_z_range", "1", "3", "--fail_radius", "14",
                   "--mu_max_xy", "1", "--mu_max_z", ".3", "--pull_rate", "1",
                   "--critic", cfg["critic"], "--twin_reduce", cfg["twin"],
                   "--dr_corner_prob", str(cfg["dr"]), "--dr_uniform",
                   "--adv_action_mode", "velocity"]
            if cfg["trainer"] == "rddpg":
                cli += ["--warmup_attack", "none", "--eta", str(cfg["eta"]),
                        "--gamma", ".99", "--critic_loss", "mse", "--lr_adv", ".0001"]
            else:
                cli += ["--spoof", "none"]
            runs.append(dict(name=name, arm=arm, seed=seed,
                             command=[sys.executable, "-u", "-m", "robust_uav_rl." + trainer] + cli,
                             status="pending"))
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), profile=profile,
                profile_spec=spec, threads=threads, source_sha256=hashes,
                cwd=str(source), runs=runs, pid=os.getpid(),
                interpretation="smoke/pilot are engineering checks, not an algorithm ranking",
                protocol=dict(selection_seed_start=620000, selection_episodes=10,
                              test_seed_start=720000, test_episodes=50,
                              selection_scenarios=["clean", "uniform", "delayed", "reverse"],
                              selection_rule="highest mean mission success, then lowest (termination OR no-takeoff) rate, lowest mission cost, earliest update",
                              failed_runs="keep every attempted training seed in the denominator",
                              initialization="same user Actor architecture and torch seed; common clean warmup; no warmstart"))
    write_json(output / "experiment.json", plan)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=list(PROFILES), default="smoke")
    p.add_argument("--output", required=True)
    p.add_argument("--arms", nargs="+", choices=list(ARMS))
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--evaluate-after", action="store_true",
                   help="After training, run checkpoint selection and held-out mission evaluation")
    p.add_argument("--warmstart", help="One common actor checkpoint for every arm")
    p.add_argument("--warmstart-critic",
                   help="One common clean critic checkpoint for every arm")
    p.add_argument("--actor-delay", type=int, default=None,
                   help="Override critic-only warmup updates (recommended 20000 with warmstart)")
    p.add_argument("--lr-actor", type=float, default=1e-4)
    p.add_argument("--policy-freq", type=int, default=2)
    p.add_argument("--actor-anchor-coef", type=float, default=0.0)
    p.add_argument("--actor-grad-clip", type=float, default=0.0)
    p.add_argument("--actor-residual-scale", type=float, default=1.0)
    p.add_argument("--save-freq", type=int)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--buffer-size", type=int)
    p.add_argument("--mu-max-xy", type=float, default=1.)
    p.add_argument("--mu-max-z", type=float, default=.3)
    p.add_argument("--pull-rate", type=float, default=1.)
    p.add_argument("--validation-episodes", type=int)
    p.add_argument("--test-episodes", type=int)
    p.add_argument("--validation-seed-start", type=int, default=620000)
    p.add_argument("--test-seed-start", type=int, default=720000)
    a = p.parse_args()
    if a.threads < 1 or (a.seeds is not None and any(s < 0 for s in a.seeds)):
        p.error("threads must be positive and seeds nonnegative")
    if not all(math.isfinite(v) and v > 0 for v in (a.mu_max_xy, a.mu_max_z, a.pull_rate)):
        p.error("box bounds and pull rate must be finite and positive")
    output = Path(a.output).resolve()
    plan = create_plan(output, a.profile, a.arms or PROFILES[a.profile]["arms"],
                       a.seeds or PROFILES[a.profile]["seeds"], a.threads)
    if a.warmstart:
        warmstart = str(Path(a.warmstart).resolve())
        if not Path(warmstart).is_file():
            p.error("warmstart checkpoint does not exist")
        for run in plan["runs"]:
            run["command"] += ["--warmstart", warmstart]
        plan["protocol"]["common_warmstart"] = warmstart
        plan["protocol"]["initialization"] = "identical actor weights from common checkpoint; common clean warmup"
    if a.warmstart_critic:
        warmstart_critic = str(Path(a.warmstart_critic).resolve())
        if not Path(warmstart_critic).is_file():
            p.error("warmstart critic checkpoint does not exist")
        for run in plan["runs"]:
            run["command"] += ["--warmstart_critic", warmstart_critic]
        plan["protocol"]["common_warmstart_critic"] = warmstart_critic
    delay = a.actor_delay if a.actor_delay is not None else (20000 if a.warmstart else 0)
    for run in plan["runs"]:
        for flag, value in (("--mu_max_xy", a.mu_max_xy), ("--mu_max_z", a.mu_max_z),
                            ("--pull_rate", a.pull_rate)):
            run["command"][run["command"].index(flag)+1] = str(value)
        i = run["command"].index("--actor_delay")
        run["command"][i+1] = str(delay)
        run["command"] += ["--lr_actor", str(a.lr_actor),
                           "--policy_freq", str(a.policy_freq),
                           "--actor_anchor_coef", str(a.actor_anchor_coef),
                           "--actor_grad_clip", str(a.actor_grad_clip),
                           "--actor_residual_scale", str(a.actor_residual_scale)]
        if a.save_freq is not None:
            i = run["command"].index("--save_freq")
            run["command"][i+1] = str(a.save_freq)
        if a.max_steps is not None:
            i = run["command"].index("--max_steps")
            run["command"][i+1] = str(a.max_steps)
        if a.buffer_size is not None:
            i = run["command"].index("--buffer_size")
            run["command"][i+1] = str(a.buffer_size)
    plan["protocol"]["actor_delay"] = delay
    plan["protocol"]["lr_actor"] = a.lr_actor
    plan["protocol"]["policy_freq"] = a.policy_freq
    plan["protocol"]["actor_anchor_coef"] = a.actor_anchor_coef
    plan["protocol"]["actor_grad_clip"] = a.actor_grad_clip
    plan["protocol"]["actor_residual_scale"] = a.actor_residual_scale
    plan["protocol"]["save_freq"] = a.save_freq or plan["profile_spec"]["save"]
    plan["protocol"]["max_steps"] = a.max_steps or plan["profile_spec"]["steps"]
    plan["protocol"]["buffer_size"] = a.buffer_size or plan["profile_spec"]["buffer"]
    plan["protocol"]["selection_seed_start"] = a.validation_seed_start
    plan["protocol"]["test_seed_start"] = a.test_seed_start
    plan["protocol"]["evaluation_env_overrides"] = dict(
        mu_max_xy=a.mu_max_xy, mu_max_z=a.mu_max_z, pull_rate=a.pull_rate)
    plan["protocol"]["sensitivity_boxes"] = "fixed absolute boxes, not multiples of the training box"
    write_json(output / "experiment.json", plan)
    if a.plan_only:
        print(f"Plan only: {output / 'experiment.json'}")
        return
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS=str(a.threads),
               MKL_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads),
               CUDA_VISIBLE_DEVICES="-1")
    # Python must import the frozen source, not an inherited workspace PYTHONPATH.
    env["PYTHONPATH"] = plan["cwd"]
    for run in plan["runs"]:
        started = time.time()
        log = output / (run["name"] + ".out")
        print(f"START {run['name']} ({a.profile})", flush=True)
        run.update(status="running", started_utc=datetime.now(timezone.utc).isoformat())
        write_json(output / "experiment.json", plan)
        try:
            with log.open("w", encoding="utf-8") as stream:
                process = subprocess.Popen(run["command"], cwd=plan["cwd"], env=env,
                                           stdout=stream, stderr=subprocess.STDOUT)
                run["pid"] = process.pid
                write_json(output / "experiment.json", plan)
                try:
                    code = process.wait()
                except BaseException:
                    process.terminate()
                    process.wait()
                    raise
            run.update(status="completed" if code == 0 else "failed", exit_code=code,
                       elapsed_seconds=time.time()-started)
        except BaseException as exc:
            run.update(status="interrupted", error=repr(exc), elapsed_seconds=time.time()-started)
            write_json(output / "experiment.json", plan)
            raise
        write_json(output / "experiment.json", plan)
        print(f"END {run['name']}: {run['status']} ({run['elapsed_seconds']:.1f}s)", flush=True)
        if run["status"] == "failed" and a.profile == "smoke":
            raise SystemExit(f"Stopped after failed training; inspect {log}")
    print(f"All runs completed: {output}", flush=True)
    if a.evaluate_after:
        val_n = a.validation_episodes or (10 if a.profile == "full" else 2)
        test_n = a.test_episodes or (50 if a.profile == "full" else 4)
        plan["evaluation"] = dict(status="running", validation_episodes=val_n,
                                  test_episodes=test_n)
        write_json(output / "experiment.json", plan)
        for stage, n in (("select", plan["evaluation"]["validation_episodes"]),
                         ("test", plan["evaluation"]["test_episodes"])):
            cmd = [sys.executable, "-u", "-m", "robust_uav_rl.eval.followup_pipeline", stage,
                   "--experiment", str(output), "--output", str(output / "evaluation"),
                   "--episodes", str(n), "--seed-start",
                   str(a.validation_seed_start if stage == "select" else a.test_seed_start)]
            if stage == "test":
                cmd += ["--sensitivity"]
            with (output / f"evaluation_{stage}.out").open("w", encoding="utf-8") as log:
                process = subprocess.Popen(cmd, cwd=plan["cwd"], env=env, stdout=log,
                                           stderr=subprocess.STDOUT)
                try:
                    code = process.wait()
                except BaseException:
                    process.terminate()
                    process.wait()
                    plan["evaluation"].update(status="interrupted", stage=stage)
                    write_json(output / "experiment.json", plan)
                    raise
            if code:
                plan["evaluation"].update(status="failed", stage=stage, exit_code=code)
                write_json(output / "experiment.json", plan)
                raise SystemExit(f"Evaluation {stage} failed; inspect its output log")
        plan["evaluation"]["status"] = "completed"
        write_json(output / "experiment.json", plan)
    if any(r["status"] == "failed" for r in plan["runs"]):
        raise SystemExit("Some training runs failed; these remain in experiment.json")


if __name__ == "__main__":
    main()
