"""Run the Phase 6 warmup attack x critic-action 2x2 diagnostic."""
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


CELLS = {
    "w0_p0": dict(warmup_attack="none", projection="legacy"),
    "w1_p0": dict(warmup_attack="random", projection="legacy"),
    "w0_p1": dict(warmup_attack="none", projection="projected"),
    "w1_p1": dict(warmup_attack="random", projection="projected"),
}
PROFILES = {
    "smoke": dict(steps=512, warmup=256, save=512, buffer=8192, seeds=[1]),
    "diagnostic": dict(steps=2_000_000, warmup=25_000, save=100_000,
                       buffer=1_000_000, seeds=[1, 2]),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def prepare(output, profile, workers, threads):
    if output.exists():
        raise FileExistsError(f"Refusing to reuse {output}")
    output.mkdir(parents=True)
    package = Path(__file__).resolve().parents[1]
    source = output/"source"
    hashes = {}
    for path in sorted(package.rglob("*.py")):
        rel = Path("robust_uav_rl")/path.relative_to(package)
        target = source/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(rel)] = sha(target)
    cfg = PROFILES[profile]
    runs = []
    for seed in cfg["seeds"]:
        for cell, factors in CELLS.items():
            name = f"{cell}_s{seed}"
            command = [sys.executable,"-X","utf8","-u","-m","robust_uav_rl.train_phase2",
                "--run_name",name,"--log_dir",str(output/"runs"),"--seed",str(seed),
                "--device","cpu","--buffer_size",str(cfg["buffer"]),
                "--max_steps",str(cfg["steps"]),"--max_episodes","300000",
                "--warmup_steps",str(cfg["warmup"]),"--save_freq",str(cfg["save"]),
                "--eval_freq","1000000000","--log_freq","100","--actor_delay","0",
                "--episode_len","20","--zeta","28000","--target_xy_range","6",
                "--target_z_range","1","3","--fail_radius","14","--mu_max_xy","1",
                "--mu_max_z",".3","--pull_rate","1","--critic","true",
                "--twin_reduce","none","--dr_corner_prob",".3","--dr_uniform",
                "--adv_action_mode","velocity","--eta","2","--gamma",".99",
                "--critic_loss","mse","--lr_adv",".0001","--lr_actor",".0001",
                "--policy_freq","2","--matched_warmup_rng",
                "--warmup_attack",factors["warmup_attack"],
                "--critic_adv_projection",factors["projection"]]
            runs.append(dict(name=name,cell=cell,seed=seed,factors=factors,
                             command=command,status="pending"))
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(),profile=profile,
                profile_spec=cfg,workers=workers,threads_per_run=threads,cells=CELLS,
                source_sha256=hashes,cwd=str(source.resolve()),runs=runs,
                fixed=dict(box=[1,1,.3],pull_rate=1,eta=2,dr_probability=.3,
                           dr_distribution="uniform sphere",gamma=.99,critic="true",
                           twin_reduce="none",actor_update="simultaneous",sensor_noise_p=0,
                           yaw_penalty=0,initialization="from scratch; common torch seed by training seed"),
                primary_endpoint="2,000,000 updates; no performance selection",
                interpretation="Two-seed causal engineering diagnostic, not final model ranking",
                rng_control=dict(warmup_user_stream=7101,warmup_attack_stream=7102,
                                 post_warmup_target_seed_offset=20000))
    write(output/"experiment.json",plan)
    print(f"Prepared {len(runs)} runs: {output}")


def run_one(output_string, name):
    output = Path(output_string)
    plan = read(output/"experiment.json")
    run = next(r for r in plan["runs"] if r["name"]==name)
    if run["status"]=="completed":
        return name,0,run.get("elapsed_seconds",0)
    env = dict(os.environ,PYTHONUTF8="1",OMP_NUM_THREADS=str(plan["threads_per_run"]),
               MKL_NUM_THREADS=str(plan["threads_per_run"]),
               OPENBLAS_NUM_THREADS=str(plan["threads_per_run"]),CUDA_VISIBLE_DEVICES="-1",
               PYTHONPATH=plan["cwd"])
    started=time.time()
    with (output/(name+".out")).open("w",encoding="utf-8") as stdout, \
         (output/(name+".err")).open("w",encoding="utf-8") as stderr:
        process=subprocess.Popen(run["command"],cwd=plan["cwd"],env=env,
                                 stdout=stdout,stderr=stderr)
        pid=process.pid
        write(output/"processes"/(name+".json"),dict(pid=pid,status="running",
              started_utc=datetime.now(timezone.utc).isoformat()))
        code=process.wait()
    elapsed=time.time()-started
    write(output/"processes"/(name+".json"),dict(pid=pid,
          status="completed" if code==0 else "failed",exit_code=code,
          elapsed_seconds=elapsed))
    return name,code,elapsed


def audit_completed(output, plan):
    import torch
    groups={}
    init_states={}
    for run in plan["runs"]:
        if run["status"]!="completed":
            continue
        folder=output/"runs"/run["name"]
        manifest=read(folder/"run_manifest.json")
        warm=read(folder/"warmup_audit.json")
        assert manifest["cli"]["warmup_attack"]==run["factors"]["warmup_attack"]
        assert manifest["cli"]["critic_adv_projection"]==run["factors"]["projection"]
        assert manifest["cli"]["matched_warmup_rng"] is True
        ck=torch.load(folder/"checkpoints"/"rddpg_asym_init.pt",map_location="cpu",weights_only=False)
        assert ck["critic_adv_projection"]==run["factors"]["projection"]
        h=hashlib.sha256()
        for section in ("user_actor","adv_actor","critic"):
            for key,value in sorted(ck[section].items()):
                h.update(section.encode());h.update(key.encode());h.update(value.numpy().tobytes())
        init_states.setdefault(run["seed"],set()).add(h.hexdigest())
        groups[(run["seed"],run["factors"]["warmup_attack"])]=groups.get(
            (run["seed"],run["factors"]["warmup_attack"]),[])+[warm]
    for hashes in init_states.values():
        assert len(hashes)==1,"Initial networks differ within a seed"
    for pair in groups.values():
        if len(pair)==2:
            assert pair[0]["transition_sha256"]==pair[1]["transition_sha256"]
    for seed in init_states:
        user={read(output/"runs"/r["name"]/"warmup_audit.json")["user_action_sha256"]
              for r in plan["runs"] if r["seed"]==seed and r["status"]=="completed"}
        assert len(user)==1,"Warmup user-action stream differs across cells"
    return dict(initial_network_hashes={str(k):next(iter(v)) for k,v in init_states.items()},
                matched_warmup_pairs=len([v for v in groups.values() if len(v)==2]))


def execute(output):
    plan=read(output/"experiment.json")
    source=Path(__file__).resolve().parents[2]
    assert source==Path(plan["cwd"]),"Execute with the frozen source"
    for path,digest in plan["source_sha256"].items():
        assert sha(source/path)==digest,path
    stable_runs=[{k:v for k,v in r.items() if k not in
                  ("status","exit_code","elapsed_seconds")} for r in plan["runs"]]
    stable_plan={k:v for k,v in plan.items() if k!="runs"}
    stable_plan["runs"]=stable_runs
    fingerprint=dict(protocol_sha256=hashlib.sha256(json.dumps(
        stable_plan,ensure_ascii=False,sort_keys=True).encode("utf-8")).hexdigest())
    if (output/"execution_manifest.json").exists():
        assert read(output/"execution_manifest.json")==fingerprint
    else:
        write(output/"execution_manifest.json",fingerprint)
    pending=[r["name"] for r in plan["runs"] if r["status"]!="completed"]
    write(output/"status.json",dict(status="running",completed=len(plan["runs"])-len(pending),
                                    total=len(plan["runs"]),failures=[]))
    failures=[]
    with ThreadPoolExecutor(max_workers=plan["workers"]) as pool:
        futures={pool.submit(run_one,str(output),name):name for name in pending}
        for future in as_completed(futures):
            name,code,elapsed=future.result()
            # Only this controller mutates the shared plan.
            run=next(r for r in plan["runs"] if r["name"]==name)
            run.update(status="completed" if code==0 else "failed",exit_code=code,
                       elapsed_seconds=elapsed)
            if code:
                failures.append(name)
            write(output/"experiment.json",plan)
            audit=audit_completed(output,plan)
            write(output/"status.json",dict(status="running",completed=sum(
                  r["status"]=="completed" for r in plan["runs"]),total=len(plan["runs"]),
                  failures=failures,audit=audit))
            print(f"{name}: {'completed' if code==0 else 'failed'} ({elapsed:.1f}s)",flush=True)
    final="completed" if not failures else "failed"
    write(output/"status.json",dict(status=final,completed=sum(
          r["status"]=="completed" for r in plan["runs"]),total=len(plan["runs"]),
          failures=failures,audit=audit_completed(output,plan)))
    if failures:
        raise SystemExit(f"Failed runs: {failures}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["prepare","execute"])
    p.add_argument("--output",required=True)
    p.add_argument("--profile",choices=PROFILES,default="smoke")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args()
    if not 1<=a.workers<=4 or not 1<=a.threads<=8:
        p.error("workers must be 1..4 and threads 1..8")
    output=Path(a.output).resolve()
    if a.stage=="prepare":
        prepare(output,a.profile,a.workers,a.threads)
    else:
        execute(output)


if __name__=="__main__":
    main()
