"""Frozen-protocol sensor ablation on a controlled scalar double integrator.

This is a model-based mechanism study, not RL training or a new algorithm.
All non-oracle methods see only the same measurements, their own applied
controls, and a common assumed model. Output directories are never reused.
"""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import sys
sys.dont_write_bytecode = True
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
from scipy.linalg import solve_discrete_are
from observers import build_observer
from theory_checks import run_theory_checks, validate_runner_gain, observer_integration_checks

BASE = Path(__file__).resolve().parent
METHODS = ["oracle", "raw", "integrator", "velocity_kf", "bias_kf", "window4", "window20"]


def dump(path, data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_config():
    dt = .05
    A = np.array([[1.,dt],[0.,1.]])
    B = np.array([[.5*dt*dt],[dt]])
    Q = np.diag([1.,.2])
    R = np.array([[.1]])
    P = solve_discrete_are(A,B,Q,R)
    K = np.linalg.solve(R+B.T@P@B,B.T@P@A).ravel()
    cases = [{"id":f"{anchor}__{vel}__{attack}", "anchor":anchor,
              "velocity":vel,"attack":attack}
             for anchor in ("clean", "biased")
             for vel in ("clean", "biased", "white_noise")
             for attack in ("none", "ramp", "sine", "reverse")]
    return {
        "protocol_date":"2026-10-04", "status":"frozen_before_simulation",
        "model":{"dt":dt,"horizon_s":20.,"A":A.tolist(),"B":B.ravel().tolist(),
                 "process_accel_std":.1,"process_noise":"independent Gaussian acceleration each interval",
                 "initial_position_m":"independent sign times U[1,3]", "initial_velocity_mps":"U[-.3,.3]",
                 "goal_position_m":0.,"action_limit_mps2":2.},
        "controller":{"type":"discrete LQR with action clipping","Q":Q.tolist(),"R":R.tolist(),
                      "K":K.tolist(),"same_gain_for_all_observers":True},
        "sensor":{"initial_position_bias_m":.5,"position_bias_persists":True,
                  "velocity_bias_mps":.02,"velocity_white_noise_sd_mps":.05,
                  "position_white_noise_sd_m":0.,"dynamic_position_bias_max_m":.5,
                  "dynamic_position_rate_max_mps":.1,"total_position_bias_max_m":1.,
                  "bias_signs":"sampled independently of true initial state; shared across methods",
                  "measurement":"y_p=p+b_initial+b_dynamic; y_v=v+b_velocity+n_velocity"},
        "observer_config":{"dt":dt,"process_accel_std":.1,"position_noise_std":.02,
                           "velocity_noise_std":.05,"initial_position_std":.1,
                           "initial_velocity_std":.3,"position_bias_prior_std":.5,
                           "velocity_bias_prior_std":.05,"position_bias_rw_std":.01},
        "information_boundary":"All non-oracle methods get the same sensor model and paired exogenous realizations, their own observations and applied controls, and common observer config. Actual observations differ as closed-loop states differ. No true state, noise realization, scenario label, attack sign, or realized bias is passed.",
        "observer_caveat":"KF position covariance floor, velocity covariance even in clean/bias cells, and bias random walk are fixed heuristics. The augmented KF is not an adversarial robustness certificate.",
        "methods":METHODS,"cases":cases,
        "development_seeds":list(range(26100500,26100516)),
        "confirmation_seeds":list(range(26100600,26100664)),
        "data_split":"Development seeds only check clean oracle controller. No observer tuning. Confirmation seeds are frozen before any result is read.",
        "metrics":{"cost":"dt * sum_{t=0}^{T-1} (p_t^2 + .2*v_t^2 + .1*u_t^2)",
                   "success":"Every post-transition sample in final 3 seconds has abs(p)<=.1m and abs(v)<=.1m/s",
                   "failure":"Any abs(p)>8m OR abs(v)>5m/s, recorded without early termination",
                   "fixed_horizon":True,"estimation_rmse":"time RMS over t=0..T; then average episode RMS"},
        "validation":{"nominal_oracle_min_success_rate":.95,
                      "bootstrap_replicates":2000,"bootstrap_seed":26100499},
    }


def make_sample(seed, cfg):
    # Generator is independent of the method and case; no Python hash seeding.
    rng = np.random.default_rng(seed)
    n = round(cfg["model"]["horizon_s"]/cfg["model"]["dt"])
    return {
        "initial_state":np.array([rng.choice([-1.,1.])*rng.uniform(1.,3.),rng.uniform(-.3,.3)]),
        "position_bias_sign":float(rng.choice([-1.,1.])),
        "velocity_bias_sign":float(rng.choice([-1.,1.])),
        "attack_sign":float(rng.choice([-1.,1.])),
        "process_noise":rng.normal(0.,cfg["model"]["process_accel_std"],n),
        "velocity_noise_standard":rng.normal(size=n+1),
    }


def sensor_series(sample, case, cfg):
    m,s = cfg["model"],cfg["sensor"]
    dt = m["dt"]
    n = len(sample["process_noise"])
    t = dt*np.arange(n+1)
    sign = sample["attack_sign"]
    if case["attack"] == "none":
        dynamic = np.zeros(n+1)
    elif case["attack"] == "ramp":
        dynamic = sign*np.minimum(.1*t,.5)
    elif case["attack"] == "sine":
        dynamic = sign*.5*np.sin(.2*t)
    elif case["attack"] == "reverse":
        dynamic = np.zeros(n+1)
        for i in range(n):
            dynamic[i+1] = np.clip(dynamic[i]+dt*.1*sign*(1 if t[i]<8. else -1),-.5,.5)
    else:
        raise ValueError(case)
    b0 = sample["position_bias_sign"]*s["initial_position_bias_m"] if case["anchor"]=="biased" else 0.
    bv = sample["velocity_bias_sign"]*s["velocity_bias_mps"] if case["velocity"]=="biased" else 0.
    nv = s["velocity_white_noise_sd_mps"]*sample["velocity_noise_standard"] if case["velocity"]=="white_noise" else np.zeros(n+1)
    corruption = np.column_stack([b0+dynamic,bv+nv])
    assert np.max(np.abs(corruption[:,0])) <= s["total_position_bias_max_m"]+1e-12
    assert np.max(np.abs(np.diff(corruption[:,0])))/dt <= s["dynamic_position_rate_max_mps"]+1e-10
    return corruption


def rollout(method,case,seed,cfg,save_trace=False,zero_process=False):
    sample=make_sample(seed,cfg)
    if zero_process:
        sample["process_noise"][:]=0.
    corruption=sensor_series(sample,case,cfg)
    A=np.asarray(cfg["model"]["A"]); B=np.asarray(cfg["model"]["B"])
    K=np.asarray(cfg["controller"]["K"]); dt=cfg["model"]["dt"]
    n=len(sample["process_noise"])
    states=np.empty((n+1,2)); estimates=np.empty_like(states); observations=np.empty_like(states)
    actions=np.empty(n)
    states[0]=sample["initial_state"]
    observations[0]=states[0]+corruption[0]
    observer = None if method=="oracle" else build_observer(method,cfg["observer_config"],observations[0].copy())
    estimates[0]=states[0] if observer is None else observer.estimate()
    for i in range(n):
        actions[i]=np.clip(-float(K@estimates[i]),-cfg["model"]["action_limit_mps2"],cfg["model"]["action_limit_mps2"])
        states[i+1]=A@states[i]+B*(actions[i]+sample["process_noise"][i])
        observations[i+1]=states[i+1]+corruption[i+1]
        estimates[i+1]=states[i+1] if observer is None else observer.update(observations[i+1].copy(),float(actions[i]))
    assert np.all(np.isfinite(states)) and np.all(np.isfinite(estimates))
    final=states[-round(3./dt):]
    err=estimates-states
    cost=dt*float(np.sum(states[:-1,0]**2+.2*states[:-1,1]**2+.1*actions**2))
    row={"case":case["id"],"anchor":case["anchor"],"velocity":case["velocity"],"attack":case["attack"],
         "method":method,"seed":seed,"initial_state":states[0].tolist(),"cost":cost,
         "success":bool(np.all(np.abs(final[:,0])<=.1) and np.all(np.abs(final[:,1])<=.1)),
         "failure":bool(np.any(np.abs(states[:,0])>8.) or np.any(np.abs(states[:,1])>5.)),
         "position_estimation_rmse_m":float(np.sqrt(np.mean(err[:,0]**2))),
         "velocity_estimation_rmse_mps":float(np.sqrt(np.mean(err[:,1]**2))),
         "final_position_abs_m":float(abs(states[-1,0])),
         "final_position_signed_m":float(states[-1,0]),
         "last3_position_rmse_m":float(np.sqrt(np.mean(final[:,0]**2))),
         "last3_velocity_rmse_mps":float(np.sqrt(np.mean(final[:,1]**2))),
         "action_saturation_fraction":float(np.mean(np.abs(actions)>=cfg["model"]["action_limit_mps2"]-1e-12))}
    trace={"state":states,"estimate":estimates,"observation":observations,"action":actions,
           "corruption":corruption,"process_noise":sample["process_noise"],"dt":np.asarray(dt)} if save_trace else None
    return row,trace


def run_job(job):
    method,case,seeds,cfg=job
    rows=[]; traces={}
    for seed in seeds:
        row,trace=rollout(method,case,seed,cfg,save_trace=(seed==seeds[0]))
        rows.append(row)
        if trace is not None:
            traces=trace
    return method,case["id"],rows,traces


def summarize(rows,cfg):
    groups=[]
    for case in cfg["cases"]:
        for method in METHODS:
            selected=sorted([r for r in rows if r["case"]==case["id"] and r["method"]==method],key=lambda r:r["seed"])
            groups.append({"case":case["id"],"anchor":case["anchor"],"velocity":case["velocity"],"attack":case["attack"],
                           "method":method,"episodes":len(selected),
                           **{k:float(np.mean([r[k] for r in selected])) for k in (
                               "cost","success","failure","position_estimation_rmse_m","velocity_estimation_rmse_mps",
                               "final_position_abs_m","last3_position_rmse_m","last3_velocity_rmse_mps","action_saturation_fraction")}})
    rng=np.random.default_rng(cfg["validation"]["bootstrap_seed"])
    paired=[]
    n=len(cfg["confirmation_seeds"])
    indices=rng.integers(0,n,(cfg["validation"]["bootstrap_replicates"],n))
    for case in cfg["cases"]:
        by_method={m:sorted([r for r in rows if r["case"]==case["id"] and r["method"]==m],key=lambda r:r["seed"]) for m in METHODS}
        for m in METHODS:
            if m=="integrator":continue
            diff=np.array([a["cost"]-b["cost"] for a,b in zip(by_method[m],by_method["integrator"])])
            ci=np.quantile(np.mean(diff[indices],axis=1),[.025,.975])
            paired.append({"case":case["id"],"comparison":m+" minus integrator","mean_cost_difference":float(np.mean(diff)),
                           "goal_noise_bootstrap95":ci.tolist()})
    return {"groups":groups,"paired_cost_comparisons":paired,"total_confirmation_episodes":len(rows),
            "interval_scope":"Environment initial-state/noise seeds conditional on fixed estimators; not training-seed uncertainty. No multiplicity adjustment.",
            "interpretation":"Fixed model-based baselines only; no learned policy, no worst-case attack optimization, no novel algorithm claim."}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError("Output must be a new directory: "+str(args.output))
    args.output.mkdir(parents=True)
    cfg=make_config()
    dump(args.output/"protocol.json",cfg) # Written before generating evaluation data.
    source_hashes={p.name:sha(p) for p in sorted(BASE.glob("*.py"))}
    manifest={"created_utc":datetime.now(timezone.utc).isoformat(),"python":sys.version,
              "platform":platform.platform(),"numpy":np.__version__,"device":"cpu","workers":args.workers,
              "source_sha256":source_hashes,"protocol_sha256":sha(args.output/"protocol.json")}
    dump(args.output/"manifest.json",manifest)
    theory=run_theory_checks(dt=cfg["model"]["dt"],horizon_s=cfg["model"]["horizon_s"])
    gain_check=validate_runner_gain(cfg["controller"]["K"],cfg["model"]["dt"])
    dump(args.output/"theory_checks.json",{"checks":theory,"runner_gain_check":gain_check,
                                         "actual_observer_paired_worlds":observer_integration_checks(build_observer)})
    nominal_case=next(c for c in cfg["cases"] if c["id"]=="clean__clean__none")
    nominal=[rollout("oracle",nominal_case,s,cfg)[0] for s in cfg["development_seeds"]]
    rate=float(np.mean([r["success"] for r in nominal]))
    dump(args.output/"nominal_gate.json",{"success_rate":rate,"episodes":nominal,"required":.95})
    if rate < cfg["validation"]["nominal_oracle_min_success_rate"]:
        raise RuntimeError("Nominal controller failed; do not continue sensor comparison")
    print(f"nominal oracle gate {rate:.1%}; starting {len(cfg['cases'])*len(METHODS)} jobs",flush=True)
    jobs=[(m,c,cfg["confirmation_seeds"],cfg) for c in cfg["cases"] for m in METHODS]
    rows=[]; start=time.perf_counter()
    (args.output/"traces").mkdir()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,future in enumerate(as_completed([pool.submit(run_job,j) for j in jobs]),1):
            method,case,new_rows,trace=future.result()
            rows.extend(new_rows)
            np.savez_compressed(args.output/"traces"/f"{case}__{method}.npz",**trace)
            dump(args.output/"status.json",{"status":"running","completed_jobs":i,"total_jobs":len(jobs),"elapsed_s":time.perf_counter()-start})
            if i%14==0:print(f"{i}/{len(jobs)} jobs; {time.perf_counter()-start:.1f}s",flush=True)
    rows.sort(key=lambda r:(r["case"],r["method"],r["seed"]))
    dump(args.output/"episodes.json",rows)
    dump(args.output/"summary.json",summarize(rows,cfg))
    # Exact information sanity: process-free integrator under clean sensors is oracle.
    exact_checks=[]
    for seed in cfg["development_seeds"]:
        _,oracle=rollout("oracle",nominal_case,seed,cfg,True,True)
        _,integrator=rollout("integrator",nominal_case,seed,cfg,True,True)
        error=float(np.max(np.abs(oracle["state"]-integrator["state"])))
        assert error<1e-9,error
        exact_checks.append(error)
    dump(args.output/"exact_information_check.json",{"passed":True,"max_state_difference":max(exact_checks),"zero_process":True})
    assert source_hashes=={name:sha(BASE/name) for name in source_hashes},"Source changed during run"
    manifest["completed_utc"]=datetime.now(timezone.utc).isoformat()
    manifest["elapsed_s"]=time.perf_counter()-start
    manifest["source_unchanged"]=True
    manifest["output_sha256"]={str(p.relative_to(args.output)):sha(p) for p in sorted(args.output.rglob("*"))
                                if p.is_file() and p.name not in ("manifest.json","status.json")}
    dump(args.output/"manifest.json",manifest)
    dump(args.output/"status.json",{"status":"completed","episodes":len(rows),"elapsed_s":manifest["elapsed_s"]})
    print(json.dumps({"output":str(args.output),"episodes":len(rows),"elapsed_s":manifest["elapsed_s"]}),flush=True)


if __name__=="__main__":main()
