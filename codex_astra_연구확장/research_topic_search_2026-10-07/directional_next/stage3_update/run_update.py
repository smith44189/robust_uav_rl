"""Frozen one-policy-update experiment with independently proposed direction."""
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
    sys.path.insert(0, str(HERE.parent.parent))
from directional_next.model import build_pools
from directional_next.reference import state_value_gradient
from directional_next.stage3_update.update_sampling import OnPolicyTrajectoryStreams, sample_direction_proposal
from directional_next.stage3_update.update_routes import run_direction_screen, run_finite_value, assemble_route

SOURCES = ("__init__.py", "update_sampling.py", "finite_confidence.py", "update_routes.py", "run_update.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def previous_hashes():
    return {str(x.relative_to(HERE.parent)): sha(x) for x in sorted(HERE.parent.rglob("*"))
            if x.is_file() and HERE not in x.parents and "__pycache__" not in x.parts}


def evaluate(pool, theta, d, step):
    old, gradients = zip(*[state_value_gradient(t.base,t.delta,theta) for t in pool.tasks])
    old = np.asarray(old)+np.asarray([t.offset for t in pool.tasks])
    new = np.asarray([t.offset+state_value_gradient(t.base,t.delta,theta+d*step)[0] for t in pool.tasks])
    k = pool.tail_count
    old_risk, new_risk = float(np.sort(old)[:k].mean()), float(np.sort(new)[:k].mean())
    tail = np.argsort(old, kind="stable")[:k]
    return {"current_task_means": old.tolist(), "candidate_task_means": new.tolist(),
            "current_risk": old_risk, "candidate_risk": new_risk, "true_gain": new_risk-old_risk,
            "true_directional_derivative": float(d*np.asarray(gradients)[tail].mean()),
            "theta_candidate": theta+d*step, "evaluation_only": True}


def job(payload):
    cfg, pool, seed, step, output = payload
    t0 = time.perf_counter()
    proposal = sample_direction_proposal(pool, cfg["theta_current"], seed, cfg["proposal_per_task"], cfg["proposal_namespace"])
    d, theta = proposal["direction"], cfg["theta_current"]
    screen_stream = OnPolicyTrajectoryStreams(pool,theta,d,seed,cfg["max_total_samples"],cfg["screen_namespace"])
    # Gate outcome/count schedule is determined before *any* finite observations.
    screen, screen_history = run_direction_screen(pool, screen_stream, cfg)
    current = OnPolicyTrajectoryStreams(pool,theta,d,seed,cfg["max_total_samples"],cfg["current_value_namespace"])
    candidate = OnPolicyTrajectoryStreams(pool,theta+d*step,d,seed,cfg["max_total_samples"],cfg["candidate_value_namespace"])
    rows, histories, details = [], {"screen": screen_history}, {"proposal": proposal, "screen": screen}
    for method in cfg["methods"]:
        screened = method == "screened_value"
        if screened and screen["sign"] < 0:
            finite = None
        else:
            remaining = cfg["max_total_samples"]-proposal["samples"]-(screen["samples"] if screened else 0)
            delta = cfg["total_delta"] if method == "direct_value" else cfg["finite_screened_delta"]
            finite, history = run_finite_value(pool,candidate,current,cfg,remaining,delta)
            histories[method] = history
            details[method] = finite
        rows.append(assemble_route(method,proposal,cfg,finite,screen if screened else None))
    # Only now attach evaluation truth; none is passed to decisions above.
    truth = evaluate(pool,theta,d,step)
    for row in rows:
        gain, local = truth["true_gain"], truth["true_directional_derivative"]
        row.update(case=pool.name, seed=seed, step=step, primary_step=step == cfg["primary_step"],
                   true_gain=gain, true_directional_derivative=local,
                   beneficial_proposal=gain > cfg["improvement_threshold"],
                   harmful_accepted=bool(row["accepted"] and gain <= cfg["improvement_threshold"]),
                   beneficial_missed=bool(not row["accepted"] and gain > cfg["improvement_threshold"]),
                   finite_false_rejection=bool(row["finite_nonimprovement_certified"] and gain > cfg["improvement_threshold"]),
                   retained_risk=truth["candidate_risk"] if row["accepted"] else truth["current_risk"],
                   retained_gain=gain if row["accepted"] else 0.,
                   positive_local_but_nonbeneficial=bool(local > 0 and gain <= cfg["improvement_threshold"]))
    folder = Path(output)/"cases"/f"{pool.name}_step{step:g}"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder/f"seed_{seed}_histories.npz",**histories)
    result = {"rows":rows,"details":details,"truth":truth,
              "cache_generation":{"proposal":proposal["cost_snapshot"],"screen":screen_stream.cost_snapshot(),
                                  "current_value":current.cost_snapshot(),"candidate_value":candidate.cost_snapshot()},
              "elapsed_seconds":time.perf_counter()-t0}
    write(folder/f"seed_{seed}.json",result)
    return result


def summarize(rows):
    groups = []
    for key in sorted({(r["case"],r["step"],r["method"]) for r in rows}):
        rr = [r for r in rows if (r["case"],r["step"],r["method"]) == key]
        groups.append({"case":key[0],"step":key[1],"method":key[2],"runs":len(rr),
                       "mean_total_samples":float(np.mean([r["samples"] for r in rr])),
                       "mean_finite_samples":float(np.mean([r["finite_samples"] for r in rr])),
                       "mean_screen_samples":float(np.mean([r["screen_samples"] for r in rr])),
                       "accepted":sum(r["accepted"] for r in rr),"censored":sum(r["censored"] for r in rr),
                       "finite_rejected":sum(r["finite_nonimprovement_certified"] for r in rr),
                       "locally_screened_out":sum(r["outcome"] == "local_screen_out" for r in rr),
                       "harmful_accepted":sum(r["harmful_accepted"] for r in rr),
                       "beneficial_proposals":sum(r["beneficial_proposal"] for r in rr),
                       "beneficial_missed":sum(r["beneficial_missed"] for r in rr),
                       "mean_retained_gain":float(np.mean([r["retained_gain"] for r in rr])),
                       "mean_retained_risk":float(np.mean([r["retained_risk"] for r in rr]))})
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol",type=Path,default=HERE/"protocol_development_2026-10-12.json")
    parser.add_argument("--output",type=Path,default=HERE/"run_development_01")
    args = parser.parse_args()
    if args.protocol.resolve().parent != HERE or args.output.resolve().parent != HERE:
        raise ValueError("protocol/output must be direct children of stage3_update")
    cfg = json.loads(args.protocol.read_text(encoding="utf-8"))
    if cfg["screen_delta"]+cfg["finite_screened_delta"] != cfg["total_delta"]:
        raise ValueError("route confidence budget mismatch")
    if len({cfg[x] for x in ["proposal_namespace","screen_namespace","current_value_namespace","candidate_value_namespace"]}) != 4:
        raise ValueError("independent namespaces required")
    args.output.mkdir(exist_ok=False)
    started = time.perf_counter()
    protected = previous_hashes()
    sources = {name:sha(HERE/name) for name in SOURCES}
    sources[args.protocol.name] = sha(args.protocol)
    write(args.output/"protected_inputs.json",protected)
    write(args.output/"provenance.json",{"started_utc":datetime.now(timezone.utc).isoformat(),"source_hashes":sources,
                                         "protocol":cfg,"numpy":np.__version__,"python":sys.version})
    pools = build_pools(cfg["conditions"],cfg["epsilons"])
    references = {f"{p.name}_d{d}_step{s:g}":evaluate(p,cfg["theta_current"],d,s)
                  for p in pools.values() for d in [-1,1] for s in cfg["steps"]}
    write(args.output/"references.json",references)
    payloads = [(cfg,p,cfg["seed_base"]+j,s,str(args.output.resolve()))
                for p in pools.values() for s in cfg["steps"] for j in range(cfg["seeds"])]
    records = []
    write(args.output/"status.json",{"status":"running","completed":0,"total":len(payloads)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg["workers"]) as executor:
        for future in concurrent.futures.as_completed([executor.submit(job,p) for p in payloads]):
            records.append(future.result())
            if len(records)%8 == 0:
                status = {"status":"running","completed":len(records),"total":len(payloads),"elapsed_seconds":time.perf_counter()-started}
                write(args.output/"status.json",status)
                print(json.dumps(status),flush=True)
    rows = sorted([row for x in records for row in x["rows"]],key=lambda r:(r["case"],r["step"],r["method"],r["seed"]))
    if previous_hashes() != protected or any(sha(HERE/name) != digest for name,digest in sources.items()):
        raise AssertionError("protected prior files or scientific sources changed")
    snapshots = [snap for record in records for snap in record["cache_generation"].values()]
    result = {"status":"completed","protocol":cfg,"rows":rows,"groups":summarize(rows),
              "unique_generated_trajectories":sum(s["unique_generated_trajectories"] for s in snapshots),
              "actual_generated_action_transitions":sum(s["actual_generated_action_transitions"] for s in snapshots),
              "charged_logical_trajectories_all_routes":sum(r["samples"] for r in rows),
              "runtime_seconds":time.perf_counter()-started,"protected_previous_files":len(protected),
              "previous_files_unchanged":True,"scientific_sources_unchanged":True}
    write(args.output/"results.json",result)
    write(args.output/"status.json",{"status":"completed","completed":len(records),"total":len(payloads),"elapsed_seconds":result["runtime_seconds"]})
    write(args.output/"artifact_manifest.json",{"sha256":{str(x.relative_to(args.output)):sha(x) for x in sorted(args.output.rglob("*")) if x.is_file()}})
    print(json.dumps({"status":"completed","routes":len(rows),"runtime_seconds":result["runtime_seconds"]}),flush=True)


if __name__ == "__main__":
    main()
