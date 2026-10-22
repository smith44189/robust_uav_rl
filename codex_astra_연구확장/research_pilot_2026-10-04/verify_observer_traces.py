"""Independently reconstruct observer inputs from saved observations.

Also measure offline sensitivity to hypothetical sensor errors on the SAME
recorded paths. This is NOT a closed-loop evaluation under noisy sensors.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.input / "config.json").read_text(encoding="utf-8"))
    episodes = json.loads((args.input / "episodes.json").read_text(encoding="utf-8"))
    expected = len(config["policies"])*len(config["seeds"])*len(config["scenarios"])*len(config["modes"])
    assert len(episodes) == expected
    assert len({(r["policy"],r["scenario"],r["mode"],r["seed"]) for r in episodes}) == expected
    paired = {}
    for row in episodes:
        key = (row["policy"],row["scenario"],row["seed"])
        if key in paired:
            for field in ("target", "direction", "delayed_onset_s"):
                assert paired[key][field] == row[field]
        else:
            paired[key] = row
    source_hashes, sensitivity = {}, []
    max_reconstruction = max_injection_error = 0.0
    n_traces = 0
    for trace in sorted(args.input.glob("traces_*.npz")):
        source_hashes[trace.name] = hashlib.sha256(trace.read_bytes()).hexdigest()
        with np.load(trace, allow_pickle=False) as data:
            for seed in config["seeds"]:
                prefix = str(seed) + "_"
                ev = data[prefix+"ev_observed"].astype(float)
                initial_ev = data[prefix+"initial_ev"].astype(float)
                initial_ep = data[prefix+"initial_ep"].astype(float)
                dt = float(data[prefix+"dt"])
                prev = np.vstack([initial_ev,ev[:-1]])
                integrated = initial_ep + np.cumsum(0.5*dt*(prev+ev),axis=0)
                saved = data[prefix+"ep_integrated"]
                truth = data[prefix+"ep_true"]
                raw = data[prefix+"ep_raw"]
                mu = data[prefix+"mu"]
                reconstruction = float(np.max(np.abs(integrated-saved)))
                injection = float(np.max(np.abs(raw-truth-mu)))
                max_reconstruction = max(max_reconstruction,reconstruction)
                max_injection_error = max(max_injection_error,injection)
                assert reconstruction < 1e-8
                assert injection < 1e-4
                n_traces += 1
                if trace.stem.endswith("_raw"):
                    t = dt*np.arange(1,len(ev)+1)
                    variants = {
                        "original_clean_sensors": integrated,
                        "initial_x_bias_0p5m": integrated + np.array([0.5,0.0,0.0]),
                        "velocity_x_bias_0p02mps": integrated + t[:,None]*np.array([0.02,0.0,0.0]),
                    }
                    for name, estimate in variants.items():
                        error = np.linalg.norm(estimate-truth,axis=1)
                        sensitivity.append({"trace":trace.name,"seed":seed,"variant":name,
                                            "duration_s":len(ev)*dt,
                                            "rmse_m":float(np.sqrt(np.mean(error**2))),
                                            "terminal_error_m":float(error[-1])})
    assert n_traces == expected
    groups = []
    for name in sorted({r["variant"] for r in sensitivity}):
        values = [r for r in sensitivity if r["variant"]==name]
        groups.append({"variant":name,"n_paths":len(values),
                       "mean_path_rmse_m":float(np.mean([r["rmse_m"] for r in values])),
                       "mean_terminal_error_m":float(np.mean([r["terminal_error_m"] for r in values]))})
    result = {
        "status":"passed", "verified_episodes":expected,"paired_conditions":len(paired),
        "max_reconstruction_abs_error_m":max_reconstruction,
        "max_position_injection_identity_error_m":max_injection_error,
        "offline_sensitivity_scope":"Modified initial/velocity measurements on fixed raw-policy paths; no policy action or path is recomputed. Not robustness performance under these errors.",
        "offline_sensitivity":groups,"offline_sensitivity_rows":sensitivity,
        "source_sha256":source_hashes,
        "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k not in ("source_sha256","offline_sensitivity_rows")},indent=2))


if __name__=="__main__":
    main()
