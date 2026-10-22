"""Paired held-out comparison of two mission_phase6 JSON results."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--output", required=True)
    p.add_argument("--bootstrap", type=int, default=50000)
    a = p.parse_args()
    base = json.loads(Path(a.baseline).read_text(encoding="utf-8"))
    cand = json.loads(Path(a.candidate).read_text(encoding="utf-8"))
    rng = np.random.RandomState(99173)
    result = {}
    scenarios = sorted(set(r["scenario"] for r in base["episodes"]))
    for scenario in scenarios:
        b = {r["seed"]: r for r in base["episodes"] if r["scenario"] == scenario}
        c = {r["seed"]: r for r in cand["episodes"] if r["scenario"] == scenario}
        seeds = sorted(set(b) & set(c))
        jb = np.array([b[s]["J_user"] for s in seeds])
        jc = np.array([c[s]["J_user"] for s in seeds])
        delta = jc - jb
        idx = rng.randint(0, len(seeds), size=(a.bootstrap, len(seeds)))
        boot = delta[idx].mean(axis=1)
        try:
            pval = float(wilcoxon(delta, alternative="two-sided").pvalue)
        except ValueError:
            pval = 1.0
        result[scenario] = dict(
            episodes=len(seeds), baseline_J_mean=float(jb.mean()), candidate_J_mean=float(jc.mean()),
            candidate_over_baseline=float(jc.mean()/jb.mean()), paired_delta_mean=float(delta.mean()),
            paired_delta_bootstrap95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            paired_wilcoxon_p=pval, candidate_lower_cost_fraction=float(np.mean(jc < jb)),
            baseline_termination=float(np.mean([b[s]["terminated"] for s in seeds])),
            candidate_termination=float(np.mean([c[s]["terminated"] for s in seeds])),
            baseline_success=float(np.mean([b[s]["mission_success"] for s in seeds])),
            candidate_success=float(np.mean([c[s]["mission_success"] for s in seeds])),
            baseline_z_saturation=float(np.mean([b[s]["z_saturation_fraction"] for s in seeds])),
            candidate_z_saturation=float(np.mean([c[s]["z_saturation_fraction"] for s in seeds])))
    payload = dict(baseline=base["checkpoint"], candidate=cand["checkpoint"],
                   seeds=sorted(set(r["seed"] for r in base["episodes"])), scenarios=result,
                   inference="negative paired delta favors candidate; exploratory p-values are uncorrected")
    Path(a.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
