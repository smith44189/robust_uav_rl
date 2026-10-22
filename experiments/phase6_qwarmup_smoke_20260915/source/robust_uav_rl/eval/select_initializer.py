"""Choose one common clean-flight initializer on fixed validation seeds."""
import argparse
import json
from pathlib import Path
import torch

from robust_uav_rl.eval.mission_phase6 import evaluate_checkpoint
from robust_uav_rl.eval.followup_pipeline import operational_failure_rate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=610000)
    a = p.parse_args()
    out = Path(a.output)
    if out.exists():
        p.error("output already exists")
    torch.set_num_threads(1)
    rows = []
    for path in a.checkpoints:
        print(f"INIT {path}", flush=True)
        result = evaluate_checkpoint(path, ["clean"], range(a.seed, a.seed+a.episodes))
        s = result["summary"]["clean"]
        score = [-s["mission_success"], operational_failure_rate(result), s["J_user"]]
        rows.append(dict(checkpoint=result["checkpoint"], sha256=result["checkpoint_sha256"],
                         score=score, clean=s))
    rows.sort(key=lambda r: (r["score"], r["checkpoint"]))
    result = dict(validation_seeds=list(range(a.seed, a.seed+a.episodes)),
                  rule="highest clean mission success, lowest (termination OR no-takeoff) rate, lowest J_user",
                  selected=rows[0], candidates=rows,
                  caveat="This chooses an initializer only; final evaluation uses disjoint seeds")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["selected"], indent=2))


if __name__ == "__main__":
    main()
