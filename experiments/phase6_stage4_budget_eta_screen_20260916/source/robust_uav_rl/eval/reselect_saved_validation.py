"""Re-select checkpoints from saved validation rollouts without rerunning them."""

import argparse
import json
from pathlib import Path

import numpy as np

from robust_uav_rl.eval.followup_pipeline import operational_failure_rate, write_new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--input-evaluation", required=True)
    parser.add_argument("--output-evaluation", required=True)
    args = parser.parse_args()

    experiment = Path(args.experiment).resolve()
    source = Path(args.input_evaluation).resolve()
    output = Path(args.output_evaluation).resolve()
    plan = json.loads((experiment / "experiment.json").read_text(encoding="utf-8"))
    old_selection = json.loads((source / "selection.json").read_text(encoding="utf-8"))
    selected = []

    for run in plan["runs"]:
        entry = dict(run=run["name"], arm=run["arm"], seed=run["seed"],
                     training_status=run["status"])
        candidates = []
        for path in (source / "validation").glob(f"{run['name']}_*.json"):
            result = json.loads(path.read_text(encoding="utf-8"))
            groups = list(result["summary"].values())
            step = int(result["training_updates"])
            score = (
                -float(np.mean([g["mission_success"] for g in groups])),
                operational_failure_rate(result),
                float(np.mean([g["J_user"] for g in groups])),
                step,
            )
            candidates.append((score, result))
        if not candidates:
            entry.update(checkpoint=None, reason="no saved validation results")
        else:
            score, result = min(candidates, key=lambda item: item[0])
            entry.update(
                checkpoint=result["checkpoint"],
                checkpoint_sha256=result["checkpoint_sha256"],
                score=score,
                candidate_count=len(candidates),
                validation_operational_failure=score[1],
                validation_clean_success=result["summary"]["clean"]["mission_success"],
            )
        selected.append(entry)

    write_new(output / "selection.json", dict(
        experiment=str(experiment),
        evaluation_env_overrides=old_selection.get("evaluation_env_overrides", {}),
        validation_seeds=old_selection["validation_seeds"],
        selection_rule="highest mean mission success, lowest (termination OR no-takeoff) rate, lowest J_user, earliest update",
        reselected_from=str(source / "selection.json"),
        runs=selected,
    ))


if __name__ == "__main__":
    main()
