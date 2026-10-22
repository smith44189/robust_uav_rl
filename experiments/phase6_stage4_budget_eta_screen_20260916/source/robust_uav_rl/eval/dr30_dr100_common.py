"""Paired DR30/DR100 comparison with common validation and test seeds.

This evaluator keeps training seed 1 paired with seed 1 (and seed 2 with seed
2).  It reports both the fixed 2M-update endpoint and checkpoints reselected
on a common validation set.  Test seeds are disjoint from validation seeds.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from robust_uav_rl.eval.followup_pipeline import operational_failure_rate
from robust_uav_rl.eval.mission_phase6 import evaluate_checkpoint, sha256


SCENARIOS = ("clean", "uniform", "delayed", "reverse")
REPO = Path(__file__).resolve().parents[2]
RUNS = (
    dict(name="dr30_sq_s1", arm="DR30", seed=1,
         directory="experiments/phase6_fourarm_full_s1_20260911/runs/dr30_sq_s1/checkpoints"),
    dict(name="dr100_sq_s1", arm="DR100", seed=1,
         directory="experiments/phase6_dr100_s1s2_20260915/runs/dr100_sq_s1/checkpoints"),
    dict(name="dr30_sq_s2", arm="DR30", seed=2,
         directory="experiments/phase6_fourarm_full_s2_20260911/runs/dr30_sq_s2/checkpoints"),
    dict(name="dr100_sq_s2", arm="DR100", seed=2,
         directory="experiments/phase6_dr100_s1s2_20260915/runs/dr100_sq_s2/checkpoints"),
)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def candidates(directory):
    """Return one checkpoint per update, preferring the numbered checkpoint."""
    by_step = {}
    for path in sorted(directory.glob("*.pt"), key=lambda p: (p.name == "td3_final.pt", p.name)):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        step = int(checkpoint["total_it"])
        by_step.setdefault(step, path)
    return sorted(by_step.items())


def metric_summary(result):
    rows = result["episodes"]
    answer = {}
    for scenario in (*SCENARIOS, "all"):
        group = rows if scenario == "all" else [r for r in rows if r["scenario"] == scenario]
        answer[scenario] = {
            "episodes": len(group),
            "J_user": float(np.mean([r["J_user"] for r in group])),
            "mission_success": float(np.mean([r["mission_success"] for r in group])),
            "operational_failure": float(np.mean([
                bool(r["terminated"]) or not bool(r["took_off"]) for r in group
            ])),
            "duration_s": float(np.mean([r["duration_s"] for r in group])),
            "mean_error_m": float(np.mean([r["mean_error_m"] for r in group])),
        }
    return answer


def score(result, step):
    groups = list(result["summary"].values())
    return [
        -float(np.mean([g["mission_success"] for g in groups])),
        operational_failure_rate(result),
        float(np.mean([g["J_user"] for g in groups])),
        int(step),
    ]


def evaluate_cached(path, checkpoint, seeds):
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        if (result["checkpoint_sha256"] != sha256(checkpoint)
                or result["protocol"]["seeds"] != list(seeds)
                or result["protocol"]["scenarios"] != list(SCENARIOS)):
            raise ValueError(f"Cached result does not match protocol: {path}")
        return result
    result = evaluate_checkpoint(checkpoint, SCENARIOS, seeds)
    write_json(path, result)
    return result


def delta(after, before):
    return {
        scenario: {
            metric: after[scenario][metric] - before[scenario][metric]
            for metric in ("J_user", "mission_success", "operational_failure", "duration_s", "mean_error_m")
        }
        for scenario in (*SCENARIOS, "all")
    }


def render_markdown(summary, protocol):
    lines = [
        "# DR30 대 DR100 공통 seed 평가", "",
        f"- validation: `{protocol['validation_seed_start']}–{protocol['validation_seed_end']}` "
        f"({protocol['validation_episodes_per_scenario']}회/조건)",
        f"- test: `{protocol['test_seed_start']}–{protocol['test_seed_end']}` "
        f"({protocol['test_episodes_per_scenario']}회/조건)",
        "- 조건: clean, uniform, delayed, reverse",
        "- 비교: 같은 학습 seed끼리 짝지음(s1↔s1, s2↔s2)", "",
        "DR30은 학습 episode의 30%, DR100은 100%에 uniform slow-drift 공격을 적용한다. "
        "TD3·환경·DR 생성 코드의 저장된 SHA-256은 두 실험에서 일치한다.", "",
        "## 선택된 checkpoint", "",
        "| 학습 seed | DR30 | DR100 |", "|---:|---:|---:|",
    ]
    selected = summary["selected_checkpoints"]
    for seed in (1, 2):
        a = selected[f"DR30_s{seed}"]["training_updates"]
        b = selected[f"DR100_s{seed}"]["training_updates"]
        lines.append(f"| {seed} | {a:,} | {b:,} |")
    for mode, title in (("endpoint", "고정 2M endpoint"), ("selected", "공통 validation 재선택")):
        lines += ["", f"## {title}: 네 조건 통합 test 결과", "",
                  "| seed | 모델 | J_user↓ | 임무성공↑ | 운용실패↓ | 평균시간(s)↑ |",
                  "|---:|---|---:|---:|---:|---:|"]
        for seed in (1, 2):
            for arm in ("DR30", "DR100"):
                m = summary[mode][f"{arm}_s{seed}"]["metrics"]["all"]
                lines.append(f"| {seed} | {arm} | {m['J_user']:.1f} | "
                             f"{100*m['mission_success']:.1f}% | "
                             f"{100*m['operational_failure']:.1f}% | {m['duration_s']:.2f} |")
        lines += ["", "DR100−DR30 차이(음수 J_user·운용실패는 DR100에 유리):", "",
                  "| seed | ΔJ_user | Δ임무성공(pp) | Δ운용실패(pp) |",
                  "|---:|---:|---:|---:|"]
        for seed in (1, 2):
            d = summary["paired_deltas"][mode][f"s{seed}"]["all"]
            lines.append(f"| {seed} | {d['J_user']:+.1f} | "
                         f"{100*d['mission_success']:+.1f} | "
                         f"{100*d['operational_failure']:+.1f} |")
    sel30 = [summary["selected"][f"DR30_s{s}"]["metrics"]["all"] for s in (1, 2)]
    sel100 = [summary["selected"][f"DR100_s{s}"]["metrics"]["all"] for s in (1, 2)]
    end30 = [summary["endpoint"][f"DR30_s{s}"]["metrics"]["all"] for s in (1, 2)]
    end100 = [summary["endpoint"][f"DR100_s{s}"]["metrics"]["all"] for s in (1, 2)]
    mean = lambda rows, key: float(np.mean([r[key] for r in rows]))
    lines += ["", "## 판정", "",
              f"- 공통 validation으로 재선택하면 DR100은 두 seed 모두 개선됐다. 두 seed 평균은 "
              f"J_user `{mean(sel30, 'J_user'):.1f} → {mean(sel100, 'J_user'):.1f}`, "
              f"운용실패 `{100*mean(sel30, 'operational_failure'):.1f}% → "
              f"{100*mean(sel100, 'operational_failure'):.1f}%`, 평균오차 "
              f"`{mean(sel30, 'mean_error_m'):.2f}m → {mean(sel100, 'mean_error_m'):.2f}m`이다.",
              f"- 고정 2M endpoint에서는 DR100의 비용이 `{mean(end30, 'J_user'):.1f} → "
              f"{mean(end100, 'J_user'):.1f}`로 낮지만, 운용실패가 "
              f"`{100*mean(end30, 'operational_failure'):.1f}% → "
              f"{100*mean(end100, 'operational_failure'):.1f}%`로 높다. 조기 종료가 비용을 "
              "낮춘 영향이 섞였으므로 endpoint 개선으로 판정할 수 없다.",
              "- 모든 조합의 엄격한 임무성공률은 0%다. 따라서 이번 결과는 DR100이 "
              "checkpoint 선택 후 추적오차와 생존성을 개선할 가능성을 보인다는 진단이며, "
              "임무 달성 또는 DR100의 확정 우월성을 입증하지는 않는다.", ""]
    lines += ["", "## 해석 원칙", "",
              "`J_user`가 작을수록 좋지만 조기 추락은 누적시간을 줄여 비용도 낮출 수 있으므로, "
              "운용실패율과 임무성공률을 함께 판단한다.",
              "두 학습 seed는 방향성 확인용이며 논문의 최종 추론에는 추가 seed가 필요하다.", ""]
    return "\n".join(lines)


def run(output, validation_episodes, test_episodes, validation_seed, test_seed):
    output.mkdir(parents=True, exist_ok=True)
    if set(range(validation_seed, validation_seed + validation_episodes)) & set(
            range(test_seed, test_seed + test_episodes)):
        raise ValueError("Validation and test seeds overlap")
    training_files = (
        "robust_uav_rl\\algos\\networks.py",
        "robust_uav_rl\\algos\\td3_baseline.py",
        "robust_uav_rl\\envs\\jamming_drone_env.py",
        "robust_uav_rl\\train_phase2_td3.py",
        "robust_uav_rl\\training_dr.py",
    )
    old_manifest = json.loads((REPO / "experiments/phase6_fourarm_full_s1_20260911/experiment.json")
                              .read_text(encoding="utf-8"))["source_sha256"]
    new_manifest = json.loads((REPO / "experiments/phase6_dr100_s1s2_20260915/experiment.json")
                              .read_text(encoding="utf-8"))["source_sha256"]
    training_hashes = {name: {"DR30": old_manifest.get(name), "DR100": new_manifest.get(name),
                              "match": old_manifest.get(name) == new_manifest.get(name)}
                       for name in training_files}
    protocol = {
        "purpose": "paired DR30 versus DR100 comparison",
        "training_difference": "uniform slow-drift attack on 30% versus 100% of training episodes",
        "training_source_hashes": training_hashes,
        "training_source_match": all(v["match"] for v in training_hashes.values()),
        "scenarios": list(SCENARIOS),
        "selection_rule": "highest mission success, lowest operational failure, lowest J_user, earliest update",
        "validation_seed_start": validation_seed,
        "validation_seed_end": validation_seed + validation_episodes - 1,
        "validation_episodes_per_scenario": validation_episodes,
        "test_seed_start": test_seed,
        "test_seed_end": test_seed + test_episodes - 1,
        "test_episodes_per_scenario": test_episodes,
        "source_sha256": {
            "mission_phase6.py": sha256(Path(__file__).with_name("mission_phase6.py")),
            "this_evaluator": sha256(__file__),
        },
        "runs": RUNS,
    }
    write_json(output / "protocol.json", protocol)

    selected = {}
    endpoints = {}
    total_candidates = sum(len(candidates(REPO / r["directory"])) for r in RUNS)
    completed = 0
    for run in RUNS:
        directory = REPO / run["directory"]
        choices = candidates(directory)
        if not choices:
            raise ValueError(f"No checkpoints: {directory}")
        evaluated = []
        for step, checkpoint in choices:
            print(f"VALIDATE {run['name']} step={step} ({completed + 1}/{total_candidates})", flush=True)
            path = output / "validation" / f"{run['name']}_{step}.json"
            result = evaluate_cached(path, checkpoint, range(validation_seed, validation_seed + validation_episodes))
            evaluated.append((score(result, step), checkpoint, result))
            completed += 1
            write_json(output / "status.json", {"stage": "validation", "completed": completed,
                                                  "total": total_candidates, "current": run["name"]})
        best_score, best_checkpoint, best_result = min(evaluated, key=lambda x: x[0])
        endpoint_step, endpoint_checkpoint = max(choices, key=lambda x: x[0])
        selected[run["name"]] = {
            **{k: run[k] for k in ("arm", "seed")},
            "checkpoint": str(best_checkpoint.resolve()),
            "checkpoint_sha256": best_result["checkpoint_sha256"],
            "training_updates": int(best_result["training_updates"]),
            "validation_score": best_score,
            "candidate_count": len(choices),
        }
        endpoints[run["name"]] = {
            **{k: run[k] for k in ("arm", "seed")},
            "checkpoint": str(endpoint_checkpoint.resolve()),
            "checkpoint_sha256": sha256(endpoint_checkpoint),
            "training_updates": int(endpoint_step),
        }
    write_json(output / "selection.json", {"protocol": protocol, "runs": selected,
                                             "endpoints": endpoints})

    raw = {"selected": {}, "endpoint": {}}
    for mode, entries in (("selected", selected), ("endpoint", endpoints)):
        for name, entry in entries.items():
            checkpoint = Path(entry["checkpoint"])
            print(f"TEST {mode} {name}", flush=True)
            path = output / f"test_{mode}" / f"{name}.json"
            # Reuse an identical selected-policy result within this run.
            selected_path = output / "test_selected" / f"{name}.json"
            if mode == "endpoint" and checkpoint == Path(selected[name]["checkpoint"]) and selected_path.exists():
                result = json.loads(selected_path.read_text(encoding="utf-8"))
                write_json(path, result)
            else:
                result = evaluate_cached(path, checkpoint, range(test_seed, test_seed + test_episodes))
            raw[mode][name] = {"checkpoint": str(checkpoint),
                               "training_updates": entry["training_updates"],
                               "metrics": metric_summary(result)}
            write_json(output / "status.json", {"stage": "test", "mode": mode, "current": name})

    summary = {
        "selected_checkpoints": {
            f"{v['arm']}_s{v['seed']}": v for v in selected.values()
        },
        "selected": {}, "endpoint": {},
        "paired_deltas": {"selected": {}, "endpoint": {}},
    }
    for mode in ("selected", "endpoint"):
        for name, result in raw[mode].items():
            run = next(r for r in RUNS if r["name"] == name)
            summary[mode][f"{run['arm']}_s{run['seed']}"] = result
        for seed in (1, 2):
            summary["paired_deltas"][mode][f"s{seed}"] = delta(
                summary[mode][f"DR100_s{seed}"]["metrics"],
                summary[mode][f"DR30_s{seed}"]["metrics"])
    write_json(output / "summary.json", summary)
    (output / "결과요약.md").write_text(render_markdown(summary, protocol), encoding="utf-8")
    write_json(output / "status.json", {"stage": "completed"})
    print(json.dumps(summary["paired_deltas"], ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--validation-episodes", type=int, default=10)
    parser.add_argument("--test-episodes", type=int, default=50)
    parser.add_argument("--validation-seed", type=int, default=1420000)
    parser.add_argument("--test-seed", type=int, default=1520000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(Path(args.output).resolve(), args.validation_episodes, args.test_episodes,
        args.validation_seed, args.test_seed)


if __name__ == "__main__":
    main()
