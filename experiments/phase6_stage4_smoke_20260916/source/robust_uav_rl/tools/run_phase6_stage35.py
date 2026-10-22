"""Parallel, resumable Phase 6 clean-flight settling diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from robust_uav_rl.eval.settling_phase6 import (
    BODY_SPIN_RATE_RADPS, BODY_SPIN_TURNS, ORBIT_MIN_RADIUS_M, ORBIT_TURNS,
    TAIL_SECONDS, rollout_chunk)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    # Windows readers (IDE/indexer/antivirus) can briefly hold the destination.
    for attempt in range(20):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proportion(rows, key):
    return float(np.mean([bool(r[key]) for r in rows]))


def numeric(rows, key, conditional=None):
    values = [r[key] for r in rows if r.get(key) is not None and
              (conditional is None or conditional(r))]
    if not values:
        return dict(n=0, mean=None, median=None, p25=None, p75=None, p95=None)
    a = np.asarray(values, dtype=np.float64)
    return dict(n=len(a), mean=float(np.mean(a)), median=float(np.median(a)),
                p25=float(np.percentile(a, 25)), p75=float(np.percentile(a, 75)),
                p95=float(np.percentile(a, 95)))


def summarize(policy, rows):
    metrics = [
        "first_entry_s", "dwell_1m_s", "dwell_after_entry_fraction", "longest_hold_s",
        "final_hold_s", "mean_error_m", "final_error_m", "final5_error_m",
        "final5_speed_mps", "final5_speed_p95_mps", "final5_within_1m_fraction",
        "final5_below_speed_fraction", "final5_xy_radius_m", "final5_xy_radius_std_m",
        "final5_path_length_m", "final5_orbit_abs_turns", "final5_orbit_net_turns",
        "final5_mean_abs_yaw_rate_radps", "final5_yaw_abs_turns", "final5_yaw_net_turns",
        "final5_mean_abs_roll_pitch_rate_radps", "final5_mean_abs_roll_pitch_rad",
        "final5_action_motor_spread", "final5_action_variation",
        "final5_rpm_motor_spread", "final5_rpm_variation",
    ]
    return dict(policy=policy, episodes=len(rows),
                rates=dict(mission_success=proportion(rows, "mission_success"),
                           operational_failure=proportion(rows, "operational_failure"),
                           entered_1m=proportion(rows, "entered_1m"),
                           ever_held=proportion(rows, "ever_held"),
                           body_spin_like=proportion(rows, "body_spin_like"),
                           position_orbit_like=proportion(rows, "position_orbit_like"),
                           both_spin_and_orbit=proportion(rows, "both_spin_and_orbit")),
                failure_types=dict(Counter(r["failure_type"] for r in rows)),
                metrics={k: numeric(rows, k, (lambda r: r["entered_1m"]) if k == "first_entry_s" else None)
                         for k in metrics})


def markdown(plan, summaries):
    lines = ["# Phase 6 3.5단계: 무공격 정지·공회전 진단", "",
             f"평가 목표 수: 정책당 {len(plan['evaluation_seeds'])}, worker: {plan['workers']}, "
             f"마지막 {TAIL_SECONDS:g}초 진단", "",
             "| 정책 | 운용실패 | 1m 진입 | 3초 hold 도달 | 최종 성공 | yaw 자전형 | 위치 선회형 | 마지막5초 속도 | yaw rate | 선회량 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        r, m = s["rates"], s["metrics"]
        lines.append(f"| {s['policy']} | {r['operational_failure']:.1%} | {r['entered_1m']:.1%} | "
                     f"{r['ever_held']:.1%} | {r['mission_success']:.1%} | {r['body_spin_like']:.1%} | "
                     f"{r['position_orbit_like']:.1%} | {m['final5_speed_mps']['mean']:.2f} m/s | "
                     f"{m['final5_mean_abs_yaw_rate_radps']['mean']:.2f} rad/s | "
                     f"{m['final5_orbit_abs_turns']['mean']:.2f} rev |")
    lines += ["", "## 종료 유형", "",
              "`moving_near_target`은 마지막 위치가 1m 안이지만 마지막 5초 평균 속도가 0.5m/s보다 큰 경우다.", "",
              "| 정책 | 성공 | 운용실패 | 1m 미진입 | 진입 후 이탈 | 목표 부근 이동 | 간헐 hold |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for s in summaries:
        c = s["failure_types"]
        lines.append(f"| {s['policy']} | {c.get('success',0)} | {c.get('operational_failure',0)} | "
                     f"{c.get('never_entered_1m',0)} | {c.get('left_after_entry',0)} | "
                     f"{c.get('moving_near_target',0)} | {c.get('intermittent_hold',0)} |")
    lines += ["", "## 진단 기준", "",
              f"- yaw 자전형: 마지막 {TAIL_SECONDS:g}초 평균 |yaw rate| ≥ {BODY_SPIN_RATE_RADPS:g} rad/s 또는 "
              f"누적 절대 yaw 회전 ≥ {BODY_SPIN_TURNS:g}회",
              f"- 위치 선회형: 목표 수평거리 ≥ {ORBIT_MIN_RADIUS_M:g}m 구간에서 마지막 {TAIL_SECONDS:g}초 "
              f"각도 이동 ≥ {ORBIT_TURNS:g}회",
              "- 분류는 원인 후보를 나누는 진단 지표이며 비행 안정성 인증 기준이 아니다.",
              "- 모든 지표는 simulator truth로 계산했다.", ""]
    return "\n".join(lines)


def prepare(output, source, episodes, workers, chunk_size, smoke):
    if output.exists():
        raise FileExistsError(output)
    source = Path(source).resolve()
    d = read(source)
    policies = []
    for x in d["selection"]:
        policies.append(dict(id=x["run"], arm=x["arm"], defender_seed=x["seed"],
                             step=x["step"], checkpoint=x["checkpoint"],
                             checkpoint_sha256=x["checkpoint_sha256"]))
    if smoke:
        policies = [p for p in policies if p["id"] in ("clean_sq_s1", "rddpg30_s1")]
        episodes = min(episodes, 2)
        workers = min(workers, 2)
        chunk_size = 1
    seed_start = 10_700_000 if not smoke else 11_700_000
    seeds = list(range(seed_start, seed_start + episodes))
    chunks = []
    for policy in policies:
        for index, begin in enumerate(range(0, len(seeds), chunk_size)):
            chunks.append(dict(id=f"{policy['id']}_{index:03d}", policy=policy,
                               seeds=seeds[begin:begin + chunk_size]))
    output.mkdir(parents=True)
    plan = dict(created_utc=stamp(), profile="smoke" if smoke else "full",
                source_summary=str(source), source_summary_sha256=sha256(source),
                workers=workers, torch_threads=1, episodes_per_policy=episodes,
                chunk_size=chunk_size, evaluation_seeds=seeds, policies=policies,
                chunks=chunks, diagnostic=dict(tail_seconds=TAIL_SECONDS,
                body_spin_rate_radps=BODY_SPIN_RATE_RADPS, body_spin_turns=BODY_SPIN_TURNS,
                orbit_min_radius_m=ORBIT_MIN_RADIUS_M, orbit_turns=ORBIT_TURNS))
    write(output / "plan.json", plan)
    write(output / "status.json", dict(status="prepared", stage="stage35", completed=0,
                                        total=len(chunks), workers=workers, updated_utc=stamp()))
    return plan


def execute(output):
    plan = read(output / "plan.json")
    completed = {}
    for chunk in plan["chunks"]:
        path = output / "chunks" / f"{chunk['id']}.json"
        if path.exists():
            saved = read(path)
            if saved["checkpoint_sha256"] != chunk["policy"]["checkpoint_sha256"] or saved["seeds"] != chunk["seeds"]:
                raise ValueError(f"cache mismatch: {path}")
            completed[chunk["id"]] = saved
    pending = [c for c in plan["chunks"] if c["id"] not in completed]
    start = time.time()
    write(output / "status.json", dict(status="running", stage="stage35", completed=len(completed),
                                        total=len(plan["chunks"]), workers=plan["workers"], updated_utc=stamp()))
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=plan["workers"]) as pool:
        futures = {pool.submit(rollout_chunk, c["policy"]["checkpoint"], c["seeds"]): c for c in pending}
        for future in as_completed(futures):
            chunk = futures[future]
            result = future.result()
            if result["checkpoint_sha256"] != chunk["policy"]["checkpoint_sha256"]:
                raise ValueError(f"checkpoint changed: {chunk['policy']['id']}")
            write(output / "chunks" / f"{chunk['id']}.json", result)
            completed[chunk["id"]] = result
            write(output / "status.json", dict(status="running", stage="stage35",
                  completed=len(completed), total=len(plan["chunks"]), workers=plan["workers"],
                  elapsed_seconds=time.time() - start, updated_utc=stamp()))
            print(f"stage35: {len(completed)}/{len(plan['chunks'])} {chunk['id']}", flush=True)

    summaries, all_rows = [], []
    for policy in plan["policies"]:
        rows = []
        for chunk in plan["chunks"]:
            if chunk["policy"]["id"] == policy["id"]:
                rows.extend(completed[chunk["id"]]["episodes"])
        rows.sort(key=lambda x: x["seed"])
        if [r["seed"] for r in rows] != plan["evaluation_seeds"]:
            raise ValueError(f"episode coverage mismatch: {policy['id']}")
        summaries.append(summarize(policy["id"], rows))
        all_rows.extend(dict(policy=policy["id"], **row) for row in rows)
    result = dict(profile=plan["profile"], protocol=plan, summaries=summaries, episodes=all_rows,
                  limitations=["Selected checkpoints only; no defender retraining.",
                               "Threshold labels are diagnostics, not certified flight-stability criteria.",
                               "Simulation truth does not establish sim-to-real performance."])
    write(output / "summary.json", result)
    (output / "결과요약.md").write_text(markdown(plan, summaries), encoding="utf-8")
    write(output / "status.json", dict(status="completed", stage="stage35", completed=len(plan["chunks"]),
                                        total=len(plan["chunks"]), workers=plan["workers"],
                                        elapsed_seconds=time.time() - start, updated_utc=stamp()))
    print(f"Completed {output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--output", required=True)
    q.add_argument("--source", default="experiments/phase6_stage23_s1s2_20260916/summary.json")
    q.add_argument("--episodes", type=int, default=100)
    q.add_argument("--workers", type=int, default=min(20, max(1, (os.cpu_count() or 2) - 2)))
    q.add_argument("--chunk-size", type=int, default=10)
    q.add_argument("--smoke", action="store_true")
    e = sub.add_parser("execute")
    e.add_argument("--output", required=True)
    a = p.parse_args()
    output = Path(a.output).resolve()
    if a.command == "prepare":
        plan = prepare(output, a.source, a.episodes, a.workers, a.chunk_size, a.smoke)
        print(json.dumps(dict(output=str(output), policies=len(plan["policies"]),
                              chunks=len(plan["chunks"]), workers=plan["workers"]), ensure_ascii=False))
    else:
        execute(output)


if __name__ == "__main__":
    main()
