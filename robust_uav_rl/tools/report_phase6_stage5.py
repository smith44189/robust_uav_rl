"""Translate saved Stage 4 results into mission evidence; no new flight runs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def generate(source, output):
    plan = read(source / "plan.json")
    assert read(source / "status.json")["status"] == "completed"
    output.mkdir(parents=True, exist_ok=True)
    rows_out = []
    targets = {}
    n_episodes = 0
    for meta in plan["budget_meta"]:
        rows = []
        jobs = [j for j in plan["budget_jobs"] if j["group"] == meta["group"]]
        for job in jobs:
            chunk = read(source / "budget/chunks" / (job["id"] + ".json"))
            assert chunk["seeds"] == job["seeds"]
            assert chunk["checkpoint_sha256"] == job["policy"]["checkpoint_sha256"]
            assert chunk["attack"] == job["attack"] and chunk["environment"] == job["env"]
            rows.extend(chunk["episodes"])
        assert len(rows) == len({r["seed"] for r in rows}) == 50
        assert {r["seed"] for r in rows} == set(plan["attack_test_seeds"])
        for r in rows:
            assert targets.setdefault(r["seed"], r["target"]) == r["target"]
            assert not r["mission_success"] or (r["ever_held"] and r["entered_1m"] and not r["operational_failure"])
            assert not r["ever_held"] or r["entered_1m"]
        entries = [r["first_entry_s"] for r in rows if r["entered_1m"]]
        holds = [r["first_hold_s"] for r in rows if r["ever_held"]]
        row = dict(**meta, episodes=len(rows),
            rates={k: mean(float(r[k]) for r in rows) for k in
                   ("entered_1m", "ever_held", "mission_success", "operational_failure", "terminated", "took_off")},
            counts={k: sum(bool(r[k]) for r in rows) for k in
                    ("entered_1m", "ever_held", "mission_success", "operational_failure")},
            first_entry_median_s_conditional=median(entries) if entries else None,
            first_hold_median_s_conditional=median(holds) if holds else None,
            failure_types=dict(Counter(r["failure_type"] for r in rows)),
            means={k: mean(r[k] for r in rows) for k in
                   ("J_user", "mean_error_m", "max_off_route_m", "dwell_1m_s", "longest_hold_s",
                    "final_hold_s", "final5_speed_mps", "final5_mean_abs_yaw_rate_radps")})
        rows_out.append(row)
        n_episodes += len(rows)
    limits = [
        "Reanalysis of existing episodes; not independent confirmation or new hardware evidence.",
        "Selected diagnostic policies, not an all-training-seed algorithm ranking; DR100 absent.",
        "Arrival is not mission success. Hold success excludes yaw/image quality and hardware safety.",
        "Times condition on reaching the event; failures remain in rate denominators.",
        "Box bias injection in policy observations is not RF GNSS spoofing or a validated navigation-stack attack.",
        "No deployment or motor commands; physical platform and command interface pending user information.",
    ]
    report = dict(source=str(source), source_plan_sha256=hashlib.sha256((source / "plan.json").read_bytes()).hexdigest(),
        created_utc=datetime.now(timezone.utc).isoformat(), episodes=n_episodes,
        mission_definition=plan["mission"], policies=plan["policies"], results=rows_out, limitations=limits)
    (output / "mission_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    lines = ["# 5A: 기존 결과의 임무 관점 재해석", "",
        "새 실험 없이 저장된 32,900개 에피소드를 재집계했다. 모델·seed·공격을 분리하고 실패를 분모에 포함했다.",
        "현재 정책 목록은 4단계 진단용 부분집합이며, 전체 알고리즘 순위는 기존 다중 seed 결과를 함께 봐야 한다.", "",
        "접근 = 실제 목표 반경 1m 진입(고도≥0.2m). 3초 정지 = 반경 1m·속도≤0.5m/s·고도≥0.2m를 한 번이라도 3초 유지.",
        "최종 성공 = 같은 조건을 마지막 3초 유지하고 정상 시간 종료. 자전·영상 품질 기준은 없다.",
        "운영 실패 = terminated 또는 미이륙. 각 열은 서로 배타적이지 않다. 접근 후 실패도 가능하다.", "",
        "## 기준 box (1,1,0.3), rate 1m/s", "",
        "| 정책 | 공격 | 접근 | 3초 정지 경험 | 최종 성공 | 운영 실패 | 평균 오차 m |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows_out:
        if row["config"] != "baseline":
            continue
        rate = row["rates"]
        lines.append(f"| {row['policy']} | {row['attack']} | {rate['entered_1m']:.0%} | "
            f"{rate['ever_held']:.0%} | {rate['mission_success']:.0%} | "
            f"{rate['operational_failure']:.0%} | {row['means']['mean_error_m']:.2f} |")
    lines += ["", "전체 7개 box·rate 설정의 상세 결과와 조건부 도착 시간은 mission_summary.json에 있다.",
        "결과 확인 후 기준을 완화한 별도 지표를 최종 성공으로 바꾸지 않았다.",
        "실기체 계획은 같은 폴더의 실기체_검증설계.md를 참고한다."]
    (output / "임무결과.md").write_text("\n".join(lines), encoding="utf8")
    status = dict(stage="5", mission_reanalysis="completed", hardware_design="draft_pending_platform_information",
        hardware_execution="not_started", extra_eta_validation="deferred", neural_eta_br="deferred",
        source_episodes=n_episodes, policy_attack_config_groups=len(rows_out),
        updated_utc=datetime.now(timezone.utc).isoformat())
    (output / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(status, ensure_ascii=False))
    for row in rows_out:
        if row["config"] == "baseline" and row["policy"] in ("rddpg30_s1", "yaw_druni_s1", "yaw_druni_s2") and row["attack"] in ("clean", "uniform", "fixed_corner"):
            print(json.dumps({k: row[k] for k in ("policy", "attack", "counts", "first_entry_median_s_conditional")}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.source.resolve(), args.output.resolve())
