"""Frozen-request budget sensitivity and finite-library eta screening.

No defender or attacker training. Eta selects attacks on validation only; test
scores never select or rerank attacks. This is a finite-library diagnostic.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from robust_uav_rl.eval.mission_phase6 import BASE_ENV, MISSION, sha256
from robust_uav_rl.eval.settling_phase6 import rollout_chunk
from robust_uav_rl.tools.run_phase6_stage35 import read, write


def stamp():
    return datetime.now(timezone.utc).isoformat()


def status(output, stage, state, completed=0, total=0, **extra):
    write(output / "status.json", dict(status=state, stage=stage, completed=completed,
          total=total, pid=os.getpid(), threads_per_worker=1, updated_utc=stamp(), **extra))
    (output / "진행상황.md").write_text(
        "# 전체 연구 흐름\n\n| 단계 | 상태 |\n|---|---|\n"
        "| 1. 기존·신규 차이 | 핵심 완료 |\n| 2. 공통 모델·seed 비교 | 완료 |\n"
        "| 3. 독립·교차 BR | 완료 |\n| 3.5. 무공격 자전·hold 진단 | 완료 |\n"
        f"| 4A. frozen 공격 box·rate 민감도 | {'완료' if stage != 'budget' else state} |\n"
        f"| 4B. 유한 공격집합 η 선택 | {state if stage != 'budget' else '대기'} |\n"
        "| 4C. η별 학습 BR 재최적화 | screen 결과 후 필요성 판단 |\n"
        "| 5. 군 임무·실기체 적용 | 예정 |\n\n"
        f"현재: `{stage}`, 완료 chunk {completed}/{total}\n"
        "새 방어/공격 학습 없음. 유한 공격집합은 전역 worst-case가 아니다.\n", encoding="utf8")


METRICS = ["J_user", "J_game", "discounted_J_user", "sum_mu2", "discounted_sum_mu2",
           "mu_energy_m2s", "operational_failure", "mission_success", "ever_held",
           "duration_s", "mean_error_m", "final_error_m", "final_hold_s",
           "final5_speed_mps", "final5_mean_abs_yaw_rate_radps", "final5_orbit_abs_turns",
           "box_saturation_fraction", "z_saturation_fraction", "rate_saturation_fraction",
           "mean_mu_m", "mean_request_rate_mps", "mean_executed_rate_mps"]


def aggregate(rows):
    return dict(episodes=len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in METRICS})


def worker(job):
    torch.set_num_threads(1)
    policy = job["policy"]
    if sha256(policy["checkpoint"]) != policy["checkpoint_sha256"]:
        raise ValueError("Defender checkpoint changed")
    attack = job["attack"]
    if attack["kind"] == "neural" and sha256(attack["checkpoint"]) != attack["checkpoint_sha256"]:
        raise ValueError("Attacker checkpoint changed")
    return rollout_chunk(policy["checkpoint"], job["seeds"], job["env"], attack)


def run_jobs(output, stage, jobs, workers):
    saved = {}
    pending = []
    for j in jobs:
        path = output / stage / "chunks" / (j["id"] + ".json")
        if path.exists():
            r = read(path)
            if r["seeds"] != j["seeds"] or r["attack"] != j["attack"] or r["environment"] != j["env"]:
                raise ValueError("Cache specification mismatch")
            if r["checkpoint_sha256"] != j["policy"]["checkpoint_sha256"]:
                raise ValueError("Cache checkpoint mismatch")
            saved[j["id"]] = r
        else:
            pending.append(j)
    started = time.time()
    status(output, stage, "running", len(saved), len(jobs), workers=workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, j): j for j in pending}
        for f in as_completed(futures):
            j = futures[f]
            r = f.result()
            write(output / stage / "chunks" / (j["id"] + ".json"), r)
            saved[j["id"]] = r
            if len(saved) % 10 == 0 or len(saved) == len(jobs):
                status(output, stage, "running", len(saved), len(jobs), workers=workers,
                       elapsed_seconds=time.time() - started)
                print(f"{stage}: {len(saved)}/{len(jobs)}", flush=True)
    groups = {}
    for j in jobs:
        groups.setdefault(j["group"], []).extend(saved[j["id"]]["episodes"])
    return groups


def chunks(policy, env, attack, seeds, group, size):
    return [dict(id=f"{group}__{i:03d}", group=group, policy=policy, env=env,
                 attack=attack, seeds=seeds[start:start + size])
            for i, start in enumerate(range(0, len(seeds), size))]


def neural(id, checkpoint):
    return dict(id=id, kind="neural", checkpoint=str(Path(checkpoint).resolve()),
                checkpoint_sha256=sha256(checkpoint))


def prepare(output, workers, smoke):
    if output.exists():
        raise FileExistsError(output)
    root = Path(__file__).resolve().parents[2]
    old = read(root / "experiments/phase6_stage23_s1s2_20260916/summary.json")
    yaw = read(root / "experiments/phase6_stage35_yaw_control_source_20260916.json")
    wanted = {"clean_sq_s1", "clean_sq_s2", "dr30_sq_s1", "rarl30_s1", "rddpg30_s1"}
    policies = [dict(id=p["run"], checkpoint=p["checkpoint"],
                checkpoint_sha256=p["checkpoint_sha256"], defender_seed=p["seed"],
                selected_update=p["step"]) for p in old["selection"] + yaw["selection"]
                if p["run"] in wanted or p["run"].startswith("yaw_")]
    brs = {b["victim"]: b for b in old["br"] if b["objective"] == "track"}
    attacks = [dict(id=k, kind=k) for k in ("clean", "uniform", "delayed", "reverse")]
    attacks += [dict(id="fixed_horizontal", kind="velocity", direction=[-2**-.5, -2**-.5, 0.], rate=1.),
                dict(id="fixed_up", kind="velocity", direction=[0., 0., 1.], rate=1.),
                dict(id="fixed_down", kind="velocity", direction=[0., 0., -1.], rate=1.)]
    corner = np.array([-1., 1., .3]); corner /= np.linalg.norm(corner)
    attacks.append(dict(id="fixed_corner", kind="velocity", direction=corner.tolist(), rate=1.))
    attacks += [neural("shared_BR_" + name, brs[name]["winner"]["checkpoint"])
                for name in ("rarl30_s1", "rddpg30_s1")]
    configs = [dict(id="baseline", box=[1., 1., .3], rate=1.),
               dict(id="box_half", box=[.5, .5, .15], rate=1.),
               dict(id="box_double", box=[2., 2., .6], rate=1.),
               dict(id="box_isotropic", box=[1., 1., 1.], rate=1.),
               dict(id="rate025", box=[1., 1., .3], rate=.25),
               dict(id="rate05", box=[1., 1., .3], rate=.5),
               dict(id="rate2", box=[1., 1., .3], rate=2.)]
    if smoke:
        policies = [p for p in policies if p["id"] == "rddpg30_s1"]
        configs = configs[:2]
        attacks = [a for a in attacks if a["id"] in ("clean", "fixed_corner", "shared_BR_rddpg30_s1")]
    val_seeds = list(range(12_100_000, 12_100_000 + (2 if smoke else 40)))
    test_seeds = list(range(12_200_000, 12_200_000 + (2 if smoke else 50)))
    budget_jobs, budget_meta = [], []
    for p in policies:
        own_attacks = attacks[:]
        if p["id"] in ("rarl30_s1", "rddpg30_s1", "yaw_druni_s1", "yaw_druni_s2"):
            own_attacks.append(neural("co_trained", p["checkpoint"]))
        for c in configs:
            env = dict(BASE_ENV, mu_max_xy=c["box"][0], mu_max_z=c["box"][2], pull_rate=c["rate"])
            for a in own_attacks:
                group = f"{p['id']}__{c['id']}__{a['id']}"
                budget_jobs += chunks(p, env, a, test_seeds, group, 10)
                budget_meta.append(dict(group=group, policy=p["id"], config=c["id"], attack=a["id"]))
    eta_policies = [p for p in policies if p["id"] in ("rarl30_s1", "rddpg30_s1")]
    dirs = [np.eye(3)[i] * sign for i in range(3) for sign in (1., -1.)]
    dirs += [np.array([x, y, .3*z]) for x in (1., -1.) for y in (1., -1.) for z in (1., -1.)]
    library = [dict(id="clean", kind="clean")]
    for i, d in enumerate(dirs):
        d = d / np.linalg.norm(d)
        for frac in ([.5, 1.] if smoke else [.25, .5, .75, 1.]):
            for rate in ([1.] if smoke else [.3, 1.]):
                library.append(dict(id=f"d{i:02d}_a{frac:g}_r{rate:g}", kind="ramp_hold",
                                    direction=d.tolist(), amplitude_fraction=frac, rate=rate))
    library += [a for a in attacks if a["kind"] == "neural"]
    eta_jobs, eta_meta = [], []
    for p in eta_policies:
        pool = library + [neural("co_trained", p["checkpoint"])]
        for a in pool:
            group = p["id"] + "__" + a["id"]
            eta_jobs += chunks(p, dict(BASE_ENV), a, val_seeds, group, 10)
            eta_meta.append(dict(group=group, policy=p, attack=a))
    output.mkdir(parents=True)
    source_hashes = {}
    for f in sorted((root / "robust_uav_rl").rglob("*.py")):
        rel = f.relative_to(root)
        dest = output / "source" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
        source_hashes[str(rel)] = sha256(dest)
    plan = dict(profile="smoke" if smoke else "full", created_utc=stamp(), workers=min(workers, 2) if smoke else workers,
        env=BASE_ENV, mission=MISSION, policies=policies, configs=configs,
        attack_validation_seeds=val_seeds, attack_test_seeds=test_seeds,
        etas=[0., 2., 8.] if smoke else [0., .5, 1., 2., 3., 4., 8.],
        source_sha256=source_hashes, budget_jobs=budget_jobs, budget_meta=budget_meta,
        eta_validation_jobs=eta_jobs, eta_meta=eta_meta,
        limitations=["Fixed defenders; no defender/attacker retraining.",
                     "Frozen attack requests in budget sweep; expanded constraints do not reoptimize neural attackers.",
                     "Eta changes validation-selected finite-library attacks, not learned equilibrium.",
                     "Mechanism cohort is selected using prior diagnostics; not an all-seed algorithm ranking.",
                     "Yaw controls have different training settings; not a matched causal intervention.",
                     "Boundary attack is not a failure criterion or a refutation of minimax modeling."])
    write(output / "plan.json", plan)
    status(output, "budget", "prepared", total=len(budget_jobs), workers=plan["workers"])
    print(f"Prepared {output}: budget {len(budget_jobs)} chunks, eta validation {len(eta_jobs)} chunks", flush=True)


def execute(output):
    plan = read(output / "plan.json")
    b = run_jobs(output, "budget", plan["budget_jobs"], plan["workers"])
    budget = [dict(**m, **aggregate(b[m["group"]])) for m in plan["budget_meta"]]
    write(output / "budget_summary.json", budget)
    lines = ["# 4A: frozen 공격 box·rate 민감도", "",
             "동일 공격 요청을 다른 제약에 적용했다. 재최적화한 worst-case 비교가 아니다.", "",
             "| 정책 | 설정 | 공격 | J_user | 실패 | 성공 | μ 에너지 | yaw rate |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in budget:
        lines.append(f"| {r['policy']} | {r['config']} | {r['attack']} | {r['J_user']:.0f} | "
                     f"{r['operational_failure']:.1%} | {r['mission_success']:.1%} | "
                     f"{r['mu_energy_m2s']:.2f} | {r['final5_mean_abs_yaw_rate_radps']:.2f} |")
    (output / "4A_결과요약.md").write_text("\n".join(lines), encoding="utf8")
    v = run_jobs(output, "eta_validation", plan["eta_validation_jobs"], plan["workers"])
    selections, test_jobs = [], []
    used = set()
    for policy in {m["policy"]["id"] for m in plan["eta_meta"]}:
        candidates = [m for m in plan["eta_meta"] if m["policy"]["id"] == policy]
        for eta in plan["etas"]:
            winner = sorted(candidates, key=lambda m: (-np.mean([
                e["discounted_J_user"] - eta ** 2 * e["discounted_sum_mu2"] for e in v[m["group"]]]), m["attack"]["id"]))[0]
            score = float(np.mean([e["discounted_J_user"] - eta ** 2 * e["discounted_sum_mu2"] for e in v[winner["group"]]]))
            selections.append(dict(policy=policy, eta=eta, attack=winner["attack"],
                                   group=winner["group"], validation_score=score))
            if winner["group"] not in used:
                used.add(winner["group"])
                test_jobs += chunks(winner["policy"], dict(BASE_ENV), winner["attack"],
                                    plan["attack_test_seeds"], winner["group"], 10)
    write(output / "eta_selection.json", selections)
    t = run_jobs(output, "eta_test", test_jobs, plan["workers"])
    eta_results = []
    for s in selections:
        rows = t[s["group"]]
        m = aggregate(rows)
        eta_results.append(dict(**s, test=dict(**m, discounted_J_game_at_eta=
            float(np.mean([e["discounted_J_user"] - s["eta"] ** 2 * e["discounted_sum_mu2"] for e in rows])))))
    write(output / "summary.json", dict(profile=plan["profile"], budget=budget, eta=eta_results,
                                         limitations=plan["limitations"]))
    lines = ["# 4B: 유한 공격집합 η 선택", "", "validation에서 선택, 별도 test에서 평가. 신경망 공격자 재학습 없음.", "",
             "| 정책 | η | 선택 공격 | test 할인 J_game | J_user | 실패 | 공격 에너지 |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for r in eta_results:
        m = r["test"]
        lines.append(f"| {r['policy']} | {r['eta']:g} | {r['attack']['id']} | {m['discounted_J_game_at_eta']:.0f} | "
                     f"{m['J_user']:.0f} | {m['operational_failure']:.1%} | {m['mu_energy_m2s']:.2f} |")
    lines += ["", *["- " + x for x in plan["limitations"]]]
    (output / "4B_결과요약.md").write_text("\n".join(lines), encoding="utf8")
    status(output, "stage4_screen", "completed", workers=plan["workers"])
    print("Completed stage4 screen", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "execute"])
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    output = Path(a.output).resolve()
    if a.command == "prepare":
        prepare(output, a.workers, a.smoke)
    else:
        try:
            execute(output)
        except BaseException as e:
            current = read(output / "status.json")
            write(output / "status.json", dict(current, status="failed", error=repr(e), updated_utc=stamp()))
            raise


if __name__ == "__main__":
    main()
