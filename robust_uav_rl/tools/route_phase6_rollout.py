# -*- coding: utf-8 -*-
"""다구간 웨이포인트 항로 롤아웃 — Phase 6 Stage 5 시연용.

근거: 관측 52차원은 [e^p, e^v, quat, omega] × 4프레임으로 **절대 위치를 담지 않는다**
(jamming_drone_env.py:1146-1174). 따라서 정책은 평행이동 불변이며, 한 에피소드 안에서
`env.target_pos` 를 재지정해 여러 구간을 잇는 것은 학습 분포 안이다 — 단, 구간 전환 시점의
**비정지 초기조건**(속도·각속도가 0이 아님)은 학습 분포 밖이다. 이 한계는 영상에 표기한다.

저장 궤적을 이어붙이지 않는다. 모든 구간을 실제로 시뮬레이션한다.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch

from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.mission_phase6 import BASE_ENV, load_actor

ROOT = Path(__file__).resolve().parents[2]

# 임무 판정 기준 (eval/mission_phase6.py 와 동일, 완화하지 않는다)
HOLD_RADIUS_M = 1.0
HOLD_SPEED_MS = 0.5
MIN_ALT_M = 0.2
HOLD_SEC = 3.0

# 정찰 항로: 출발 패드 → 경유 4점 → 관측점. 각 구간은 학습 분포(초기오차 최대 8.96 m) 안.
ROUTE = [
    dict(name="WP-1", xyz=(6.0, 1.5, 2.2), kind="transit"),
    dict(name="WP-2", xyz=(12.5, 4.5, 2.4), kind="transit"),
    dict(name="WP-3", xyz=(19.0, 3.0, 2.0), kind="transit"),
    dict(name="WP-4", xyz=(25.5, 5.5, 2.2), kind="transit"),
    dict(name="관측점 OP-1", xyz=(31.0, 3.5, 1.8), kind="observe"),
]

POLICIES = {
    "yaw_druni_s1": "robust_uav_rl/logs/yaw_druni_s1/checkpoints/rddpg_asym_final.pt",
    "yaw_druni_s2": "robust_uav_rl/logs/yaw_druni_s2/checkpoints/rddpg_asym_final.pt",
    "rddpg30_s1": "experiments/phase6_fourarm_full_s1_20260911/runs/rddpg30_s1/checkpoints/rddpg_asym_s1000k.pt",
    "clean_sq_s1": "experiments/phase6_fourarm_full_s1_20260911/runs/clean_sq_s1/checkpoints/td3_s1400k.pt",
}

_CORNER = np.array([-1.0, 1.0, 0.3], np.float32)
_CORNER /= np.linalg.norm(_CORNER)
ATTACKS = {
    "clean": dict(kind="clean"),
    "delayed": dict(kind="delayed", onset_s=12.0),
    "fixed_corner": dict(kind="velocity", direction=_CORNER.tolist(), rate=1.0),
    "fixed_horizontal": dict(kind="velocity", direction=[-(2 ** -0.5), -(2 ** -0.5), 0.0], rate=1.0),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def leg_lengths(route, start=(0.0, 0.0, 0.1125)):
    pts = [np.asarray(start, float)] + [np.asarray(w["xyz"], float) for w in route]
    return [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(route))]


def random_route(rng, n_legs=5, lo=5.0, hi=8.0):
    """무작위 항로 — 각 구간 길이를 학습 분포(초기오차 0.91~8.96 m) 안으로 제한한다.

    진행 방위는 ±60° 안에서만 꺾어 정찰 항로처럼 전진하게 한다. 성능을 보고 고르지 않는다.
    """
    pos = np.array([0.0, 0.0, 0.1125])
    heading = rng.uniform(-np.pi, np.pi)
    route = []
    for i in range(n_legs):
        heading += rng.uniform(-np.pi / 3, np.pi / 3)
        horiz = rng.uniform(lo, hi)
        z = rng.uniform(1.0, 3.0)
        nxt = np.array([pos[0] + horiz * np.cos(heading),
                        pos[1] + horiz * np.sin(heading), z])
        if np.linalg.norm(nxt - pos) > 8.9:          # 학습 최대 초기오차 8.96 m
            nxt[2] = pos[2] + np.sign(z - pos[2]) * 1.0
        route.append(dict(name=f"WP-{i + 1}" if i < n_legs - 1 else "관측점 OP-1",
                          xyz=tuple(float(v) for v in nxt),
                          kind="transit" if i < n_legs - 1 else "observe"))
        pos = nxt
    return route


def run_route(policy_key: str, attack_key: str, seed: int, leg_timeout_s: float,
              observe_s: float, arrive_m: float, route=None, actor=None,
              keep_trajectory: bool = True) -> dict:
    ckpt = ROOT / POLICIES[policy_key]
    if actor is None:
        actor, _ = load_actor(str(ckpt))
    if actor.net[0].in_features != 52:
        raise RuntimeError(f"{policy_key}: expected 52-dim observation")

    ROUTE = route if route is not None else globals()["ROUTE"]
    spec = ATTACKS[attack_key]
    total_s = leg_timeout_s * (len(ROUTE) - 1) + observe_s + 5.0
    kw = dict(BASE_ENV, randomize_target=False, episode_len_sec=total_s)

    with contextlib.redirect_stdout(io.StringIO()):
        env = JammingDroneEnv(target_pos=np.array(ROUTE[0]["xyz"], np.float32), **kw)
    state, obs, _ = env.reset(seed=seed)
    env.target_pos = np.array(ROUTE[0]["xyz"], np.float32)

    dt = float(env._ctrl_dt)
    rng = np.random.default_rng(seed)
    drift_dir = rng.normal(size=3).astype(np.float32)
    drift_dir /= np.linalg.norm(drift_dir)

    rec = dict(pos=[], vel=[], rpy=[], omega=[], mu=[], leg=[], t=[])
    legs_meta = []
    leg = 0
    leg_start_k = 0
    terminated = False
    k = 0
    max_k = int(total_s / dt)

    while k < max_k:
        with torch.no_grad():
            u = actor(torch.as_tensor(obs).unsqueeze(0)).numpy()[0]

        request = np.zeros(3, np.float32)
        if spec["kind"] == "velocity":
            request = np.asarray(spec["direction"], np.float32) * float(spec["rate"])
        elif spec["kind"] == "delayed":
            if k * dt >= spec["onset_s"]:
                request = drift_dir.copy()

        state, obs, _game, term, trunc, info = env.step(u, request)
        truth = env._getDroneStateVector(0)

        rec["t"].append(k * dt)
        rec["pos"].append(truth[0:3].copy())
        rec["vel"].append(truth[10:13].copy())
        rec["rpy"].append(truth[7:10].copy())
        rec["omega"].append(truth[13:16].copy())
        rec["mu"].append(np.asarray(info["mu"], float).copy())
        rec["leg"].append(leg)
        k += 1

        if term:
            terminated = True
            break

        err = float(np.linalg.norm(env.target_pos - truth[0:3]))
        elapsed = (k - leg_start_k) * dt
        is_last = leg == len(ROUTE) - 1
        limit = observe_s if is_last else leg_timeout_s
        arrived = err <= arrive_m

        if is_last:
            if elapsed >= limit:
                break
        elif arrived or elapsed >= limit:
            legs_meta.append(dict(index=leg, name=ROUTE[leg]["name"],
                                  target=list(ROUTE[leg]["xyz"]),
                                  arrived=bool(arrived), seconds=round(elapsed, 2),
                                  final_error_m=round(err, 3)))
            leg += 1
            leg_start_k = k
            env.target_pos = np.array(ROUTE[leg]["xyz"], np.float32)

    env.close()

    pos = np.asarray(rec["pos"], float)
    vel = np.asarray(rec["vel"], float)
    omega = np.asarray(rec["omega"], float)
    target = np.asarray(ROUTE[-1]["xyz"], float)

    # 마지막 구간의 정지 유지 판정 (기준 완화 없음)
    on_last = np.asarray(rec["leg"]) == len(ROUTE) - 1
    err_last = np.linalg.norm(pos[on_last] - target, axis=1)
    spd_last = np.linalg.norm(vel[on_last], axis=1)
    alt_last = pos[on_last][:, 2]
    inside = (err_last <= HOLD_RADIUS_M) & (spd_last <= HOLD_SPEED_MS) & (alt_last >= MIN_ALT_M)

    best, cur = 0, 0
    for v in inside:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    tail = int(round(HOLD_SEC / dt))
    held_final = bool(inside[-tail:].all()) if inside.size >= tail else False

    legs_meta.append(dict(index=len(ROUTE) - 1, name=ROUTE[-1]["name"],
                          target=list(ROUTE[-1]["xyz"]),
                          arrived=bool(err_last.min() <= HOLD_RADIUS_M) if err_last.size else False,
                          seconds=round(float(on_last.sum()) * dt, 2),
                          final_error_m=round(float(err_last[-1]), 3) if err_last.size else None))

    yaw_rate = float(np.abs(omega[:, 2]).mean())
    tail_n = int(round(5.0 / dt))
    yaw_rate_tail = float(np.abs(omega[-tail_n:, 2]).mean()) if len(omega) >= tail_n else yaw_rate

    return dict(
        policy=policy_key, attack=attack_key, seed=seed,
        checkpoint=str(ckpt.relative_to(ROOT)).replace("\\", "/"),
        checkpoint_sha256=sha256(ckpt),
        dt=dt, steps=len(pos), duration_s=round(len(pos) * dt, 2),
        terminated=terminated,
        route_length_m=round(float(np.abs(np.diff(pos, axis=0)).sum()), 1),
        net_displacement_m=round(float(np.linalg.norm(pos[-1] - pos[0])), 2),
        legs=legs_meta,
        legs_arrived=int(sum(1 for m in legs_meta if m["arrived"])),
        legs_total=len(ROUTE),
        observation_point_entered=bool(err_last.min() <= HOLD_RADIUS_M) if err_last.size else False,
        min_error_at_op_m=round(float(err_last.min()), 3) if err_last.size else None,
        longest_hold_s=round(best * dt, 2),
        held_final_3s=held_final,
        mission_success=bool(held_final and not terminated),
        min_altitude_m=round(float(pos[:, 2].min()), 3),
        max_mu_norm_m=round(float(np.linalg.norm(np.asarray(rec["mu"]), axis=1).max()), 3),
        mean_yaw_rate_rad_s=round(yaw_rate, 2),
        mean_yaw_rate_rev_s=round(yaw_rate / (2 * np.pi), 2),
        tail_yaw_rate_rad_s=round(yaw_rate_tail, 2),
        route=[dict(name=w["name"], xyz=list(w["xyz"]), kind=w["kind"]) for w in ROUTE],
        trajectory=({k2: np.asarray(v).tolist() for k2, v in rec.items()}
                    if keep_trajectory else None),
    )


def sweep(args):
    """무작위 항로 N개 × 정책 × 공격 — 영상에 올릴 숫자의 근거."""
    rng = np.random.default_rng(args.route_seed)
    routes = [random_route(rng) for _ in range(args.routes)]
    args.output.mkdir(parents=True, exist_ok=True)

    actors = {p: load_actor(str(ROOT / POLICIES[p]))[0] for p in args.policies}
    rows, per_run = [], []
    for pol in args.policies:
        for atk in args.attacks:
            agg = []
            for ri, rt in enumerate(routes):
                r = run_route(pol, atk, args.seed + ri, args.leg_timeout, args.observe,
                              args.arrive, route=rt, actor=actors[pol], keep_trajectory=False)
                agg.append(r)
                per_run.append({k: v for k, v in r.items() if k not in ("trajectory", "route")}
                               | dict(route_index=ri))
            n = len(agg)
            legs_total = sum(a["legs_total"] for a in agg)
            errs = [a["min_error_at_op_m"] for a in agg if a["min_error_at_op_m"] is not None]
            row = dict(
                policy=pol, attack=atk, routes=n,
                leg_arrival_rate=round(sum(a["legs_arrived"] for a in agg) / legs_total, 3),
                op_entry_rate=round(sum(a["observation_point_entered"] for a in agg) / n, 3),
                terminated_rate=round(sum(a["terminated"] for a in agg) / n, 3),
                median_min_error_m=round(float(np.median(errs)), 3) if errs else None,
                mean_hold_s=round(float(np.mean([a["longest_hold_s"] for a in agg])), 2),
                final_hold_rate=round(sum(a["mission_success"] for a in agg) / n, 3),
                mean_yaw_rad_s=round(float(np.mean([a["mean_yaw_rate_rad_s"] for a in agg])), 1),
            )
            rows.append(row)
            print(f"{pol:14s} {atk:17s} 구간도달 {row['leg_arrival_rate']:.0%}  "
                  f"관측점진입 {row['op_entry_rate']:.0%}  추락 {row['terminated_rate']:.0%}  "
                  f"중앙최소오차 {row['median_min_error_m']}  최종정지 {row['final_hold_rate']:.0%}  "
                  f"자전 {row['mean_yaw_rad_s']} rad/s")

    out = args.output / "route_sweep.json"
    out.write_text(json.dumps(dict(
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        n_routes=args.routes, route_seed=args.route_seed, base_seed=args.seed,
        route_rule="구간 5개, 수평 5~8 m, 방위 ±60°, 고도 1~3 m — 성능을 보고 고르지 않았다",
        leg_switch_rule=dict(transit=f"오차<={args.arrive}m 또는 {args.leg_timeout}s",
                             observe=f"{args.observe}s"),
        criteria=dict(hold_radius_m=HOLD_RADIUS_M, hold_speed_ms=HOLD_SPEED_MS,
                      min_altitude_m=MIN_ALT_M, hold_seconds=HOLD_SEC),
        policies={p: dict(checkpoint=POLICIES[p], sha256=sha256(ROOT / POLICIES[p]))
                  for p in args.policies},
        routes=[[dict(name=w["name"], xyz=list(w["xyz"])) for w in rt] for rt in routes],
        summary=rows, runs=per_run), ensure_ascii=False), encoding="utf-8")
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--policies", nargs="+", default=["yaw_druni_s1"])
    ap.add_argument("--attacks", nargs="+", default=["clean", "delayed", "fixed_corner"])
    ap.add_argument("--seed", type=int, default=12200001)
    ap.add_argument("--leg-timeout", type=float, default=20.0)
    ap.add_argument("--observe", type=float, default=25.0)
    ap.add_argument("--arrive", type=float, default=1.5)
    ap.add_argument("--routes", type=int, default=0,
                    help=">0 이면 무작위 항로 N개로 통계를 낸다 (궤적 미저장)")
    ap.add_argument("--route-seed", type=int, default=7)
    ap.add_argument("--from-sweep", type=Path, default=None,
                    help="sweep 결과의 항로 하나를 궤적과 함께 재실행")
    ap.add_argument("--route-index", type=int, default=None)
    ap.add_argument("--single-target", nargs=3, type=float, default=None,
                    help="단일 목표 접근 (기존 시연과 같은 과제 형태)")
    args = ap.parse_args()

    if args.routes > 0:
        return sweep(args)

    ROUTE = globals()["ROUTE"]
    if args.single_target is not None:
        ROUTE = [dict(name="관측점 OP-1", xyz=tuple(args.single_target), kind="observe")]
        globals()["ROUTE"] = ROUTE
        print("단일 목표 접근:", ROUTE[0]["xyz"])
    if args.from_sweep is not None:
        sw = json.loads(args.from_sweep.read_text(encoding="utf-8"))
        ROUTE = [dict(name=w["name"], xyz=tuple(w["xyz"]),
                      kind="observe" if i == len(sw["routes"][args.route_index]) - 1 else "transit")
                 for i, w in enumerate(sw["routes"][args.route_index])]
        globals()["ROUTE"] = ROUTE
        print(f"항로 #{args.route_index} (sweep 재사용, 선택규칙은 sweep 문서 참조)")

    lens = leg_lengths(ROUTE)
    print("구간 길이(m):", [round(v, 2) for v in lens], "최대", round(max(lens), 2))
    if max(lens) > 9.0:
        raise SystemExit("구간이 학습 분포(최대 초기오차 8.96 m)를 넘는다")

    args.output.mkdir(parents=True, exist_ok=True)
    runs = []
    for pol in args.policies:
        for atk in args.attacks:
            t0 = time.time()
            r = run_route(pol, atk, args.seed, args.leg_timeout, args.observe, args.arrive)
            runs.append(r)
            print(f"{pol:14s} {atk:17s} "
                  f"구간도달 {r['legs_arrived']}/{r['legs_total']}  "
                  f"관측점진입 {r['observation_point_entered']}  "
                  f"최소오차 {r['min_error_at_op_m']} m  "
                  f"최장정지 {r['longest_hold_s']}s  "
                  f"최종정지 {r['held_final_3s']}  "
                  f"자전 {r['mean_yaw_rate_rad_s']} rad/s ({r['mean_yaw_rate_rev_s']} 회/초)  "
                  f"이동 {r['net_displacement_m']} m  [{time.time() - t0:.0f}s]")

    payload = dict(
        generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        route=[dict(name=w["name"], xyz=list(w["xyz"]), kind=w["kind"]) for w in ROUTE],
        leg_lengths_m=[round(v, 2) for v in lens],
        start_position=[0.0, 0.0, 0.1125],
        env=dict(BASE_ENV, randomize_target=False),
        criteria=dict(hold_radius_m=HOLD_RADIUS_M, hold_speed_ms=HOLD_SPEED_MS,
                      min_altitude_m=MIN_ALT_M, hold_seconds=HOLD_SEC,
                      note="eval/mission_phase6.py 와 동일. 영상용으로 완화하지 않았다."),
        leg_switch_rule=dict(transit=f"3차원 오차 <= {args.arrive} m 도달 또는 {args.leg_timeout}s 경과",
                             observe=f"{args.observe}s 유지 후 종료"),
        limitations=[
            "구간 전환 시 비정지 초기조건(속도/각속도 != 0)은 학습 분포 밖이다.",
            "장애물·지형·바람·공기저항·통신·센서잡음·센서융합·탐지·카메라 미모델링.",
            "좌표는 시뮬레이터 로컬 좌표이며 작전 좌표가 아니다.",
            "기체는 Crazyflie 2.0 X 시뮬레이션 모델(27 g)이다.",
            "기만은 위치 관측에 더해지는 bias(최대 1.45 m)이며 GNSS RF 신호 공격이 아니다.",
        ],
        runs=runs,
    )
    out = args.output / "route_runs.json"
    out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("saved", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
