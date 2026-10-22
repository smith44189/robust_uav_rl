"""
체크포인트 선택(model selection) 스크립트 — zero-sum 순환 대응.

■ 왜 필요한가
    적대적 zero-sum 학습은 안장점(saddle point)으로 단조 수렴하지 않고
    best-response 순환(cycling)을 도는 것이 알려진 현상이다. 실제로 무작위
    목표 과제에서 (c) 학습이 "좋은 정책 ↔ 붕괴"를 오가는 것을 관측했다
    (2026-07-13, phase2_both_pilot). 이런 학습에서 "마지막" 체크포인트를
    쓰는 것은 순환의 어느 위상에서 멈췄는지에 대한 복권 뽑기와 같다.
    → 저장된 모든 체크포인트를 고정 평가 프로토콜로 스윕해, 검증 성능이
    가장 좋은 시점을 고른다 (지도학습의 validation 기반 model selection과
    동일한 방법론 — 선택에 쓴 조건과 최종 보고 평가는 seed를 달리할 것).

■ 선택 기준 (--rank)
    "crash" (기본): 3조건(random/clean/drift) 평균 추락률 → 동률이면 스텝당
                    cost 평균. (안전이 최우선인 과제 특성 반영)
    "cost"        : 3조건 평균 스텝당 cost → 동률이면 추락률.

사용 예:
    python eval/select_checkpoint.py \
        --run logs/phase2_both_pilot logs/phase2_both_pilot2 \
        --episodes 20
"""

import argparse
import glob
import os
import shutil
import sys
import numpy as np
import torch

# eval/ 는 패키지보다 한 단계 더 깊으므로 dirname 세 번으로 패키지 부모를 추가.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import (JammingDroneEnv, RandomSpoofer,
                                SlowDriftSpoofer, CornerSpoofer)
from robust_uav_rl.algos import RDDPGAsym, TD3
from robust_uav_rl.train_phase2 import (add_env_sensor_args,  # noqa: E402
                                        env_sensor_kwargs)


def load_user_policy(ckpt_path: str, env):
    """체크포인트 종류 자동 감지 → 'õ→u' 결정론 콜백 (evaluation_matrix와 동일 규약)."""
    dim = env.observation_space.shape[0]
    adv_max = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z],
                       dtype=np.float32)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "user_actor" in ckpt:
        mode  = RDDPGAsym.ckpt_critic_mode(ckpt)
        amode = RDDPGAsym.ckpt_adv_action_mode(ckpt)   # 차원이 달라지므로 필수
        a_max = (np.full(3, env._pull_rate, dtype=np.float32)
                 if amode == "velocity" else adv_max)
        agent = RDDPGAsym(state_dim=dim, obs_dim=dim, user_dim=4, adv_dim=3,
                          adv_max_action=a_max, critic_mode=mode, device="cpu",
                          adv_action_mode=amode, dt=env._ctrl_dt, mu_box=adv_max,
                          # 확률적(가우시안) 적대자면 마지막 층 출력이 2×adv_dim 이라
                          # 같은 구조로 만들지 않으면 load()가 shape mismatch 로 실패한다.
                          # 이 함수는 사용자 정책만 쓰지만 load()는 6개 망을 모두 읽는다.
                          adv_stochastic=RDDPGAsym.ckpt_adv_stochastic(ckpt),
                      adv_episode_z=RDDPGAsym.ckpt_adv_episode_z(ckpt))
        agent.load(ckpt_path)
        return lambda o: agent.select_user_action(o, add_noise=False)
    elif "actor" in ckpt:
        agent = TD3(state_dim=dim, action_dim=4, max_action=1.0, device="cpu",
                    critic_mode=ckpt.get("critic_mode", "obs"))
        agent.load(ckpt_path)
        return lambda o: agent.select_action(o, add_noise=False)
    raise KeyError(f"'{ckpt_path}'에서 정책 키를 찾지 못함")


def sweep_one(env, act_fn, n_episodes, seed):
    """
    한 체크포인트를 3조건(random/clean/drift)으로 평가.
    반환: (평균 추락률, 평균 스텝당 cost, 조건별 상세 dict)
    """
    rng = np.random.RandomState(seed)
    ctrl_freq = int(env.CTRL_FREQ)
    detail = {}
    # ★"corner" 추가 (2026-08-19). 기존 3조건은 어느 것도 "빠르고 방향이 유지되는"
    #   공격이 아니어서, μ 거부 능력이 순위에 반영되지 않았다:
    #     clean  : μ=0 — 공격 자체가 없음
    #     random : 무작위 걷기, 정상상태 ‖μ‖≈0.57 (박스 최대의 39%) — 누적 안 됨
    #     drift  : drift_rate 기본값 0.1 m/s — μ̇가 탐지 하한(0.105) 수준
    #   실측: 같은 8런에서 거부 능력이 있는 체크포인트를 3/8만 골랐고,
    #   실제로는 7/8이 그런 체크포인트를 갖고 있었다.
    #   corner는 에피소드마다 무작위 모서리를 골라 최대 속도로 밀고 유지한다 —
    #   방향은 무작위화해 특정 방향을 편애하지 않으면서, 지속성과 속도는 확보한다.
    for kind in ("random", "clean", "drift", "corner"):
        spoofer = {"random": RandomSpoofer(ctrl_freq=ctrl_freq, rng=rng),
                   "drift":  SlowDriftSpoofer(ctrl_freq=ctrl_freq, rng=rng),
                   "corner": CornerSpoofer(mu_max_xy=env._mu_max_xy,
                                           mu_max_z=env._mu_max_z, rng=rng),
                   }.get(kind)
        step_costs, crashes, alts, tgt_alts = [], 0, [], []
        for ep_i in range(n_episodes):
            # ★ 모든 후보 체크포인트가 같은 과제 시퀀스를 겪도록 결정론적 seed.
            #   (seed 없이 reset하면 후보마다 다른 목표를 풀게 되어, 선택이
            #    실력이 아니라 어떤 목표를 뽑았는지에 좌우된다.)
            _, obs, _ = env.reset(seed=seed * 100_000 + ep_i)
            if spoofer is not None:
                spoofer.reset()
            tc, n = 0.0, 0
            term = trunc = False
            while not (term or trunc):
                u  = act_fn(obs)
                mu = (spoofer.step() if spoofer is not None
                      else np.zeros(3, dtype=np.float32))
                _, obs, _, term, trunc, _ = env.step(u, mu)
                tc += env._last_c_user
                # ★고도 기록 — "이륙했는가" 판정용 (아래 필터 참조).
                alts.append(float(env._getDroneStateVector(0)[2]))
                n  += 1
            tgt_alts.append(float(env.target_pos[2]))
            step_costs.append(tc / n)
            crashes += int(term)
        detail[kind] = {"step_cost": float(np.mean(step_costs)),
                        "crash": crashes / n_episodes,
                        "alt_ratio": (float(np.mean(alts) / np.mean(tgt_alts))
                                      if alts else 0.0)}
    mean_crash = float(np.mean([detail[k]["crash"] for k in detail]))
    mean_cost  = float(np.mean([detail[k]["step_cost"] for k in detail]))
    mean_alt   = float(np.mean([detail[k]["alt_ratio"] for k in detail]))
    return mean_crash, mean_cost, mean_alt, detail


def main(args):
    # --run 에 준 각 디렉토리의 checkpoints/*.pt 를 모두 수집.
    # ★ selected*.pt 는 제외한다 — 이전 실행이 남긴 "선택 결과"의 복사본이므로
    #   후보에 넣으면 (i) 같은 가중치를 두 번 채점하고, (ii) 그것이 최선으로
    #   뽑히면 자기 자신에게 덮어쓰기를 시도해 SameFileError로 죽는다.
    ckpts = []
    for run in args.run:
        found = sorted(p for p in glob.glob(os.path.join(run, "checkpoints", "*.pt"))
                       if not os.path.basename(p).startswith("selected"))
        if not found:
            print(f"[warn] {run}/checkpoints 에 체크포인트 없음")
        # ★stride: 후보를 건너뛰어 시간을 줄인다. 거부 능력의 순환 주기가
        #   200~400k 스텝이므로 100k 간격(stride 2)이면 위상을 놓치지 않는다.
        ckpts += found[::args.stride]
    if not ckpts:
        raise SystemExit("평가할 체크포인트가 없습니다")

    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
          # ★환경 센서·상자 인자는 학습과 같은 단일 출처에서 온다.
          #   없으면 52차원 기본 환경이 만들어져 68차원 정책과 맞지 않는다.
          **env_sensor_kwargs(args),
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=not args.fixed_target,
                          # ★학습 때와 같은 기만 상자를 써야 한다 (물리 제약의 정의).
                          mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z,
                          target_xy_range=args.target_xy_range,
                          target_z_range=args.target_z_range,
                          fail_radius=args.fail_radius,
                          detect_pfa=args.detect_pfa,
                          detect_tau=args.detect_tau)

    rows = []
    print(f"[sweep] {len(ckpts)}개 체크포인트 × 3조건 × {args.episodes}에피소드\n")
    for path in ckpts:
        act_fn = load_user_policy(path, env)
        mean_crash, mean_cost, mean_alt, d = sweep_one(env, act_fn, args.episodes,
                                                       args.seed)
        rows.append((path, mean_crash, mean_cost, d, mean_alt))
        flag = "" if mean_alt >= args.min_alt_ratio else "  ★미이륙"
        print(f"  {os.path.relpath(path):<60} crash평균={mean_crash*100:5.1f}%  "
              f"cost평균={mean_cost:7.2f}  고도비={mean_alt:4.2f}{flag}  "
              f"(random {d['random']['crash']*100:.0f}%/"
              f"clean {d['clean']['crash']*100:.0f}%/"
              f"drift {d['drift']['crash']*100:.0f}%/"
              f"corner {d['corner']['crash']*100:.0f}%)  "
              f"corner비용={d['corner']['step_cost']:.1f}")
    env.close()

    # ---- 순위 기준 ----
    # crash: 추락률 우선(동점이면 cost) / cost: 그 반대.
    key = ((lambda r: (r[1], r[2])) if args.rank == "crash"
           else (lambda r: (r[2], r[1])))

    # ---- ★이륙 필터 ----
    #   추락률 기준 선택은 "안 뜨는 정책"을 최선으로 고른다 — 지면에 앉아 있으면
    #   ‖e^p‖ < 5 m 이고 롤/피치도 0이라 추락이 영구히 0%다. 실제로 두 번 당했다
    #   (v20_true_s2, w_td3 모두 추락 0%인 미이륙 체크포인트가 뽑혔다).
    #   평균 고도가 목표 고도의 min_alt_ratio 배 미만이면 후보에서 뺀다.
    flying = [r for r in rows if r[4] >= args.min_alt_ratio]
    dropped = len(rows) - len(flying)
    if dropped:
        print(f"\n[filter] 미이륙 후보 {dropped}개 제외 "
              f"(고도비 < {args.min_alt_ratio})")
    if not flying:
        raise SystemExit("모든 후보가 미이륙 — 학습이 실패했습니다")
    rows = flying

    # ---- run(=모델)별로 각자의 최선을 고른다 ----
    # ★ 여러 run을 한 번에 스윕해도 선택은 반드시 run 단위여야 한다.
    #   각 run은 최종 비교표의 서로 다른 행(다른 방법)이므로, 전체에서 하나만
    #   고르면 나머지 방법은 대표 정책이 없어 표를 채울 수 없다.
    print("\n" + "=" * 90)
    print("★ 모델별 최선 체크포인트")
    print("=" * 90)
    for run in args.run:
        run_rows = [r for r in rows
                    if os.path.abspath(r[0]).startswith(os.path.abspath(run) + os.sep)]
        if not run_rows:
            continue
        best = min(run_rows, key=key)
        print(f"  {os.path.basename(run.rstrip(os.sep)):<22} → "
              f"{os.path.basename(best[0]):<24} "
              f"crash평균={best[1]*100:5.1f}%  cost평균={best[2]:7.2f}")
        if args.link:
            # 고정 이름 selected.pt 로 복사 → 이후 단계(BR 학습·매트릭스) 명령 단순화.
            # 심볼릭 링크 대신 복사: 체크포인트가 지워져도 선택이 남도록.
            dst = os.path.join(run, "checkpoints", "selected.pt")
            shutil.copyfile(best[0], dst)
            print(f"  {'':22}   저장: {os.path.relpath(dst)}")
    print("=" * 90)
    print("주의: 이 선택에 쓴 seed와 다른 seed로 최종 평가(evaluation_matrix)를 "
          "돌려야 선택 편향이 없다.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="+", required=True,
                   help="체크포인트를 스윕할 run 디렉토리 (복수 지정 가능)")
    p.add_argument("--episodes",    type=int,   default=20,
                   help="체크포인트당·조건당 평가 에피소드 수")
    p.add_argument("--episode_len", type=float, default=8.0)
    p.add_argument("--seed",        type=int,   default=7,
                   help="스윕용 seed — 최종 평가와 다른 값을 쓸 것")
    p.add_argument("--mu_max_xy",   type=float, default=None,
                   help="수평 기만 한계 [m] — ★학습 때와 일치")
    p.add_argument("--mu_max_z",    type=float, default=None,
                   help="수직 기만 한계 [m] — ★학습 때와 일치")
    # ── 과제 규모 (2026-08-28) — ★학습 때와 반드시 일치 ────────────────
    #   미지정이면 환경 기본값(목표 ±1.5 m, 실패 반경 5 m). 먼 목표로 학습한
    #   모델을 기본값으로 평가하면 목표가 실패 반경 밖이라 즉시 실패한다.
    p.add_argument("--target_xy_range", type=float, default=None,
                   help="목표 |x|,|y| 상한 [m] — ★학습 때와 일치")
    p.add_argument("--target_z_range", type=float, nargs=2, default=None,
                   metavar=("LO", "HI"), help="목표 z 범위 [m] — ★학습 때와 일치")
    p.add_argument("--fail_radius", type=float, default=None,
                   help="실패 판정 반경 [m] — ★학습 때와 일치")
    # ── 스푸핑 탐지 (2026-09-01) — ★학습 때와 반드시 일치 ──────────────
    p.add_argument("--detect_pfa", type=float, default=None,
                   help="임무당 오탐률 — ★학습 때와 일치. None/0 이면 탐지 없음")
    p.add_argument("--detect_tau", type=float, default=None,
                   help="μ̇ 추정의 1σ 잡음 [m/s]. None이면 실측값 0.105")

    p.add_argument("--zeta",        type=float, default=None,
                   help="추락 페널티 ζ (미지정=환경 기본 10000). ★Phase 2 모델은 1000★")
    p.add_argument("--min_alt_ratio", type=float, default=0.5,
                   help="평균 고도 ÷ 목표 고도의 하한. 이보다 낮은 후보는 "
                        "'이륙 실패'로 보고 선택에서 제외한다")
    p.add_argument("--stride", type=int, default=1,
                   help="체크포인트 후보 건너뛰기 (1=전부, 2=격간)")
    p.add_argument("--rank", default="crash", choices=["crash", "cost"])
    p.add_argument("--link", action="store_true",
                   help="run별 최선을 checkpoints/selected.pt 로 저장")
    p.add_argument("--fixed_target", action="store_true")
    add_env_sensor_args(p)
    main(p.parse_args())
