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

from robust_uav_rl.envs import (JammingDroneEnv, RandomSpoofer, SlowDriftSpoofer)
from robust_uav_rl.algos import RDDPGAsym, TD3


def load_user_policy(ckpt_path: str, env):
    """체크포인트 종류 자동 감지 → 'õ→u' 결정론 콜백 (evaluation_matrix와 동일 규약)."""
    dim = env.observation_space.shape[0]
    adv_max = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z],
                       dtype=np.float32)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "user_actor" in ckpt:
        mode = RDDPGAsym.ckpt_critic_mode(ckpt)
        agent = RDDPGAsym(state_dim=dim, obs_dim=dim, user_dim=4, adv_dim=3,
                          adv_max_action=adv_max, critic_mode=mode, device="cpu")
        agent.load(ckpt_path)
        return lambda o: agent.select_user_action(o, add_noise=False)
    elif "actor" in ckpt:
        agent = TD3(state_dim=dim, action_dim=4, max_action=1.0, device="cpu")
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
    for kind in ("random", "clean", "drift"):
        spoofer = {"random": RandomSpoofer(ctrl_freq=ctrl_freq, rng=rng),
                   "drift":  SlowDriftSpoofer(ctrl_freq=ctrl_freq, rng=rng),
                   }.get(kind)
        step_costs, crashes = [], 0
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
                n  += 1
            step_costs.append(tc / n)
            crashes += int(term)
        detail[kind] = {"step_cost": float(np.mean(step_costs)),
                        "crash": crashes / n_episodes}
    mean_crash = float(np.mean([detail[k]["crash"] for k in detail]))
    mean_cost  = float(np.mean([detail[k]["step_cost"] for k in detail]))
    return mean_crash, mean_cost, detail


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
        ckpts += found
    if not ckpts:
        raise SystemExit("평가할 체크포인트가 없습니다")

    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=not args.fixed_target)

    rows = []
    print(f"[sweep] {len(ckpts)}개 체크포인트 × 3조건 × {args.episodes}에피소드\n")
    for path in ckpts:
        act_fn = load_user_policy(path, env)
        mean_crash, mean_cost, d = sweep_one(env, act_fn, args.episodes, args.seed)
        rows.append((path, mean_crash, mean_cost, d))
        print(f"  {os.path.relpath(path):<60} crash평균={mean_crash*100:5.1f}%  "
              f"cost평균={mean_cost:7.2f}  "
              f"(random {d['random']['crash']*100:.0f}%/"
              f"clean {d['clean']['crash']*100:.0f}%/"
              f"drift {d['drift']['crash']*100:.0f}%)")
    env.close()

    # ---- 순위 기준 ----
    # crash: 추락률 우선(동점이면 cost) / cost: 그 반대.
    key = ((lambda r: (r[1], r[2])) if args.rank == "crash"
           else (lambda r: (r[2], r[1])))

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
    p.add_argument("--zeta",        type=float, default=None,
                   help="추락 페널티 ζ (미지정=환경 기본 10000). ★Phase 2 모델은 1000★")
    p.add_argument("--rank", default="crash", choices=["crash", "cost"])
    p.add_argument("--link", action="store_true",
                   help="run별 최선을 checkpoints/selected.pt 로 저장")
    p.add_argument("--fixed_target", action="store_true")
    main(p.parse_args())
