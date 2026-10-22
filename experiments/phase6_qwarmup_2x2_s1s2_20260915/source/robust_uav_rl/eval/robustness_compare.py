"""
Phase 1 강건성 비교: RDDPG vs plain TD3 (수행계획서 Section 3·6 검증 기준).

논문 방식대로, 두 정책 모두 "학습 중 한 번도 못 본" 무작위 외란
w_x, w_y, w_z ~ U[-scale, scale] (매 스텝 샘플)에 노출시켜, 여러 에피소드의
누적 cost 분포(평균·표준편차)와 생존/완주율을 비교한다.

기대 결과: 적대적으로 학습한 RDDPG가 TD3보다 평균 cost와 분산이 모두 낮다
          (= 최악의 경우에 더 강건하다).

사용 예:
    python eval/robustness_compare.py \
        --rddpg logs/phase1_rddpg_v3/checkpoints/rddpg_final.pt \
        --td3   logs/phase1_td3/checkpoints/td3_final.pt \
        --scale 0.2 --episodes 500
"""

import argparse
import os
import sys
import numpy as np

# eval/ 는 패키지보다 한 단계 더 깊으므로 dirname을 세 번 (…/robust_uav_rl/eval
# → …/robust_uav_rl → …/Minsuk) 적용해 패키지의 부모 폴더를 경로에 추가한다.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import AdversarialDroneEnv
from robust_uav_rl.algos import RDDPG, TD3


def rollout(env, pick_action, n_episodes, scale, seed=0):
    """
    무작위 외란 하 롤아웃. pick_action(obs)->u 콜백만 다르게 주면
    RDDPG/TD3 어느 쪽이든 동일 프로토콜로 평가한다.

    두 종류의 비용을 함께 집계한다:
      - track_cost : 추종 비용 c_user 만의 합 (외란 감쇠 성능의 진짜 지표).
                     적대자 페널티 항 −η²‖w‖² 을 제외해 무작위 외란에서 공정.
      - game_cost  : 학습에 쓰는 전체 게임 비용 c_user − η²‖w‖² 의 합 (참고용).

    반환: (track_cost 배열, game_cost 배열, 생존스텝 배열, 완주 횟수)
    """
    rng = np.random.RandomState(seed)   # 두 정책이 동일한 외란 시퀀스를 겪도록 고정
    track_costs, game_costs, steps, completed = [], [], [], 0
    for _ in range(n_episodes):
        obs, _ = env.reset()
        tc, gc, n, term, trunc = 0.0, 0.0, 0, False, False
        while not (term or trunc):
            u = pick_action(obs)
            w = rng.uniform(-scale, scale, size=3).astype(np.float32)
            obs, cost, term, trunc, _ = env.step(u, w)
            tc += env._last_c_user   # 추종 비용만 누적
            gc += cost               # 전체 게임 비용 누적
            n += 1
        track_costs.append(tc); game_costs.append(gc); steps.append(n)
        if trunc and not term:
            completed += 1
    return np.array(track_costs), np.array(game_costs), np.array(steps), completed


def main(args):
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = AdversarialDroneEnv(target_pos=target, gui=False,
                              episode_len_sec=args.episode_len, adv_max=args.scale)
    obs_dim = env.observation_space.shape[0]

    # ---- RDDPG 로드 ----
    rddpg = RDDPG(state_dim=obs_dim, user_dim=4, adv_dim=3,
                  adv_max_action=AdversarialDroneEnv.ADV_MAX_TRAIN)
    rddpg.load(args.rddpg)

    # ---- TD3 로드 ----
    td3 = TD3(state_dim=obs_dim, action_dim=4, max_action=1.0)
    td3.load(args.td3)

    # ---- 동일 프로토콜로 평가 (같은 seed → 같은 외란 시퀀스) ----
    print(f"\n무작위 외란 U[-{args.scale}, {args.scale}], "
          f"{args.episodes} 에피소드, 최대 {int(args.episode_len*30)} 스텝\n")

    r_track, r_game, rs, rcomp = rollout(
        env, lambda o: rddpg.select_user_action(o, add_noise=False),
        args.episodes, args.scale, seed=args.seed)
    t_track, t_game, ts, tcomp = rollout(
        env, lambda o: td3.select_action(o, add_noise=False),
        args.episodes, args.scale, seed=args.seed)
    env.close()

    def line(name, track, game, s, comp):
        return (f"{name:<8} 추종cost 평균={track.mean():8.1f} 표준편차={track.std():8.1f} │ "
                f"생존={s.mean():6.1f} 완주율={comp/args.episodes*100:5.1f}% │ "
                f"게임cost 평균={game.mean():8.1f}")

    print("=" * 92)
    print(line("RDDPG", r_track, r_game, rs, rcomp))
    print(line("TD3",   t_track, t_game, ts, tcomp))
    print("=" * 92)

    # ---- 판정: 추종 비용(c_user)과 완주율을 기준으로 (외란 감쇠 성능) ----
    better_track_mean = r_track.mean() < t_track.mean()
    better_track_std  = r_track.std()  < t_track.std()
    better_complete   = rcomp >= tcomp
    print(f"\n[판정 — 추종 비용 c_user 기준, 외란 감쇠 성능]")
    print(f"  RDDPG 평균 추종cost 더 낮음: {better_track_mean}  "
          f"(RDDPG {r_track.mean():.1f} vs TD3 {t_track.mean():.1f})")
    print(f"  RDDPG 추종cost 분산 더 낮음: {better_track_std}  "
          f"(RDDPG {r_track.std():.1f} vs TD3 {t_track.std():.1f})")
    print(f"  RDDPG 완주율 더 높음(동률포함): {better_complete}  "
          f"(RDDPG {rcomp/args.episodes*100:.1f}% vs TD3 {tcomp/args.episodes*100:.1f}%)")
    if better_track_mean and better_track_std:
        print("\n✅ Phase 1 강건성 검증 통과: 적대적 학습이 외란 감쇠 성능을 높였다.")
    elif better_complete and better_track_std:
        print("\n△ 부분 통과: RDDPG가 더 안정적(완주율↑, 분산↓)이나 평균 추종은 재검토 필요.")
    else:
        print("\n⚠️  검증 미통과: RDDPG 우위가 명확하지 않음. 추가 학습/튜닝 필요.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rddpg", required=True, help="RDDPG 체크포인트 경로")
    p.add_argument("--td3",   required=True, help="TD3 체크포인트 경로")
    p.add_argument("--scale", type=float, default=0.2, help="무작위 외란 크기")
    p.add_argument("--episodes", type=int, default=500, help="평가 에피소드 수")
    p.add_argument("--episode_len", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
