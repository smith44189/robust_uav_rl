"""
Phase 2 강건성 비교: (a) 대칭 critic vs (b) 비대칭 critic
(Phase2 수행계획서 Section 4의 3단 비교 중 (a)/(b) — (c) RNN은 추후 결정 사항).

두 정책 모두 "학습 중 한 번도 못 본" 무작위 기만 궤적(RandomSpoofer —
박스·pull-off rate 물리 제약을 지키는 무작위 걷기)에 노출시켜 비교한다.
같은 seed로 같은 기만 시퀀스를 겪게 해 공정성을 확보한다.

측정 지표 (수행계획서 Section 4 "측정 지표"):
    - track_cost   : 에피소드 추종 비용 c_user 합의 평균·표준편차
                     (−η²‖μ‖² 항 제외 — 무작위 기만에서 공정한 진짜 지표)
    - tracking bias: 에피소드 종료 시점 진짜 위치 오차 ‖e^p‖ [m].
                     "조용한 실패"(기만에 끌려가 비껴 호버링) 포착용 —
                     cost 평균만으로는 놓칠 수 있다.
    - 추락률       : term 종료 비율 (ζ=1000 페널티가 발동한 빈도의 대리)
    - 완주율       : 시간초과(trunc)까지 생존한 비율

기대 결과 (Phase 2 검증 기준 1):
    (b) 비대칭 critic이 (a) 대칭보다 unseen 기만 하에서 추종이 안정
    (track_cost 평균·tracking bias 모두 낮음).

사용 예:
    python eval/jamming_robustness.py \
        --asym logs/phase2_asym/checkpoints/rddpg_asym_final.pt \
        --sym  logs/phase2_sym/checkpoints/rddpg_asym_final.pt \
        --episodes 500
    ((a) 대조군 없이 (b)만 평가하려면 --sym 생략)
"""

import argparse
import os
import sys
import numpy as np

# eval/ 는 패키지보다 한 단계 더 깊으므로 dirname을 세 번 (…/robust_uav_rl/eval
# → …/robust_uav_rl → …/Minsuk) 적용해 패키지의 부모 폴더를 경로에 추가한다.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import JammingDroneEnv, RandomSpoofer
from robust_uav_rl.algos import RDDPGAsym


def rollout(env, agent, n_episodes, seed=0):
    """
    무작위 기만 하 롤아웃. agent의 select_user_action만 사용하므로
    (a)/(b) 어느 체크포인트든 동일 프로토콜로 평가한다.

    seed 고정 → 두 정책이 완전히 같은 기만 궤적 시퀀스를 겪는다.
    (RandomSpoofer는 드론 상태와 무관하게 궤적을 만들므로, 정책이 달라도
     스텝 수가 같은 한 같은 기만이 재현된다. 에피소드 길이가 달라질 수 있어
     기만 궤적이 완전히 동일하진 않지만, 통계적으로 동일 분포다.)

    ★ 스텝당 비용(step_cost)을 함께 집계하는 이유:
      일찍 추락한 정책은 에피소드가 짧아 "누적" 비용이 오히려 작게 나온다
      (예: 24스텝 만에 추락한 (a)의 누적 1282 < 240스텝 완주한 (b)의 1382 —
       스텝당으로는 53.9 vs 5.7로 10배 차이). 생존 시간이 크게 다른 정책 간
      누적 비용 비교는 무의미하므로, 판정은 스텝당 비용을 기준으로 한다.

    반환: (track_cost 배열, step_cost 배열, bias 배열, 생존스텝 배열,
           완주 횟수, 추락 횟수)
    """
    rng     = np.random.RandomState(seed)
    spoofer = RandomSpoofer(ctrl_freq=int(env.CTRL_FREQ), rng=rng)

    track_costs, step_costs, biases, steps = [], [], [], []
    completed, crashed = 0, 0
    for _ in range(n_episodes):
        _, obs, _ = env.reset()   # 진짜 x 스택은 배포 조건 평가에선 쓰지 않는다
        spoofer.reset()
        tc, n, term, trunc = 0.0, 0, False, False
        info = {}
        while not (term or trunc):
            # 사용자: 피조 관측 õ만 보고 결정론적 행동 (배포 조건과 동일).
            u  = agent.select_user_action(obs, add_noise=False)
            # 적대자 대신 물리 제약을 지키는 무작위 기만.
            mu = spoofer.step()
            _, obs, _, term, trunc, info = env.step(u, mu)
            tc += env._last_c_user   # 추종 비용만 누적 (η²‖μ‖² 제외)
            n  += 1
        track_costs.append(tc)
        step_costs.append(tc / n)   # 에피소드별 스텝당 평균 추종 비용
        steps.append(n)
        # 종료 시점 진짜 위치 오차 = tracking bias (조용한 실패의 직접 지표).
        biases.append(float(np.linalg.norm(info["pos_error"])))
        if term:
            crashed += 1
        else:
            completed += 1
    return (np.array(track_costs), np.array(step_costs), np.array(biases),
            np.array(steps), completed, crashed)


def load_agent(ckpt_path: str, asymmetric: bool, env) -> RDDPGAsym:
    """
    체크포인트에서 에이전트를 복원한다.

    asymmetric 플래그는 체크포인트 저장값과 일치해야 하며(불일치 시
    RDDPGAsym.load가 에러), 환경의 μ 물리 제약으로 축별 한계를 구성한다.
    """
    dim = env.observation_space.shape[0]   # 진짜 x/피조 õ 스택 공통 52
    adv_max = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z],
                       dtype=np.float32)
    agent = RDDPGAsym(state_dim=dim, obs_dim=dim, user_dim=4, adv_dim=3,
                      adv_max_action=adv_max, asymmetric=asymmetric)
    agent.load(ckpt_path)
    return agent


def main(args):
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
                          episode_len_sec=args.episode_len)

    # ---- (b) 비대칭 critic 로드 (필수) ----
    asym_agent = load_agent(args.asym, asymmetric=True, env=env)
    # ---- (a) 대칭 critic 로드 (선택 — 대조군) ----
    sym_agent = (load_agent(args.sym, asymmetric=False, env=env)
                 if args.sym else None)

    max_steps = int(args.episode_len * env.CTRL_FREQ)
    print(f"\n무작위 기만(RandomSpoofer, 박스 ±[{env._mu_max_xy}, "
          f"{env._mu_max_xy}, {env._mu_max_z}]m, rate {env._pull_rate}m/s), "
          f"{args.episodes} 에피소드, 최대 {max_steps} 스텝\n")

    # ---- 동일 프로토콜로 평가 (같은 seed → 같은 기만 분포) ----
    b_tc, b_pc, b_bias, b_steps, b_comp, b_crash = rollout(
        env, asym_agent, args.episodes, seed=args.seed)
    if sym_agent is not None:
        a_tc, a_pc, a_bias, a_steps, a_comp, a_crash = rollout(
            env, sym_agent, args.episodes, seed=args.seed)
    env.close()

    def line(name, tc, pc, bias, s, comp, crash):
        return (f"{name:<12} 스텝당cost 평균={pc.mean():6.2f} 표준편차={pc.std():6.2f} │ "
                f"bias={bias.mean():5.3f}m │ 생존={s.mean():6.1f} "
                f"완주율={comp/args.episodes*100:5.1f}% 추락률={crash/args.episodes*100:5.1f}% │ "
                f"누적cost={tc.mean():8.1f}(참고)")

    print("=" * 118)
    print(line("(b) 비대칭", b_tc, b_pc, b_bias, b_steps, b_comp, b_crash))
    if sym_agent is not None:
        print(line("(a) 대칭",   a_tc, a_pc, a_bias, a_steps, a_comp, a_crash))
    print("=" * 118)

    # ---- 판정 (Phase 2 검증 기준 1: 비대칭이 대칭보다 추종 안정) ----
    # 판정 축: ① 스텝당 추종 비용 (생존 시간 차이에 공정한 추종 성능),
    #          ② tracking bias (조용한 실패), ③ 추락률 (안전).
    # 누적 비용은 "일찍 추락할수록 작아지는" 역설이 있어 판정에서 제외 (참고만).
    if sym_agent is None:
        print("\n(a) 대칭 대조군 미지정 — (b) 단독 지표만 출력했습니다. "
              "검증 기준 1 판정에는 --sym 체크포인트가 필요합니다.")
        return

    better_step  = b_pc.mean()   < a_pc.mean()
    better_bias  = b_bias.mean() < a_bias.mean()
    better_crash = b_crash <= a_crash
    print(f"\n[판정 — Phase 2 검증 기준 1: 비대칭 critic의 우위]")
    print(f"  (b) 스텝당 추종cost 더 낮음: {better_step}  "
          f"((b) {b_pc.mean():.2f} vs (a) {a_pc.mean():.2f})")
    print(f"  (b) tracking bias 더 낮음: {better_bias}  "
          f"((b) {b_bias.mean():.3f}m vs (a) {a_bias.mean():.3f}m)")
    print(f"  (b) 추락률 더 낮음(동률포함): {better_crash}  "
          f"((b) {b_crash/args.episodes*100:.1f}% vs (a) {a_crash/args.episodes*100:.1f}%)")
    if better_step and better_bias and better_crash:
        print("\n✅ Phase 2 검증 기준 1 통과: 비대칭 critic이 unseen 기만에서 추종 안정.")
    elif better_bias and better_crash:
        print("\n△ 부분 통과: bias·추락률은 우위이나 스텝당 추종cost는 재검토 필요.")
    else:
        print("\n⚠️  검증 미통과: 비대칭 우위가 명확하지 않음. 추가 학습/η·clip 튜닝 필요.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--asym", required=True,
                   help="(b) 비대칭 critic 체크포인트 경로 (필수)")
    p.add_argument("--sym",  default=None,
                   help="(a) 대칭 critic 체크포인트 경로 (선택 — 대조군)")
    p.add_argument("--episodes", type=int, default=500, help="평가 에피소드 수")
    p.add_argument("--episode_len", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
