"""
drift 강도 스윕 — "drift에서 (c)>(b)"라는 예상이 왜 빗나갔는지 규명.

가설: 기본 drift_rate=0.1 m/s는 너무 약해(평균 ‖μ‖≈0.375, clean과 유사) aliasing을
저격하지 못하고, 결과가 "평시 보수성 순위"를 베낀다. 세기를 올리면(→random과 동급)
누적 기만이 커져 state-only critic (b)의 aliasing 취약점이 drift에서도 드러나야 한다.

이 스크립트는 5개 정책을 여러 drift_rate·seed로 drift 공격만 평가한다 (BR 불필요).
사용: python eval/drift_strength_probe.py --episodes 200 --rates 0.1 0.3 0.5 1.0 --seeds 0 1 2
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy, rollout_cell

POLICIES = {
    "both": "logs/phase2_both_slowadv/checkpoints/selected.pt",
    "true": "logs/phase2_true/checkpoints/selected.pt",
    "obs":  "logs/phase2_obs/checkpoints/selected.pt",
    "td3":  "logs/phase2_td3_none/checkpoints/selected.pt",
    "dr":   "logs/phase2_td3_random/checkpoints/selected.pt",
}


def main(args):
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
                          episode_len_sec=args.episode_len,
                          randomize_target=not args.fixed_target)
    acts = {n: load_policy(p, env)[0] for n, p in POLICIES.items()}

    print(f"\ndrift 강도 스윕 — 스텝당 추종비용 (평균±SEM, {args.episodes}ep × "
          f"{len(args.seeds)}seed)\n")
    header = "정책   " + "".join(f"│ drift={r:<4}    " for r in args.rates)
    print(header); print("-" * len(header))
    for name, act in acts.items():
        row = f"{name:<6}"
        for rate in args.rates:
            # 여러 seed의 에피소드별 step_cost를 모아 평균±SEM.
            costs = []
            for sd in args.seeds:
                c = rollout_cell(env, act, "drift", args.episodes, sd,
                                 drift_rate=rate)
                costs.append(c["step_cost"])
            m = np.mean(costs); sem = np.std(costs)/np.sqrt(len(costs)) if len(costs)>1 else 0
            row += f"│ {m:6.2f}±{sem:4.2f} "
        print(row)
    env.close()
    print("\n해석 포인트: drift_rate가 커질수록 (b) true가 (c) both보다 나빠지는(cost↑) "
          "역전이 나타나면 aliasing 가설 지지. 안 나타나면 drift는 aliasing 저격에 "
          "부적합하고 BR만이 유효한 저격 공격.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--episode_len", type=float, default=8.0)
    p.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.3, 0.5, 1.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--fixed_target", action="store_true")
    main(p.parse_args())
