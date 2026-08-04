"""
Phase 2 최종 평가 매트릭스: 정책 × 공격 전수 평가 (Phase2_평가설계_근거.md Section 3).

■ 매트릭스 구조
    정책 축 (--policy 로 임의 개수):
        (a) obs / (b) true / (c) both  — critic ablation (RDDPGAsym 계열)
        plain TD3 / DR-TD3             — 비강건/DR baseline (TD3 계열)
        체크포인트 종류·critic_mode는 파일에서 자동 감지.
    공격 축:
        clean  : μ=0 (기만 없음 — 기본기 확인)
        random : RandomSpoofer (무작위 걷기 — 평균적/범용 강건성)
        drift  : SlowDriftSpoofer (느린 드리프트 — aliasing 최대 조건)
        br     : Best-Response 학습 공격자 (--br 로 정책별 지정 — worst-case 근사)
    지표: 스텝당 추종비용 c_user (생존 보정) / 종료시점 tracking bias / 추락률.

■ 공정성 규약
    - 같은 seed → clean/random/drift는 모든 정책이 같은 기만 시퀀스 분포를 겪는다.
    - br 공격자는 "그 정책만 공격하도록 새로 학습"된 것을 정책별로 지정
      (자기 공동학습 적대자 재사용 금지 — co-adaptation 편향).

사용 예:
    python eval/evaluation_matrix.py --episodes 200 \
        --policy both=logs/phase2_both/checkpoints/rddpg_asym_final.pt \
        --policy true=logs/phase2_true/checkpoints/rddpg_asym_final.pt \
        --policy obs=logs/phase2_obs/checkpoints/rddpg_asym_final.pt \
        --policy td3=logs/phase2_td3_none/checkpoints/td3_final.pt \
        --policy dr=logs/phase2_td3_random/checkpoints/td3_final.pt \
        --br both=logs/br_both/checkpoints/br_final.pt \
        --br true=logs/br_true/checkpoints/br_final.pt \
        ...
    (--br 미지정 정책은 br 열이 빈 칸으로 남는다)
"""

import argparse
import csv
import os
import sys
import numpy as np
import torch

# eval/ 는 패키지보다 한 단계 더 깊으므로 dirname 세 번으로 패키지 부모를 추가.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import (JammingDroneEnv, RandomSpoofer, SlowDriftSpoofer)
from robust_uav_rl.algos import RDDPGAsym, TD3


# ------------------------------------------------------------------ #
# 정책/공격자 로딩
# ------------------------------------------------------------------ #

def load_policy(ckpt_path: str, env):
    """
    체크포인트 종류를 자동 감지해 "피조 관측 õ → 행동 u" 콜백을 만든다.

    - "user_actor" 키 → RDDPGAsym 계열 (critic_mode도 자동 감지해 복원)
    - "actor" 키      → TD3 계열
    반환: (act(obs)->u 콜백, 종류 설명 문자열)
    """
    dim = env.observation_space.shape[0]
    adv_max = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z],
                       dtype=np.float32)
    ckpt = torch.load(ckpt_path, map_location="cpu")

    if "user_actor" in ckpt:
        mode = RDDPGAsym.ckpt_critic_mode(ckpt)
        agent = RDDPGAsym(state_dim=dim, obs_dim=dim, user_dim=4, adv_dim=3,
                          adv_max_action=adv_max, critic_mode=mode, device="cpu")
        agent.load(ckpt_path)
        return (lambda o: agent.select_user_action(o, add_noise=False),
                f"RDDPGAsym({mode})")
    elif "actor" in ckpt:
        agent = TD3(state_dim=dim, action_dim=4, max_action=1.0, device="cpu")
        agent.load(ckpt_path)
        return (lambda o: agent.select_action(o, add_noise=False), "TD3")
    raise KeyError(f"'{ckpt_path}'에서 정책 키를 찾지 못함 (user_actor/actor)")


def load_br_attacker(ckpt_path: str, env):
    """BR 공격자 로드 → "진짜 상태 x → 왜곡 μ" 콜백 (결정론)."""
    dim = env.observation_space.shape[0]
    adv_max = np.array([env._mu_max_xy, env._mu_max_xy, env._mu_max_z],
                       dtype=np.float32)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    mode = RDDPGAsym.ckpt_critic_mode(ckpt)
    agent = RDDPGAsym(state_dim=dim, obs_dim=dim, user_dim=4, adv_dim=3,
                      adv_max_action=adv_max, critic_mode=mode,
                      freeze_user=True, device="cpu")
    agent.load(ckpt_path)
    return lambda x: agent.select_adv_action(x, add_noise=False)


# ------------------------------------------------------------------ #
# 롤아웃
# ------------------------------------------------------------------ #

def rollout_cell(env, act_fn, attack_kind, n_episodes, seed, br_fn=None,
                 drift_rate=0.1):
    """
    매트릭스 한 칸: (정책, 공격) 조합으로 n_episodes 롤아웃.

    attack_kind: "clean" | "random" | "drift" | "br"
    drift_rate: SlowDriftSpoofer의 드리프트 속도[m/s]. 기본 0.1은 매우 약한
      공격(평균 ‖μ‖≈0.375, 사실상 clean과 유사)이라 aliasing 저격이 약하다.
      RandomSpoofer와 세기를 맞추려면 1.0(평균 ‖μ‖≈0.56) 사용 — 이때 drift와
      random의 차이는 "방향 고정 단조 누적 vs 무작위 방향"만 남아 시간 구조
      효과를 분리할 수 있다.
    반환 dict: step_cost / bias / crash (평균), step_cost_std
    """
    rng = np.random.RandomState(seed)
    ctrl_freq = int(env.CTRL_FREQ)
    spoofer = {"random": RandomSpoofer(ctrl_freq=ctrl_freq, rng=rng),
               "drift":  SlowDriftSpoofer(ctrl_freq=ctrl_freq, rng=rng,
                                          drift_rate=drift_rate),
               }.get(attack_kind)

    step_costs, biases, crashes = [], [], 0
    for ep_i in range(n_episodes):
        # ★ 에피소드마다 결정론적 seed → 모든 정책·모든 공격이 "같은 과제 시퀀스"
        #   (같은 목표 위치 순서)를 겪는 짝지은 비교(paired comparison)가 된다.
        #   seed를 주지 않으면 env.np_random이 생성 시점 OS 엔트로피에서 출발해
        #   계속 흘러가므로, 환경을 공유하는 정책들이 서로 다른 과제를 풀게 되고
        #   비교에 불필요한 분산이 섞인다(재현도 불가능).
        state, obs, _ = env.reset(seed=seed * 100_000 + ep_i)
        if spoofer is not None:
            spoofer.reset()
        tc, n = 0.0, 0
        term = trunc = False
        info = {}
        while not (term or trunc):
            u = act_fn(obs)   # 정책은 항상 피조 관측 õ만 (배포 조건)
            if attack_kind == "clean":
                mu = np.zeros(3, dtype=np.float32)
            elif attack_kind == "br":
                mu = br_fn(state)     # BR 공격자는 god-view x 사용
            else:
                mu = spoofer.step()
            state, obs, _, term, trunc, info = env.step(u, mu)
            tc += env._last_c_user
            n  += 1
        step_costs.append(tc / n)
        biases.append(float(np.linalg.norm(info["pos_error"])))
        if term:
            crashes += 1
    return {
        "step_cost":     float(np.mean(step_costs)),
        "step_cost_std": float(np.std(step_costs)),
        "bias":          float(np.mean(biases)),
        "crash":         crashes / n_episodes,
    }


# ------------------------------------------------------------------ #

def parse_kv(items):
    """["name=path", ...] → {name: path} (형식 오류는 즉시 에러)."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"'{it}' — name=path 형식이어야 함")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def main(args):
    policies = parse_kv(args.policy)
    brs      = parse_kv(args.br)
    unknown  = set(brs) - set(policies)
    if unknown:
        raise ValueError(f"--br의 정책 이름이 --policy에 없음: {unknown}")

    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=not args.fixed_target)

    attacks = ["clean", "random", "drift"]  # br은 지정된 정책만
    results = {}   # results[정책][공격] = 지표 dict

    for name, path in policies.items():
        act_fn, kind = load_policy(path, env)
        print(f"\n===== 정책 {name} ({kind}) =====")
        results[name] = {}
        for atk in attacks + (["br"] if name in brs else []):
            br_fn = load_br_attacker(brs[name], env) if atk == "br" else None
            cell = rollout_cell(env, act_fn, atk, args.episodes, args.seed,
                                br_fn=br_fn, drift_rate=args.drift_rate)
            results[name][atk] = cell
            print(f"  {atk:>6}: 스텝당cost={cell['step_cost']:7.2f}"
                  f"±{cell['step_cost_std']:6.2f}  bias={cell['bias']:5.3f}m  "
                  f"crash={cell['crash']*100:5.1f}%")
    env.close()

    # ---- 요약 표 출력 ----
    print("\n" + "=" * 100)
    print(f"{'정책':<8}" + "".join(f"│ {a:^27}" for a in attacks + ["br"]))
    print(f"{'':<8}" + "│ 스텝당cost / bias / crash%  " * (len(attacks) + 1))
    print("-" * 100)
    for name in policies:
        row = f"{name:<8}"
        for atk in attacks + ["br"]:
            c = results[name].get(atk)
            row += ("│ " + (f"{c['step_cost']:7.2f} / {c['bias']:5.3f} / "
                            f"{c['crash']*100:5.1f} " if c else " " * 27))
        print(row)
    print("=" * 100)

    # ---- CSV 저장 (논문 표/그림 재료) ----
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "attack", "step_cost", "step_cost_std",
                    "bias", "crash", "episodes", "seed"])
        for name in policies:
            for atk, c in results[name].items():
                w.writerow([name, atk, c["step_cost"], c["step_cost_std"],
                            c["bias"], c["crash"], args.episodes, args.seed])
    print(f"[matrix] CSV 저장 → {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", action="append", required=True,
                   help="name=ckpt 형식, 반복 지정 (종류 자동 감지)")
    p.add_argument("--br",     action="append", default=None,
                   help="name=ckpt 형식 — 해당 정책 전용 BR 공격자 (반복 지정)")
    p.add_argument("--episodes",    type=int,   default=200)
    p.add_argument("--episode_len", type=float, default=8.0)
    p.add_argument("--seed",        type=int,   default=0)
    p.add_argument("--zeta",        type=float, default=None,
                   help="추락 페널티 ζ (미지정=환경 기본 10000). ★Phase 2 모델은 1000★")
    p.add_argument("--drift_rate",  type=float, default=0.1,
                   help="SlowDriftSpoofer 드리프트 속도[m/s]. 0.1(약함, 기본)/"
                        "1.0(random과 세기 동일)로 세기 통제 후 시간구조 효과 분리")
    p.add_argument("--fixed_target", action="store_true")
    p.add_argument("--out", default="eval_results/phase2_matrix.csv",
                   help="결과 CSV 경로")
    main(p.parse_args())
