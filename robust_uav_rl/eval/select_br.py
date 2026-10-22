"""
BR(Best-Response) 공격자 체크포인트 선택 — "최강 공격"을 고르는 단계.

■ 왜 필요한가
    BR 프로토콜(Phase2_평가설계_근거.md Section 1.4)은 학습된 BR이 진짜 sup의
    "근사"이므로 **최강 공격 결과를 worst-case로 보고**하도록 요구한다.
    그런데 학습 중 BR은 단조 증가하지 않는다 — 영합게임 학습 특유의 진동이 있고,
    train_best_response.py의 주기적 평가는 5에피소드짜리라 잡음이 매우 크다.
    (실측: A′ 피해자에 대해 ep1300에서 "추락 40%"였다가 ep1500에서 "0%" — 이는
     공격이 약해진 게 아니라 5에피소드 표본에 추락이 우연히 2번 들어간 것.)
    따라서 최종 체크포인트만 쓰거나 5에피소드 봉우리로 고르면 둘 다 틀린다.

■ 하는 일
    피해자 1명 × BR 체크포인트 여러 개를 **같은 seed·같은 에피소드 수**로 재평가해
    피해자 손상이 가장 큰 체크포인트를 고른다.

■ 공정성
    - 모든 BR 체크포인트를 같은 seed로 평가 → 목표 무작위화 시퀀스가 동일.
    - 비교하는 피해자들에게 같은 BR 예산(--episodes, 후보 개수)을 준다.
    - ζ는 피해자가 학습된 값과 반드시 일치시킨다.

■ 선택 기준 (--criterion)
    "step_cost" (기본): 스텝당 추종비용 c_user 최대 — 매트릭스의 주 지표와 일치.
    "crash"          : 추락률 최대 — 안전 관점의 worst-case를 보고할 때.
    두 기준이 다른 체크포인트를 가리키면 그 사실 자체가 보고 대상이다
    (공격 양상이 "밀어내기" vs "추락 유도"로 갈린다는 뜻).

사용 예:
    python eval/select_br.py --victim logs/z10k_Ap_single_mse/checkpoints/selected.pt \
        --br_dir logs/br_z10k_Ap_single_mse/checkpoints --zeta 10000 --episodes 40
"""

import argparse
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import (load_policy, load_br_attacker,
                                                  rollout_cell)
from robust_uav_rl.train_phase2 import (add_env_sensor_args,  # noqa: E402
                                        env_sensor_kwargs)


def br_candidates(br_dir: str):
    """
    br_dir 안의 BR 체크포인트를 학습 진행 순으로 정렬해 반환.

    두 가지 저장 규약을 모두 인식한다:
      br_s<N>k.pt  — 스텝 기준 (현행). 에피소드 기준이면 붕괴가 길었던 런일수록
                     후보가 많아져 모델 선택이 불공평해지므로 이쪽으로 전환했다.
      br_ep<N>.pt  — 에피소드 기준 (구버전 로그 호환용).
    br_final.pt는 마지막 체크포인트와 내용이 같으므로(train_best_response.py가
    루프 종료 직후 둘 다 저장) 중복 평가를 피하려 제외한다.
    """
    out = []
    for p in glob.glob(os.path.join(br_dir, "br_s*k.pt")):
        m = re.search(r"br_s(\d+)k\.pt$", os.path.basename(p))
        if m:
            out.append((int(m.group(1)) * 1000, p))
    for p in glob.glob(os.path.join(br_dir, "br_ep*.pt")):
        m = re.search(r"br_ep(\d+)\.pt$", os.path.basename(p))
        if m:
            out.append((int(m.group(1)), p))
    if not out:                                   # ep 체크포인트가 없으면 final 사용
        fin = os.path.join(br_dir, "br_final.pt")
        if os.path.exists(fin):
            out.append((-1, fin))
    return sorted(out)


def main(args):
    target = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    env = JammingDroneEnv(target_pos=target, gui=False,
          # ★환경 센서·상자 인자는 학습과 같은 단일 출처에서 온다.
          #   없으면 52차원 기본 환경이 만들어져 68차원 정책과 맞지 않는다.
          **env_sensor_kwargs(args),
                          episode_len_sec=args.episode_len, zeta=args.zeta,
                          randomize_target=not args.fixed_target,
                          # ★피해자·공격자가 학습된 상자와 일치해야 한다.
                          mu_max_xy=args.mu_max_xy, mu_max_z=args.mu_max_z)

    act_fn, kind = load_policy(args.victim, env)
    cands = br_candidates(args.br_dir)
    if not cands:
        raise FileNotFoundError(f"{args.br_dir} 에 BR 체크포인트가 없음")

    print(f"피해자: {args.victim}  ({kind})")
    print(f"BR 후보 {len(cands)}개, 각 {args.episodes}에피소드, seed={args.seed}, "
          f"ζ={args.zeta}\n")

    rows = []
    for ep, path in cands:
        br_fn = load_br_attacker(path, env)
        # 모든 후보에 같은 seed → 동일한 목표/초기조건 시퀀스에서 공격력만 비교.
        c = rollout_cell(env, act_fn, "br", args.episodes, args.seed, br_fn=br_fn)
        rows.append((ep, path, c))
        tag = "final" if ep < 0 else (f"{ep//1000}k스텝" if ep >= 1000
                                      else f"ep{ep}")
        print(f"  BR {tag:>8}: 피해자 스텝당cost={c['step_cost']:8.2f}"
              f"±{c['step_cost_std']:7.2f}  bias={c['bias']:5.3f}m  "
              f"crash={c['crash']*100:5.1f}%")
    env.close()

    key = (lambda r: r[2]["step_cost"]) if args.criterion == "step_cost" \
        else (lambda r: r[2]["crash"])
    best = max(rows, key=key)
    # 두 기준이 갈리는지 확인 — 갈리면 공격 양상이 다르다는 신호이므로 알린다.
    alt_key = (lambda r: r[2]["crash"]) if args.criterion == "step_cost" \
        else (lambda r: r[2]["step_cost"])
    alt = max(rows, key=alt_key)

    print(f"\n★ 최강 BR ({args.criterion} 기준): {best[1]}")
    print(f"   스텝당cost={best[2]['step_cost']:.2f}  "
          f"crash={best[2]['crash']*100:.1f}%")
    # 동점(alt_key가 같음)이면 max가 앞의 것을 고른 것일 뿐이므로 경고하지 않는다.
    if alt[1] != best[1] and alt_key(alt) > alt_key(best):
        print(f"   ⚠ 다른 기준으로는 {alt[1]} 이 최강 "
              f"(스텝당cost={alt[2]['step_cost']:.2f}, "
              f"crash={alt[2]['crash']*100:.1f}%) — 공격 양상이 갈린다.")

    if args.link:
        # 최강 BR을 고정 이름으로 심볼릭 링크 → 매트릭스 명령을 단순화.
        dst = os.path.join(args.br_dir, "br_selected.pt")
        if os.path.islink(dst) or os.path.exists(dst):
            os.remove(dst)
        os.symlink(os.path.basename(best[1]), dst)
        print(f"   링크 생성: {dst} → {os.path.basename(best[1])}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--victim",  required=True, help="공격 대상 피해자 체크포인트")
    p.add_argument("--br_dir",  required=True,
                   help="BR 체크포인트 폴더 (logs/<run>/checkpoints)")
    p.add_argument("--episodes",    type=int,   default=40,
                   help="후보당 평가 에피소드 (학습 중 5에피소드 평가는 잡음이 큼)")
    p.add_argument("--episode_len", type=float, default=8.0)
    p.add_argument("--seed",        type=int,   default=0)
    p.add_argument("--mu_max_xy",   type=float, default=None,
                   help="수평 기만 한계 [m] — ★학습 때와 일치")
    p.add_argument("--mu_max_z",    type=float, default=None,
                   help="수직 기만 한계 [m] — ★학습 때와 일치")
    p.add_argument("--zeta",        type=float, default=None,
                   help="★피해자가 학습된 ζ와 반드시 일치")
    p.add_argument("--fixed_target", action="store_true")
    p.add_argument("--criterion", default="step_cost", choices=["step_cost", "crash"])
    p.add_argument("--link", action="store_true",
                   help="최강 BR을 br_selected.pt로 심볼릭 링크")
    add_env_sensor_args(p)
    main(p.parse_args())
