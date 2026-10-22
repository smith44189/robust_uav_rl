# -*- coding: utf-8 -*-
"""환경 회귀 검사 — 편집 전후로 물리·센서 경로가 비트 단위로 같은지 확인한다.

■ 왜 이 도구가 저장소 안에 있어야 하는가
    이 프로젝트에서 반복된 실패 유형은 "에러 없이 조용히 다른 실험이 되는 것"이다.
    환경을 건드리는 모든 편집 뒤에 이 값을 대조해 왔다.  그런데 도구 자체가
    임시 폴더에만 있으면 다른 기계로 옮길 수도, 이력에 남길 수도 없다.

■ 기준값 (2026-09-08 확인, CPU/GPU 무관 — 평가 경로는 원래 CPU 다)
        센서 OFF  cost = 91490.355880324   muhat = 0.000000000
        센서 ON   cost = 130641.679391952  muhat = 6019.614164099

■ 무엇을 보증하고 무엇을 보증하지 않는가
    보증한다   : 같은 기계 안에서 환경(물리 + 센서 + 추정기) 이 비트 단위로 동일
    보증 안 한다: 플랫폼 간 동일성.  Ubuntu vs Windows 는 쿼드로터 동역학의
                 카오스성 때문에 에피소드 단위로 최대 3% 어긋난다
                 (SETUP_Windows.md §4 검증 2).  집계는 일치한다.
                 → 논문 표는 한 플랫폼에서 일괄 재생성할 것.
    보증 안 한다: 학습의 재현성.  학습은 같은 기계·같은 seed·같은 스레드 수로
                 두 번 돌려도 갈라진다 (torch CPU 부동소수 연산의 비결정성이
                 카오스 동역학을 통해 증폭.  2026-09-08 실측: ep=10 완전 일치 →
                 ep=20 6번째 자리 → ep=50 궤적 발산).

■ 사용
    python tools/regression.py
    python tools/regression.py --ckpt <다른 정책> --episodes 5
"""
import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = os.path.dirname(_HERE)          # .../robust_uav_rl/robust_uav_rl
_ROOT = os.path.dirname(_PKG)          # .../robust_uav_rl
sys.path.insert(0, _ROOT)

from robust_uav_rl.envs import JammingDroneEnv                    # noqa: E402
from robust_uav_rl.eval.evaluation_matrix import load_policy      # noqa: E402

# 기준 과제 — 어느 값도 바꾸지 말 것 (바꾸면 기준값이 무의미해진다)
BASE = dict(mu_max_xy=1.0, mu_max_z=0.3, zeta=28000.0, target_xy_range=6.0,
            target_z_range=(1.0, 3.0), fail_radius=14.0,
            adv_action_mode="velocity", eta=2.0)
SENSOR = dict(sensor_noise_p=1.0, sensor_noise_v=0.05, imu_noise=0.02,
              imu_bias_sd=0.02, baro_noise=0.2, spoof_velocity=True,
              estimator="kf", estimator_box=True)
EXPECT = {"OFF": (91490.355880324, 0.000000000),
          "ON":  (130641.679391952, 6019.614164099)}
DEFAULT_CKPT = os.path.join(_PKG, "logs", "long5_druni_s4",
                            "checkpoints", "selected.pt")


def _stack_minus_muhat(o, mu_hat, d):
    """센서 모드에서 정책이 보는 관측 — 프레임마다 위치에서 μ̂ 를 뺀다."""
    frames = [o[d * i:d * i + 13].copy() for i in range(4)]
    for f in frames:
        f[0:3] -= mu_hat
    return np.concatenate(frames).astype(np.float32)


# 상자 제거 + rhofree 경로 회귀 (2026-09-08 추가) ────────────────────────── #
#  ★왜 따로 필요한가
#      위 검사는 estimator="kf" + 상자 + σ_b=0.02 경로만 지난다.  상자를 제거한
#      rhofree 경로(방안 B)에는 회귀 검사가 아예 없었다 — 그 경로를 편집하면
#      조용히 다른 실험이 되는데 아무도 눈치채지 못한다.
#  ★정책을 쓰지 않는다
#      고정 시드 난수 행동열을 쓴다.  드론은 곧 추락하지만 센서·추정기 경로는
#      그대로 실행되고, 체크포인트 파일에 의존하지 않아 어느 기계로도 옮겨진다.
RHOFREE = dict(sensor_noise_p=1.0, sensor_noise_v=0.05, imu_noise=0.02,
               imu_bias_sd=0.002, baro_noise=0.2, spoof_velocity=0.5,
               estimator="rhofree", kf_q_mudot=1e-4, q_nu_ddot=1e-4,
               estimator_box=False)
# 기준값 (2026-09-08 생성, 2회 실행 동일 확인, 4에피소드 2228스텝)
RHOFREE_EXPECT = (1448609.985934315, 9446.016322270)


def rhofree_check(episodes=4, seed0=555, emit=False):
    env = JammingDroneEnv(target_pos=np.array([0, 0, 1.], dtype=np.float32),
                          gui=False, episode_len_sec=20.0, randomize_target=True,
                          mu_clip=False, **dict(BASE, **RHOFREE))
    rng = np.random.RandomState(seed0)
    d = np.array([1., 1., 0.3]); d /= np.linalg.norm(d)
    # ★호버 근방 행동을 쓴다 — 균등 난수 RPM 은 1.2초 만에 추락해 추정기가
    #   수렴할 시간이 없다(실측 36스텝).  rpm = (a+1)/2·MAX_RPM 이므로
    #   호버 행동은 2·HOVER_RPM/MAX_RPM − 1 이다.  거기에 작은 결정론적
    #   섭동을 더해 자세가 변하게 만든다(자세 변화가 body-frame 드리프트를
    #   깨우므로 추정기 경로를 온전히 지난다).
    a_hover = float(2.0 * env.HOVER_RPM / env.MAX_RPM - 1.0)
    tot, muhat, steps = 0.0, 0.0, 0
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        k = 0
        while True:
            u = (a_hover + rng.uniform(-0.03, 0.03, 4)).astype(np.float32)
            sign = 1.0 if (k * (1.0 / 30.0)) % 10 < 5 else -1.0
            _, _, _, term, trunc, _ = env.step(u, (d * sign).astype(np.float32))
            tot += env._last_c_track
            muhat += float(np.abs(env._mu_hat).sum())
            k += 1; steps += 1
            if term or trunc:
                break
    env.close()
    if emit:
        print("RHOFREE_EXPECT = (%.9f, %.9f)   # steps=%d" % (tot, muhat, steps))
        return 0
    if RHOFREE_EXPECT is None:
        print("---- rhofree  cost=%.9f  muhat=%.9f   (기준값 미설정)" % (tot, muhat))
        return 0
    ec, em = RHOFREE_EXPECT
    ok = abs(tot - ec) < 1e-6 and abs(muhat - em) < 1e-6
    print("%s rhofree  cost=%.9f  muhat=%.9f   기준 %.9f / %.9f"
          % ("OK  " if ok else "DIFF", tot, muhat, ec, em))
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--emit", action="store_true",
                   help="rhofree 기준값을 생성해 출력한다 (최초 1회)")
    p.add_argument("--ckpt", default=DEFAULT_CKPT,
                   help="정책 체크포인트 (기준값은 long5_druni_s4/selected.pt)")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed0", type=int, default=777)
    a = p.parse_args()

    if a.emit:
        return rhofree_check(emit=True)

    if not os.path.exists(a.ckpt):
        print("체크포인트가 없다: %s" % a.ckpt)
        print("→ 기준값을 재현하려면 이 파일이 필요하다 (2.6 MB). 함께 옮길 것.")
        return 2

    e0 = JammingDroneEnv(target_pos=np.array([0, 0, 1.], dtype=np.float32),
                         gui=False, episode_len_sec=20.0,
                         randomize_target=True, **BASE)
    act, _ = load_policy(a.ckpt, e0)
    e0.close()

    direction = np.array([-1., -1., 0.3])
    direction /= np.linalg.norm(direction)

    rc = 0
    for tag, kw, sensor_on in [("OFF", BASE, False),
                               ("ON", dict(BASE, **SENSOR), True)]:
        env = JammingDroneEnv(target_pos=np.array([0, 0, 1.], dtype=np.float32),
                              gui=False, episode_len_sec=20.0,
                              randomize_target=True, **kw)
        d = env.observation_space.shape[0] // 4
        total, muhat_sum = 0.0, 0.0
        for ep in range(a.episodes):
            _, obs, _ = env.reset(seed=a.seed0 + ep)
            k = 0
            while True:
                # 10초 주기로 방향을 뒤집는 결정론적 기만 (재현성을 위해 고정)
                sign = 1.0 if (k * (1.0 / 30.0)) % 20 < 10 else -1.0
                mu_dot = (direction * sign).astype(np.float32)
                a_in = (_stack_minus_muhat(obs, env._mu_hat, d) if sensor_on
                        else obs)
                _, obs, _, term, trunc, _ = env.step(act(a_in), mu_dot)
                total += env._last_c_track
                muhat_sum += float(np.abs(env._mu_hat).sum())
                k += 1
                if term or trunc:
                    break
        env.close()
        exp_c, exp_m = EXPECT[tag]
        ok = (abs(total - exp_c) < 1e-6 and abs(muhat_sum - exp_m) < 1e-6
              and a.episodes == 5 and a.seed0 == 777
              and os.path.abspath(a.ckpt) == os.path.abspath(DEFAULT_CKPT))
        mark = "OK  " if ok else ("DIFF" if a.episodes == 5 else "----")
        print("%s 센서 %-3s cost=%.9f  muhat=%.9f   기준 %.9f / %.9f"
              % (mark, tag, total, muhat_sum, exp_c, exp_m))
        if not ok and a.episodes == 5 and a.seed0 == 777 \
                and os.path.abspath(a.ckpt) == os.path.abspath(DEFAULT_CKPT):
            rc = 1
    rc = max(rc, rhofree_check())
    print("\n%s" % ("★회귀 통과 — 환경이 비트 단위로 동일하다★" if rc == 0
                    else "☠ 회귀 실패 — 환경이 바뀌었다. 편집을 되돌리고 원인을 찾을 것"))
    return rc


if __name__ == "__main__":
    sys.exit(main())
