"""
평가 출력의 메타데이터 머리말 — 표를 읽을 때 필요한 정보를 자동으로 찍는다.

■ 왜 필요한가 (2026-08-20)
    숫자만 보고하다 실제로 두 번 틀렸다:
      · `mu_profile` 결과를 "s1의 공동학습 적대자"로 적었으나, 실제로는
        --victim에 s3만 주고 --br에 둘을 준 **교차 쌍**이었다 (s1 적대자 vs s3 피해자).
      · `selected.pt`가 재선택으로 교체되어, 같은 이름이 다른 체크포인트를
        가리키는 상태에서 두 측정을 비교했다 (s3: 1850k vs final).
    두 오류 모두 "어느 정책·어느 체크포인트·어느 공격·어느 표본"이 출력에
    없었기 때문이다. 그래서 모든 평가 스크립트가 다음 다섯 줄을 강제로 찍는다:

        ■ 측정: eval/adv_J.py
          피해자   dr_rddpg_s3 @ it=2,000,258 (selected.pt)
          공격자   dr_rddpg_s3 @ it=2,000,258 (공동학습 쌍)
          표본     40 에피소드 × seed 블록 9
          환경     ζ=1000, η=2, 20초, 배리어 없음

    ★특히 `it=`가 중요하다★ — selected.pt는 선택 기준이 바뀌면 다른 파일을
    가리키므로, 파일명만으로는 어느 시점의 정책인지 알 수 없다.
"""

import os

import torch


def ckpt_it(path):
    """체크포인트에 기록된 학습 스텝 수(total_it). 못 읽으면 None."""
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if not isinstance(ck, dict):
        return None
    for k in ("total_it", "_total_it", "it"):
        if k in ck:
            try:
                return int(ck[k])
            except (TypeError, ValueError):
                return None
    return None


def ckpt_label(path, note=None):
    """
    '런이름 @ it=2,000,258 (selected.pt)' 형태의 라벨.

    경로 규약: logs/<런이름>/checkpoints/<파일>.pt
    note를 주면 뒤에 괄호로 덧붙인다 (예: "공동학습 쌍", "교차 쌍").
    """
    p = os.path.abspath(path)
    parts = p.split(os.sep)
    run = parts[-3] if len(parts) >= 3 else "?"
    it = ckpt_it(path)
    s = f"{run} @ " + (f"it={it:,}" if it is not None else "it=?")
    s += f" ({os.path.basename(p)})"
    if note:
        s += f"  — {note}"
    return s


def env_desc(env, eta=None, gamma=None, extra=None):
    """평가에 쓴 환경 조건 한 줄. 배리어가 켜져 있으면 반드시 드러낸다."""
    bits = [f"ζ={env._zeta:g}"]
    bits.append(f"η={eta:g}(사후)" if eta is not None else f"η={env._eta:g}(환경)")
    bits.append(f"{env.EPISODE_LEN_SEC:g}초")
    bits.append(f"박스[±{env._mu_max_xy:g},±{env._mu_max_xy:g},±{env._mu_max_z:g}]"
                f" rate={env._pull_rate:g}")
    bar = getattr(env, "_mu_barrier", 0.0)
    bits.append(f"★배리어 η_b={bar:g}" if bar else "배리어 없음")
    if gamma is not None:
        bits.append(f"γ={gamma:g}")
    if extra:
        bits.append(extra)
    return ", ".join(bits)


def print_header(tool, rows):
    """
    ■ 머리말 출력. rows는 (라벨, 값) 튜플 목록.
    라벨 폭을 자동으로 맞춘다 (한글은 2칸으로 계산).
    """
    def w(s):   # 표시 폭 (한글/기호를 2칸으로)
        return sum(2 if ord(c) > 0x2000 else 1 for c in str(s))
    pad = max((w(k) for k, _ in rows), default=0)
    print(f"■ 측정: {tool}")
    for k, v in rows:
        print(f"  {k}{' ' * (pad - w(k) + 2)}{v}")
    print()
