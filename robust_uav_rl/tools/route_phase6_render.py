# -*- coding: utf-8 -*-
"""다구간 항로 시연 영상 — Phase 6 Stage 5.

좌: 적대적 학습 정책 / 우: 무방어 기준선. 같은 항로·같은 기만·같은 시간축.
기울기(roll/pitch)는 실측값으로 애니메이션한다. 자전(yaw)은 실측이 프레임률보다 빨라
(무방어 7~9 회/초) 그릴 수 없어 HUD 에 숫자로 쓴다.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[2]

BG = "#0d1117"
PANEL = "#12181f"
INK = "#e6edf3"
INK2 = "#8b949e"
GRID = "#1f2937"
TRUE = "#2a78d6"      # 실제 위치
GHOST = "#e87ba4"     # 기만된 관측이 암시하는 위치
WP = "#eda100"        # 웨이포인트
OPC = "#1baf7a"       # 관측점 (주변 지형지물과 구분)
OK = "#1baf7a"
BAD = "#e34948"

plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "text.color": INK,
})

ATTACK_KO = {
    "clean": "무공격 — 정상 위치 관측",
    "delayed": "지연 기만 — 이륙 12초 후 위치 관측 오염 시작",
    "fixed_corner": "고정 방향 기만 — 상자 꼭짓점 방향 지속 오염",
    "fixed_horizontal": "수평 고정 기만 — 수평 한 방향 지속 오염",
}
POLICY_KO = {
    "yaw_druni_s1": "적대적 학습 + 구면균등 DR (자전벌점, seed 1)",
    "yaw_druni_s2": "적대적 학습 + 구면균등 DR (자전벌점, seed 2)",
    "rddpg30_s1": "적대적 학습 RDDPG+DR30 (seed 1)",
    "clean_sq_s1": "무방어 기준선 — 공격 없이만 학습 (seed 1)",
}


_course_cache: dict[int, object] = {}


def course_track(vel, dt, win_s=1.5, gate=0.25, slew_deg_s=90.0):
    """아이콘 기수로 쓸 진행 방향. **데이터가 아니라 그리기 선택이다.**

    순간 속도의 arctan2 는 기체가 거의 멈춘 구간에서 각도 정보가 없어 노이즈를
    증폭한다 — 실측상 프레임 간 90도 넘게 튀는 구간의 기체 이동량은 1.8~4.6 cm 였다.
    그래서 (1) 속도 벡터를 1.5초 이동평균한 뒤 각도를 취하고 (2) 남는 급반전만
    회전율 제한으로 눌러 이어 그린다. 위치·속도·자세 데이터 자체는 건드리지 않는다.
    """
    v = np.asarray(vel, float)[:, :2]
    w = max(1, int(round(win_s / dt)))
    k = np.ones(w) / w
    vs = np.column_stack([np.convolve(v[:, i], k, mode="same") for i in range(2)])
    sp = np.hypot(vs[:, 0], vs[:, 1])
    raw = np.arctan2(vs[:, 1], vs[:, 0])
    moving = sp > gate
    cur = float(raw[int(np.argmax(moving))]) if moving.any() else 0.0
    lim = np.radians(slew_deg_s) * dt
    out = np.empty(len(raw))
    for i in range(len(raw)):
        if moving[i]:
            dd = (raw[i] - cur + np.pi) % (2 * np.pi) - np.pi
            cur += float(np.clip(dd, -lim, lim))
        out[i] = cur
    return out


def course_for(run):
    key = id(run)
    if key not in _course_cache:
        _course_cache[key] = course_track(run["trajectory"]["vel"], float(run["dt"]))
    return _course_cache[key]


def rot(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr]])


_BX, _BY, _BZ = 0.48, 0.36, 0.54       # 포드 반지름 (앞뒤 / 좌우 / 위아래)
_HUB, _ROT_R, _STUB = 0.86, 0.31, 0.09
_LIGHT = np.array([-0.30, -0.70, 0.65]); _LIGHT = _LIGHT / np.linalg.norm(_LIGHT)
_HUB4 = np.array([[1, 1, 0], [1, -1, 0], [-1, -1, 0], [-1, 1, 0]]) / np.sqrt(2)
_FRONT = _HUB4[:, 0] > 0
_glyph_cache: dict = {}


def _pod(rx, ry, rz, nlon=12, nlat=5):
    """저면수 UV 타원체 — 면 (F,4,3) 과 바깥 법선 (F,3)."""
    lat = np.linspace(-np.pi / 2, np.pi / 2, nlat + 1)
    lon = np.linspace(0, 2 * np.pi, nlon, endpoint=False)

    def q(la, lo):
        return np.array([rx * np.cos(la) * np.cos(lo), ry * np.cos(la) * np.sin(lo),
                         rz * np.sin(la)])

    faces = []
    for i in range(nlat):
        for k in range(nlon):
            la0, la1 = lat[i], lat[i + 1]
            lo0, lo1 = lon[k], lon[(k + 1) % nlon]
            if i == 0:
                f = [q(la0, 0.0), q(la1, lo1), q(la1, lo0), q(la0, 0.0)]
            elif i == nlat - 1:
                f = [q(la0, lo0), q(la0, lo1), q(la1, 0.0), q(la1, 0.0)]
            else:
                f = [q(la0, lo0), q(la0, lo1), q(la1, lo1), q(la1, lo0)]
            faces.append(np.asarray(f))
    F = np.asarray(faces)
    n = F.mean(axis=1) / np.array([rx ** 2, ry ** 2, rz ** 2])
    return F, n / np.linalg.norm(n, axis=1, keepdims=True)


def _glyph_geom(arm):
    g = _glyph_cache.get(arm)
    if g is not None:
        return g
    F, N = _pod(arm * _BX, arm * _BY, arm * _BZ)
    hubs = _HUB4 * arm * _HUB + np.array([0.0, 0.0, arm * _STUB])
    t = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = np.column_stack([arm * _ROT_R * np.cos(t), arm * _ROT_R * np.sin(t), np.zeros(12)])
    rotors = np.asarray([ring + h for h in hubs])
    nan = np.full(3, np.nan)
    arms = np.vstack([np.vstack([[h[0] * 0.30, h[1] * 0.30, 0.0], h, nan]) for h in hubs])
    nose = np.array([[arm * _BX * 0.80, 0.0, arm * _BZ * 0.24],
                     [arm * (_BX + 0.22), 0.0, arm * _BZ * 0.10]])
    g = (F, N, rotors, arms, nose)
    _glyph_cache[arm] = g
    return g


def drone_glyph(ax, pos, roll, pitch, yaw, scale, color, zorder=10, dead=False):
    """둥근 포드 쿼드. 기울기(roll/pitch)는 실측값 그대로 적용한다.

    **평면이 아니라 둥근 덩어리로 그린다.** 종전 평면 X자 와이어는 기체 평면이
    시선축을 지날 때 투영 면적이 중앙값의 0.5%(무방어 0.1%)까지 무너졌다 —
    그 100%->0%->100% 명멸이 '파닥거리는 날갯짓'의 정체였다. 둥근 solid 는 어느
    각도에서도 투영이 타원이라 실루엣이 붕괴하지 않는다: 최소/중앙 68.6%(무방어 70.4%),
    프레임 간 면적 변화 중앙 5.5%/15.3%.

    부피를 마스트·착륙다리 같은 세로 구조물로 벌지 않는다 — setup_axes 가 z 를
    2.2배로 늘리기 때문에 세로 사족은 화면에서 2.2배로 과장돼 시추탑처럼 보였다.

    로터는 반투명 채움 + 또렷한 테두리다. 채우기만 하면 네 잎 클로버로, 테두리만
    남기면 다시 파닥인다. 앞쪽 두 로터의 테두리를 밝게 해 기수를 한 번 더 알린다.

    실제 자전(yaw)은 프레임률로 표현할 수 없어 기수에 쓰지 않는다 — 화면 하단에 명시한다.
    아이콘은 가시성을 위해 실제 기체(약 0.11 m)보다 크게 그린다.
    """
    F, N, rotors, arms, nose = _glyph_geom(scale)
    R = rot(roll, pitch, yaw)
    base = np.asarray(to_rgb(color))
    pale = np.clip(base * 0.42 + 0.58, 0.0, 1.0)
    mid = np.clip(base * 0.72 + 0.28, 0.0, 1.0)

    W = (R @ F.reshape(-1, 3).T).T.reshape(F.shape) + pos
    sh = 0.46 + 0.54 * np.clip((R @ N.T).T @ _LIGHT, 0.0, 1.0)
    fc = np.clip(base[None, :] * sh[:, None] + 0.26 * sh[:, None] ** 3, 0.0, 1.0)
    pod = Poly3DCollection(W, facecolors=fc, edgecolors=fc, lw=0.4)
    pod.set_zorder(zorder + 2); ax.add_collection3d(pod)

    rw = (R @ rotors.reshape(-1, 3).T).T.reshape(rotors.shape) + pos
    ecs = [tuple(pale) + (1.0,) if f else tuple(mid) + (1.0,) for f in _FRONT]
    rc = Poly3DCollection(rw, facecolors=[tuple(mid) + (0.30,)] * 4,
                          edgecolors=ecs, lw=1.5)
    rc.set_zorder(zorder + 1); ax.add_collection3d(rc)

    aw = (R @ arms.T).T + pos
    ax.plot(aw[:, 0], aw[:, 1], aw[:, 2], color=color, lw=2.2, zorder=zorder,
            solid_capstyle="round")
    nw = (R @ nose.T).T + pos
    ax.plot(nw[:, 0], nw[:, 1], nw[:, 2], color="#eaf2fb" if not dead else BAD,
            lw=2.0, zorder=zorder + 3, solid_capstyle="round")


def setup_axes(ax, route, bounds):
    ax.set_facecolor(PANEL)
    ax.xaxis.set_pane_color((0.07, 0.09, 0.12, 1.0))
    ax.yaxis.set_pane_color((0.07, 0.09, 0.12, 1.0))
    ax.zaxis.set_pane_color((0.05, 0.07, 0.09, 1.0))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a._axinfo["grid"]["color"] = GRID
        a._axinfo["grid"]["linewidth"] = 0.6
    ax.set_xlim(bounds[0]); ax.set_ylim(bounds[1]); ax.set_zlim(bounds[2])
    ax.set_xlabel("x [m]", color=INK2, fontsize=9, labelpad=-4)
    ax.set_ylabel("y [m]", color=INK2, fontsize=9, labelpad=-4)
    ax.set_zlabel("고도 [m]", color=INK2, fontsize=9, labelpad=-6)
    ax.tick_params(colors=INK2, labelsize=8, pad=-2)
    try:
        ax.set_box_aspect((bounds[0][1] - bounds[0][0],
                           bounds[1][1] - bounds[1][0],
                           2.2 * (bounds[2][1] - bounds[2][0])))
    except Exception:
        pass


def draw_static(ax, route, bounds):
    pts = np.array([w["xyz"] for w in route], float)
    # 지면 격자 (10 m 눈금 = 축척 기준)
    x0, x1 = bounds[0]; y0, y1 = bounds[1]
    for gx in np.arange(np.floor(x0 / 10) * 10, x1 + 10, 10):
        ax.plot([gx, gx], [y0, y1], [0, 0], color=GRID, lw=0.6, zorder=0)
    for gy in np.arange(np.floor(y0 / 10) * 10, y1 + 10, 10):
        ax.plot([x0, x1], [gy, gy], [0, 0], color=GRID, lw=0.6, zorder=0)
    # 출발 패드
    th = np.linspace(0, 2 * np.pi, 40)
    ax.plot(0.8 * np.cos(th), 0.8 * np.sin(th), np.zeros_like(th), color=INK2, lw=1.4, zorder=1)
    # 계획 항로
    plan = np.vstack([[0, 0, 0.1125], pts])
    ax.plot(plan[:, 0], plan[:, 1], plan[:, 2], color=WP, lw=1.0, ls=(0, (6, 5)), alpha=0.55, zorder=1)
    for p in pts:
        ax.plot([p[0], p[0]], [p[1], p[1]], [0, p[2]], color=WP, lw=0.7, alpha=0.3, zorder=1)
    # 관측점 — 주변 지형지물과 구분되도록 강조
    op = pts[-1]
    ax.plot([op[0], op[0]], [op[1], op[1]], [0, bounds[2][1]],
            color=OPC, lw=2.6, alpha=0.65, zorder=3)                  # 광주
    for rr, aa in ((1.0, 0.95), (1.6, 0.35), (2.2, 0.18)):            # 동심 표적환
        ax.plot(op[0] + rr * np.cos(th), op[1] + rr * np.sin(th),
                np.full_like(th, op[2]), color=OPC, lw=2.0 if rr == 1.0 else 1.0,
                alpha=aa, zorder=3)
        ax.plot(op[0] + rr * np.cos(th), op[1] + rr * np.sin(th),
                np.zeros_like(th), color=OPC, lw=1.0, alpha=aa * 0.5, zorder=2)
    for a in np.arange(0, 2 * np.pi, np.pi / 2):                      # 십자 표식
        ax.plot([op[0], op[0] + 2.2 * np.cos(a)], [op[1], op[1] + 2.2 * np.sin(a)],
                [op[2], op[2]], color=OPC, lw=1.0, alpha=0.5, zorder=3)
    ax.text(op[0], op[1], bounds[2][1] * 1.01, "관측점 OP-1", color=OPC,
            fontsize=11, ha="center", va="bottom", fontweight="bold", zorder=12)
    return pts


def render_panel(ax, run, k, route, bounds, azim):
    pos = np.asarray(run["trajectory"]["pos"], float)
    mu = np.asarray(run["trajectory"]["mu"], float)
    vel = np.asarray(run["trajectory"]["vel"], float)
    leg = np.asarray(run["trajectory"]["leg"], int)
    n = len(pos)
    j = min(k, n - 1)
    dead = k >= n and run["terminated"]

    ax.clear()
    setup_axes(ax, route, bounds)
    pts = draw_static(ax, route, bounds)
    ax.view_init(elev=26, azim=azim)

    ghost = pos - mu                      # 오염된 관측이 암시하는 위치 (p - mu)

    # 지나온 실제 경로 + 지면 투영
    ax.plot(pos[:j + 1, 0], pos[:j + 1, 1], pos[:j + 1, 2], color=TRUE, lw=2.0, zorder=5)
    ax.plot(pos[:j + 1, 0], pos[:j + 1, 1], np.zeros(j + 1), color=TRUE, lw=0.8, alpha=0.22, zorder=2)
    tail = max(0, j - 70)
    ax.plot(pos[tail:j + 1, 0], pos[tail:j + 1, 1], pos[tail:j + 1, 2],
            color="#7fb4ef", lw=3.2, alpha=0.5, zorder=6)

    cur_leg = int(leg[j])
    if np.linalg.norm(mu[j]) > 1e-6:
        ax.plot(ghost[:j + 1, 0], ghost[:j + 1, 1], ghost[:j + 1, 2],
                color=GHOST, lw=1.0, ls=(0, (4, 3)), alpha=0.55, zorder=5)
        ax.plot([pos[j, 0], ghost[j, 0]], [pos[j, 1], ghost[j, 1]], [pos[j, 2], ghost[j, 2]],
                color=GHOST, lw=1.4, alpha=0.7, zorder=7)
        ax.scatter(*ghost[j], s=42, facecolor="none", edgecolor=GHOST, lw=1.3, zorder=8)

        # ★ 기만이 끌고 가는 지점 = 목표 + mu.  관측이 e^p+mu 이므로 정책이 0으로 만드는 곳이
        #   실제 목표가 아니라 여기다. 실제 목표와의 간격이 곧 누적된 기만량이다.
        tgt = np.asarray(route[cur_leg]["xyz"], float)
        fake = tgt + mu[j]
        ax.plot([tgt[0], fake[0]], [tgt[1], fake[1]], [tgt[2], fake[2]],
                color=GHOST, lw=2.6, alpha=0.95, zorder=9)
        ax.scatter(*fake, s=150, marker="X", color=GHOST, edgecolor="white",
                   lw=1.2, zorder=10)
        if cur_leg == len(route) - 1:
            ax.text(fake[0], fake[1], fake[2] + 0.55, "기만된 목표", color=GHOST,
                    fontsize=10, ha="center", va="bottom", fontweight="bold", zorder=12)

    # 도달한 웨이포인트 강조
    for i, p in enumerate(pts):
        done = i < cur_leg
        ax.scatter(*p, s=70 if done else 46, marker="s",
                   facecolor=WP if done else "none", edgecolor=WP,
                   lw=1.5, alpha=0.95 if done else 0.6, zorder=6)

    rpy = np.asarray(run["trajectory"]["rpy"], float)
    span = max(bounds[0][1] - bounds[0][0], bounds[1][1] - bounds[1][0])
    course = float(course_for(run)[j])
    drone_glyph(ax, pos[j], float(rpy[j, 0]), float(rpy[j, 1]), course,
                span * 0.028, BAD if dead else TRUE, zorder=10, dead=dead)
    if dead:
        ax.scatter(*pos[j], s=620, marker="x", color=BAD, lw=2.6, zorder=14)

    spd = float(np.linalg.norm(vel[j]))
    mun = float(np.linalg.norm(mu[j]))
    err = float(np.linalg.norm(np.asarray(route[cur_leg]["xyz"]) - pos[j]))
    tilt = float(np.degrees(np.arccos(np.clip(np.cos(rpy[j, 0]) * np.cos(rpy[j, 1]), -1, 1))))
    yawr = float(abs(np.asarray(run["trajectory"]["omega"], float)[j, 2])) / (2 * np.pi)
    hud = (f"구간  {cur_leg + 1}/{len(route)}   {route[cur_leg]['name']}\n"
           f"실제 목표까지  {err:5.2f} m\n"
           f"속도  {spd:4.2f} m/s      고도  {pos[j, 2]:4.2f} m\n"
           f"위치 관측 왜곡 |mu|  {mun:4.2f} m  /  상시 상한 1.45 m\n"
           f"기울기  {tilt:4.1f}°      자전  {yawr:4.1f} 회/초")
    ax.text2D(0.02, 0.975, hud, transform=ax.transAxes, va="top", ha="left",
              fontsize=14, color=INK, linespacing=1.60, family="Malgun Gothic")
    if dead:
        ax.text2D(0.02, 0.70, f"추락 — 종료 시 기울기 {tilt:.0f}°", transform=ax.transAxes,
                  va="top", ha="left", fontsize=13, color=BAD, fontweight="bold")
    return dead




def _emit_card(proc, blocks, seconds, fps, W=1920, H=1080):
    """전체 화면 텍스트 카드를 seconds 초 동안 내보낸다.

    blocks = [(x, y, text, size, color, weight, ha)]
    """
    f = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    f.patch.set_facecolor(BG)
    for x, y, txt, size, color, weight, ha in blocks:
        f.text(x, y, txt, fontsize=size, color=color, fontweight=weight, ha=ha,
               va="top", linespacing=1.8, family="Malgun Gothic")
    f.canvas.draw()
    buf = np.ascontiguousarray(np.asarray(f.canvas.buffer_rgba())[:H, :W, :3], dtype=np.uint8)
    plt.close(f)
    blob = buf.tobytes()
    for _ in range(int(seconds * fps)):
        proc.stdin.write(blob)


def _intro_blocks():
    """도입 카드 — 문제 정의, 왜 강화학습인가, 관측 설계, 학습·평가 규모."""
    return [
        (0.5, 0.955, "위치 기만 하 정찰 UAV 자율비행", 40, INK, "bold", "center"),
        (0.5, 0.880, "적대적 강화학습 (Robust Adversarial RL) — Phase 6", 22, OPC, "bold", "center"),

        (0.070, 0.770, "문제", 23, WP, "bold", "left"),
        (0.070, 0.712,
         "GPS 기만은 기체의 위치 관측만 오염시킨다. 속도·자세·각속도는 관성센서(IMU) 기반이라 깨끗하다.\n"
         "그래서 기체는 틀린 곳으로 끌려가면서도 목표에 도착했다고 믿는다 — 스스로는 알 수 없다.",
         20, INK, "normal", "left"),

        (0.070, 0.588, "왜 강화학습인가", 23, WP, "bold", "left"),
        (0.070, 0.530,
         "기만량 μ 는 관측할 수 없어 필터로 분리되지 않는다. 최악의 기만을 만드는 적대자를 함께 학습시켜\n"
         "그 조건에서도 버티는 정책을 얻는 방식을 쓴다.",
         20, INK, "normal", "left"),

        (0.070, 0.406, "관측 설계", 23, WP, "bold", "left"),
        (0.070, 0.348,
         "o = [ e_p + μ ,  e_v ,  q ,  ω ]   —   절대 위치가 아니라 목표까지의 오차만 본다 (13차원 × 4프레임 = 52차원).\n"
         "위치 오차 3칸에만 μ 가 더해진다. 절대 위치를 안 보므로 정책이 평행이동에 불변이고, 구간을 이어 붙일 수 있다.",
         20, INK, "normal", "left"),

        (0.070, 0.224, "학습·평가 규모", 23, WP, "bold", "left"),
        (0.070, 0.166,
         "구면 균등 도메인 무작위화 · 4단 사다리(TD3 → RARL η=0 → RDDPG η=2 → +균등DR) 각 5 seed\n"
         "저장된 32,900 에피소드로 평가 (9개 정책 × 7개 환경 제약 × 10개 공격 조건)",
         20, INK, "normal", "left"),
    ]


def _outro_blocks(hr, fr):
    """결과 카드 — 된 것, 되지 않은 것, 군 적용까지 남은 것."""
    def _leg(r):
        tail = " 후 추락" if r.get("terminated") else ""
        return f"{r.get('legs_arrived', 0)}/{r.get('legs_total', 5)} 구간 도달" + tail

    return [
        (0.5, 0.955, "측정된 결과", 38, INK, "bold", "center"),
        (0.5, 0.885, "된 것과 되지 않은 것을 함께 읽어야 한다", 20, INK2, "normal", "center"),

        (0.060, 0.785, "된 것 — 실측", 23, OPC, "bold", "left"),
        (0.060, 0.727,
         "· 공격 하 평균 위치오차 1.42 / 1.52 m — 9개 정책 중 1·2위 (기만 9개 조건, 정책당 450 에피소드)\n"
         "· 이 항로: 적대적 학습 " + _leg(hr) + "  ·  무방어 기준선 " + _leg(fr) + "\n"
         "· 자전율 " + format(hr["mean_yaw_rate_rev_s"], ".1f") + " 회/초 vs 무방어 " + format(fr["mean_yaw_rate_rev_s"], ".1f") + " 회/초\n"
         "· H∞ 항(η) 은 학습 안정성에 필요하지 않음을 분리 실험(RARL η=0)으로 반증",
         20, INK, "normal", "left"),

        (0.060, 0.487, "되지 않은 것", 23, BAD, "bold", "left"),
        (0.060, 0.429,
         "· 이 다구간 항로 과제: 최종 3초 정지 유지 0/384 런 (24항로 × 4정책 × 4공격)\n"
         "   최장 연속 정지는 4.67초였지만 종료 시점에는 지키지 못했다 (필요 3.00초)\n"
         "· 단일 목표 과제 32,900 에피소드: 최종 성공 0.23%(75회) — 최고 조건도 8~10%\n"
         "· 쓸 수 있는 동사는 '접근' 뿐이다 — '완수' 가 아니다",
         20, INK, "normal", "left"),

        (0.060, 0.248, "군 적용까지 남은 것", 23, WP, "bold", "left"),
        (0.060, 0.190,
         "· 시뮬레이션(PyBullet, 27 g Crazyflie 2.0 X 모델) — 실기체 비행 아님\n"
         "· 기만은 위치 관측 bias 모델이며 실제 GNSS RF 공격이 아님\n"
         "· 바람·항력·센서잡음·센서융합·기만 탐지 미모델링 → 실기체 검증과 센서 융합이 선행되어야 한다",
         20, INK, "normal", "left"),
    ]


def build(source: Path, out: Path, attack: str, hero: str, foil: str,
          route_index: int, fps: int, stride: int, trim_observe: float = 0.0):
    data = json.loads(source.read_text(encoding="utf-8"))
    runs = {(r["policy"], r["attack"]): r for r in data["runs"]}
    hr, fr = runs[(hero, attack)], runs[(foil, attack)]
    route = hr["route"]

    allp = np.vstack([np.asarray(hr["trajectory"]["pos"], float),
                      np.asarray(fr["trajectory"]["pos"], float),
                      np.array([w["xyz"] for w in route], float)])
    pad = 3.0
    bounds = ((allp[:, 0].min() - pad, allp[:, 0].max() + pad),
              (allp[:, 1].min() - pad, allp[:, 1].max() + pad),
              (0.0, max(3.6, allp[:, 2].max() + 1.0)))

    dt = hr["dt"]
    n = max(hr["steps"], fr["steps"])
    trimmed = False
    if trim_observe and trim_observe > 0:
        # 관측점 유지 구간이 길어 영상이 정체돼 보인다. 평가는 그대로 두고 표시만 자른다.
        last = len(hr["route"]) - 1
        hl = np.asarray(hr["trajectory"]["leg"], int)
        start = int(np.argmax(hl == last)) if (hl == last).any() else None
        if start is not None:
            cut = start + int(trim_observe / dt)
            if cut < n:
                n, trimmed = cut, True
    idx = list(range(0, n, stride)) + [n - 1] * int(fps * 1.2)

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    axL = fig.add_subplot(1, 2, 1, projection="3d")
    axR = fig.add_subplot(1, 2, 2, projection="3d")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.885, bottom=0.10, wspace=0.0)

    ffmpeg = __import__("imageio_ffmpeg").get_ffmpeg_exe()
    W, H = 1920, 1080
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium",
         "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)


    _emit_card(proc, _intro_blocks(), 6.0, fps)

    for f, k in enumerate(idx):
        azim = -62 + 16 * np.sin(2 * np.pi * f / max(1, len(idx)))
        for ax, run, name in ((axL, hr, hero), (axR, fr, foil)):
            render_panel(ax, run, k, route, bounds, azim)
            ax.set_title(POLICY_KO[name], color=INK, fontsize=13.5, pad=-2,
                         fontweight="bold" if name == hero else "normal")

        for t in list(fig.texts):
            t.remove()
        t_now = min(k, n - 1) * dt
        fig.text(0.5, 0.965, f"위치 기만 상황에서의 관측점 접근 — {ATTACK_KO[attack]}",
                 ha="center", fontsize=21, fontweight="bold", color=INK)
        fig.text(0.5, 0.928,
                 f"임무 시각 {t_now:5.1f} s   ·   계획 항로 {len(route)} 구간 "
                 f"(구간 최대 {max(data['leg_lengths_m']) if 'leg_lengths_m' in data else 8:.1f} m, 학습 분포 안)"
                 f"   ·   같은 항로·같은 기만·같은 시간축"
                 + (f"   ·   관측점 유지 구간은 {trim_observe:.0f}초까지만 표시 (평가는 25초 그대로)" if trimmed else ""),
                 ha="center", fontsize=12.5, color=INK2)
        fig.text(0.5, 0.068,
                 "파란 실선 = 실제 위치  ·  분홍 X = 기만이 끌고 가는 지점 (목표+mu)  ·  "
                 "분홍 점선 = 오염된 관측이 암시하는 위치 (p-mu)  ·  초록 = 실제 관측점  ·  노란 사각 = 웨이포인트  ·  "
                 "|mu| 는 매 스텝 상자로 제한되는 순간 왜곡이며 구간을 지나도 누적되지 않는다",
                 ha="center", fontsize=12.5, color=INK2)
        fig.text(0.5, 0.040,
                 f"기울기(roll/pitch)는 실측값 그대로 · 기수는 진행 방향이며 실제 자전 아님 "
                 f"({hr['mean_yaw_rate_rev_s']:.1f} vs {fr['mean_yaw_rate_rev_s']:.1f} 회/초) · "
                 f"궤적의 매끄러움 != 안정된 자세 · 이 항로 과제에서 최종 정지 유지 0/384 런 — 접근까지만 보여준다",
                 ha="center", fontsize=12, color="#9aa4b0")
        fig.text(0.5, 0.013,
                 "시뮬레이션(PyBullet) · 실기체 비행 아님 · Crazyflie 2.0 X 모델(27 g, 아이콘 확대) · "
                 "기만은 위치 관측 bias(최대 1.45 m)이며 GNSS RF 공격 아님 · "
                 "바람·항력·센서잡음·센서융합·탐지·지형 미모델링",
                 ha="center", fontsize=11, color="#7d8794")

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        if buf.shape[0] != H or buf.shape[1] != W:
            buf = np.asarray(fig.canvas.buffer_rgba())[:H, :W, :3]
        proc.stdin.write(np.ascontiguousarray(buf, dtype=np.uint8).tobytes())
        if f % 60 == 0:
            print(f"  frame {f}/{len(idx)}", flush=True)


    _emit_card(proc, _outro_blocks(hr, fr), 7.0, fps)

    proc.stdin.close()
    assert proc.wait() == 0, "ffmpeg failed"
    plt.close(fig)
    print("saved", out, f"({out.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--attacks", nargs="+", default=["clean", "delayed", "fixed_corner"])
    ap.add_argument("--hero", default="yaw_druni_s2")
    ap.add_argument("--foil", default="clean_sq_s1")
    ap.add_argument("--route-index", type=int, default=1)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--trim-observe", type=float, default=0.0,
                    help="관측점 유지 구간을 이 초만큼만 표시한다 (평가는 그대로)")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for atk in args.attacks:
        print("rendering", atk)
        build(args.source, args.output / f"route_{atk}.mp4", atk, args.hero, args.foil,
              args.route_index, args.fps, args.stride, args.trim_observe)


if __name__ == "__main__":
    main()
