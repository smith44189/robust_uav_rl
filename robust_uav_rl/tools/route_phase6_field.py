# -*- coding: utf-8 -*-
"""야전 배경 다구간 항로 시연 영상 (추적 카메라).

`render_phase6_field_demo.py` 의 장면 구성 요소를 항로 규모로 확장하고 카메라를 움직인다.
배경 시설물은 장식이며 충돌 판정이 없다. 기울기(roll/pitch)는 실측값으로
애니메이션하고, 자전(yaw)은 프레임률로 표현할 수 없어 그리지 않는다.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
TRUE = (68, 146, 226)
GHOST = (232, 123, 164)
WPC = (237, 161, 0)
BADC = (227, 73, 72)
INK = (238, 242, 247)
INK2 = (150, 160, 172)


def font(size, name="malgun.ttf"):
    return ImageFont.truetype("C:/Windows/Fonts/" + name, size)


def build_scene(route):
    """야전 관측 기지 + 항로 주변 지형. 모든 물체는 질량 0의 시각 요소다."""
    client = p.connect(p.DIRECT)

    def box(pos, half, color, orn=None):
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[*color, 1])
        return p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=pos,
                                 baseOrientation=orn or [0, 0, 0, 1])

    def cyl(pos, r, l, color):
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=r, length=l, rgbaColor=[*color, 1])
        return p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=pos)

    pts = np.array([w["xyz"] for w in route], float)
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    box([cx, cy, -0.09], [300, 300, 0.08], [0.60, 0.56, 0.41])          # 지면 (가장자리가 안 보이게 넓게)

    rng = np.random.default_rng(345)
    for _ in range(520):                                                  # 자갈/수풀 얼룩
        x = rng.uniform(min(0, pts[:, 0].min()) - 14, max(0, pts[:, 0].max()) + 14)
        y = rng.uniform(min(0, pts[:, 1].min()) - 14, max(0, pts[:, 1].max()) + 14)
        s = float(rng.uniform(0.46, 0.66))
        box([x, y, 0.012], [float(rng.uniform(.10, .55)), float(rng.uniform(.08, .32)), .008],
            [s, s * .94, s * .70])
    for _ in range(46):                                                   # 관목
        x = rng.uniform(pts[:, 0].min() - 12, pts[:, 0].max() + 12)
        y = rng.uniform(pts[:, 1].min() - 12, pts[:, 1].max() + 12)
        h = float(rng.uniform(.25, .75))
        box([x, y, h / 2], [float(rng.uniform(.3, .8)), float(rng.uniform(.3, .8)), h / 2],
            [.20, .26, .15])

    def tent(x, y):
        box([x, y, .42], [1.0, .72, .42], [.22, .28, .15])
        v = [[-1, -.80, .80], [1, -.80, .80], [-1, 0, 1.42], [1, 0, 1.42], [-1, .80, .80], [1, .80, .80]]
        i = [0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 0, 2, 4, 1, 5, 3]
        vis = p.createVisualShape(p.GEOM_MESH, vertices=v, indices=i, rgbaColor=[.28, .34, .18, 1])
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=[x, y, 0])

    # 출발 기지
    tent(-2.4, 3.6); tent(1.6, 4.2)
    box([4.6, 3.4, .62], [1.05, .63, .62], [.33, .39, .24])
    for x, y in [(-3.6, 1.2), (-4.1, 1.2), (-3.85, .75)]:
        box([x, y, .20], [.20, .20, .20], [.34, .30, .18])
    cyl([5.8, 1.4, 1.4], .045, 2.8, [.28, .30, .24])
    box([5.8, 1.4, 2.82], [.23, .13, .10], [.25, .29, .22])
    for x in np.arange(-6, 7, .48):                                       # 모래주머니
        box([float(x), 5.6, .12], [.23, .16, .095], [.56, .53, .38])
    cyl([0, 0, .013], .64, .015, [.34, .37, .31])                         # 출발 패드
    for x in [-.20, .20]:
        box([x, 0, .024], [.025, .28, .004], [.82, .84, .70])

    # 관측점 표지 (비무장) — 주변 지형지물과 확실히 구분되게
    op = pts[-1]
    cyl([float(op[0]), float(op[1]), .012], 1.2, .014, [.10, .62, .42])      # 착륙 원반
    cyl([float(op[0]), float(op[1]), float(op[2]) * 1.6], .07,
        float(op[2]) * 3.2, [.10, .72, .48])                                  # 표지 기둥
    for h in (1.0, 2.0, 3.0):                                                 # 기둥 밴드
        cyl([float(op[0]), float(op[1]), h], .16, .10, [.95, .95, .95])
    for a in np.arange(0, 2 * np.pi, np.pi / 4):                              # 방사 표식
        box([float(op[0] + 1.7 * np.cos(a)), float(op[1] + 1.7 * np.sin(a)), .30],
            [.07, .07, .30], [.10, .62, .42])
    return client


def cam(drone, look, t):
    """드론 뒤쪽 상공에서 천천히 도는 추적 카메라."""
    ang = 2.35 + 0.16 * np.sin(t * 0.10)
    d = 13.0
    eye = [float(drone[0] - d * np.cos(ang)), float(drone[1] - d * np.sin(ang)),
           float(drone[2] + 6.2)]
    view = p.computeViewMatrix(eye, [float(look[0]), float(look[1]), float(look[2])], [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(fov=50, aspect=W / H, nearVal=.1, farVal=260)
    return view, proj


def project(points, matrix):
    a = np.asarray(points, float).reshape(-1, 3)
    clip = np.column_stack([a, np.ones(len(a))]) @ matrix.T
    w = clip[:, 3:4].copy()
    w[np.abs(w) < 1e-9] = 1e-9
    ndc = clip[:, :3] / w
    out = [(float((x + 1) * W / 2), float((1 - y) * H / 2)) for x, y in ndc[:, :2]]
    return out, (clip[:, 3] > 0)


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


def rot(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr]])


_pod_cache = {}


def _pod_faces(rx, ry, rz, nlon=10, nlat=4):
    hit = _pod_cache.get((rx, ry, rz))
    if hit is not None:
        return hit
    lat = np.linspace(-np.pi/2, np.pi/2, nlat+1)
    lon = np.linspace(0, 2*np.pi, nlon, endpoint=False)
    def q(la, lo):
        return np.array([rx*np.cos(la)*np.cos(lo), ry*np.cos(la)*np.sin(lo), rz*np.sin(la)])
    F = []
    for i in range(nlat):
        for k in range(nlon):
            la0, la1 = lat[i], lat[i+1]; lo0, lo1 = lon[k], lon[(k+1) % nlon]
            F.append(np.asarray([q(la0, lo0), q(la0, lo1), q(la1, lo1), q(la1, lo0)]))
    F = np.asarray(F)
    n = F.mean(axis=1) / np.array([rx**2, ry**2, rz**2])
    out = (F, n / np.linalg.norm(n, axis=1, keepdims=True))
    _pod_cache[(rx, ry, rz)] = out
    return out


_LIGHT_F = np.array([-0.30, -0.70, 0.65]); _LIGHT_F = _LIGHT_F/np.linalg.norm(_LIGHT_F)
_HUB4F = np.array([[1, 1, 0], [1, -1, 0], [-1, -1, 0], [-1, 1, 0]])/np.sqrt(2)


def draw_drone(d, m, pos, roll, pitch, yaw, scale, color, dead=False):
    """둥근 포드 쿼드 — 기울기는 실측 roll/pitch, 기수는 진행 방향.

    평면 아이콘은 기체 평면이 시선축을 지날 때 실루엣이 선으로 무너져(투영 면적이
    중앙값의 0.5%까지) 파닥거리는 것처럼 보였다. 둥근 solid 는 어느 각도에서도
    투영이 타원이라 붕괴하지 않는다. 자세 데이터는 그대로다.
    """
    R = rot(roll, pitch, yaw)
    F, N = _pod_faces(scale*0.48, scale*0.36, scale*0.54)
    base = np.array([c/255.0 for c in color])

    # 포드 — 면 단위 음영, 카메라에서 먼 면부터 그린다
    W = (R @ F.reshape(-1, 3).T).T.reshape(F.shape) + pos
    sh = 0.46 + 0.54*np.clip((R @ N.T).T @ _LIGHT_F, 0.0, 1.0)
    order = np.argsort(-np.linalg.norm(W.mean(axis=1) - pos, axis=1))
    for i in order:
        q, ok = project(W[i], m)
        if ok.all():
            c = np.clip(base*sh[i] + 0.26*sh[i]**3, 0, 1)
            d.polygon(q, fill=tuple(int(v*255) for v in c))

    th = np.linspace(0, 2*np.pi, 12, endpoint=False)
    ring = np.column_stack([scale*0.31*np.cos(th), scale*0.31*np.sin(th), np.zeros(12)])
    pale = tuple(int(min(255, v*0.42*255 + 0.58*255)) for v in base)
    mid = tuple(int(min(255, v*0.72*255 + 0.28*255)) for v in base)
    for h in _HUB4F*scale*0.86 + [0, 0, scale*0.09]:
        a, ok = project(np.vstack([h*0.30, h]) @ R.T + pos, m)
        if ok.all():
            d.line(a, fill=(*color, 245), width=2)
        rr, ok2 = project((R @ (ring + h).T).T + pos, m)
        if ok2.all():
            d.polygon(rr, outline=pale if h[0] > 0 else mid)

    nz, okn = project((R @ np.array([[scale*0.38, 0, scale*0.13],
                                     [scale*0.70, 0, scale*0.05]]).T).T + pos, m)
    if okn.all():
        d.line(nz, fill=(234, 242, 251) if not dead else color, width=2)


def dashed(d, coords, fill, width=2, on=4, off=3):
    i = 0
    while i < len(coords) - 1:
        d.line(coords[i:i + on], fill=fill, width=width)
        i += on + off


def chunk(args):
    src, idxs, route, meta, out_dir = args
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    run = [r for r in data["runs"] if r["policy"] == meta["policy"] and r["attack"] == meta["attack"]][0]
    pos = np.asarray(run["trajectory"]["pos"], float)
    mu = np.asarray(run["trajectory"]["mu"], float)
    vel = np.asarray(run["trajectory"]["vel"], float)
    leg = np.asarray(run["trajectory"]["leg"], int)
    rpy = np.asarray(run["trajectory"]["rpy"], float)
    course_arr = course_track(vel, float(run["dt"]))
    ghost = pos - mu
    n = len(pos)
    pts = np.array([w["xyz"] for w in route], float)
    plan = np.vstack([[0, 0, 0.1125], pts])

    client = build_scene(route)
    f18, f15, f13, f11 = font(19), font(16), font(14), font(12)
    for fi, k in idxs:
        j = min(k, n - 1)
        dead = k >= n and run["terminated"]
        ahead = pos[min(j + 25, n - 1)]
        look = 0.5 * (pos[j] + ahead)
        view, proj = cam(pos[j], look, fi / 15.0)
        img = p.getCameraImage(W, H, viewMatrix=view, projectionMatrix=proj,
                               renderer=p.ER_TINY_RENDERER, shadow=1,
                               lightDirection=[-3, -4, 9], lightColor=[1, .96, .88],
                               lightAmbientCoeff=.58, lightDiffuseCoeff=.65)
        frame = Image.fromarray(np.asarray(img[2], np.uint8).reshape(H, W, 4)[:, :, :3]).convert("RGB")
        m = np.array(proj).reshape(4, 4, order="F") @ np.array(view).reshape(4, 4, order="F")
        d = ImageDraw.Draw(frame, "RGBA")

        pl, ok = project(plan, m)
        if ok.all():
            dashed(d, pl, (*WPC, 150), 2, 7, 6)
        wp, okw = project(pts, m)
        cur = int(leg[j])
        for i, (c, good) in enumerate(zip(wp, okw)):
            if not good:
                continue
            r = 9 if i < cur else 7
            d.rectangle([c[0] - r, c[1] - r, c[0] + r, c[1] + r],
                        outline=WPC, width=2, fill=(*WPC, 170) if i < cur else None)
            d.text((c[0] + 12, c[1] - 9), route[i]["name"], font=f13, fill=WPC)

        tr, okt = project(pos[:j + 1], m)
        tr = [c for c, g in zip(tr, okt) if g]
        if len(tr) > 1:
            d.line(tr, fill=(*TRUE, 235), width=4, joint="curve")
        if np.linalg.norm(mu[j]) > 1e-6:
            gh, okg = project(ghost[:j + 1], m)
            gh = [c for c, g in zip(gh, okg) if g]
            if len(gh) > 1:
                dashed(d, gh, (*GHOST, 220), 3, 5, 4)
            a2, oka = project(np.vstack([pos[j], ghost[j]]), m)
            if oka.all():
                d.line(a2, fill=(*GHOST, 240), width=3)
                d.ellipse([a2[1][0] - 7, a2[1][1] - 7, a2[1][0] + 7, a2[1][1] + 7],
                          outline=GHOST, width=3)

        # 기만이 끌고 가는 지점 = 목표 + mu (관측이 e^p+mu 이므로 정책이 향하는 실제 지점)
        if np.linalg.norm(mu[j]) > 1e-6:
            tgt = pts[cur]
            fake = tgt + mu[j]
            seg, oks = project(np.vstack([tgt, fake]), m)
            if oks.all():
                d.line(seg, fill=(*GHOST, 245), width=4)
                fx, fy = seg[1]
                d.line([fx - 11, fy - 11, fx + 11, fy + 11], fill=GHOST, width=4)
                d.line([fx - 11, fy + 11, fx + 11, fy - 11], fill=GHOST, width=4)
                d.text((fx + 14, fy - 8), "기만된 목표", font=f13, fill=GHOST)

        v = vel[j]
        draw_drone(d, m, pos[j], float(rpy[j, 0]), float(rpy[j, 1]), float(course_arr[j]),
                   0.95, BADC if dead else TRUE, dead)
        dp, okd = project(pos[j][None, :], m)
        if okd[0] and dead:
            c = dp[0]
            d.line([c[0] - 22, c[1] - 22, c[0] + 22, c[1] + 22], fill=BADC, width=4)
            d.line([c[0] - 22, c[1] + 22, c[0] + 22, c[1] - 22], fill=BADC, width=4)

        d.rectangle([0, 0, W, 54], fill=(10, 14, 20, 205))
        d.rectangle([0, H - 76, W, H], fill=(10, 14, 20, 215))
        d.text((18, 9), meta["title"], font=f18, fill=INK)
        d.text((18, 32), meta["subtitle"], font=f13, fill=INK2)

        spd = float(np.linalg.norm(vel[j]))
        mun = float(np.linalg.norm(mu[j]))
        err = float(np.linalg.norm(pts[cur] - pos[j]))
        d.rectangle([16, 70, 300, 186], fill=(10, 14, 20, 175))
        for i, line in enumerate([
                f"임무 시각   {min(k, n-1)*run['dt']:5.1f} s",
                f"구간   {cur+1}/{len(route)}   {route[cur]['name']}",
                f"실제 목표까지   {err:5.2f} m",
                f"속도 {spd:4.2f} m/s    고도 {pos[j,2]:4.2f} m",
                f"위치 관측 왜곡 |mu|   {mun:4.2f} m / 상시 상한 1.45"]):
            d.text((28, 80 + i * 21), line, font=f15, fill=INK)
        if dead:
            d.text((28, 196), "추락 — 자세 90도 초과", font=f18, fill=BADC)

        d.text((18, H - 68), meta["legend"], font=f13, fill=INK2)
        d.text((18, H - 48), meta["disc1"], font=f11, fill=(120, 130, 142))
        d.text((18, H - 30), meta["disc2"], font=f11, fill=(120, 130, 142))
        frame.save(Path(out_dir) / f"f{fi:05d}.png")
    p.disconnect(client)
    return len(idxs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--policy", default="yaw_druni_s2")
    ap.add_argument("--attack", default="fixed_corner")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--trim-observe", type=float, default=0.0)
    args = ap.parse_args()

    data = json.loads(args.source.read_text(encoding="utf-8"))
    run = [r for r in data["runs"] if r["policy"] == args.policy and r["attack"] == args.attack][0]
    route = run["route"]
    n = run["steps"]
    if args.trim_observe > 0:
        hl = np.asarray(run["trajectory"]["leg"], int); last = len(route) - 1
        if (hl == last).any():
            cut = int(np.argmax(hl == last)) + int(args.trim_observe / run["dt"])
            n = min(n, cut)
    idx = list(range(0, n, args.stride)) + [n - 1] * int(args.fps * 1.5)
    frames = list(enumerate(idx))

    atk = {"clean": "무공격 — 정상 위치 관측",
           "delayed": "지연 기만 — 이륙 12초 후 위치 관측 오염 시작",
           "fixed_corner": "고정 방향 기만 — 상자 꼭짓점 방향 지속 오염",
           "fixed_horizontal": "수평 고정 기만 — 수평 한 방향 지속 오염"}[args.attack]
    meta = dict(
        policy=args.policy, attack=args.attack,
        title=f"위치 기만 하 관측점 접근 — {atk}",
        subtitle=(f"적대적 학습 + 구면균등 DR (자전벌점 대조군, seed {args.policy[-1]})  ·  "
                  f"계획 항로 {len(route)} 구간 / 구간 최대 {max(data['leg_lengths_m']):.1f} m  ·  "
                  f"자전 {run['mean_yaw_rate_rad_s']:.1f} rad/s ({run['mean_yaw_rate_rev_s']:.1f} 회/초)"),
        legend="파란 실선 = 실제 위치  ·  분홍 X = 기만이 끌고 가는 지점 (목표+mu)  ·  분홍 점선 = 오염된 관측이 암시하는 위치 (p-mu)  ·  노란 사각 = 웨이포인트",
        disc1=("시뮬레이션(PyBullet) · 실기체 비행 아님 · 좌표는 시뮬레이터 로컬 좌표 · 기체 Crazyflie 2.0 X 모델(27 g) · "
               "기만은 위치 관측 bias(최대 1.45 m)이며 GNSS RF 공격 아님 · 배경 시설물은 장식이며 충돌 판정 없음"),
        disc2=("장애물·지형·바람·통신·센서잡음·센서융합·탐지·카메라 미모델링 · 아이콘 기울기(roll/pitch)는 실측값 · 기수는 진행 방향(course, 1.5초 평활+회전율 90°/s 제한) — 실제 자전(yaw) 아님 · "
               "최종 정지 유지는 모든 조건에서 0% (접근까지만 보여준다)"),
    )

    tmp = args.output / f"_frames_{args.policy}_{args.attack}"
    tmp.mkdir(parents=True, exist_ok=True)
    parts = [frames[i::args.workers] for i in range(args.workers)]
    with ProcessPoolExecutor(args.workers) as pool:
        for done in pool.map(chunk, [(str(args.source), pr, route, meta, str(tmp))
                                     for pr in parts if pr]):
            print("  chunk", done, flush=True)

    out = args.output / f"field_{args.policy}_{args.attack}.mp4"
    ffmpeg = __import__("imageio_ffmpeg").get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps),
                    "-i", str(tmp / "f%05d.png"), "-c:v", "libx264", "-preset", "medium",
                    "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                   check=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    tmp.rmdir()
    print("saved", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
