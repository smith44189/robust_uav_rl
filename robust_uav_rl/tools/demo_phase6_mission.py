"""Render measured simulation trajectories for a waypoint mission illustration.

Geometry-only episode selection; frozen Stage 4 policies and attacks. An animation
is an illustration, not an independent performance experiment.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from robust_uav_rl.eval.settling_phase6 import rollout_chunk
from robust_uav_rl.eval.mission_phase6 import sha256


POLICIES = ["clean_sq_s1", "dr30_sq_s1", "rarl30_s1", "rddpg30_s1"]
LABELS = ["Clean (single-Q)", "Uniform DR30", "RARL + DR30", "RDDPG + DR30"]
ATTACKS = ["clean", "delayed", "fixed_corner"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def simulate(job):
    assert sha256(job["policy"]["checkpoint"]) == job["policy"]["checkpoint_sha256"]
    result = rollout_chunk(job["policy"]["checkpoint"], [job["seed"]], job["env"], job["attack"], True)
    row = result["episodes"][0]
    old = job["previous"]
    for key in ("J_user", "mean_error_m", "duration_s", "mu_energy_m2s"):
        assert abs(row[key] - old[key]) < .01, (job["policy"]["id"], key, row[key], old[key])
    for key in ("mission_success", "operational_failure", "entered_1m", "ever_held", "target"):
        assert row[key] == old[key]
    return dict(policy=job["policy"]["id"], attack=job["attack"]["id"], row=row)


def render(data, attack, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    trajectories = [next(r for r in data["runs"] if r["policy"] == p and r["attack"] == attack) for p in POLICIES]
    target = np.asarray(data["target"])
    all_pos = np.concatenate([np.asarray(r["row"]["trajectory"]["position"]) for r in data["runs"]])
    all_obs = np.concatenate([np.asarray(r["row"]["trajectory"]["observed_position"]) for r in data["runs"]])
    cloud = np.vstack([all_pos, all_obs, [0,0,0], target])
    # Identical axes in every model panel AND every attack movie.
    low, high = cloud.min(0)-.6, cloud.max(0)+.6
    low[2] = min(0., low[2])
    span = max(high[0]-low[0], high[1]-low[1])
    center = (low+high)/2
    low[:2], high[:2] = center[:2]-span/2, center[:2]+span/2
    fig = plt.figure(figsize=(11,8), facecolor="#f6f8fb")
    parts = []
    colors = ["#6b7280", "#1873bb", "#dd8b18", "#177a63"]
    for i, (run, label, color) in enumerate(zip(trajectories, LABELS, colors)):
        ax = fig.add_subplot(2,2,i+1, projection="3d")
        ax.set(xlim=(low[0],high[0]), ylim=(low[1],high[1]), zlim=(low[2],high[2]),
               xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
        ax.set_box_aspect(high-low)
        ax.view_init(elev=27, azim=-57)
        ax.set_title(label, fontsize=12, color=color, fontweight="bold", pad=1)
        ax.scatter(*target, marker="*", s=105, color="#ae273d", label="Observation point")
        a=np.linspace(0,2*np.pi,80)
        ax.plot(target[0]+np.cos(a), target[1]+np.sin(a), np.full_like(a,target[2]),
                color="#ae273d", alpha=.35, lw=1)
        init=np.asarray(run["row"]["trajectory"]["initial_position"])
        ax.plot([init[0],target[0]],[init[1],target[1]],[init[2],target[2]],color="#aaaaaa",ls=":",lw=1)
        ax.scatter(*init,color="#333333",s=20)
        actual,=ax.plot([],[],[],color=color,lw=1.6)
        implied,=ax.plot([],[],[],color="#b74f9a",alpha=.65,ls="--",lw=1)
        drone,=ax.plot([],[],[],color=color,marker="o",ms=5)
        ghost,=ax.plot([],[],[],color="#b74f9a",marker="x",ms=6)
        connector,=ax.plot([],[],[],color="#b74f9a",alpha=.6,lw=1)
        status=ax.text2D(.02,.96,"",transform=ax.transAxes,fontsize=9,va="top")
        parts.append((run,actual,implied,drone,ghost,connector,status))
    header=fig.suptitle("",fontsize=15,y=.985)
    fig.text(.5,.032,"Solid: actual trajectory   |   Dashed pink: position implied by spoofed observation\n"
        "Same seed 1 policies / target / attack law / axes. Illustration only; yaw spin is NOT resolved at video frame rate.",
        ha="center",fontsize=9)
    fig.subplots_adjust(left=.035,right=.965,bottom=.10,top=.88,wspace=.01,hspace=.11)
    times=np.arange(0,20.101,.1) # Include final recorded step just after nominal 20s.
    onset=data["delayed_onset_s"]
    def set3(line,p):
        line.set_data(p[:,0],p[:,1]); line.set_3d_properties(p[:,2])
    def update(t):
        attack_state="OFF" if attack=="clean" or (attack=="delayed" and t<onset) else "ON"
        header.set_text(f"Observation-point approach | {attack} | t = {t:4.1f}s | bias {attack_state}")
        for run,actual,implied,drone,ghost,connector,status in parts:
            r=run["row"]; tr=r["trajectory"]
            raw=np.asarray(tr["position"]); seen=np.asarray(tr["observed_position"])
            n=max(0,min(len(raw),int(t/tr["dt"]+1e-8)))
            init=np.asarray(tr["initial_position"])
            if n:
                p,q=raw[n-1],seen[n-1]
                set3(actual,np.vstack([init,raw[:n]])); set3(implied,np.vstack([init,seen[:n]]))
                error=tr["error"][n-1]; speed=np.linalg.norm(tr["velocity"][n-1]); bias=np.linalg.norm(tr["mu"][n-1])
            else:
                p=q=init; error=np.linalg.norm(target-init); speed=bias=0.
                set3(actual,init[None]);set3(implied,init[None])
            set3(drone,p[None]);set3(ghost,q[None]);set3(connector,np.vstack([p,q]))
            end = n==len(raw)
            state = "STOPPED (failure)" if end and r["operational_failure"] else "FLYING"
            if t>=20.1-1e-8:
                state="FINAL HOLD PASS" if r["mission_success"] else ("STOPPED (failure)" if r["operational_failure"] else "FINAL HOLD NOT MET")
            status.set_text(f"error {error:.2f}m | speed {speed:.2f}m/s | bias {bias:.2f}m\n{state}")
        return []
    animation=FuncAnimation(fig,update,frames=times,interval=100,blit=False)
    animation.save(output / f"mission_{attack}.gif",writer=PillowWriter(fps=10),dpi=80)
    update(20.1)
    fig.savefig(output / f"mission_{attack}.png",dpi=130)
    plt.close(fig)
    return attack


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); source=args.source.resolve(); output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    plan=read(source/"plan.json")
    target_rows=[]
    for job in plan["budget_jobs"]:
        if job["group"]=="clean_sq_s1__baseline__clean":
            target_rows.extend(read(source/"budget/chunks"/(job["id"]+".json"))["episodes"])
    # Geometry-only selection from a fixed reference point, not outcome ranking.
    ordered=sorted(target_rows,key=lambda r:(np.linalg.norm(np.asarray(r["target"])-[0,0,.1]),r["seed"]))
    chosen=ordered[(len(ordered)-1)//2]
    seed=chosen["seed"]
    jobs=[]
    for policy in POLICIES:
        for attack in ATTACKS:
            group=f"{policy}__baseline__{attack}"
            job=next(j for j in plan["budget_jobs"] if j["group"]==group and seed in j["seeds"])
            old=next(r for r in read(source/"budget/chunks"/(job["id"]+".json"))["episodes"] if r["seed"]==seed)
            jobs.append(dict(**job,seed=seed,previous=old))
    manifest=dict(seed=seed,target=chosen["target"],policies=POLICIES,attacks=ATTACKS,
        selection="Lower median target distance from [0,0,0.1] among original 50 test goals; no outcome ranking",
        role="Diagnostic illustration using current seed 1; not proof of general superiority",
        source_plan_sha256=sha256(source/"plan.json"),jobs=jobs)
    write(output/"manifest.json",manifest)
    write(output/"status.json",dict(stage="simulation",status="running",episodes=12,workers=4))
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs=list(pool.map(simulate,jobs))
    rng=np.random.RandomState(seed+12345); rng.normal(size=3); onset=float(rng.uniform(3.,8.))
    data=dict(seed=seed,target=chosen["target"],delayed_onset_s=onset,runs=runs)
    write(output/"trajectories.json",data)
    write(output/"status.json",dict(stage="render",status="running",verified_episodes=12,workers=3))
    with ProcessPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(render,data,attack,output) for attack in ATTACKS]
        for future in futures:
            print("Rendered",future.result(),flush=True)
    rows=["# 관측 지점 접근 시연", "", "이 영상은 기존 평가 중 목표 거리 중앙값으로 고른 한 목표의 재현이다. 성능 우위를 보이도록 에피소드를 고르지 않았다.",
        f"목표 seed: {seed}, 목표 좌표(m): {chosen['target']}", "",
        "실선은 실제 위치, 분홍 점선은 기만된 위치 오차로부터 계산되는 위치다. 같은 축척과 시간으로 비교한다.",
        "회전율이 영상 프레임 속도보다 빨라 실제 자전은 표현하지 않는다. 점 마커의 움직임을 안정된 자세로 해석하면 안 된다.",
        "원본 12개 에피소드의 비용·위치오차·종료·공격 에너지를 저장된 평가와 대조했다. 새로운 성능 표본은 아니다.", "",
        "| 정책 | 공격 | J_user | 목표 진입 | 최종 정지 | 운영 실패 | 마지막 5초 평균 yaw rad/s |",
        "|---|---|---:|---|---|---|---:|"]
    for run in runs:
        r=run["row"]
        rows.append(f"| {run['policy']} | {run['attack']} | {r['J_user']:.0f} | {r['entered_1m']} | {r['mission_success']} | {r['operational_failure']} | {r['final5_mean_abs_yaw_rate_radps']:.1f} |")
    rows.extend(["", "작전적 맥락: 위치 정보가 신뢰하기 어려운 지역에서 무인기가 지정 관측 지점으로 접근·유지하는 상황.",
        "현재 검증은 단일 목표·20초·위치 관측 bias 모델이다. 장애물, 영상 정보 수집, 통신 단절, 실전 GNSS RF 공격은 검증하지 않았다.",
        "전체 알고리즘 우열은 5-seed 결과와 공격별 집계를 기준으로 해석하며, 이 영상만으로 결론 내리지 않는다."])
    (output/"시연설명.md").write_text("\n".join(rows),encoding="utf8")
    write(output/"status.json",dict(stage="mission_animation",status="completed",verified_episodes=12,
        seed=seed,gifs=[f"mission_{a}.gif" for a in ATTACKS]))
    print(json.dumps(dict(seed=seed,target=chosen["target"],output=str(output))))


if __name__=="__main__":
    main()
