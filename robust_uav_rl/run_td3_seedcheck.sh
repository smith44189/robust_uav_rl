#!/bin/bash
# 단일 Q TD3(=DDPG)의 이륙 실패가 seed 우연인지 확인 — seed 2,3을 60만 스텝만.
# w_td3(seed 1)은 50k 체크포인트부터 이미 전부 미이륙이었으므로 짧게도 판정된다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=10
log(){ echo "[tc] $1 $(date +'%m-%d %H:%M')"; }
log "seed 2,3 학습 시작 (단일 Q, 60만 스텝)"
for S in 2 3; do
  nohup python -u train_phase2_td3.py --spoof none --zeta 10000 \
    --twin_reduce none --episode_len 20 --max_steps 600000 --max_episodes 300000 \
    --save_freq 50000 --warmup_steps 25000 --actor_delay 0 --seed $S \
    --run_name tc_td3_s$S > logs_tc_td3_s$S.out 2>&1 &
done
wait
log "학습 완료 — 이륙 판정"
python -u - > tc_takeoff.out 2>&1 <<'PY'
import numpy as np, sys, glob, re, os
import os as _os; sys.path.insert(0, _os.path.abspath('..'))   # 저장소 루트 (cwd = 패키지 폴더)
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy
env=JammingDroneEnv(target_pos=np.array([0,0,1.],dtype=np.float32),gui=False,
                    episode_len_sec=20.,zeta=10000.,randomize_target=True)
runs=[("w_td3(seed1)","logs/w_td3","td3_s*k.pt"),
      ("tc_td3_s2","logs/tc_td3_s2","td3_s*k.pt"),
      ("tc_td3_s3","logs/tc_td3_s3","td3_s*k.pt")]
for nm,d,pat in runs:
    S=[]
    for p in glob.glob(f"{d}/checkpoints/{pat}"):
        m=re.search(r"_s(\d+)k\.pt$", os.path.basename(p))
        if m: S.append((int(m.group(1)), p))
    S=sorted(S)[:12]
    print(f"\n[{nm}]  ({len(S)}개 체크포인트, 각 8ep)")
    print(f"  {'스텝':>7}{'고도비':>8}{'추종비용':>10}{'추락%':>7}{'길이':>6}  판정")
    for k,p in S:
        f,_=load_policy(p,env); Z=[];T=[];TK=[];L=[];cr=0
        for e in range(8):
            _,o,_=env.reset(seed=900_000+e); term=trunc=False; t=0.;m=0
            while not(term or trunc):
                _,o,_,term,trunc,_=env.step(f(o), np.zeros(3,dtype=np.float32))
                Z.append(env._getDroneStateVector(0)[2]); t+=env._last_c_track; m+=1
            T.append(env.target_pos[2]); TK.append(t/m); L.append(m); cr+=int(term)
        r=np.mean(Z)/np.mean(T)
        print(f"  {k:>5}k{r:>8.2f}{np.mean(TK):>10.2f}{cr/8*100:>7.0f}{np.mean(L):>6.0f}"
              f"  {'이륙' if r>=0.5 else '★미이륙'}")
env.close()
PY
cat tc_takeoff.out
log "전체 종료"
