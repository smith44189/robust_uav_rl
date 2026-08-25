#!/bin/bash
# RDDPG가 ζ=1000에서 작동하는지 확인 — A런(TD3, ζ=1000)과 완전히 같은 예산·설정.
# 유일한 차이는 알고리즘(적대자 유무)이므로 결과를 직접 비교할 수 있다.
#   A런 결과: 이륙 100k, 최종 추종비용 1.10
# seed 2도 같이 돌린다 — ζ=10000에서 RDDPG seed 2가 취약했으므로(C런) 견고성 확인.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=8
log(){ echo "[z1k] $1 $(date +'%m-%d %H:%M')"; }
log "RDDPG ζ=1000 학습 시작 (seed 1,2 × 60만 스텝)"
for S in 1 2; do
  nohup python -u train_phase2.py --critic true --adv_action_mode velocity --eta 2 \
    --zeta 1000 --twin_reduce none --critic_loss mse --lr_adv 1e-4 \
    --episode_len 20 --max_steps 600000 --max_episodes 300000 --save_freq 50000 \
    --warmup_steps 25000 --actor_delay 0 --seed $S --run_name z1k_rddpg_s$S \
    > logs_z1k_rddpg_s$S.out 2>&1 &
done
wait
log "학습 완료 — 이륙 판정"
python -u - > z1k_takeoff.out 2>&1 <<'PY'
import numpy as np, sys, glob, re, os
import os as _os; sys.path.insert(0, _os.path.abspath('..'))   # 저장소 루트 (cwd = 패키지 폴더)
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy
env=JammingDroneEnv(target_pos=np.array([0,0,1.],dtype=np.float32),gui=False,
                    episode_len_sec=20.,zeta=1000.,randomize_target=True)
for nm,run,pat in (("RDDPG ζ=1000 s1","z1k_rddpg_s1","rddpg_asym_s*k.pt"),
                   ("RDDPG ζ=1000 s2","z1k_rddpg_s2","rddpg_asym_s*k.pt"),
                   ("[대조] TD3 ζ=1000","ab_A_zeta1k","td3_s*k.pt")):
    S=[]
    for p in glob.glob(f"logs/{run}/checkpoints/{pat}"):
        m=re.search(r"_s(\d+)k\.pt$", os.path.basename(p))
        if m: S.append((int(m.group(1)), p))
    S=sorted(S); first=None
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
        if r>=0.5 and first is None: first=k
        print(f"  {k:>5}k{r:>8.2f}{np.mean(TK):>10.2f}{cr/8*100:>7.0f}{np.mean(L):>6.0f}"
              f"  {'이륙' if r>=0.5 else '미이륙'}", flush=True)
    print(f"  ★ 최초 이륙: {str(first)+'k' if first else '없음'}", flush=True)
env.close()
PY
cat z1k_takeoff.out
log "전체 종료"
