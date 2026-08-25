#!/bin/bash
# 본 실험 + ζ 흡수상태 탐침.
#
# ■ 본 실험 (6런): RDDPG vs TD3, ζ=1000, 3 seed, 200만 스텝
#   ζ=1000 근거: 이륙 장벽 실험에서 ζ=10000은 이륙을 165만까지 지연(RDDPG s1)
#   또는 완전 차단(RDDPG s2, TD3 3/3)했고, ζ=1000에서는 10~20만에 이륙했다.
#   자살 유인은 정책 품질 의존적이라 자기해소된다(나쁜 정책 18,060 > 1,000 →
#   좋은 정책 662 < 1,000).
#
# ■ ζ 탐침 (2런): ζ = c_fail/(1−γ) = 1000 × 100 = 100,000, 60만 스텝
#   흡수 상태의 올바른 종단 가치. 이론적으로 자살 유인을 원천 제거하지만
#   지면 국소최적을 10배 깊게 만들 것으로 예측된다 — 60만에 이륙하는지로 판정.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=3
log(){ echo "[fin] $1 $(date +'%m-%d %H:%M')"; }
RC="--critic true --adv_action_mode velocity --eta 2 --twin_reduce none \
--critic_loss mse --lr_adv 1e-4 --episode_len 20 --max_episodes 300000 \
--save_freq 50000 --warmup_steps 25000 --actor_delay 0"
TC="--spoof none --twin_reduce none --episode_len 20 --max_episodes 300000 \
--save_freq 50000 --warmup_steps 25000 --actor_delay 0"

log "본 실험 6런 + ζ탐침 2런 시작"
for S in 1 2 3; do
  nohup python -u train_phase2.py $RC --zeta 1000 --max_steps 2000000 --seed $S \
    --run_name f_rddpg_s$S > logs_f_rddpg_s$S.out 2>&1 &
  nohup python -u train_phase2_td3.py $TC --zeta 1000 --max_steps 2000000 --seed $S \
    --run_name f_td3_s$S > logs_f_td3_s$S.out 2>&1 &
done
nohup python -u train_phase2.py $RC --zeta 100000 --max_steps 600000 --seed 1 \
  --run_name f_rddpg_absorb > logs_f_rddpg_absorb.out 2>&1 &
nohup python -u train_phase2_td3.py $TC --zeta 100000 --max_steps 600000 --seed 1 \
  --run_name f_td3_absorb > logs_f_td3_absorb.out 2>&1 &
wait
log "학습 완료 — 이륙 판정"
python -u - > f_takeoff.out 2>&1 <<'PY'
import numpy as np, sys, glob, re, os
import os as _os; sys.path.insert(0, _os.path.abspath('..'))   # 저장소 루트 (cwd = 패키지 폴더)
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy
RUNS=[("RDDPG ζ=1k s1","f_rddpg_s1",1000.),("RDDPG ζ=1k s2","f_rddpg_s2",1000.),
      ("RDDPG ζ=1k s3","f_rddpg_s3",1000.),("TD3 ζ=1k s1","f_td3_s1",1000.),
      ("TD3 ζ=1k s2","f_td3_s2",1000.),("TD3 ζ=1k s3","f_td3_s3",1000.),
      ("RDDPG 흡수 ζ=100k","f_rddpg_absorb",100000.),
      ("TD3 흡수 ζ=100k","f_td3_absorb",100000.)]
for nm,run,z in RUNS:
    env=JammingDroneEnv(target_pos=np.array([0,0,1.],dtype=np.float32),gui=False,
                        episode_len_sec=20.,zeta=z,randomize_target=True)
    S=[]
    for p in glob.glob(f"logs/{run}/checkpoints/*_s*k.pt"):
        m=re.search(r"_s(\d+)k\.pt$", os.path.basename(p))
        if m: S.append((int(m.group(1)), p))
    S=sorted(S); first=None; best=(1e9,None)
    print(f"\n[{nm}]  ζ={z:.0f}, {len(S)}개 체크포인트")
    print(f"  {'스텝':>7}{'고도비':>8}{'추종비용':>10}{'추락%':>7}{'길이':>6}  판정")
    for k,p in S:
        f,_=load_policy(p,env); Z=[];T=[];TK=[];L=[];cr=0
        for e in range(8):
            _,o,_=env.reset(seed=900_000+e); term=trunc=False; t=0.;m=0
            while not(term or trunc):
                _,o,_,term,trunc,_=env.step(f(o), np.zeros(3,dtype=np.float32))
                Z.append(env._getDroneStateVector(0)[2]); t+=env._last_c_track; m+=1
            T.append(env.target_pos[2]); TK.append(t/m); L.append(m); cr+=int(term)
        r=np.mean(Z)/np.mean(T); tk=np.mean(TK)
        if r>=0.5 and first is None: first=k
        if r>=0.5 and tk<best[0]: best=(tk,k)
        print(f"  {k:>5}k{r:>8.2f}{tk:>10.2f}{cr/8*100:>7.0f}{np.mean(L):>6.0f}"
              f"  {'이륙' if r>=0.5 else '미이륙'}", flush=True)
    print(f"  ★ 최초 이륙 {str(first)+'k' if first else '없음'}   "
          f"최선 추종비용 {best[0]:.2f} @ {best[1]}k" if best[1] else
          f"  ★ 최초 이륙 없음", flush=True)
    env.close()
PY
cat f_takeoff.out
log "전체 종료"
