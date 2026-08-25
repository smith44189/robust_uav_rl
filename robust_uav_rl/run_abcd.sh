#!/bin/bash
# 백지 학습에서 단일 Q baseline이 이륙을 못 배운 원인 규명 — 60만 스텝 4런.
#   A  ζ=1000            추락 페널티가 이륙 시도를 억제했는가
#   B  액터 bias=호버     무작위 초기화의 추력 부족이 국소최적을 만들었는가
#   C  RDDPG seed 2       단일 Q RDDPG의 성공이 seed 견고한가
#   D  twin=max           축약 가설 (우선순위 낮음)
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=5
log(){ echo "[abcd] $1 $(date +'%m-%d %H:%M')"; }
COM="--episode_len 20 --max_steps 600000 --max_episodes 300000 --save_freq 50000 \
--warmup_steps 25000 --actor_delay 0 --seed 1"

log "A~D 학습 시작 (각 60만 스텝)"
nohup python -u train_phase2_td3.py --spoof none --zeta 1000 --twin_reduce none \
  $COM --run_name ab_A_zeta1k > logs_ab_A.out 2>&1 &
nohup python -u train_phase2_td3.py --spoof none --zeta 10000 --twin_reduce none \
  $COM --actor_init_bias 0.3333 --run_name ab_B_hoverbias > logs_ab_B.out 2>&1 &
nohup python -u train_phase2.py --critic true --adv_action_mode velocity --eta 2 \
  --zeta 10000 --twin_reduce none --critic_loss mse --lr_adv 1e-4 \
  --episode_len 20 --max_steps 600000 --max_episodes 300000 --save_freq 50000 \
  --warmup_steps 25000 --actor_delay 0 --seed 2 --run_name ab_C_rddpg_s2 \
  > logs_ab_C.out 2>&1 &
nohup python -u train_phase2_td3.py --spoof none --zeta 10000 --twin_reduce max \
  $COM --run_name ab_D_twinmax > logs_ab_D.out 2>&1 &
wait
log "학습 완료 — 이륙 판정"
python -u - > ab_takeoff.out 2>&1 <<'PY'
import numpy as np, sys, glob, re, os
sys.path.insert(0, os.path.abspath('..'))   # 저장소 루트 (robust_uav_rl 패키지의 부모)
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy
RUNS=[("A ζ=1000","ab_A_zeta1k",1000.0),("B 호버bias","ab_B_hoverbias",10000.0),
      ("C RDDPG s2","ab_C_rddpg_s2",10000.0),("D twin=max","ab_D_twinmax",10000.0)]
for nm,run,z in RUNS:
    env=JammingDroneEnv(target_pos=np.array([0,0,1.],dtype=np.float32),gui=False,
                        episode_len_sec=20.,zeta=z,randomize_target=True)
    S=[]
    for p in glob.glob(f"logs/{run}/checkpoints/*_s*k.pt"):
        m=re.search(r"_s(\d+)k\.pt$", os.path.basename(p))
        if m: S.append((int(m.group(1)), p))
    S=sorted(S)
    print(f"\n[{nm}]  (ζ={z:.0f}, {len(S)}개 체크포인트, 각 8ep)")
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
              f"  {'이륙' if r>=0.5 else '미이륙'}", flush=True)
    env.close()
PY
cat ab_takeoff.out
log "전체 종료"
