#!/bin/bash
# 백지 학습(w_rddpg / w_td3) 평가 — 스윕(블록7) → 매트릭스(블록9) → 자전·비대칭.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=6
log(){ echo "[w] $1 $(date +'%m-%d %H:%M')"; }

log "스윕 시작 (41후보 × 2런 × 3조건 × 50ep)"
python -u eval/select_checkpoint.py --run logs/w_rddpg logs/w_td3 \
  --zeta 10000 --episode_len 20 --episodes 50 --seed 7 --link > sel_w.out 2>&1
sed -n '/모델별 최선/,$p' sel_w.out
log "스윕 완료"

# ★선택된 정책이 실제로 이륙하는지 확인 — 이전에 스윕이 미이륙 정책을
#   "추락 0%"라는 이유로 최선으로 고른 사고가 있었다.
python -u - > w_takeoff.out 2>&1 <<'PY'
import numpy as np, sys
import os as _os; sys.path.insert(0, _os.path.abspath('..'))   # 저장소 루트 (cwd = 패키지 폴더)
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy
env=JammingDroneEnv(target_pos=np.array([0,0,1.],dtype=np.float32),gui=False,
                    episode_len_sec=20.,zeta=10000.,randomize_target=True)
for nm,ck in (("w_rddpg","logs/w_rddpg/checkpoints/selected.pt"),
              ("w_td3","logs/w_td3/checkpoints/selected.pt")):
    f,_=load_policy(ck,env); Z=[];T=[]
    for e in range(10):
        _,o,_=env.reset(seed=900_000+e); term=trunc=False
        while not(term or trunc):
            _,o,_,term,trunc,_=env.step(f(o), np.zeros(3,dtype=np.float32))
            Z.append(env._getDroneStateVector(0)[2])
        T.append(env.target_pos[2])
    print(f"  {nm}: 평균 고도 {np.mean(Z):.2f} m / 목표 고도 {np.mean(T):.2f} m "
          f"→ {'이륙 확인' if np.mean(Z) > 0.5*np.mean(T) else '★미이륙 의심'}")
env.close()
PY
cat w_takeoff.out
log "이륙 확인 완료"

python -u eval/evaluation_matrix.py --zeta 10000 --episode_len 20 \
  --episodes 500 --corner_episodes 60 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 \
  --policy RDDPG_scratch=logs/w_rddpg/checkpoints/selected.pt \
  --policy TD3_scratch=logs/w_td3/checkpoints/selected.pt \
  --policy RDDPG_warm=logs/v20_true/checkpoints/selected.pt \
  --policy TD3_warm=logs/v20_td3/checkpoints/selected.pt \
  --out eval_results/scratch.csv > eval_w.out 2>&1
log "매트릭스 완료"

python -u eval/mu_profile.py --zeta 10000 --episode_len 20 --episodes 60 --seed 9 \
  --victim logs/w_rddpg/checkpoints/selected.pt \
  --br logs/w_rddpg/checkpoints/selected.pt --include_baselines > mu_w.out 2>&1
log "전체 종료"
