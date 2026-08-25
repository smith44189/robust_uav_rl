#!/bin/bash
# 3-seed 최종 파이프라인 — v20_true_s2 완주 → 스윕 → 6정책 통합 매트릭스.
# 앞선 seed 1/3 평가(run_seed13_eval.sh)와 v20_true_s2 학습이 끝날 때까지 대기.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=6
log(){ echo "[final3] $1 $(date +'%m-%d %H:%M')"; }

# ★자기 자신을 잡지 않도록 스크립트명이 아니라 실제 파이썬 프로세스를 본다
#   (이전에 pkill -f 가 자기 명령줄을 매칭해 셸을 죽인 적이 있다).
while pgrep -f "train_phase2.py.*v20_true_s2" > /dev/null; do sleep 120; done
log "v20_true_s2 학습 완료"
while pgrep -f "eval/select_checkpoint.py|eval/evaluation_matrix.py" > /dev/null; do sleep 120; done
log "앞선 seed 1/3 평가 완료 — 최종 단계 시작"

python -u eval/select_checkpoint.py --run logs/v20_true_s2 \
  --zeta 10000 --episode_len 20 --episodes 50 --seed 7 --link > sel_s2.out 2>&1
sed -n '/모델별 최선/,$p' sel_s2.out
log "s2 스윕 완료"

# 6정책 = RDDPG 3seed + TD3 3seed. 보고 블록 9, 모서리 선택 블록 7.
python -u eval/evaluation_matrix.py --zeta 10000 --episode_len 20 \
  --episodes 500 --corner_episodes 60 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 \
  --policy RDDPG_s1=logs/v20_true/checkpoints/selected.pt \
  --policy RDDPG_s2=logs/v20_true_s2/checkpoints/selected.pt \
  --policy RDDPG_s3=logs/v20_true_s3/checkpoints/selected.pt \
  --policy TD3_s1=logs/v20_td3/checkpoints/selected.pt \
  --policy TD3_s2=logs/v20_td3_s2/checkpoints/selected.pt \
  --policy TD3_s3=logs/v20_td3_s3/checkpoints/selected.pt \
  --out eval_results/seed3_final.csv > eval_final3.out 2>&1
log "3-seed 통합 매트릭스 완료"

# 방향 비대칭의 seed 재현성 — 6정책 × 8모서리, 보고 블록 9.
python -u - > corner_3seed.out 2>&1 <<'PY'
import numpy as np, sys, itertools
import os as _os; sys.path.insert(0, _os.path.abspath('..'))   # 저장소 루트 (cwd = 패키지 폴더)
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy
env=JammingDroneEnv(target_pos=np.array([0,0,1.],dtype=np.float32),gui=False,
                    episode_len_sec=20.,zeta=10000.,randomize_target=True)
box=np.array([1.,1.,.3],dtype=np.float32)
CK={"RDDPG_s1":"logs/v20_true/checkpoints/selected.pt",
    "RDDPG_s2":"logs/v20_true_s2/checkpoints/selected.pt",
    "RDDPG_s3":"logs/v20_true_s3/checkpoints/selected.pt",
    "TD3_s1":"logs/v20_td3/checkpoints/selected.pt",
    "TD3_s2":"logs/v20_td3_s2/checkpoints/selected.pt",
    "TD3_s3":"logs/v20_td3_s3/checkpoints/selected.pt",
    "phase1_RDDPG(학습전)":"logs/phase1_rddpg_v3/checkpoints/rddpg_final.pt",
    "phase1_TD3(학습전)":"logs/phase1_td3/checkpoints/td3_ep3000.pt"}
S=list(itertools.product([1,-1],repeat=3))
print(f"  {'정책':<20}" + "".join(f"{str(s):>13}" for s in S) + f"{'최악':>14}{'비대칭':>8}")
for nm,ck in CK.items():
    f,_=load_policy(ck,env); r={}
    for s_ in S:
        t=np.asarray(s_,dtype=np.float32)*box; tk=[];sv=[]
        for e in range(60):
            _,o,_=env.reset(seed=900_000+e); c=0.;k=0;term=trunc=False
            while not(term or trunc):
                _,o,_,term,trunc,_=env.step(f(o),t); c+=env._last_c_track;k+=1
            tk.append(c/k); sv.append(not term)
        m=np.array(sv); r[s_]=float(np.array(tk)[m].mean())
    w=max(r,key=r.get)
    print(f"  {nm:<20}" + "".join(f"{r[s]:>13.2f}" for s in S)
          + f"{str(w):>14}{max(r.values())/min(r.values()):>7.1f}x", flush=True)
env.close()
PY
cat corner_3seed.out
log "방향 비대칭 seed 재현성 완료 — 전체 종료"
