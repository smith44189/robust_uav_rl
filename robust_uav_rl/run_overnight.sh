#!/bin/bash
# 야간 파이프라인 — 학습 12런이 모두 끝나면 스윕 → 매트릭스 → 방향 비대칭까지 진행.
#
# ★대기 조건은 스크립트명이 아니라 실제 파이썬 학습 프로세스로 잡는다
#   (pkill/pgrep -f 가 자기 명령줄을 매칭해 셸을 죽인 사고가 두 번 있었다).
# ★스윕 에피소드를 30으로 낮췄다 — 후보가 410개(10런 × 41)로 많아 50이면
#   3시간을 넘는다. 20은 선택 편향이 컸던 값이므로 그 사이를 택했다.
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=6
log(){ echo "[night] $1 $(date +'%m-%d %H:%M')"; }

while pgrep -f "^python -u train_phase2" > /dev/null; do sleep 180; done
log "학습 12런 완료"
# run_final_z.sh의 이륙 판정(python -u -)이 돌고 있으면 끝날 때까지 대기.
while pgrep -f "^python -u -" > /dev/null; do sleep 120; done
log "이륙 판정 완료 — 스윕 시작"

# 1) 스윕 — 이륙 필터 포함. ζ=1000 런 10개만 (흡수 탐침은 별도).
python -u eval/select_checkpoint.py \
  --run logs/f_rddpg_s1 logs/f_rddpg_s2 logs/f_rddpg_s3 logs/f_rddpg_s4 logs/f_rddpg_s5 \
        logs/f_td3_s1 logs/f_td3_s2 logs/f_td3_s3 logs/f_td3_s4 logs/f_td3_s5 \
  --zeta 1000 --episode_len 20 --episodes 30 --seed 7 --link \
  --min_alt_ratio 0.5 > sel_f.out 2>&1
sed -n '/모델별 최선/,$p' sel_f.out
log "스윕 완료"

# 2) 500ep 매트릭스 — 보고 블록 9, 모서리 선택 블록 7.
python -u eval/evaluation_matrix.py --zeta 1000 --episode_len 20 \
  --episodes 500 --corner_episodes 40 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 \
  --policy RDDPG_s1=logs/f_rddpg_s1/checkpoints/selected.pt \
  --policy RDDPG_s2=logs/f_rddpg_s2/checkpoints/selected.pt \
  --policy RDDPG_s3=logs/f_rddpg_s3/checkpoints/selected.pt \
  --policy RDDPG_s4=logs/f_rddpg_s4/checkpoints/selected.pt \
  --policy RDDPG_s5=logs/f_rddpg_s5/checkpoints/selected.pt \
  --policy TD3_s1=logs/f_td3_s1/checkpoints/selected.pt \
  --policy TD3_s2=logs/f_td3_s2/checkpoints/selected.pt \
  --policy TD3_s3=logs/f_td3_s3/checkpoints/selected.pt \
  --policy TD3_s4=logs/f_td3_s4/checkpoints/selected.pt \
  --policy TD3_s5=logs/f_td3_s5/checkpoints/selected.pt \
  --out eval_results/final_z1k.csv > eval_f.out 2>&1
log "500ep 매트릭스 완료"

# 3) 방향 비대칭 — 8모서리 × 10정책, 보고 블록 9.
python -u - > corner_f.out 2>&1 <<'PY'
import numpy as np, sys, itertools
import os as _os; sys.path.insert(0, _os.path.abspath('..'))   # 저장소 루트 (cwd = 패키지 폴더)
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy
env=JammingDroneEnv(target_pos=np.array([0,0,1.],dtype=np.float32),gui=False,
                    episode_len_sec=20.,zeta=1000.,randomize_target=True)
box=np.array([1.,1.,.3],dtype=np.float32); S=list(itertools.product([1,-1],repeat=3))
print(f"  {'정책':<12}"+"".join(f"{str(s):>13}" for s in S)+f"{'최악':>14}{'비대칭':>8}")
for tag in ("rddpg","td3"):
    for i in (1,2,3,4,5):
        ck=f"logs/f_{tag}_s{i}/checkpoints/selected.pt"
        try: f,_=load_policy(ck,env)
        except Exception as e: print(f"  f_{tag}_s{i}: 건너뜀 ({e})"); continue
        r={}
        for s_ in S:
            t=np.asarray(s_,dtype=np.float32)*box; tk=[];sv=[]
            for e in range(40):
                _,o,_=env.reset(seed=900_000+e); c=0.;k=0;term=trunc=False
                while not(term or trunc):
                    _,o,_,term,trunc,_=env.step(f(o),t); c+=env._last_c_track;k+=1
                tk.append(c/k); sv.append(not term)
            m=np.array(sv)
            r[s_]=float(np.array(tk)[m].mean()) if m.any() else float('nan')
        w=max(r,key=lambda k:(r[k] if r[k]==r[k] else -1))
        print(f"  {tag}_s{i:<8}"+"".join(f"{r[s]:>13.2f}" for s in S)
              +f"{str(w):>14}{max(r.values())/min(r.values()):>7.1f}x", flush=True)
env.close()
PY
cat corner_f.out
log "전체 종료"
