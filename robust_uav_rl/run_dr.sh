#!/bin/bash
# 모서리 domain randomization 실험 — 세 갈래.
#
#   RDDPG+DR : 학습된 적대자 + 확률 0.3으로 무작위 모서리 스크립트 (제안된 개입)
#   TD3+DR   : ★대조군★ 적대적 학습 없이 DR만. DR만으로 같은 효과가 나면
#              "이 위협 모델에서는 적대적 학습보다 DR이 낫다"가 결론이 된다.
#   (기존)    : f_rddpg_s*, f_td3_s* 가 DR 없는 대조군 역할 — 재실행 불필요
#
# ■ 이 개입이 겨냥하는 것 (n=5 실측)
#   방향 비대칭: RDDPG 평균 3.6배 (최대 8.8배) vs TD3 1.4배
#   worst_corner 추종비용: RDDPG 29.40 vs TD3 22.43 (1.31배 열세)
# ■ 겨냥하지 않는 것
#   clean 5.1배 열세 — DR은 오히려 더 보수적으로 만들어 악화 가능
# 스크립트 자신이 있는 폴더(=robust_uav_rl 패키지 폴더)로 이동한다.
# Ubuntu 절대경로를 박아두면 다른 PC에서 못 돈다 (Windows 이전 시 실제로 깨졌다).
cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
log(){ echo "[dr] $1 $(date +'%m-%d %H:%M')"; }
RC="--critic true --adv_action_mode velocity --eta 2 --zeta 1000 --twin_reduce none \
--critic_loss mse --lr_adv 1e-4 --episode_len 20 --max_steps 2000000 \
--max_episodes 300000 --save_freq 50000 --warmup_steps 25000 --actor_delay 0 \
--dr_corner_prob 0.3"
TC="--spoof none --zeta 1000 --twin_reduce none --episode_len 20 --max_steps 2000000 \
--max_episodes 300000 --save_freq 50000 --warmup_steps 25000 --actor_delay 0 \
--dr_corner_prob 0.3"

log "DR 실험 6런 시작 (RDDPG+DR × 3, TD3+DR × 3)"
for S in 1 2 3; do
  nohup python -u train_phase2.py $RC --seed $S --run_name dr_rddpg_s$S \
    > logs_dr_rddpg_s$S.out 2>&1 &
  nohup python -u train_phase2_td3.py $TC --seed $S --run_name dr_td3_s$S \
    > logs_dr_td3_s$S.out 2>&1 &
done
wait
log "학습 완료 — 스윕"

python -u eval/select_checkpoint.py \
  --run logs/dr_rddpg_s1 logs/dr_rddpg_s2 logs/dr_rddpg_s3 \
        logs/dr_td3_s1 logs/dr_td3_s2 logs/dr_td3_s3 \
  --zeta 1000 --episode_len 20 --episodes 30 --seed 7 --link \
  --min_alt_ratio 0.5 > sel_dr.out 2>&1
sed -n '/모델별 최선/,$p' sel_dr.out
log "스윕 완료"

# 6정책(DR) + 기존 6정책(DR 없음, seed 1~3) = 12정책 한 표에.
python -u eval/evaluation_matrix.py --zeta 1000 --episode_len 20 \
  --episodes 500 --corner_episodes 40 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 \
  --policy RDDPG_DR_s1=logs/dr_rddpg_s1/checkpoints/selected.pt \
  --policy RDDPG_DR_s2=logs/dr_rddpg_s2/checkpoints/selected.pt \
  --policy RDDPG_DR_s3=logs/dr_rddpg_s3/checkpoints/selected.pt \
  --policy TD3_DR_s1=logs/dr_td3_s1/checkpoints/selected.pt \
  --policy TD3_DR_s2=logs/dr_td3_s2/checkpoints/selected.pt \
  --policy TD3_DR_s3=logs/dr_td3_s3/checkpoints/selected.pt \
  --policy RDDPG_s1=logs/f_rddpg_s1/checkpoints/selected.pt \
  --policy RDDPG_s2=logs/f_rddpg_s2/checkpoints/selected.pt \
  --policy RDDPG_s3=logs/f_rddpg_s3/checkpoints/selected.pt \
  --policy TD3_s1=logs/f_td3_s1/checkpoints/selected.pt \
  --policy TD3_s2=logs/f_td3_s2/checkpoints/selected.pt \
  --policy TD3_s3=logs/f_td3_s3/checkpoints/selected.pt \
  --out eval_results/dr.csv > eval_dr.out 2>&1
log "매트릭스 완료"

# 방향 비대칭 — DR이 비대칭을 실제로 줄였는지가 이 실험의 1차 판정 기준.
python -u - > corner_dr.out 2>&1 <<'PY'
import numpy as np, sys, itertools
import os as _os; sys.path.insert(0, _os.path.abspath('..'))   # 저장소 루트 (cwd = 패키지 폴더)
from robust_uav_rl.envs import JammingDroneEnv
from robust_uav_rl.eval.evaluation_matrix import load_policy
env=JammingDroneEnv(target_pos=np.array([0,0,1.],dtype=np.float32),gui=False,
                    episode_len_sec=20.,zeta=1000.,randomize_target=True)
box=np.array([1.,1.,.3],dtype=np.float32); S=list(itertools.product([1,-1],repeat=3))
print(f"  {'정책':<16}{'최악':>14}{'최선':>10}{'비대칭':>9}")
for run in ("dr_rddpg_s1","dr_rddpg_s2","dr_rddpg_s3","dr_td3_s1","dr_td3_s2",
            "dr_td3_s3","f_rddpg_s1","f_rddpg_s2","f_rddpg_s3","f_td3_s1",
            "f_td3_s2","f_td3_s3"):
    ck=f"logs/{run}/checkpoints/selected.pt"
    try: f,_=load_policy(ck,env)
    except Exception as e: print(f"  {run}: 건너뜀"); continue
    r={}
    for s_ in S:
        t=np.asarray(s_,dtype=np.float32)*box; tk=[];sv=[]
        for e in range(40):
            _,o,_=env.reset(seed=900_000+e); c=0.;k=0;term=trunc=False
            while not(term or trunc):
                _,o,_,term,trunc,_=env.step(f(o),t); c+=env._last_c_track;k+=1
            tk.append(c/k); sv.append(not term)
        m=np.array(sv); r[s_]=float(np.array(tk)[m].mean()) if m.any() else float('nan')
    print(f"  {run:<16}{max(r.values()):>14.2f}{min(r.values()):>10.2f}"
          f"{max(r.values())/min(r.values()):>8.1f}x", flush=True)
env.close()
PY
cat corner_dr.out
log "전체 종료"
