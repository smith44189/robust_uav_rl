#!/bin/bash
# 에피소드 단위 잠재변수 z — 적대자의 혼합전략을 학습되게. 2026-08-27.
#
# ■ gauss_s1~5(스텝 단위 가우시안)와 --adv_episode_z 하나만 다르다.
#   그쪽은 학습 신뢰성을 크게 개선했으나(수렴 실패율 0%) 방향 붕괴는 못 풀었다
#   (집중도 0.770, 결정론 0.710 대비 개선 없음).
#   원인은 적분 구조다 — mu = sum(mudot*dt) 에서 매 스텝 새로 뽑은 노이즈는
#   +와 -가 상쇄되어 sqrt(43)=6.6 배로만 자라고, 평균은 43배로 자라 방향을 지배한다.
#   z 를 에피소드당 한 번만 뽑아 내내 고정하면 상쇄가 없어져 평균과 대등해진다.
#
# ■ 학습 없이 확인한 전제 (43스텝 200에피소드)
#     스텝 노이즈만  집중도 0.34  ||mu|| 0.264
#     + 에피소드 z   집중도 0.18  ||mu|| 0.933   (완전균등 0.125)
#
# ■ 판정 기준
#     방향 집중도       0.770 -> 0.3 이하면 성공
#     ||mu|| 정상상태   0.65 보다 올라가야 함 (더 떨어지면 무작위 걷기 퇴화)
#     worst_corner     23.41 개선. 11.34(적대자+DR)에 근접하면 DR 대체 성공
#     수렴 실패율       0% 유지
#
# ■ 무엇을 가르는 실험인가
#   학습된 적대자가 8개 박스 모서리 중 하나로 붕괴한다 (집중도 η=2에서 0.710,
#   η=0에서 0.894, 완전균등이면 0.125). η를 없애도 붕괴가 남았으므로 원인은
#   H∞ 항이 아니라 결정론성이다 — 제로섬 게임은 일반적으로 순수전략 균형이
#   없는데 DDPG/TD3 계열 결정론적 정책은 혼합전략을 표현할 수 없다.
#
#   모서리 DR 은 그 혼합전략을 손으로 만들어 준 것이고(그래서 "작위적"이라는
#   지적을 받았다), 이 실험은 그것을 학습되게 만든다.
#
#   ★핵심 질문: 확률적 적대자가 모서리 DR 을 대체하는가?
#
# ■ 비교 대상 — 학습 설정이 완전히 같아야 한다 (이 스크립트의 존재 이유)
#   기존 세 군의 실제 명령을 run_dr.sh / run_dr_more.sh / run_final_z.sh 에서
#   대조했고, 체크포인트 메타데이터(critic_mode/adv_action_mode/twin_reduce/
#   critic_loss)로도 일치를 확인했다.
#
#     dr_rddpg_s1~8  적대자 + 모서리 DR   ← 아래 RC + --dr_corner_prob 0.3
#     f_rddpg_s1~5   적대자만             ← 아래 RC 와 완전히 동일
#     f_td3_s1~5     둘 다 없음           ← train_phase2_td3.py, --spoof none
#     epz_s1~5     확률적 적대자        ← 아래 RC + --adv_stochastic   (이 실행)
#
#   즉 gauss 는 f_rddpg 와 **--adv_stochastic 하나만 다르다.** DR 은 없다
#   (--dr_corner_prob 기본값 0.0, 명시적으로 주지 않는다).
#
# ■ 인자를 전부 명시하는 이유
#   train_phase2.py 의 기본값은 확정 레시피와 다르다 —
#   critic=both / position / eta=10 / 8초 / twin=min / actor_delay=20000 /
#   warmup=1000. 기본값에 기대면 조용히 다른 실험이 된다.
#   (warmstart 는 기본 None = 백지 학습. Phase 3.5 §4 에서 제거 확정.)

cd "$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUTF8=1

log(){ echo "[epz] $1 $(date +'%m-%d %H:%M')"; }

# f_rddpg_s1~5 (적대자만) 와 동일한 레시피. Phase4_사양 §6 확정값.
RC="--critic true --adv_action_mode velocity --eta 2 --zeta 1000 --twin_reduce none \
--critic_loss mse --lr_adv 1e-4 --episode_len 20 --max_steps 2000000 \
--max_episodes 300000 --save_freq 50000 --warmup_steps 25000 --actor_delay 0"

log "확률적 적대자 seed 1~5 — DR 없음, 5런 동시, 약 8~9시간 예상"
for S in 1 2 3 4 5; do
  nohup python -u train_phase2.py $RC --adv_stochastic --adv_episode_z --seed $S --run_name epz_s$S \
    > logs_epz_s$S.out 2>&1 &
done
wait
log "학습 완료 — 체크포인트 선택 (블록 7, 이륙 필터 필수)"

python -u eval/select_checkpoint.py \
  --run logs/epz_s1 logs/epz_s2 logs/epz_s3 logs/epz_s4 logs/epz_s5 \
  --zeta 1000 --episode_len 20 --episodes 30 --seed 7 --link --min_alt_ratio 0.5 \
  > sel_epz.out 2>&1
sed -n '/모델별 최선/,$p' sel_epz.out
log "스윕 완료"

# 판정 지표 ① 방향 집중도 — 기준선 f_rddpg(η=2) 평균 0.710, 완전균등 0.125
log "방향 집중도 측정"
DIRARGS=""
for S in 1 2 3 4 5; do
  [ -f logs/epz_s$S/checkpoints/selected.pt ] && \
    DIRARGS="$DIRARGS --policy epz_s$S=logs/epz_s$S/checkpoints/selected.pt"
done
python -u eval/mu_direction.py --episode_len 20 --zeta 1000 --episodes 40 --seed 7 \
  $DIRARGS \
  --policy RDDPG_s1=logs/f_rddpg_s1/checkpoints/selected.pt \
  --policy RDDPG_s3=logs/f_rddpg_s3/checkpoints/selected.pt \
  > dir_epz.out 2>&1
sed -n '/모서리 분포/,$p' dir_epz.out

# 판정 지표 ② 성능 — 기존 표와 같은 프로토콜 (500ep, 보고 블록 9, 모서리 블록 7×40ep)
log "성능 매트릭스"
MATARGS=""
for S in 1 2 3 4 5; do
  [ -f logs/epz_s$S/checkpoints/selected.pt ] && \
    MATARGS="$MATARGS --policy epz_s$S=logs/epz_s$S/checkpoints/selected.pt"
done
python -u eval/evaluation_matrix.py --zeta 1000 --episode_len 20 \
  --episodes 500 --corner_episodes 40 --corner_select_seed 7 --seed 9 \
  --worst_corner --drift_rate 1.0 $MATARGS \
  --out eval_results/epz.csv > eval_epz.out 2>&1
log "전체 완료"

# ※ 표를 만들 때는 Phase 3.5 §15 판독 규칙 B 를 먼저 적용하고 n 을 함께 표기할 것
#    (clean 추종비용 ≥ 8.0  또는  worst_corner 추락률 ≥ 15% 배제)
