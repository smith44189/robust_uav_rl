# Robust Adversarial RL for UAV under GPS Spoofing

GPS 스푸핑(관측 기만) 하에서 강인한 UAV 추종 정책을 2인 제로섬 적대적 RL로 학습하는 연구.
지도: 이동환 교수님(KAIST). 기반 논문: RDDPG(arXiv:2502.21057), MMDDPG(arXiv:2603.12110),
Log-barrier LP(ICLR 2026).

> **이 파일은 색인이다.** 연구 내용은 아래 문서 지도를 따라갈 것.
> 결론이 여러 번 뒤집혔으므로 **반드시 시간순으로 읽어야 한다** — 뒤집힌 결론이
> 앞 문서에 그대로 남아 있다.

---

## 현재 상태 (2026-08-21 기준)

**주장**: 학습된 적대자와 모서리 domain randomization을 **함께** 쓴 정책이 강한 공격에서
plain TD3를 2배 앞선다. 어느 하나만으로는 안 되고, **적대자 단독은 baseline보다 나쁘다.**

| 학습 구성 | worst_corner 스텝당 추종비용 |
|---|---|
| **적대자 + 모서리 DR (Ours)** | **11.34 ± 3.80** |
| 모서리 DR만 | 21.24 ± 0.93 |
| 적대자만 (RDDPG) | 24.97 ± 3.56 ← baseline보다 나쁨 |
| 둘 다 없음 (plain TD3) | 22.47 ± 1.85 |

전선이 공격 강도에 대해 단조 이동한다 — clean에서 지고(0.38배), 은밀 drift에서 비기고,
drift 1.0에서 1.87배·worst_corner에서 1.98배 이긴다.

**기제**: 정적 μ는 원리적으로 식별 불가능(bias ≥ ‖μ‖). rate 제약이 강제하는 램프 구간의
μ̇만 관측 가능하고(선형 프로브 R²=0.894), 방어는 전적으로 여기에 의존한다.

**대가**: clean 2.6배 열세 / 추락률 14배 / **수렴 실패율 25~37.5%**.

**다음 작업**: 속도 채널까지 오염시키는 정합적 기만 실험(§`26.8.21_논문미팅_자료.md` 3장).
그다음 EKF innovation + 기압계 도입, 박스 제거와 묶어서.

---

## 실행 환경

**[SETUP_Windows.md](SETUP_Windows.md)** 를 볼 것. 요약:

```powershell
conda env create -f environment.yml
conda activate uav
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e gym-pybullet-drones --no-build-isolation --no-deps
```

전체 동결은 `requirements-freeze.txt`.

### ★ 시뮬레이터 핀 — 반드시 지킬 것

```
https://github.com/learnsyslab/gym-pybullet-drones   @  24fccff   (2026-08-22)
```

원본 upstream(`utiasDSL/gym-pybullet-drones`)이 **아니라 learnsyslab fork**이며,
173개 런 전체가 이 커밋에서 학습·평가되었다. 로컬 소스를 fork 히스토리와 바이트 단위로
대조해 확정했다(`24fccff`에서 `gym_pybullet_drones/` 차이 0건). 로컬 수정은 0건이므로
`git clone` + `git checkout 24fccff` 로 정확히 복원된다.

> **`9bc12bc`가 아니다.** 그 커밋(2026-05-31)과의 사이에 `envs/BaseAviary.py`(물리 코어)와
> `control/DSLPIDControl.py`가 바뀌었고 `MRAC.py`→`MRACControl.py` 개명, `CFAviary.py`
> 삭제가 있었다. 잘못 checkout하면 체크포인트 재평가 숫자가 어긋난다.

---

## 문서 지도 (시간순)

**★** = 현행 정본 / **⚠** = 결론이 이후에 뒤집힘 / *(대체됨)* = 후속 문서로 완전 대체

| 날짜 | 문서 | 상태 |
|---|---|---|
| 07-10 | [코드_수행계획서_v1.md](코드_수행계획서_v1.md) | *(대체됨 → v2)* 최초 전체 계획 |
| 07-10 | [Phase2_평가설계_근거.md](Phase2_평가설계_근거.md) | BR 평가·DR baseline의 문헌 근거. §2.3 가설은 이후 철회 |
| 07-13 | [코드_수행계획서_v2.md](코드_수행계획서_v2.md) | 전체 계획 개정 2판. Phase 구조는 유효, Phase 2~3 결론은 무효 |
| 07-13 | [Phase2_수행계획서_v1.md](Phase2_수행계획서_v1.md) | *(대체됨 → v2)* |
| 07-13 | [Phase2_수행계획서_v2.md](Phase2_수행계획서_v2.md) | Phase 2 사양. 검증기준 §7은 이후 미달 |
| 07-13 | [Phase2_작업지시_비대칭critic_2026-07-13.md](Phase2_작업지시_비대칭critic_2026-07-13.md) | `critic_mode` 3단 ablation 도입 지시서. 예측은 반증됨 |
| 07-14 | [Phase2_결과정리.md](Phase2_결과정리.md) | **⚠ 전면 무효.** "(c) both가 worst-case에서 압도"는 8/06에 철회됨 |
| 07-15 | [presentation/Pitch_Script.md](presentation/Pitch_Script.md) | 경연 5분 발표 대본 |
| 07-28 | [26 7 28 이동환 교수님 2nd 미팅.txt](26%207%2028%20이동환%20교수님%202nd%20미팅.txt) | 2차 미팅 준비 메모 |
| 08-03 | [Phase3_결과정리.md](Phase3_결과정리.md) | **⚠ ζ 결론 역전.** log-barrier 발산 규명은 유효, ζ=10000 처방은 8/17에 뒤집힘 |
| 08-06 | [Phase2_재검증_zeta10000.md](Phase2_재검증_zeta10000.md) | **§5-E가 최종**(앞 절은 시간순으로 뒤집힌 내용). ζ=10000 조건 자체는 이후 폐기 |
| 08-17 | [Phase3.5_결과정리.md](Phase3.5_결과정리.md) | **★ 현행 결과 정본.** μ→μ̇, ζ=1000 복원, warmstart 제거, 모서리 DR, 기제 규명(§17) |
| 08-19 | [Phase4_진입_전_현재모델_사양.md](Phase4_진입_전_현재모델_사양.md) | **★ 현행 모델 사양 정본.** 이 문서만 보고 재현 가능해야 한다 |
| 08-21 | [26.8.21_논문미팅_자료.md](26.8.21_논문미팅_자료.md) | **★** 논문미팅 자료 + 다음 방향(2장) + 다음 실험(3장) |
| 08-21 | [발표자료_수정안_2026-08-21.md](발표자료_수정안_2026-08-21.md) | **★** 중간발표 PPT 정정안(사실 오류 3건 포함) |
| 08-25 | [SETUP_Windows.md](SETUP_Windows.md) | **★** Ubuntu→Windows 이전 기록·환경 구축 |
| 08-25 | [references/README.md](references/README.md) | **★** 참고문헌 색인 — 역할·검증 상태·추가로 받아야 할 목록 |

### 결론이 뒤집힌 지점 (읽기 전 알아둘 것)

| 시기 | 그때의 결론 | 현재 |
|---|---|---|
| 07-14 | (c) unbiased 비대칭 critic이 기여한다 | **지지 안 됨.** 확정 모델은 (b) `true`. 이유는 Phase4 사양 §2.2-a |
| 07-14 | 적대적 학습 > DR (교차 구조) | **철회.** 공정 baseline(단일 Q TD3) 도입 후 성립 안 함 |
| 08-03 | ζ=1000이 자살 임계값을 만든다 → 10000으로 | **역전.** 20초 조건에서 ζ=10000은 이륙을 차단. **ζ=1000(논문값)이 정답** |
| 08-06 | η는 논문값 10으로 복원 | **무효.** `η² < α = 10` 조건에서 **η=2 확정** |
| ~08-12 | 적대자 행동 = μ(위치) | **μ̇(속도)로 재매개화.** rate 제약을 행동 공간 정의로 흡수 |
| ~08-12 | warm-start + actor_delay로 안정화 | **둘 다 제거.** warmstart가 붕괴율 5.9%→73~91% |
| ~08-17 | worst-case는 BR 공격자로 측정 | **worst_corner(8모서리 전수)로 대체.** BR이 손으로 짠 공격보다 약함 |

---

## 디렉토리

```
robust_uav_rl/                      ← 저장소 루트
├── gym-pybullet-drones/            ← 미추적. 시뮬레이터(위 핀 참조)
├── references/                     ← 참고 논문 PDF (주제별 6폴더 + README.md 색인)
├── presentation/                   ← 발표자료
└── robust_uav_rl/                  ← 연구 코드 패키지
    ├── envs/       jamming_drone_env.py (Phase 2~), adversarial_drone_env.py (Phase 1)
    ├── algos/      rddpg_asym.py, td3_baseline.py, networks.py, replay_buffer.py
    ├── eval/       evaluation_matrix.py, select_checkpoint.py, mu_sweep.py, …
    ├── train_phase2.py / train_phase2_td3.py / train_best_response.py
    ├── run_*.sh    실험 실행 스크립트 (스크립트 자기 위치 기준으로 동작)
    ├── logs/            ← 미추적. 173런·5.9GB. git이 아니라 디스크로 옮길 것
    ├── research_records/ ← 미추적. 콘솔 로그 408개. 문서가 근거로 인용함
    └── eval_results/    ← 추적됨. 평가 결과 CSV (CRLF가 원본 — .gitattributes 참조)
```

**`logs/`와 `research_records/`는 git에 없다.** 백업을 별도로 유지할 것 —
없으면 재평가·이어학습·논문 그림 재생성이 불가능하다.
