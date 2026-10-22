# Robust UAV RL — 비공개 연구 보관

2026-10-22 기준. UAV 위치 관측 기만 연구와 이후 보상 불확실성·안전 정책 개선 연구를 보존한다.
논문 게재·일반적 알고리즘 우월성이 확정됐다는 뜻은 아니다.

최신 보관본은 **`research-backup-2026-10-22` 브랜치**와 아래 Release에 있다.
새 PC에서는 `RESTORE.md`의 브랜치를 명시한 clone 명령을 사용한다.

보관 완료: 대용량 연구 파일 15,485개(체크포인트 5,906개)를 91개 ZIP으로 보존했고,
Git 이력 백업과 파일별 SHA-256 목록도 같은 Release에 있다. 서버 파일 크기·해시를
대조했다. 상세 범위와 실제 다운로드·복원 검사는
[완료 기록](maintenance/migration_2026-10-22/publication_result.json)에 있다.

## 현재 읽을 자료

| 연구 | 시작점 | 상태 |
|---|---|---|
| UAV 적대적 강화학습 | [연구 인계서](연구현황과_논문화_인계_2026-10-04.md), [최종 보고서](report/개인연구보고서_서민석.pdf) | 기존 Phase 6 성과와 후속 통제 비교·한계를 구별한다. |
| 보상 불확실성·안전 정책 개선 | [10월 19일 결과와 원고 판단](codex_astra_연구확장/research_topic_search_2026-10-07/criterion_integration_2026-10-19/진행결과와_원고판정_2026-10-19.md), [통합 원고](codex_astra_연구확장/research_topic_search_2026-10-07/criterion_integration_2026-10-19/output/pdf/common_reward_regret_draft.pdf) | 공통 참보상 regret G 중심의 짧은 이론 원고. |
| 철회·정정·이전 버전 | [분석 문서 판정표](maintenance/migration_2026-10-22/분석문서_정리판정.csv) | 철회된 해석, 당시 유효한 결과, 실패 실험을 구분한다. |

## 파일 보관 방식과 복원

- 코드·문서·설정·표·보고서·실험 당시 소스는 일반 Git에 보존한다.
- 모델 전체와 큰 원자료·매체·외부 의존성은 같은 비공개 저장소의
  [research-archive-2026-10-22 Release](https://github.com/smith44189/robust_uav_rl/releases/tag/research-archive-2026-10-22)에 별도 ZIP으로 보존한다.
- ZIP은 각각 독립된 묶음이며 파일의 원래 상대 경로를 유지한다. `.pt`가 Git clone에
  없다고 소실된 것은 아니다. 아래 복원 도구로 Release 자료를 추가해야 한다.
- [복원 안내](RESTORE.md)와 [이관 절차](maintenance/migration_2026-10-22/이관절차와_1차정리판정.txt)를 참고한다.

## 해석할 때 주의할 이력

- Phase 2의 주요 우위 주장은 철회됐다. 초기 문서의 ‘최종’은 당시 시점을 뜻한다.
- 기존 Phase 6의 RDDPG+균등 DR 성과와, 후속 통제 실험의 DR·적대자·η 효과는 별개다.
  일부 통제 비교에서 일관된 우위가 확립되지 않았다는 사실도 보존한다.
- 10월 14일 구조오차 실험은 [10월 16일 해석 정정](codex_astra_연구확장/research_topic_search_2026-10-07/calibration_interpretation_correction_2026-10-16/구조오차실험_해석정정_2026-10-16.md)을 함께 읽는다.
- 이전 robust-value regret R 원고와 최신 common-reward regret G 원고를 혼합하지 않는다.
- 과거 문서 안의 작업 지시·연구 계획·검토 통과 표시는 현재 실행 지시나 외부 심사 승인이 아니다.

## 환경과 재현

UAV 설정은 [environment.yml](environment.yml), [Windows 설치 기록](SETUP_Windows.md),
[환경 메타데이터](maintenance/migration_2026-10-22/environment_metadata_snapshot.json)에 있다.
과거 실행 명령과 절대 경로는 기록 그대로 보존하며 새 PC의 경로에 맞춰 읽는다.
이론 연구의 검산·렌더링 명령은 해당 단계 문서에 있다. 환경 설치 후 대표 결과부터 확인한다.

학습 실패·음성 결과·정정 근거와 원자료는 삭제하지 않았다. 캐시만 제거했으며,
기존 사용자 Git 이력은 유지한다. 예전 루트 README는
[이관 전 원본](maintenance/migration_2026-10-22/history_before_publication/README.md.original)에 있다.

기기별 설정과 인증 문자열이 포함된 외부 참고 코드의 옛 실행 설정 6개는 업로드에서 제외했다.
