# 비공개 연구 보관 자료 복원

2026-10-22. 코드·문서와 모델·원자료를 같은 저장소의 Git 및 Release에 나누어 보존한다.
현재 PC의 연구 원본은 유지한다. 캐시와 기기별 설정은 연구 자료 복원 대상에서 제외한다.

## 1. 코드·문서 받기

```powershell
git clone -c core.longpaths=true --branch research-backup-2026-10-22 https://github.com/smith44189/robust_uav_rl.git
cd robust_uav_rl
```

비공개 저장소이므로 본인 GitHub 계정으로 인증해야 한다.
최신 보관본은 `research-backup-2026-10-22` 브랜치다. 기본 `main`에 대한 대량 직접
반영은 자동 승인 심사에서 거부되어, 기존 기본 브랜치를 변경하지 않는 보관 브랜치를 사용한다.

## 2. 모델·큰 원자료 받기

Python 3.10 이상과 Git이 필요하다. 추가 Python 패키지는 필요 없다.
Git Credential Manager의 기존 GitHub 로그인을 사용하며 인증 정보를 출력·저장하지 않는다.

```powershell
python -B -X utf8 maintenance/migration_2026-10-22/restore_assets.py
```

[보관 Release](https://github.com/smith44189/robust_uav_rl/releases/tag/research-archive-2026-10-22)의
`archive_manifest.json`을 읽고, ZIP을 하나씩 다운로드·검증·복원한다. 원래 상대 경로를
사용하므로 모델이 `robust_uav_rl/logs/` 또는 `experiments/`의 원래 위치로 돌아간다.
이미 존재하는 파일은 해시가 같을 때만 건너뛰며 다른 파일을 덮어쓰지 않는다.
실패·중단 실험도 이력 자료에 포함되며 최신 성능의 근거로 자동 채택하지 않는다.

특정 ZIP만 필요하면 `--part models-001.zip`처럼 이름을 지정한다. 실제 이름은
Release의 manifest에서 확인한다. 수동으로 내려받을 경우 같은 프로젝트 루트에
각 ZIP을 풀되, 현재 파일을 무조건 덮어쓰지 말고 SHA-256 목록을 함께 확인한다.

큰 전송의 연결 끊김을 줄이기 위해 일부 모델 ZIP은 약 100MB 이하로 나눴다.
`models-002-s001.zip` 등도 각각 독립된 ZIP이므로 ZIP끼리 이어 붙이지 않는다.
모든 ZIP의 전체 파일 목록과 SHA-256은 manifest에 있다.

별도 `git-history.bundle.part001` 등의 첨부는 사용자 Git 이력을 추가 보관한 파일이다.
필요할 때 숫자 순서로 바이트를 이어 붙여 `git-history.bundle`을 만들고, manifest의
`git_history_bundle.sha256` 및 `git bundle verify git-history.bundle`로 확인한다.
일반 연구 자료 복원은 위의 clone과 ZIP 복원으로 진행하며 이 파일을 합칠 필요는 없다.

## 3. 환경 설치와 대표 결과 확인

- UAV 환경은 `environment.yml`, `SETUP_Windows.md`, 환경 메타데이터를 참고한다.
- 시뮬레이터 소스는 Git에 포함했다. 설치용 로컬 `pyproject.toml`도 보존했다.
- 외부 참고 코드 클론과 Windows 문서 생성 의존성은 별도 support ZIP에 포함한다.
- 과거 manifest의 `C:\Minsuk\robust_uav_rl` 절대 경로는 이 PC의 기록이다. 새 PC에서는
  프로젝트 루트를 대응시킨다. 과거 원자료를 일괄 문자열 치환해 덮어쓰지 않는다.
- 최신 문서의 실행 명령을 따라 대표 모델 1개 평가 또는 이론 검산부터 확인한다.

Git과 Release 복원은 파일 내용의 보존을 확인한다. 원래 파일 수정 시각·디렉터리 시각과
OS 권한까지 같은 디스크 복제는 아니므로, 과거의 시각 기반 보존 검사를 새 PC에서
그대로 현재 실패 판정으로 사용하지 않는다. 해시는 별도로 확인할 수 있다.
개인 노트북으로 원본 폴더 전체를 옮길 때는 `transfer_archive.py`를 사용할 수 있다.

## 이전 분석과 최신 결과

루트 README가 최신 진입점이다. 철회된 결론·이전 계획·부분 정정의 위치는
`maintenance/migration_2026-10-22/분석문서_정리판정.csv`에 있다. 동결 원본은 보존했다.
