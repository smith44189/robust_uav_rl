# Windows 실행 환경 구축 (2026-08-25, Ubuntu → Windows 이전)

Ubuntu에서 Phase 3.5까지 진행한 저장소를 Windows에서 그대로 이어서 돌리기 위한 기록.
**"이 문서만 보고 새 Windows PC에서 재현할 수 있어야 한다"**를 기준으로 썼다.

---

## 0. 검증된 구성

| 항목 | 값 |
|---|---|
| OS | Windows 11 Pro 26200 |
| CPU / RAM | i9-12900 (16C/24T) / 32 GB |
| GPU | RTX 3080 10 GB (sm_86), 드라이버 591.86 (CUDA 13.1 지원) |
| Python | 3.10.21 (conda-forge) |
| conda 환경명 | `uav` |
| PyTorch | 2.11.0+cu128 (공식 wheel, `cuda.is_available() == True`) |
| numpy / BLAS | 2.2.6 / **OpenBLAS** (MKL 아님 — §2 참조) |
| pybullet | 3.25 (conda-forge, PyPI wheel 없음 — §1 참조) |
| gymnasium | 1.3.0 |
| 시뮬레이터 | **learnsyslab/gym-pybullet-drones @ `24fccff`** (2026-08-22) — §1 참조 |

**측정된 처리량** (`train_phase2.py`, 20초 에피소드, 실측):

| 동시 실행 | 런당 속도 | 합계 | GPU 사용률 | 2M 스텝 1런 |
|---|---|---|---|---|
| 1 | 169 step/s | 169 | — | 3.3 h |
| 3 | 100 step/s | 300 | 96 % | 5.6 h |
| 6 | 54 step/s | 322 | 99 % | 10.3 h |

**GPU가 병목이고 3런이면 이미 포화한다.** 신경망이 작아(hidden 256, batch 256)
연산량이 아니라 커널 실행 횟수가 한계이기 때문이다. VRAM은 런당 약 330 MB로
10 GB에서 문제가 되지 않는다.

→ 실용 권장은 **동시 4~6런**. 8 seed × 2M 스텝 전체가 약 **15~17시간**이다.

---

## 1. 설치 절차

```powershell
# (1) conda 환경
conda env create -f environment.yml
conda activate uav

# (2) PyTorch (CUDA 12.8 wheel — RTX 3080 sm_86 지원)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# (3) 시뮬레이터 editable 설치
#     의존성은 이미 conda가 관리하므로 --no-deps 로 설치한다.
pip install -e gym-pybullet-drones --no-build-isolation --no-deps
```

검증:

```powershell
python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
python -c "import numpy as np;print(np.linalg.inv(np.eye(3)*2)[0,0])"   # → 0.5
python -c "from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary;print('OK')"
```

### 시뮬레이터 배치

Ubuntu와 동일하게 저장소 루트 아래에 둔다 (`.gitignore`가 `gym-pybullet-drones/`를 제외한다):

```
robust_uav_rl/                       ← git 저장소 루트
├── gym-pybullet-drones/             ← 미추적. 상류 소스 + 아래 pyproject.toml
│   ├── pyproject.toml               ← editable 설치용 최소 메타데이터 (신규 작성)
│   └── gym_pybullet_drones/
└── robust_uav_rl/                   ← 연구 코드 패키지
```

**어느 저장소의 어느 커밋인지가 결정적이다.** 173개 런 전부가
`learnsyslab/gym-pybullet-drones @ 24fccff`(2026-08-22)에서 학습·평가되었다.
README가 오래 가리키던 원본 upstream `utiasDSL/...` 이 **아니다.**

이 값은 추측이 아니라 대조로 확정했다 — Ubuntu에서 옮겨온 로컬 소스를 fork
히스토리의 커밋들과 바이트 단위로 비교했고, `24fccff`에서만 `gym_pybullet_drones/`
차이가 0건이었다.

> **`9bc12bc`가 아니다.** 이전 과정에서 그 해시를 쓰라는 조언이 있었으나 틀렸다.
> `9bc12bc`(2026-05-31)와 `24fccff` 사이에 `envs/BaseAviary.py`(물리 코어)와
> `control/DSLPIDControl.py`가 바뀌었고, `MRAC.py`→`MRACControl.py` 이름 변경과
> `CFAviary.py` 삭제가 있었다. 그 커밋으로 복원하면 체크포인트 재평가 숫자가 어긋난다.

복원은 `git clone` + `git checkout 24fccff` 로 충분하다 (로컬 수정 0건).
단 그 소스에는 `pyproject.toml`이 없어 editable 설치용으로 새로 작성했다.

---

## 2. Windows 고유 함정 (다시 밟지 말 것)

| 함정 | 증상 | 원인 | 대응 |
|---|---|---|---|
| **pybullet PyPI 설치** | `pip install pybullet` 이 소스 빌드 시도 → 실패 | PyPI에 Windows wheel이 없다 (sdist만). 빌드하려면 MSVC C++ 빌드툴 필요 | **conda-forge**에서 설치 |
| **MKL BLAS** | 학습 시작 직후 프로세스가 조용히 죽음(exit 127), `Windows fatal exception: code 0xc06d007f` at `numpy/linalg/_linalg.py:609 inv` ← `BaseAviary._parseURDFParameters` | conda-forge 기본 BLAS가 MKL 2026이고 delay-load에 실패한다 | `conda install "libblas=*=*openblas"` |
| **콘솔 cp949** | `UnicodeEncodeError: 'cp949' codec can't encode character '‖'` (학습 로그의 `‖μ‖`) | Windows 기본 코드페이지 | `PYTHONUTF8=1` (환경 변수로 고정 완료) |
| **NanumGothic 없음** | 플롯 한글이 두부(□)로 나옴 | Ubuntu 전용 폰트를 하드코딩했었다 | `eval/*.py`의 `font.family`를 폴백 리스트로 수정 (NanumGothic → Malgun Gothic → DejaVu Sans) |
| **파일명에 개행** | `git clone` 실패 | `references/`의 PDF 하나가 파일명에 개행을 포함 (Linux는 허용, Windows는 불가) | 커밋 `dc00cb2`에서 삭제, 개행 없는 이름으로 재추가 |
| **CRLF 변환** | `run_*.sh` 가 Git Bash에서 깨짐. `\` 줄 이음이 `\<CR>` 이 되어 이어지지 않고, `export OMP_NUM_THREADS=4` 의 값이 `"4" + CR` 이 된다 | `core.autocrlf=true` 가 클론 시 전 파일을 CRLF로 바꿈 | `.gitattributes`로 `* text=auto eol=lf` 고정 + `core.autocrlf=false`. **단 `*.csv`는 `-text`로 제외** — `csv.writer`가 RFC 4180대로 CRLF를 쓰므로 저장소의 CRLF가 원본이다 |
| **Ubuntu 절대경로** | 스크립트가 엉뚱한 폴더에서 돌거나 `ModuleNotFoundError` | 32개 `run_*.sh` 전부에 `cd /home/user/Minsuk/robust_uav_rl`, 8개에 `sys.path.insert(0,'/home/user/Minsuk')` 하드코딩 | 스크립트 자기 위치 기준으로 치환 (`cd "$(cd "$(dirname "$0")" && pwd)"`, `_os.path.abspath('..')`) — 두 OS 공통 |

`PYTHONUTF8` / `PYTHONIOENCODING`은 `conda env config vars`로 `uav` 환경에 박아뒀다.
따라서 **반드시 `conda activate uav` 로 활성화한 뒤 실행할 것.** `envs\uav\python.exe`를
직접 호출하면 이 변수들이 적용되지 않아 cp949 오류가 되살아난다.

---

## 3. 실행

`run_*.sh`는 bash 스크립트다. Windows에서는 **Git Bash**로 돌린다:

```bash
source /c/Users/user/anaconda3/etc/profile.d/conda.sh   # Git Bash에서 conda를 쓰려면 1회 필요
conda activate uav
cd /c/Minsuk/robust_uav_rl/robust_uav_rl
bash run_dr_more.sh
```

`source .../conda.sh` 를 `~/.bashrc`에 넣어두면 매번 칠 필요가 없다.
검증 완료: Git Bash에서 `conda activate uav` → `python`이 환경 인터프리터로 잡히고
`PYTHONUTF8=1`이 적용되며 `torch.cuda.is_available()`가 True다.
`run_*.sh`가 쓰는 `nohup … & … wait` 패턴도 정상 동작한다.

### 병렬 실행

§0의 실측대로 **4~6런**이 적정하다 (그 이상은 GPU 포화라 합계가 늘지 않는다).
torch가 런마다 전 코어를 잡으려 하므로 스레드 수를 제한해야 서로 갉아먹지 않는다:

```bash
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
```

---

## 4. 학습 산출물 이전과 연속성 검증

Ubuntu의 `logs/`(5.9 GB, 173런, 체크포인트 2,592개, `selected.pt` 86개)와
`research_records/`(37 MB)를 옮겨왔다. `.gitignore`가 이들을 제외하므로 **git이 아니라
디스크로 옮겨야 하고, 옮긴 뒤에도 추적되지 않는다** — 백업은 별도로 유지할 것.

배치: `robust_uav_rl/robust_uav_rl/logs`, `.../research_records` (Ubuntu와 동일.
`run_*.sh`가 패키지 폴더 기준 상대경로 `logs/...`를 쓰기 때문에 이 위치여야 한다).

### 검증 1 — 체크포인트가 열리는가

Ubuntu의 torch 버전은 어디에도 기록되지 않았고 복원할 방법이 없다. 대신 결과로
확인했다: `selected.pt` / `*final*.pt` 40개를 torch 2.11.0에서 로드 → **40/40 성공.**

### 검증 2 — 숫자가 재현되는가 (핵심)

버전 고증보다 강한 증거다. 커밋된 `eval_results/phase2_matrix_final.csv`
(정책 `s1_obs`, 200 에피소드, seed 0)을 Windows에서 그대로 재실행해 대조했다:

| 지표 (clean) | Ubuntu (커밋값) | Windows (재현) |
|---|---|---|
| 추종비용 track_cost | 27.9920 | 27.9959 |
| bias [m] | 1.50589 | 1.50902 |
| 추락률 | 0.065 (13/200) | 0.080 (16/200) |

| 지표 (random) | Ubuntu | Windows |
|---|---|---|
| 추락률 | 0.125 | **0.125** (동일) |
| 생존 에피소드 | 175 | **175** (동일) |
| 추종비용 | 28.194 | 28.624 |

**집계는 일치한다. 다만 에피소드 단위로는 일치하지 않는다.** per-episode 덤프를
대조하면 어떤 에피소드는 1 ulp까지 같고(ep1: 22.250913260741890 vs …893) 어떤
에피소드는 3% 어긋난다(ep2: 28.083 vs 27.300).

원인은 버전 차이가 아니라 **쿼드로터 동역학의 카오스성**이다. Windows 안에서 같은
명령을 두 번 돌리면 비트 단위로 동일하므로 코드에 비결정성은 없다. Ubuntu와
Windows의 부동소수점 미세 차이(BLAS 구현·CPU 벡터 명령)가 242스텝에 걸쳐 증폭될 뿐이다.

**따라서: 집계 통계는 이어서 써도 되지만, 논문에 싣는 표는 한 플랫폼에서 일괄
재생성할 것.** Ubuntu 숫자와 Windows 숫자를 한 표에 섞지 말 것.

### 함정 — `--drift_rate` 기본값이 바뀌었다

위 대조에서 `drift` 행만 크게 어긋났다(추락률 0.115 vs 0.045). 플랫폼 문제가 아니라
**그 CSV를 만든 뒤 `--drift_rate` 기본값이 1.0 → 0.1로 바뀐 것**이다. 재현 실행에서
`drift`가 `drift_covert`(0.1)와 완전히 같은 값을 낸 것이 증거다.
**옛 CSV의 `drift` 열을 재현하려면 `--drift_rate 1.0`을 명시해야 한다.**

## 5. 이전 과정에서 코드에 가한 수정

Windows에서 돌리기 위한 최소 수정이며, **Ubuntu에서도 그대로 동작한다.**

| 대상 | 수정 |
|---|---|
| `eval/{clean_drift,plot_mu_traj,plot_traj,plot_traj3d,train_curves}.py` | `font.family`를 `"NanumGothic"` 문자열 → 폴백 리스트 |
| `run_*.sh` 32개 | `cd` 하드코딩 경로 → 스크립트 자기 위치 |
| `run_*.sh` 8개 | `sys.path.insert` 하드코딩 경로 → `abspath('..')` |
| 신규 `.gitattributes` | 줄바꿈 규약 고정 |
| 신규 `environment.yml`, `requirements-freeze.txt`, `SETUP_Windows.md` | 환경 명세·전체 동결·이 문서 |
| `README.md` §1 | 시뮬레이터 출처를 실제 fork + 커밋 해시로 정정 |
| 신규 `gym-pybullet-drones/pyproject.toml` | editable 설치용 (미추적 폴더) |

알고리즘·환경·비용·하이퍼파라미터는 **한 줄도 건드리지 않았다.**
