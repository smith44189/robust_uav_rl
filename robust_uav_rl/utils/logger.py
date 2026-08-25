"""
RDDPG 학습 지표를 기록하는 가벼운 CSV 로거.

에피소드 단위로 기록하는 항목:
    총비용, 스텝 수, 크리틱 손실, 액터 손실, (평가시) 평가비용 등.
Phase 3에서는 여기에 실행가능성(feasibility) 지표 등을 확장해 붙일 수 있다.

■ 설계 포인트
    학습 초기에는 버퍼가 다 안 차서 손실 컬럼이 없다가 나중에 생기고,
    평가(eval_cost) 컬럼도 특정 에피소드에서만 나타난다. 파이썬 csv.DictWriter는
    첫 기록 시점에 컬럼(fieldnames)을 고정해 버려, 나중에 새 컬럼이 생기면 에러가 난다.
    그래서 모든 행(row)을 메모리에 들고 있다가, **컬럼 구성이 실제로 바뀔 때만**
    파일 전체를 다시 쓴다. 평상시에는 append 로 한 줄만 덧붙인다.

■ ★2026-08-25 성능 수정 — 매 에피소드 전체 재기록은 O(n²)였다★
    이전 구현은 에피소드마다 open(path, "w") 로 파일 전체를 다시 썼다. 주석에는
    "파일이 크지 않아 충분히 빠르다"고 적혀 있었으나, 그 전제는 에피소드가
    길 때만 성립한다. 적대자가 강해 즉시 추락하는 조건에서는 에피소드가 3~7
    스텝으로 짧아져 개수가 폭증하고(실측 4만 개, CSV 3 MB), 스텝 몇 개마다
    3 MB 를 통째로 재기록하게 된다.

    실측(η=0 실험, 5런): 처리량이 초기 대비 22~33% 로 떨어졌고, 남은 시간
    추정이 8시간에서 44시간으로 늘었다. 에피소드가 쌓일수록 더 나빠지는
    이차 열화다.

    수정 후에는 컬럼이 늘어나는 순간(전체 학습에서 서너 번)에만 재기록한다.
    부수 효과로, 학습 중에 train_log.csv 를 읽어도 재기록 도중의 잘린 파일을
    보는 일이 없어진다 (eval/train_curves.py 가 안전해진다).
"""

import csv
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional


class Logger:
    def __init__(self, log_dir: str, filename: str = "train_log.csv"):
        os.makedirs(log_dir, exist_ok=True)          # 로그 디렉토리 없으면 생성
        self.log_path = os.path.join(log_dir, filename)
        self._fields: List[str] = []                 # 지금까지 본 모든 컬럼명(합집합)
        self._rows: List[Dict[str, float]] = []      # 기록된 모든 에피소드 행
        # 한 에피소드 동안 매 스텝의 지표를 모으는 임시 버퍼 (키→값 리스트).
        self._episode_metrics: Dict[str, List[float]] = defaultdict(list)
        self._start_time = time.time()               # 경과 시간 계산 기준점
        self._closed = False                         # close() 멱등 처리 플래그
        # append 로 열어 둔 핸들과 그 writer. 컬럼 구성이 바뀌면 새로 만든다.
        self._fh = None
        self._writer = None

    def _open_append(self):
        """현재 컬럼 구성으로 append 핸들을 연다."""
        self._fh = open(self.log_path, "a", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=self._fields)

    def _rewrite_all(self):
        """
        모아 둔 모든 행으로 CSV 파일 전체를 다시 쓴다.

        ★컬럼 구성이 바뀐 순간에만 호출한다★ (새 손실 컬럼·평가 컬럼이 처음
        등장할 때 — 전체 학습에서 서너 번). 매 에피소드 호출하면 O(n²)가 된다.
        각 행에 없는 컬럼은 빈 문자열("")로 채운다.
        """
        if self._fh is not None:
            self._fh.close()
            self._fh = self._writer = None
        with open(self.log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fields)
            writer.writeheader()
            for r in self._rows:
                writer.writerow({k: r.get(k, "") for k in self._fields})
        self._open_append()

    def _flush_csv(self):
        """하위 호환용 별칭 — 전체 재기록."""
        self._rewrite_all()

    # ------------------------------------------------------------------ #

    def step(self, metrics: Dict[str, float]):
        """매 환경 스텝마다 호출. 스텝 지표(손실 등)를 에피소드 버퍼에 누적."""
        for k, v in metrics.items():
            self._episode_metrics[k].append(float(v))

    def episode_end(self, episode: int, episode_cost: float,
                    n_steps: int, extra: Optional[Dict] = None):
        """
        누적된 스텝 지표를 정리해 CSV 한 행으로 기록한다.

        Parameters
        ----------
        episode      : 에피소드 인덱스 (0부터 시작)
        episode_cost : 이 에피소드의 총(비할인) 비용
        n_steps      : 이 에피소드의 스텝 수
        extra        : 추가 스칼라 (예: {"eval_cost": ...})
        """
        # 기본 컬럼들.
        row: Dict[str, float] = {
            "episode":      episode,
            "episode_cost": episode_cost,
            "n_steps":      n_steps,
            "elapsed_sec":  round(time.time() - self._start_time, 1),  # 누적 경과 초
        }

        # 스텝 지표들의 "평균"을 mean_ 접두사로 기록 (예: mean_critic_loss).
        # 값이 없으면 NaN (해당 에피소드에 학습이 없었던 경우).
        for k, vals in self._episode_metrics.items():
            row[f"mean_{k}"] = float(sum(vals) / len(vals)) if vals else float("nan")

        # 평가비용 등 추가 지표 병합.
        if extra:
            row.update(extra)

        # 지금까지 본 적 없는 새 컬럼이 있는가?
        new_fields = [k for k in row if k not in self._fields]
        self._rows.append(row)          # 행 저장 (재기록 때 필요)

        if new_fields or self._writer is None:
            # 컬럼 구성이 바뀌었다 → 헤더부터 다시 써야 한다. 드물게만 일어난다.
            self._fields.extend(new_fields)
            self._rewrite_all()
        else:
            # 평상시 경로 — 한 줄만 덧붙인다. flush 로 즉시 디스크에 반영해
            # 중간에 죽어도 기록이 남게 한다(기존 동작 유지).
            self._writer.writerow({k: row.get(k, "") for k in self._fields})
            self._fh.flush()

        self._episode_metrics.clear()   # 다음 에피소드를 위해 스텝 버퍼 비움

        return row  # 콘솔 출력 등에 재사용할 수 있게 방금 쓴 행을 돌려줌

    def close(self):
        """마지막으로 한 번 더 파일을 정리해 씀 (남은 행 보장). 중복 호출 안전."""
        if self._closed:
            return
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = self._writer = None
        elif self._rows:
            self._rewrite_all()
            self._fh.close()
            self._fh = self._writer = None
        self._closed = True

    def __del__(self):
        # 객체 소멸 시에도 안전하게 파일이 기록되도록 close 호출.
        # 인터프리터 종료 중 GC가 부를 때는 builtin(open)이 이미 사라졌을 수
        # 있으므로 예외를 삼킨다 (이미 close()됐다면 아무것도 안 함).
        try:
            self.close()
        except Exception:
            pass
