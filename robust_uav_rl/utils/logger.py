"""
RDDPG 학습 지표를 기록하는 가벼운 CSV 로거.

에피소드 단위로 기록하는 항목:
    총비용, 스텝 수, 크리틱 손실, 액터 손실, (평가시) 평가비용 등.
Phase 3에서는 여기에 실행가능성(feasibility) 지표 등을 확장해 붙일 수 있다.

■ 설계 포인트
    학습 초기에는 버퍼가 다 안 차서 손실 컬럼이 없다가 나중에 생기고,
    평가(eval_cost) 컬럼도 특정 에피소드에서만 나타난다. 파이썬 csv.DictWriter는
    첫 기록 시점에 컬럼(fieldnames)을 고정해 버려, 나중에 새 컬럼이 생기면 에러가 난다.
    그래서 이 로거는 모든 행(row)을 메모리에 모아 두고, 컬럼이 늘어날 때마다
    파일 전체를 다시 쓰는(rewrite) 방식으로 이 문제를 피한다.
    (에피소드 단위 기록이라 파일이 크지 않아 이 방식으로도 충분히 빠르다.)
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

    def _flush_csv(self):
        """
        모아 둔 모든 행으로 CSV 파일 전체를 다시 쓴다.
        시간이 지나며 새 컬럼(eval_cost, 손실 등)이 생겨도 안전하게 반영된다.
        각 행에 없는 컬럼은 빈 문자열("")로 채운다.
        """
        with open(self.log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fields)
            writer.writeheader()
            for r in self._rows:
                writer.writerow({k: r.get(k, "") for k in self._fields})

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

        # 지금까지 본 적 없는 새 컬럼이 있으면 전체 컬럼 목록에 추가.
        new_fields = [k for k in row if k not in self._fields]
        if new_fields:
            self._fields.extend(new_fields)

        self._rows.append(row)          # 행 저장
        self._flush_csv()               # 파일에 즉시 반영 (중간에 죽어도 기록 보존)
        self._episode_metrics.clear()   # 다음 에피소드를 위해 스텝 버퍼 비움

        return row  # 콘솔 출력 등에 재사용할 수 있게 방금 쓴 행을 돌려줌

    def close(self):
        """마지막으로 한 번 더 파일을 정리해 씀 (남은 행 보장). 중복 호출 안전."""
        if self._closed:
            return
        if self._rows:
            self._flush_csv()
        self._closed = True

    def __del__(self):
        # 객체 소멸 시에도 안전하게 파일이 기록되도록 close 호출.
        # 인터프리터 종료 중 GC가 부를 때는 builtin(open)이 이미 사라졌을 수
        # 있으므로 예외를 삼킨다 (이미 close()됐다면 아무것도 안 함).
        try:
            self.close()
        except Exception:
            pass
