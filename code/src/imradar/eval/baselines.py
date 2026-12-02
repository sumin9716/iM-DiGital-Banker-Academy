"""기준선 예측기. 학습이 없고 target_frame 열만 쓴다. 예측은 학습 대상 척도."""

from __future__ import annotations

import numpy as np
import pandas as pd

from imradar.eval.frames import Task


class Persistence:
    """지속성: y(t+h) = y(t)."""

    name = "persistence"
    output_scale = "target"

    def fit(self, train: pd.DataFrame, task: Task) -> "Persistence":
        return self

    def predict(self, frame: pd.DataFrame, task: Task) -> np.ndarray:
        return frame["y_now"].to_numpy(dtype="float64")


class SeasonalNaive:
    """계절 나이브: y(t+h) = y(t+h-12), 없으면 지속성."""

    name = "seasonal_naive"
    output_scale = "target"

    def fit(self, train: pd.DataFrame, task: Task) -> "SeasonalNaive":
        return self

    def predict(self, frame: pd.DataFrame, task: Task) -> np.ndarray:
        return frame["y_snaive"].to_numpy(dtype="float64")


# 이름 → 생성자. 백테스트 후보 목록과 선택 규칙의 '기준선'이 이 이름을 쓴다.
BASELINES = {"persistence": Persistence, "seasonal_naive": SeasonalNaive}
