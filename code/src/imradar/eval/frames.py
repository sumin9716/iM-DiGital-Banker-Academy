"""평가 행 만들기: KPI × horizon마다 (세그먼트, 원점월 t) 행에 t+h 라벨과 기준선 값을 붙인다.

라벨·계절 나이브는 행 위치가 아니라 월로 찾는다(빠진 달이 있어도 다른 달 값을 끌어오지 않음).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.eval.metrics import metric_blocks, subset_masks
from imradar.features.kpi import TARGET_COLS, inverse_target_col, transform_target_col
from imradar.features.selection import non_feature_cols

# target_frame이 붙이는 열. 예측기는 이 열을 피처로 쓰면 안 된다.
HARNESS_COLS = ("label_month", "y_now", "y_true", "y_snaive", "y_now_raw", "y_true_raw", "cc_now", "cc_true")
# 원점 시점에는 모르는 값. 하네스는 예측 입력에서 이 열을 뺀다.
LABEL_COLS = ("y_true", "y_true_raw", "cc_true")


@dataclass(frozen=True)
class Task:
    """평가 대상 하나: 원 KPI 이름, 학습 대상 변환 열, 예측 시점."""

    kpi: str
    target_col: str
    horizon: int

    def inverse(self, y) -> np.ndarray:
        return inverse_target_col(self.target_col, y)

    def transform(self, x) -> np.ndarray:
        return transform_target_col(self.target_col, x)


def default_tasks(
    panel: pd.DataFrame, horizons: Iterable[int] = (1, 2, 3), targets: Optional[Dict[str, str]] = None
) -> List[Task]:
    """패널에 있는 학습 대상 열(기본 TARGET_COLS)마다 horizon별 Task."""
    targets = TARGET_COLS if targets is None else targets
    return [Task(k, c, int(h)) for k, c in targets.items() if c in panel.columns for h in horizons]


def to_month(m) -> pd.Timestamp:
    """'202312', 202312, '2023-12', Timestamp를 월초 Timestamp로."""
    if isinstance(m, (int, np.integer)) or (isinstance(m, str) and m.isdigit() and len(m) == 6):
        s = str(m)
        return pd.Timestamp(year=int(s[:4]), month=int(s[4:]), day=1)
    return pd.Timestamp(m).to_period("M").to_timestamp()


def shift_months(months: pd.Series, k: int) -> pd.Series:
    return (pd.to_datetime(months).dt.to_period("M") + k).dt.to_timestamp()


def value_at(panel: pd.DataFrame, col: str, k: int, time_col: str = "month", group_col: str = "segment_id") -> np.ndarray:
    """각 행의 같은 세그먼트 t+k월 값(없으면 NaN)."""
    left = pd.DataFrame({group_col: panel[group_col].to_numpy(), "__m": shift_months(panel[time_col], 0).to_numpy()})
    src = pd.DataFrame({
        group_col: panel[group_col].to_numpy(),
        "__m": shift_months(panel[time_col], -k).to_numpy(),
        "__v": panel[col].to_numpy(dtype="float64"),
    })
    out = left.merge(src, on=[group_col, "__m"], how="left")
    return out["__v"].to_numpy()


def target_frame(
    panel: pd.DataFrame,
    target_col: str,
    horizon: int,
    time_col: str = "month",
    group_col: str = "segment_id",
) -> pd.DataFrame:
    """학습·평가에 쓰는 행(pre_birth가 아니고 t와 t+h 값이 있는 행)과 하네스 열.

    y_now/y_true/y_snaive는 학습 대상 척도, *_raw는 원 척도(역변환). y_snaive는 t+h-12월 값이고
    없으면(패널 시작 전이거나 pre_birth로 결측) y_now로 대신한다. cc_now/cc_true는 t, t+h 고객 수.
    """
    if panel.duplicated([group_col, time_col]).any():
        raise ValueError(f"패널에 ({group_col}, {time_col})가 중복된 행이 있습니다")
    y_now = panel[target_col].to_numpy(dtype="float64")
    y_true = value_at(panel, target_col, horizon, time_col, group_col)
    y_snaive = value_at(panel, target_col, horizon - 12, time_col, group_col)
    y_snaive = np.where(np.isnan(y_snaive), y_now, y_snaive)
    has_cc = "customer_count" in panel.columns
    cc_now = panel["customer_count"].to_numpy(dtype="float64") if has_cc else np.full(len(panel), np.nan)
    cc_true = value_at(panel, "customer_count", horizon, time_col, group_col) if has_cc else np.full(len(panel), np.nan)

    pre_birth = panel["pre_birth"].to_numpy() if "pre_birth" in panel.columns else np.zeros(len(panel))
    keep = (pre_birth == 0) & ~np.isnan(y_true) & ~np.isnan(y_now)
    out = panel.loc[keep].copy()
    out["label_month"] = shift_months(out[time_col], horizon).to_numpy()
    out["y_now"] = y_now[keep]
    out["y_true"] = y_true[keep]
    out["y_snaive"] = y_snaive[keep]
    out["y_now_raw"] = inverse_target_col(target_col, out["y_now"].to_numpy())
    out["y_true_raw"] = inverse_target_col(target_col, out["y_true"].to_numpy())
    out["cc_now"] = cc_now[keep]
    out["cc_true"] = cc_true[keep]
    return out.sort_values([group_col, time_col]).reset_index(drop=True)


def feature_columns(
    frame: pd.DataFrame,
    target_col: str,
    categorical_cols: Iterable[str] = (),
    time_col: str = "month",
    group_col: str = "segment_id",
    cfg: Optional[RadarConfig] = None,
) -> List[str]:
    """예측기가 피처로 쓸 수 있는 열: train_lgbm_forecast와 같은 규칙(숫자 열 + 범주 열, 학습 대상과
    features.selection.non_feature_cols 제외)에 하네스 열(HARNESS_COLS)을 더 뺀다."""
    cats = set(categorical_cols)
    drop = {target_col, time_col, group_col, *HARNESS_COLS} | non_feature_cols(cfg)
    return [
        c for c in frame.columns
        if c not in drop and (c in cats or pd.api.types.is_numeric_dtype(frame[c]))
    ]


def predict_by_origin(
    predict: Callable[[pd.DataFrame], np.ndarray], frame: pd.DataFrame, time_col: str = "month", name: str = "predict"
) -> np.ndarray:
    """원점월마다 따로 predict를 불러 frame 행 순서대로 모은다.

    여러 원점월을 한 번에 넘기면 뒤 원점월 행의 현재값(앞 원점의 t+h 실적)이 예측 입력에 섞인다.
    """
    out = np.full(len(frame), np.nan)
    months = frame[time_col].to_numpy()
    for m in np.unique(months):
        idx = np.flatnonzero(months == m)
        pred = np.asarray(predict(frame.iloc[idx]), dtype="float64").ravel()
        if len(pred) != len(idx):
            raise ValueError(f"{name}: 예측 {len(pred)}개, 평가 행 {len(idx)}개({pd.Timestamp(m):%Y-%m})")
        out[idx] = pred
    return out


def score_frame(frame: pd.DataFrame, y_pred, target_col: str, seasonal: bool = True) -> Dict[str, float]:
    """target_frame 행과 예측(학습 대상 척도)으로 전체·관측·양수→양수 행 지표 블록을 만든다."""
    has_cc = bool(frame["cc_now"].notna().any()) if len(frame) else False
    masks = subset_masks(
        frame["y_now_raw"], frame["y_true_raw"],
        frame["cc_now"] if has_cc else None, frame["cc_true"] if has_cc else None,
    )
    return metric_blocks(
        frame["y_true"], y_pred, frame["y_now"],
        lambda a: inverse_target_col(target_col, a), masks,
        y_seasonal=frame["y_snaive"] if seasonal else None,
    )


def evaluate_predictions(
    panel: pd.DataFrame,
    target_col: str,
    horizon: int,
    predict: Callable[[pd.DataFrame], np.ndarray],
    test_start_month: Optional[pd.Timestamp] = None,
    test_end_month: Optional[pd.Timestamp] = None,
    time_col: str = "month",
    group_col: str = "segment_id",
) -> Dict[str, float]:
    """원점월 t가 [test_start, test_end]인 평가 행에 predict(행 → 학습 대상 척도 예측)를 적용해 지표를 낸다.
    predict에는 LABEL_COLS를 뺀 행을 원점월 하나씩 넘긴다."""
    frame = target_frame(panel, target_col, horizon, time_col, group_col)
    mask = np.ones(len(frame), dtype=bool)
    if test_start_month is not None:
        mask &= (frame[time_col] >= test_start_month).to_numpy()
    if test_end_month is not None:
        mask &= (frame[time_col] <= test_end_month).to_numpy()
    test = frame.loc[mask]
    test_in = test.drop(columns=list(LABEL_COLS))
    y_pred = predict_by_origin(predict, test_in, time_col)
    return score_frame(test, y_pred, target_col)
