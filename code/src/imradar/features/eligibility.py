"""세그먼트-월 적격성: 관측 여부와 활동 상태.

패널은 세그먼트 첫 관측 뒤 고객이 없는 달의 값을 0으로 채운다(값은 그대로 둔다).
모델 평가·경보·추천은 이 모듈의 정의 하나로 0 채움 행을 구분한다.

- 관측(is_observed): 고객 수 > 0 이고 첫 관측 이후(pre_birth == 0)
- ACTIVE: 전월·당월 모두 관측. 전월 행이 없으면(패널 첫 달) 당월 관측만으로 ACTIVE
- NEW: 전월 미관측(첫 관측 전 포함) → 당월 관측
- EMPTY(신규 공백): 전월 관측 → 당월 고객 0
- DORMANT(연속 무거래): 첫 관측 이후 전월·당월 모두 고객 0
- PRE_BIRTH: 첫 관측 전
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

ACTIVE = "ACTIVE"
NEW = "NEW"
EMPTY = "EMPTY"
DORMANT = "DORMANT"
PRE_BIRTH = "PRE_BIRTH"
ACTIVITY_STATES = (ACTIVE, NEW, EMPTY, DORMANT, PRE_BIRTH)

ELIGIBLE_BASES = ("current", "either", "both")


def observed_flag(panel: pd.DataFrame, customer_col: str = "customer_count") -> pd.Series:
    """관측 여부(int8, 패널 인덱스). 고객 수가 결측(첫 관측 전)이거나 0이면 미관측."""
    obs = pd.to_numeric(panel[customer_col], errors="coerce").fillna(0).to_numpy() > 0
    if "pre_birth" in panel.columns:
        obs &= pd.to_numeric(panel["pre_birth"], errors="coerce").fillna(0).to_numpy() == 0
    return pd.Series(obs.astype("int8"), index=panel.index, name="is_observed")


def _month_number(values: pd.Series) -> np.ndarray:
    m = pd.to_datetime(values)
    return (m.dt.year * 12 + m.dt.month - 1).to_numpy()


def value_at_offset(
    panel: pd.DataFrame,
    values: pd.Series,
    months: int,
    group_col: str = "segment_id",
    time_col: str = "month",
) -> pd.Series:
    """같은 세그먼트의 months개월 뒤(음수면 앞) 값. 그 달 행이 없으면 NaN.

    행 위치가 아니라 (세그먼트, 월)로 찾으므로 입력 행 순서·빠진 달과 무관하다.
    values가 Series면 panel 인덱스 라벨로 맞춘다(중복 인덱스면 같은 순서여야 한다).
    """
    if isinstance(values, pd.Series) and not values.index.equals(panel.index):
        if not (panel.index.is_unique and values.index.is_unique):
            raise ValueError("values 인덱스가 panel 인덱스와 다릅니다(중복 인덱스에서는 같은 순서여야 함).")
        values = values.reindex(panel.index)
    seg = panel[group_col].to_numpy()
    mnum = _month_number(panel[time_col])
    key = pd.MultiIndex.from_arrays([seg, mnum])
    if key.has_duplicates:
        raise ValueError(f"({group_col}, {time_col}) 중복 행이 있습니다.")
    lookup = pd.Series(pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64"), index=key)
    target = pd.MultiIndex.from_arrays([seg, mnum + months])
    return pd.Series(lookup.reindex(target).to_numpy(), index=panel.index)


def classify_activity(
    panel: pd.DataFrame,
    customer_col: str = "customer_count",
    group_col: str = "segment_id",
    time_col: str = "month",
) -> pd.Series:
    """행마다 ACTIVITY_STATES 중 하나(패널 인덱스)."""
    cur = observed_flag(panel, customer_col).to_numpy() == 1
    prev = value_at_offset(panel, observed_flag(panel, customer_col), -1, group_col, time_col).to_numpy()
    prev_known = ~np.isnan(prev)
    prev_obs = prev_known & (prev == 1)
    if "pre_birth" in panel.columns:
        pre_birth = pd.to_numeric(panel["pre_birth"], errors="coerce").fillna(0).to_numpy() == 1
    else:
        pre_birth = np.zeros(len(panel), dtype=bool)
    state = np.select(
        [pre_birth, cur & (prev_obs | ~prev_known), cur, prev_obs],
        [PRE_BIRTH, ACTIVE, NEW, EMPTY],
        default=DORMANT,
    )
    return pd.Series(state, index=panel.index, name="activity")


def eligible_mask(
    panel: pd.DataFrame,
    basis: str = "current",
    min_customers: Optional[float] = None,
    month: Optional[pd.Timestamp] = None,
    customer_col: str = "customer_count",
    group_col: str = "segment_id",
    time_col: str = "month",
) -> pd.Series:
    """분석 대상 행(bool, 패널 인덱스).

    basis
      current: 당월 관측(ACTIVE·NEW). 예측 출력·추천 대상
      either:  전월 또는 당월 관측(ACTIVE·NEW·EMPTY). 연속 무거래와 첫 관측 전만 뺀다. 경보 대상
      both:    전월·당월 모두 관측(ACTIVE)
    min_customers: 고객 수 하한(선택). current는 당월, either는 max(전월, 당월), both는 min(전월, 당월)에 적용.
    month: 주면 그 달 행만 True가 될 수 있다.
    """
    if basis not in ELIGIBLE_BASES:
        raise ValueError(f"basis는 {ELIGIBLE_BASES} 중 하나여야 합니다: {basis!r}")
    state = classify_activity(panel, customer_col, group_col, time_col)
    allowed = {"current": (ACTIVE, NEW), "either": (ACTIVE, NEW, EMPTY), "both": (ACTIVE,)}[basis]
    mask = state.isin(allowed).to_numpy()
    if min_customers is not None:
        cur_n = pd.to_numeric(panel[customer_col], errors="coerce").fillna(0).to_numpy(dtype="float64")
        prev_raw = value_at_offset(panel, panel[customer_col], -1, group_col, time_col).to_numpy()
        # 전월 값이 없으면(패널 첫 달, 첫 관측 전) 당월 고객 수로 본다
        prev_n = np.where(np.isnan(prev_raw), cur_n, prev_raw)
        ref = {"current": cur_n, "either": np.maximum(cur_n, prev_n), "both": np.minimum(cur_n, prev_n)}[basis]
        mask &= ref >= min_customers
    if month is not None:
        mask &= (pd.to_datetime(panel[time_col]) == pd.Timestamp(month)).to_numpy()
    return pd.Series(mask, index=panel.index, name="eligible")


def observed_to_observed(
    panel: pd.DataFrame,
    horizon: int,
    customer_col: str = "customer_count",
    group_col: str = "segment_id",
    time_col: str = "month",
) -> pd.Series:
    """t와 t+horizon 모두 관측인 행(bool). '관측→관측' 평가 부분집합."""
    obs = observed_flag(panel, customer_col)
    ahead = value_at_offset(panel, obs, horizon, group_col, time_col).to_numpy()
    return pd.Series((obs.to_numpy() == 1) & (ahead == 1), index=panel.index, name="obs_to_obs")


def activity_frame(
    panel: pd.DataFrame,
    month: pd.Timestamp,
    customer_col: str = "customer_count",
    group_col: str = "segment_id",
    time_col: str = "month",
) -> pd.DataFrame:
    """한 달의 세그먼트별 [segment_id, customer_count, prev_customer_count, activity]."""
    prev_n = value_at_offset(panel, panel[customer_col], -1, group_col, time_col)
    out = pd.DataFrame({
        group_col: panel[group_col].to_numpy(),
        "customer_count": pd.to_numeric(panel[customer_col], errors="coerce").to_numpy(),
        "prev_customer_count": prev_n.to_numpy(),
        "activity": classify_activity(panel, customer_col, group_col, time_col).to_numpy(),
    })
    sel = (pd.to_datetime(panel[time_col]) == pd.Timestamp(month)).to_numpy()
    return out[sel].reset_index(drop=True)


def observed_segments(
    panel: pd.DataFrame,
    month: pd.Timestamp,
    customer_col: str = "customer_count",
    group_col: str = "segment_id",
    time_col: str = "month",
) -> pd.Index:
    """month에 관측된 세그먼트 ID."""
    sel = (pd.to_datetime(panel[time_col]) == pd.Timestamp(month)).to_numpy()
    obs = observed_flag(panel, customer_col).to_numpy() == 1
    return pd.Index(panel.loc[sel & obs, group_col].unique(), name=group_col)


def restrict_to_observed(
    df: pd.DataFrame,
    panel: pd.DataFrame,
    month: pd.Timestamp,
    segment_col: str = "segment_id",
    customer_col: str = "customer_count",
    time_col: str = "month",
) -> pd.DataFrame:
    """df(예: 다음 달 예측)를 panel의 month에 관측된 세그먼트 행으로 줄인다."""
    keep = observed_segments(panel, month, customer_col, segment_col, time_col)
    return df[df[segment_col].isin(keep)].reset_index(drop=True)
