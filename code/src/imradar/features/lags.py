from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd


def add_lag_features(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    value_cols: Sequence[str],
    lags: Sequence[int] = (1, 2, 3, 6, 12),
) -> pd.DataFrame:
    """
    시계열 Lag 피처 생성
    
    Args:
        df: Input DataFrame
        group_col: 그룹 컬럼 (세그먼트 ID)
        time_col: 시간 컬럼
        value_cols: Lag 피처를 생성할 값 컬럼들
        lags: Lag 기간 리스트
    
    Returns:
        Lag 피처가 추가된 DataFrame
    """
    out = df.sort_values([group_col, time_col]).copy()
    for c in value_cols:
        if c not in out.columns:
            continue
        for l in lags:
            out[f"{c}__lag{l}"] = out.groupby(group_col)[c].shift(l)
    return out


def _grouped_rolling(values: np.ndarray, codes: np.ndarray, window: int, stats: Sequence[str]) -> dict:
    """세그먼트 코드별 rolling. 입력은 (세그먼트, 시간) 정렬 순서이고, 결과를 같은 위치에 돌려준다."""
    s = pd.Series(values, index=pd.RangeIndex(len(values)))
    rolling = s.groupby(codes, sort=False).rolling(window, min_periods=1)
    out = {}
    for stat in stats:
        res = getattr(rolling, stat)()
        arr = np.full(len(values), np.nan)
        arr[res.index.get_level_values(-1).to_numpy()] = res.to_numpy()
        out[stat] = arr
    return out


def add_rolling_features(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    value_cols: Sequence[str],
    windows: Sequence[int] = (3, 6),
    include_min_max: bool = False,
) -> pd.DataFrame:
    """
    Rolling 통계 피처 생성 (mean, std, 선택적으로 min/max)

    세그먼트 안에서 직전 w개월(lag1..lagw) 값의 통계다(결측 제외, 하나라도 있으면 계산).
    세그먼트 첫 달은 NaN이고, 입력 행 순서·인덱스(중복 포함)와 무관하다.

    Args:
        df: Input DataFrame
        group_col: 그룹 컬럼
        time_col: 시간 컬럼
        value_cols: 피처 생성할 값 컬럼들
        windows: Rolling 윈도우 크기 리스트
        include_min_max: min/max 피처 포함 여부

    Returns:
        Rolling 피처가 추가된 DataFrame ((group, time) 정렬, 입력 인덱스 유지)
    """
    out = df.sort_values([group_col, time_col], kind="mergesort").copy()
    codes = pd.factorize(out[group_col])[0]
    # 정렬 후 같은 세그먼트 행이 연속해야 위치 기준 계산이 맞다(결측 세그먼트 ID는 -1이라 여기서 걸린다)
    if (np.diff(codes) < 0).any():
        raise ValueError(f"{group_col} 정렬 후 세그먼트 행이 연속하지 않습니다(결측 ID 확인).")
    stats = ("mean", "std", "min", "max") if include_min_max else ("mean", "std")

    new = {}
    for c in value_cols:
        if c not in out.columns:
            continue
        shifted = out.groupby(group_col, sort=False)[c].shift(1).to_numpy(dtype="float64")
        for w in windows:
            for stat, arr in _grouped_rolling(shifted, codes, w, stats).items():
                new[f"{c}__roll{w}_{stat}"] = arr
    for name, arr in new.items():
        out[name] = arr
    return out


def add_change_features(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    value_cols: Sequence[str],
    include_acceleration: bool = False,
) -> pd.DataFrame:
    """
    변화율 피처 생성 (MoM, YoY, 선택적으로 가속도)
    
    Args:
        df: Input DataFrame
        group_col: 그룹 컬럼
        time_col: 시간 컬럼
        value_cols: 피처 생성할 값 컬럼들
        include_acceleration: 가속도(2차 차분) 포함 여부
    
    Returns:
        변화율 피처가 추가된 DataFrame
    """
    out = df.sort_values([group_col, time_col]).copy()
    for c in value_cols:
        if c not in out.columns:
            continue
        g = out.groupby(group_col)[c]

        # Month-over-Month 변화율
        out[f"{c}__mom"] = g.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)

        # Year-over-Year 변화율
        out[f"{c}__yoy"] = g.pct_change(12, fill_method=None).replace([np.inf, -np.inf], np.nan)

        # 3개월 변화율
        out[f"{c}__3m_change"] = g.pct_change(3, fill_method=None).replace([np.inf, -np.inf], np.nan)

        if include_acceleration:
            # 가속도 (2차 차분): 변화율의 변화
            out[f"{c}__accel"] = out.groupby(group_col)[f"{c}__mom"].diff()

    return out
