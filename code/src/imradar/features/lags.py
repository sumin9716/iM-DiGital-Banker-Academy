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
    
    Args:
        df: Input DataFrame
        group_col: 그룹 컬럼
        time_col: 시간 컬럼
        value_cols: 피처 생성할 값 컬럼들
        windows: Rolling 윈도우 크기 리스트
        include_min_max: min/max 피처 포함 여부
    
    Returns:
        Rolling 피처가 추가된 DataFrame
    """
    out = df.sort_values([group_col, time_col]).copy()
    for c in value_cols:
        if c not in out.columns:
            continue
        g = out.groupby(group_col)[c]
        for w in windows:
            shifted = g.shift(1)
            rolling = shifted.rolling(w, min_periods=1)

            out[f"{c}__roll{w}_mean"] = rolling.mean().reset_index(level=0, drop=True)
            out[f"{c}__roll{w}_std"] = rolling.std().reset_index(level=0, drop=True)

            if include_min_max:
                out[f"{c}__roll{w}_min"] = rolling.min().reset_index(level=0, drop=True)
                out[f"{c}__roll{w}_max"] = rolling.max().reset_index(level=0, drop=True)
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
