"""모델 피처에서 빼는 열."""

from __future__ import annotations

from typing import FrozenSet, Optional

from imradar.config import RadarConfig

# 식별·날짜 열
ID_DATE_COLS = ("segment_id", "month", "first_month")


def non_feature_cols(cfg: Optional[RadarConfig] = None) -> FrozenSet[str]:
    """식별·날짜 열, 원천 기준년월, 발표 시차가 있는 외부지표의 같은 달 값(cfg.macro_late_cols).

    기준년월(YYYYMM)은 관측된 달에만 값이 있어 관측 여부의 대용이 된다. 관측 여부는 is_observed로 쓴다.
    """
    cfg = cfg or RadarConfig()
    return frozenset((*ID_DATE_COLS, cfg.month_col, *cfg.macro_late_cols))
