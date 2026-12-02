"""FX 단계: 환율 레짐과 FX 세그먼트 점수."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

from imradar.models.fx_regime import FXRegimeResult, compute_fx_regime_from_external, compute_fx_segment_scores


@dataclass
class FxResult:
    regime: FXRegimeResult
    scores: pd.DataFrame  # compute_fx_segment_scores 출력
    summary: Optional[Dict[str, Any]]  # 경영 요약 환율 카드: fx_level, trend, volatility, mom_pct(%)


def regime_summary(regime: FXRegimeResult) -> Optional[Dict[str, Any]]:
    """레짐 표의 마지막 달 요약."""
    if not hasattr(regime, "fx_monthly") or len(regime.fx_monthly) == 0:
        return None
    latest = regime.fx_monthly.iloc[-1]
    return {
        "fx_level": latest.get("fx_level", 0),
        "trend": latest.get("fx_trend_regime", "Range"),
        "volatility": latest.get("fx_vol_regime", "MedVol"),
        "mom_pct": latest.get("fx_mom_pct", 0) * 100,
    }


def build_fx(panel_fe: pd.DataFrame, external_dir: Optional[str] = None) -> Optional[FxResult]:
    """FX 총액이 있는 패널에서 레짐(외부 일별 파일 우선, 없으면 패널 월별 환율)과 세그먼트 점수를 계산한다."""
    if "FX총액" not in panel_fe.columns:
        return None
    regime = compute_fx_regime_from_external(panel_fe, external_dir)
    if regime is None:
        print("FX Radar skipped: FX regime data not available")
        return None
    scores = compute_fx_segment_scores(panel_fe, regime)
    return FxResult(regime=regime, scores=scores, summary=regime_summary(regime))
