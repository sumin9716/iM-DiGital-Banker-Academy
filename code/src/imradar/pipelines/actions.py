"""추천 단계: 다음 달 예측으로 세그먼트별 액션과 전역 목록을 만든다. 경보는 사유 문구·alert_flag에만 쓴다."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd

from imradar.config import RadarConfig
from imradar.features.eligibility import restrict_to_observed
from imradar.recommend.enhanced_rules import (
    IGNORED_ALERT_TYPES,
    action_coverage,
    recommend_enhanced_actions,
    select_top_actions,
)
from imradar.utils import month_add


@dataclass
class ActionsResult:
    all: pd.DataFrame  # 세그먼트별 액션(actions_enhanced.csv)
    top: pd.DataFrame  # 전역 목록(actions_top.csv)
    coverage: Dict

    def summary(self) -> str:
        c = self.coverage
        return (
            f"추천 {c['month']}: 활성 세그먼트 {c['n_active']:,}개 중 {c['n_segments']:,}개에 {c['n_actions']:,}건"
            f"(정기 점검 제외 {c['n_segments_acting']:,}개, {c['coverage_acting']:.1%}), 전역 목록 {len(self.top)}건"
        )


def next_month_preds(fc: pd.DataFrame, month: pd.Timestamp) -> pd.DataFrame:
    """month + 1 예측을 segment_id + '{KPI}__pred' 열로 바꾼다."""
    fc1 = fc[fc["pred_month"] == month_add(month, 1)].copy()
    pred_cols = [c for c in fc1.columns if c not in {"segment_id", "pred_month"}]
    return fc1.rename(columns={c: f"{c}__pred" for c in pred_cols}).drop(columns=["pred_month"])


def alerts_for_actions(alerts: Optional[pd.DataFrame], panel_fe: pd.DataFrame, month: pd.Timestamp) -> Optional[pd.DataFrame]:
    """엔진에 넘길 경보: 그 달, NORMAL·EMPTY가 아닌 행, 당월 관측 세그먼트."""
    if alerts is None or alerts.empty:
        return None
    a = alerts[(pd.to_datetime(alerts["month"]) == pd.Timestamp(month)) & ~alerts["alert_type"].isin(IGNORED_ALERT_TYPES)]
    return restrict_to_observed(a, panel_fe, month)


def recommend_actions(
    panel_fe: pd.DataFrame,
    preds: pd.DataFrame,
    alerts: Optional[pd.DataFrame],
    month: pd.Timestamp,
    cfg: RadarConfig,
) -> ActionsResult:
    """preds는 next_month_preds 출력. 세그먼트당 최대 cfg.nba_top_k_per_segment건, 전역 cfg.nba_top_n_global건."""
    actions = recommend_enhanced_actions(
        panel_fe, preds, alerts=alerts_for_actions(alerts, panel_fe, month), month=month, cfg=cfg,
    )
    res = ActionsResult(all=actions, top=select_top_actions(actions, cfg=cfg), coverage=action_coverage(actions, panel_fe, month, cfg))
    print(f"     {res.summary()}")
    print(f"     유형별: {res.coverage['by_type']}")
    return res
