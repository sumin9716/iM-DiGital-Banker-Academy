"""추천 단계: 다음 달 예측과 이번 달 경보로 세그먼트별 액션을 만든다."""

from __future__ import annotations

from typing import List, Optional, Tuple

import pandas as pd

from imradar.config import RadarConfig
from imradar.recommend.enhanced_rules import recommend_enhanced_actions
from imradar.recommend.rules import recommend_actions
from imradar.utils import month_add

ACTION_KPI_COLS = ("예금총잔액", "대출총잔액", "카드총사용", "디지털거래금액", "순유입", "FX총액")


def next_month_preds(fc: pd.DataFrame, month: pd.Timestamp) -> pd.DataFrame:
    """month + 1 예측을 segment_id + '{KPI}__pred' 열로 바꾼다."""
    fc1 = fc[fc["pred_month"] == month_add(month, 1)].copy()
    pred_cols = [c for c in fc1.columns if c not in {"segment_id", "pred_month"}]
    return fc1.rename(columns={c: f"{c}__pred" for c in pred_cols}).drop(columns=["pred_month"])


def action_kpi_cols(panel_fe: pd.DataFrame) -> List[str]:
    return [c for c in ACTION_KPI_COLS if c in panel_fe.columns]


def _alerts_for_month(alerts: Optional[pd.DataFrame], month: pd.Timestamp) -> Optional[pd.DataFrame]:
    if alerts is None or alerts.empty:
        return None
    return alerts[alerts["month"] == month]


def recommend_rule_actions(
    panel_fe: pd.DataFrame,
    preds: pd.DataFrame,
    alerts: Optional[pd.DataFrame],
    month: pd.Timestamp,
) -> pd.DataFrame:
    """rules.recommend_actions(세그먼트당 3건, 전체 200건). preds는 next_month_preds 출력."""
    return recommend_actions(
        current_df=panel_fe,
        pred_df=preds,
        month=month,
        kpi_cols=action_kpi_cols(panel_fe),
        alerts=_alerts_for_month(alerts, month),
        top_k_per_segment=3,
        top_n_global=200,
    )


def recommend_enhanced(
    panel_fe: pd.DataFrame,
    preds: pd.DataFrame,
    alerts: Optional[pd.DataFrame],
    month: pd.Timestamp,
    cfg: RadarConfig,
) -> pd.DataFrame:
    """enhanced_rules 엔진. preds는 next_month_preds 출력."""
    preds_for_enhanced = preds.rename(columns={c: c.replace("__pred", "") for c in preds.columns if "__pred" in c})
    panel_with_regime = panel_fe.copy()
    if "regime" not in panel_with_regime.columns:
        panel_with_regime["regime"] = ""
    enhanced = recommend_enhanced_actions(
        panel=panel_with_regime,
        preds_df=preds_for_enhanced,
        alerts=_alerts_for_month(alerts, month),
        fx_regime_col="regime",
        top_k=5,
        cfg=cfg,
    )
    if not enhanced.empty:
        print(f"     Action Types: {dict(enhanced['action_type'].value_counts().head(5))}")
        print(f"     Categories: {dict(enhanced['category'].value_counts())}")
        print(f"     Total Enhanced Actions: {len(enhanced)}")
        print(f"     Unique Segments: {enhanced['segment_id'].nunique()}")
    return enhanced


def enrich_with_similarity(actions: pd.DataFrame, panel_fe: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """액션에 유사 세그먼트 정보를 붙이고, 액션 상위 100개 세그먼트의 유사도 리포트를 만든다."""
    from imradar.recommend.embedding_recommender import (
        compute_segment_similarity_report,
        enrich_actions_with_collaborative,
    )

    kpi_cols = action_kpi_cols(panel_fe)
    enriched = enrich_actions_with_collaborative(actions, panel_fe, kpi_cols)
    target_segments = actions["segment_id"].unique()[:100].tolist()
    report = compute_segment_similarity_report(panel_fe, kpi_cols, target_segments, top_k=3)
    return enriched, report
