"""경보 단계: 한 달의 잔차 경보, 워치리스트, 경보 세그먼트의 피처 기여도 설명.

score_alerts_for_month는 월 m의 실적을 m-1 행에 1개월 모델을 적용한 예측과 비교한다.
월별로 따로 부르면 경보 백테스트에도 같은 함수를 쓸 수 있다.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import pandas as pd

from imradar.explain.lgbm_contrib import driver_sentence, local_feature_contrib
from imradar.features.kpi import inverse_target_transform
from imradar.models.residual_alerts import build_watchlist, score_residual_alerts
from imradar.pipelines.forecasting import ModelRegistry, as_lgbm_forecast, predict_model
from imradar.utils import month_add

ALERT_KPIS = ("예금총잔액", "대출총잔액", "카드총사용", "디지털거래금액")

DRIVER_COLS = ["month", "segment_id", "kpi", "alert_type", "residual_pct", "driver"]


def predict_for_month(
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    kpi: str,
    month: pd.Timestamp,
    horizon: int = 1,
) -> Optional[pd.DataFrame]:
    """month - horizon 행에 (kpi, horizon) 모델을 적용한 원 단위 예측. 모델이 없으면 None.

    반환 열: segment_id, month(=예측 대상 월), pred_{kpi}
    """
    model_entry = registry.get((kpi, horizon))
    if model_entry is None:
        return None
    base_rows = panel_fe[panel_fe["month"] == month_add(month, -horizon)]
    y_hat = predict_model(model_entry, base_rows)
    return pd.DataFrame({
        "segment_id": base_rows["segment_id"].values,
        "month": month,
        f"pred_{kpi}": inverse_target_transform(kpi, y_hat),
    })


def score_alerts_for_month(
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    model_targets: Dict[str, str],
    month: pd.Timestamp,
    kpis: Iterable[str] = ALERT_KPIS,
) -> pd.DataFrame:
    """KPI별 잔차 경보를 이어 붙인다(score_residual_alerts 출력 열). 경보 대상 KPI가 없으면 빈 표."""
    cur_rows = panel_fe[panel_fe["month"] == month]
    frames = []
    for kpi in kpis:
        if kpi not in model_targets:
            continue
        pred_df = predict_for_month(panel_fe, registry, kpi, month)
        if pred_df is None:
            continue
        merged = cur_rows[["segment_id", "month", kpi]].copy().merge(pred_df, on=["segment_id", "month"], how="left")
        frames.append(score_residual_alerts(
            merged,
            kpi=kpi,
            pred_col=f"pred_{kpi}",
            actual_col=kpi,
            month_col="month",
            segment_col="segment_id",
        ))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_watchlist_for_month(alerts: pd.DataFrame, segment_meta: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
    """워치리스트(build_watchlist 출력 + 세그먼트 키 4열)."""
    if alerts.empty:
        return pd.DataFrame()
    return build_watchlist(alerts, top_n=top_n).merge(segment_meta, on="segment_id", how="left")


def _select_with_diversity(df: pd.DataFrame, n: int = 30, ascending: bool = True, max_per_ind: int = 3) -> pd.DataFrame:
    """잔차율 순으로 고르되 업종당 max_per_ind건까지만."""
    if df.empty:
        return pd.DataFrame()
    df = df.sort_values("residual_pct", ascending=ascending)
    selected = []
    ind_counts: Dict[str, int] = {}
    for _, row in df.iterrows():
        ind = row["_industry"]
        cnt = ind_counts.get(ind, 0)
        if cnt < max_per_ind:
            selected.append(row)
            ind_counts[ind] = cnt + 1
        if len(selected) >= n:
            break
    return pd.DataFrame(selected)


def _driver_row(model_entry, kpi_target: str, row_df: pd.DataFrame, month, seg, kpi, alert_type, residual_pct):
    fm_explain = as_lgbm_forecast(model_entry, kpi_target, 1)
    if fm_explain is None:
        return None
    contrib = local_feature_contrib(fm_explain, row_df, top_k=8)
    return {
        "month": month,
        "segment_id": seg,
        "kpi": kpi,
        "alert_type": alert_type,
        "residual_pct": residual_pct,
        "driver": driver_sentence(contrib),
    }


def build_drivers(
    alerts: pd.DataFrame,
    watchlist: pd.DataFrame,
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    model_targets: Dict[str, str],
    month: pd.Timestamp,
    kpis: Iterable[str] = ALERT_KPIS,
) -> pd.DataFrame:
    """경보 세그먼트의 예측 피처 기여도 문장(DRIVER_COLS).

    KPI별 DROP·SPIKE 상위 30건(업종당 3건)과, 그 밖의 워치리스트 상위 50건 세그먼트를 설명한다.
    설명은 예측 기준월(month - 1) 행의 1개월 모델 기여도다.
    """
    if alerts.empty:
        return pd.DataFrame()
    prev_rows = panel_fe[panel_fe["month"] == month_add(month, -1)]
    rows: List[dict] = []

    for kpi in kpis:
        if kpi not in model_targets:
            continue
        model_entry = registry.get((kpi, 1))
        if model_entry is None:
            continue
        kpi_alerts = alerts[alerts["kpi"] == kpi]
        alerts_bad = kpi_alerts[kpi_alerts["alert_type"] != "NORMAL"].copy()
        if alerts_bad.empty:
            continue
        alerts_bad["_industry"] = alerts_bad["segment_id"].apply(
            lambda x: x.split("|")[0] if isinstance(x, str) and "|" in x else x
        )
        top_drop = _select_with_diversity(alerts_bad[alerts_bad["alert_type"] == "DROP"], n=30, ascending=True)
        top_spike = _select_with_diversity(alerts_bad[alerts_bad["alert_type"] == "SPIKE"], n=30, ascending=False)
        top_bad = pd.concat([top_drop, top_spike], ignore_index=True)

        for _, arow in top_bad.iterrows():
            seg = arow["segment_id"]
            row_df = prev_rows[prev_rows["segment_id"] == seg].head(1)
            if row_df.shape[0] != 1:
                continue
            drv = _driver_row(
                model_entry, model_targets[kpi], row_df, month, seg, kpi, arow["alert_type"], arow["residual_pct"]
            )
            if drv is not None:
                rows.append(drv)

    # 워치리스트 상위 세그먼트 중 설명이 없는 것을 해당 KPI 모델로 추가
    existing = set(r["segment_id"] for r in rows)
    for _, wrow in watchlist.head(50).iterrows():
        seg = wrow["segment_id"]
        kpi = wrow.get("kpi", "예금총잔액")
        if seg in existing:
            continue
        model_entry = registry.get((kpi, 1))
        if model_entry is None:
            continue
        row_df = prev_rows[prev_rows["segment_id"] == seg].head(1)
        if row_df.shape[0] != 1:
            continue
        try:
            drv = _driver_row(
                model_entry, model_targets.get(kpi, kpi), row_df, month, seg, kpi,
                wrow.get("alert_type", ""), wrow.get("residual_pct", 0),
            )
            if drv is None:
                continue
            rows.append(drv)
            existing.add(seg)
        except Exception as e:
            print(f"     드라이버 생성 건너뜀 ({seg}, {kpi}): {e}")

    return pd.DataFrame(rows) if rows else pd.DataFrame()
