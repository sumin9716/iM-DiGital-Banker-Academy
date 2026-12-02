"""경보 단계: 한 달의 잔차 경보, 워치리스트, 경보 세그먼트의 설명.

경보 입력은 대상 월 M의 예측 테이블(residual_alerts.ALERT_INPUT_COLS)이다. 예측을 고르고 만드는 것은
예측 단계 몫이고, 여기의 registry_forecast_table은 레지스트리 1개월 모델로 그 테이블을 만드는 기본 생산자다.
백테스트에서는 harness_forecast_table로 롤링 원점 예측 테이블(imradar.eval.backtest)을 같은 형식으로 바꾼다.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import pandas as pd

from imradar.config import RadarConfig
from imradar.explain.lgbm_contrib import driver_sentence, local_feature_contrib
from imradar.features.eligibility import activity_frame
from imradar.features.kpi import inverse_target_transform
from imradar.models.residual_alerts import ALERT_INPUT_COLS, COUNT_COLS, build_watchlist, score_alerts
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


def registry_forecast_table(
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    model_targets: Dict[str, str],
    month: pd.Timestamp,
    kpis: Iterable[str] = ALERT_KPIS,
) -> pd.DataFrame:
    """레지스트리의 1개월 모델(month - 1 행에 적용)로 대상 월 예측 테이블(ALERT_INPUT_COLS + model)을 만든다.

    model 열은 레지스트리 항목 종류('lgbm', 'ensemble' 등)다. 모델이 없는 KPI는 빠진다.
    """
    month = pd.Timestamp(month)
    cur = panel_fe[panel_fe["month"] == month]
    prev = panel_fe[panel_fe["month"] == month_add(month, -1)]
    frames = []
    for kpi in kpis:
        if kpi not in model_targets:
            continue
        pred_df = predict_for_month(panel_fe, registry, kpi, month)
        if pred_df is None:
            continue
        t = cur[["segment_id", kpi]].rename(columns={kpi: "y_true"})
        t = t.merge(prev[["segment_id", kpi]].rename(columns={kpi: "y_prev"}), on="segment_id", how="left")
        t = t.merge(pred_df.drop(columns="month").rename(columns={f"pred_{kpi}": "y_pred"}), on="segment_id", how="left")
        t["month"] = month
        t["kpi"] = kpi
        t["model"] = registry[(kpi, 1)]["type"]
        frames.append(t[[*ALERT_INPUT_COLS, "model"]])
    if not frames:
        return pd.DataFrame(columns=[*ALERT_INPUT_COLS, "model"])
    return pd.concat(frames, ignore_index=True)


def harness_forecast_table(table: pd.DataFrame, month: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """롤링 원점 예측 테이블(imradar.eval.backtest.TABLE_COLS)의 h=1 행을 경보 입력 테이블로 바꾼다.

    경보 월 = target_month, 전월 = 원점월. 고객 수(cc_now, cc_true)도 함께 옮기므로 패널 없이 score_alerts에 넣을 수 있다.
    """
    t = table[table["horizon"] == 1]
    if month is not None:
        t = t[pd.to_datetime(t["target_month"]) == pd.Timestamp(month)]
    out = pd.DataFrame({
        "segment_id": t["segment_id"].to_numpy(),
        "month": pd.to_datetime(t["target_month"]).to_numpy(),
        "kpi": t["kpi"].to_numpy(),
        "y_prev": t["y_now"].to_numpy(),
        "y_true": t["y_true"].to_numpy(),
        "y_pred": t["y_pred"].to_numpy(),
        "customer_count": t["cc_true"].to_numpy(),
        "prev_customer_count": t["cc_now"].to_numpy(),
        "model": t["model"].to_numpy(),
    })
    if "train_end" in t.columns:
        out["train_end"] = t["train_end"].to_numpy()
    return out


def score_alerts_for_month(
    forecasts: pd.DataFrame,
    panel_fe: pd.DataFrame,
    month: pd.Timestamp,
    cfg: Optional[RadarConfig] = None,
) -> pd.DataFrame:
    """대상 월 예측 테이블 → 경보 표(residual_alerts.ALERT_COLS).

    고객 수 열이 없으면 패널에서 당월·전월 고객 수를 붙인다(features.eligibility.activity_frame).
    """
    month = pd.Timestamp(month)
    t = forecasts[pd.to_datetime(forecasts["month"]) == month]
    if not set(COUNT_COLS) <= set(t.columns):
        counts = activity_frame(panel_fe, month)[["segment_id", *COUNT_COLS]]
        t = t.drop(columns=[c for c in COUNT_COLS if c in t.columns]).merge(counts, on="segment_id", how="left")
    return score_alerts(t, cfg)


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
