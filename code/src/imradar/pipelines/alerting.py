"""경보 단계: 한 달의 잔차 경보, 워치리스트, 경보 세그먼트의 설명.

경보 입력은 대상 월 M의 예측 테이블(residual_alerts.ALERT_INPUT_COLS)이다. 예측을 고르고 만드는 것은
예측 단계 몫(forecasting.forecasts_for_month)이고, forecast_alert_table이 그 출력을 경보 입력으로 바꾼다.
registry_forecast_table은 레지스트리로 두 단계를 잇는 운영 생산자다.
백테스트에서는 harness_forecast_table로 롤링 원점 예측 테이블(imradar.eval.backtest)을 같은 형식으로 바꾼다.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.eval.baselines import BASELINES
from imradar.explain.lgbm_contrib import driver_sentence, local_feature_contrib
from imradar.features.eligibility import activity_frame
from imradar.models.residual_alerts import ALERT_INPUT_COLS, COUNT_COLS, build_watchlist, score_alerts
from imradar.pipelines import forecasting
from imradar.pipelines.forecasting import BASELINE_TYPES, ModelRegistry, as_lgbm_forecast
from imradar.utils import month_add, safe_float

ALERT_KPIS = ("예금총잔액", "대출총잔액", "카드총사용", "디지털거래금액")

DRIVER_COLS = ["month", "segment_id", "kpi", "alert_type", "residual_pct", "driver_kind", "driver"]

# 경보 표 model 열에서 기준선으로 보는 이름: 하네스 후보 이름(persistence 등)과 레지스트리 model_label(naive 등)
BASELINE_MODELS = frozenset(BASELINES) | frozenset(BASELINE_TYPES)


def predict_for_month(
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    kpi: str,
    month: pd.Timestamp,
    horizon: int = 1,
) -> Optional[pd.DataFrame]:
    """month - horizon 행에 (kpi, horizon) 항목을 적용한 원 단위 예측(forecasting.predict_for_month). 없으면 None.

    반환 열: segment_id, month(=예측 대상 월), pred_{kpi}
    """
    return forecasting.predict_for_month(panel_fe, registry, kpi, month, horizon)


def forecast_alert_table(forecasts: pd.DataFrame, panel_fe: pd.DataFrame, month: pd.Timestamp) -> pd.DataFrame:
    """예측 단계의 표본 외 예측(forecasting.FORECAST_COLS, forecasts_for_month 출력)의 대상 월 h=1 행을
    경보 입력 테이블(ALERT_INPUT_COLS + model)로 바꾼다.

    y_prev·y_true는 패널의 month - 1·month 실적, model은 model_type. 전월 행이 없거나 첫 관측 전(pre_birth)인
    세그먼트는 표본 외 예측이 없으므로 뺀다(하네스 target_frame과 같음).
    """
    month = pd.Timestamp(month)
    cols = [*ALERT_INPUT_COLS, "model"]
    f = forecasts[(pd.to_datetime(forecasts["target_month"]) == month) & (forecasts["horizon"] == 1)]
    if f.empty:
        return pd.DataFrame(columns=cols)
    cur = panel_fe[panel_fe["month"] == month]
    prev = panel_fe[panel_fe["month"] == month_add(month, -1)]
    if "pre_birth" in prev.columns:
        prev = prev[pd.to_numeric(prev["pre_birth"], errors="coerce").fillna(0).to_numpy() == 0]
    frames = []
    for kpi, g in f.groupby("kpi", sort=False):
        t = cur[["segment_id", kpi]].rename(columns={kpi: "y_true"})
        t = t.merge(prev[["segment_id", kpi]].rename(columns={kpi: "y_prev"}), on="segment_id", how="inner")
        t = t.merge(g[["segment_id", "pred", "model_type"]].rename(columns={"pred": "y_pred", "model_type": "model"}),
                    on="segment_id", how="left")
        t["month"] = month
        t["kpi"] = kpi
        frames.append(t[cols])
    return pd.concat(frames, ignore_index=True)


def registry_forecast_table(
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    model_targets: Dict[str, str],
    month: pd.Timestamp,
    kpis: Iterable[str] = ALERT_KPIS,
) -> pd.DataFrame:
    """레지스트리의 1개월 항목으로 대상 월 예측 테이블(ALERT_INPUT_COLS + model)을 만든다.

    forecasting.forecasts_for_month(표본 외 예측) → forecast_alert_table. 계절 나이브는 패널에서 1년 전 값을
    찾고, 대상 월 라벨을 학습한 모델이면 ValueError다(운영에서는 TrainResult.asof를 넘긴다).
    model 열은 forecasting.model_label(naive, seasonal_naive, lgbm_<모드>)이고 모델이 없는 KPI는 빠진다.
    """
    kpis = [k for k in kpis if k in model_targets]
    fc = forecasting.forecasts_for_month(panel_fe, registry, month, kpis=kpis, horizon=1)
    return forecast_alert_table(fc, panel_fe, month)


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


def _pct(new: float, old: float) -> str:
    return f"{(new / old - 1) * 100:+.0f}%"


def change_sentence(prev_actual, actual, prev_customers, customers) -> str:
    """전월 대비 실제 변화를 고객 수 변화와 고객당 금액 변화로 나눈 한 줄(백만원)."""
    prev_actual, actual = safe_float(prev_actual, np.nan), safe_float(actual, np.nan)
    pcc, cc = safe_float(prev_customers, np.nan), safe_float(customers, np.nan)
    if np.isnan(prev_actual) or np.isnan(actual) or np.isnan(pcc) or np.isnan(cc):
        return "전월 값 없음"
    if pcc <= 0:
        return f"전월 고객 없음 → 당월 {actual:,.1f}백만원(고객 {cc:.0f}명, 신규 관측)"
    if prev_actual <= 0:
        return f"전월 0 → 당월 {actual:,.1f}백만원(고객 {pcc:.0f}→{cc:.0f}명)"
    head = f"전월 대비 {_pct(actual, prev_actual)}: 고객 {pcc:.0f}→{cc:.0f}명({_pct(cc, pcc)})"
    if cc <= 0:
        return head
    return f"{head}, 고객당 {prev_actual / pcc:,.1f}→{actual / cc:,.1f}백만원({_pct(actual / cc, prev_actual / pcc)})"


def _contrib_sentence(entry, kpi_target: str, row_df: pd.DataFrame) -> Optional[str]:
    fm = as_lgbm_forecast(entry, kpi_target, 1)
    if fm is None or row_df.shape[0] != 1:
        return None
    return driver_sentence(local_feature_contrib(fm, row_df, top_k=8))


def build_drivers(
    watchlist: pd.DataFrame,
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    model_targets: Dict[str, str],
    month: pd.Timestamp,
) -> pd.DataFrame:
    """워치리스트 행마다 (segment_id, kpi) 설명 한 줄(DRIVER_COLS).

    - driver_kind = "contrib": 그 KPI 예측에 학습 모델을 썼으면 그 모델(1개월)의 예측 기준월(month - 1) 행
      피처 기여도 문장(예측 근거. 잔차의 원인은 아님).
    - driver_kind = "mom_change": 기준선 예측기(지속성 등)거나 기여도를 낼 모델이 없으면 전월 대비 실제 변화를
      고객 수와 고객당 금액으로 나눈 한 줄(change_sentence).
    """
    if watchlist is None or watchlist.empty:
        return pd.DataFrame(columns=DRIVER_COLS)
    prev_rows = panel_fe[panel_fe["month"] == month_add(month, -1)]
    rows: List[dict] = []
    for _, w in watchlist.iterrows():
        seg, kpi = w["segment_id"], w["kpi"]
        text, kind = None, "contrib"
        entry = registry.get((kpi, 1))
        if entry is not None and w.get("model") not in BASELINE_MODELS:
            text = _contrib_sentence(entry, model_targets.get(kpi, kpi), prev_rows[prev_rows["segment_id"] == seg])
        if text is None:
            text, kind = change_sentence(
                w.get("prev_actual"), w.get("actual"), w.get("prev_customer_count"), w.get("customer_count")
            ), "mom_change"
        rows.append({
            "month": month, "segment_id": seg, "kpi": kpi, "alert_type": w.get("alert_type"),
            "residual_pct": w.get("residual_pct"), "driver_kind": kind, "driver": text,
        })
    return pd.DataFrame(rows, columns=DRIVER_COLS)


def attach_drivers(watchlist: pd.DataFrame, drivers: pd.DataFrame) -> pd.DataFrame:
    """워치리스트에 (segment_id, kpi)로 driver_kind, driver_summary 열을 붙인다(행 순서 유지)."""
    if watchlist is None or watchlist.empty:
        return watchlist
    if drivers is None or drivers.empty:
        return watchlist.assign(driver_kind=None, driver_summary=None)
    d = drivers[["segment_id", "kpi", "driver_kind", "driver"]].drop_duplicates(["segment_id", "kpi"])
    w = watchlist.drop(columns=[c for c in ("driver_kind", "driver_summary") if c in watchlist.columns])
    return w.merge(d.rename(columns={"driver": "driver_summary"}), on=["segment_id", "kpi"], how="left")
