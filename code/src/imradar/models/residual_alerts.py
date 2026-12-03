"""잔차 경보와 워치리스트.

입력은 대상 월 M의 예측 테이블(ALERT_INPUT_COLS + 고객 수 2열)이다. y_pred는 선택된 예측기(KPI별로
지속성 또는 학습 모델)의 표본 외 예측이고, 테이블을 만드는 쪽은 예측 단계다(docs/PIPELINE.md).

- 대상: 당월 고객 > 0 인 행. 연속 무거래(전월·당월 고객 0)와 첫 관측 전은 뺀다.
  신규 공백(전월 고객 > 0 → 당월 0)은 세그먼트당 한 행의 EMPTY로 따로 낸다(총 경보 수에 넣지 않음).
- 실질성: max(예측, 전월, 당월) >= KPI 하한(cfg.alert_min_scale)인 행만 DROP/SPIKE가 될 수 있다.
- 척도: 대칭 log 비율 log((실적 + c) / (예측 + c)), c = KPI 하한. 하락도 CRITICAL이 될 수 있다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from imradar.config import RadarConfig

ALERT_INPUT_COLS = ("segment_id", "month", "kpi", "y_prev", "y_true", "y_pred")
COUNT_COLS = ("customer_count", "prev_customer_count")
ALERT_TYPES = ("DROP", "SPIKE", "EMPTY", "NORMAL")
SEV_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

# score_alerts 출력 열. 입력에 model(예측기 이름)이 있으면 뒤에 붙는다
ALERT_COLS = [
    "segment_id", "month", "kpi", "alert_type", "severity",
    "actual", "predicted", "prev_actual", "residual", "residual_pct", "log_ratio", "impact",
    "customer_count", "prev_customer_count", "material", "empty_kpis",
]


@dataclass
class Alert:
    segment_id: str
    month: pd.Timestamp
    kpi: str
    actual: float
    predicted: float
    residual: float
    residual_pct: float
    severity: str
    alert_type: str


def kpi_floor(kpi: str, cfg: Optional[RadarConfig] = None) -> float:
    """KPI 실질성 하한(백만원). log 비율 오프셋 c와 같다."""
    cfg = cfg or RadarConfig()
    return float(cfg.alert_min_scale.get(kpi, cfg.alert_default_min_scale))


def kpi_thresholds(kpi: str, cfg: Optional[RadarConfig] = None):
    """(하락, 상승) 탐지 임계(실적/예측 - 1)."""
    cfg = cfg or RadarConfig()
    return tuple(cfg.alert_thresholds.get(kpi, cfg.alert_default_threshold))


def _num(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64")


def score_alerts(table: pd.DataFrame, cfg: Optional[RadarConfig] = None) -> pd.DataFrame:
    """예측 테이블 → 경보 표(ALERT_COLS). 입력 행 순서와 무관하게 (month, segment_id, kpi) 순으로 낸다.

    table 열: ALERT_INPUT_COLS(y_prev = 전월 실적, y_true = 당월 실적, y_pred = 당월 예측, 백만원),
    customer_count(당월), prev_customer_count(전월, 결측은 0). 선택 열 model은 그대로 넘긴다.
    """
    cfg = cfg or RadarConfig()
    missing = [c for c in (*ALERT_INPUT_COLS, *COUNT_COLS) if c not in table.columns]
    if missing:
        raise ValueError(f"경보 입력 테이블에 열이 없습니다: {', '.join(missing)}")
    extra = ["model"] if "model" in table.columns else []
    cols = ALERT_COLS + extra
    if table.empty:
        return pd.DataFrame(columns=cols)

    d = table[[*ALERT_INPUT_COLS, *COUNT_COLS, *extra]].copy()
    kpis = d["kpi"].astype(str)
    c = kpis.map(lambda k: kpi_floor(k, cfg)).to_numpy(dtype="float64")
    thr = kpis.map(lambda k: kpi_thresholds(k, cfg))
    dn = np.log1p(np.array([t[0] for t in thr], dtype="float64"))
    up = np.log1p(np.array([t[1] for t in thr], dtype="float64"))

    a, p, prev = _num(d["y_true"]), _num(d["y_pred"]), _num(d["y_prev"])
    cc = np.nan_to_num(_num(d["customer_count"]), nan=0.0)
    pcc = np.nan_to_num(_num(d["prev_customer_count"]), nan=0.0)
    material = np.fmax(np.fmax(p, prev), a) >= c  # fmax는 결측을 건너뛴다

    with np.errstate(invalid="ignore", divide="ignore"):
        log_ratio = np.log((np.clip(a, 0, None) + c) / (np.clip(p, 0, None) + c))
        residual = a - p
        residual_pct = residual / np.fmax(p, c)
    severity = np.select(
        [np.abs(log_ratio) >= np.log(r) for r in reversed(cfg.alert_severity_ratios)],
        ["CRITICAL", "HIGH", "MEDIUM"],
        default="LOW",
    ).astype(object)
    alert_type = np.where(material & (log_ratio <= dn), "DROP",
                          np.where(material & (log_ratio >= up), "SPIKE", "NORMAL"))
    severity[alert_type == "NORMAL"] = None

    out = pd.DataFrame({
        "segment_id": d["segment_id"].to_numpy(),
        "month": d["month"].to_numpy(),
        "kpi": kpis.to_numpy(),
        "alert_type": alert_type,
        "severity": severity,
        "actual": a,
        "predicted": p,
        "prev_actual": prev,
        "residual": residual,
        "residual_pct": residual_pct,
        "log_ratio": log_ratio,
        "impact": np.abs(residual),
        "customer_count": cc,
        "prev_customer_count": pcc,
        "material": material,
        "empty_kpis": None,
    })
    for col in extra:
        out[col] = d[col].to_numpy()

    observed = cc > 0
    parts = [out[observed]]
    empty_src = out[(~observed) & (pcc > 0) & material]
    if not empty_src.empty:
        g = empty_src.groupby(["segment_id", "month"], sort=False)
        empty = g.agg(
            prev_customer_count=("prev_customer_count", "max"),
            empty_kpis=("kpi", lambda s: ",".join(sorted(set(s)))),
            **{col: (col, "first") for col in extra},
        ).reset_index()
        empty["alert_type"] = "EMPTY"
        empty["customer_count"] = 0.0
        empty["material"] = True
        parts.append(empty.reindex(columns=cols))
    parts = [x for x in parts if not x.empty]
    res = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    res = res[cols].sort_values(["month", "segment_id", "kpi"], na_position="last", kind="mergesort")
    return res.reset_index(drop=True)


def build_watchlist(alerts: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
    """DROP·SPIKE 경보를 심각도 → 영향 금액(|실적 - 예측|) → segment_id → kpi 순으로 top_n건.

    쿼터(심각도·KPI·업종 할당)는 두지 않는다. 정렬 키가 (세그먼트, KPI)까지 가므로 입력 행 순서와 무관하다.
    alert_score는 |log 비율|(표시용).
    """
    if alerts.empty or "alert_type" not in alerts.columns:
        return pd.DataFrame()
    a = alerts[alerts["alert_type"].isin(["DROP", "SPIKE"])].copy()
    a["alert_score"] = a["log_ratio"].abs()
    a["_sev"] = a["severity"].map(SEV_RANK).fillna(0)
    a = a.sort_values(
        ["_sev", "impact", "segment_id", "kpi", "month"],
        ascending=[False, False, True, True, True],
        kind="mergesort",
    )
    return a.head(top_n).drop(columns="_sev").reset_index(drop=True)


def get_alert_summary(alerts: pd.DataFrame) -> Dict[str, float]:
    """경보 요약. total_alerts는 DROP·SPIKE만 센다(EMPTY는 empty_count)."""
    hits = alerts[alerts["alert_type"].isin(["DROP", "SPIKE"])]
    return {
        "total_alerts": len(hits),
        "critical_count": int((hits["severity"] == "CRITICAL").sum()),
        "high_count": int((hits["severity"] == "HIGH").sum()),
        "medium_count": int((hits["severity"] == "MEDIUM").sum()),
        "low_count": int((hits["severity"] == "LOW").sum()),
        "drop_count": int((hits["alert_type"] == "DROP").sum()),
        "spike_count": int((hits["alert_type"] == "SPIKE").sum()),
        "empty_count": int((alerts["alert_type"] == "EMPTY").sum()),
        "unique_segments": int(hits["segment_id"].nunique()),
        "avg_abs_log_ratio": float(hits["log_ratio"].abs().mean()) if len(hits) else 0.0,
    }
