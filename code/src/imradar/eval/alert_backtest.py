"""경보 백테스트: 롤링 원점 예측 테이블 위에서 월별 경보를 재현하고 사후 라벨로 정밀도·재현율을 잰다.

라벨 두 가지(대상 행 = 경보 월 M의 (세그먼트, KPI), 금액은 원 척도 백만원, 하한은 경보 실질성 하한과 같음):
- persistent(이동 지속성): M의 전월 대비 이동 log((a+1)/(L+1))이 ±move 이상이고, 이후 horizon개월 평균 F도
  전월 L 대비 같은 방향으로 ±move 이상이며 |L - F| >= 하한. 당월 이동을 조건으로 쓰므로 '조기경보'가 아니라
  '이동 지속성 탐지'를 잰다(전월 대비 기준 경보에 유리).
- forward(전향): 직전 3개월 평균 B → 이후 horizon개월 평균 F가 ±move 이상이고 |B - F| >= 하한. 당월 이동 조건 없음.
상승 문턱은 하락과 대칭(log 비율 -log(1 - move))이다.
"""

from __future__ import annotations

import warnings
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.features.eligibility import value_at_offset
from imradar.models.residual_alerts import SEV_RANK, build_watchlist, kpi_floor, score_alerts

LABELS = ("persistent", "forward")
HITS = ("DROP", "SPIKE")

NOTES = (
    "persistent 라벨은 당월 전월 대비 ±20% 이동을 조건으로 쓰므로 '이동 지속성 탐지'를 잰다. "
    "전월 대비 변화가 작은 경보(모델만 낸 경보 등)는 정의상 사건이 될 수 없어 전월 대비 기준에 유리하다.",
    "forward 라벨(직전 3개월 평균 → 이후 3개월 평균)은 당월 이동 조건이 없어 두 기준을 더 공정하게 비교한다.",
    "라벨의 금액 하한(|이동 금액| >= KPI 하한)과 경보 실질성 하한(max(예측, 전월, 당월) >= KPI 하한)이 같은 값이다. "
    "하한 미만 행은 정의상 사건이 될 수 없으므로, 하한으로 거른 만큼 정밀도가 기계적으로 오른다.",
    "EMPTY(신규 공백)는 DROP·SPIKE 정밀도·재현율에 넣지 않고 따로 센다.",
)


def shift_labels(
    panel: pd.DataFrame,
    kpis: Iterable[str],
    cfg: Optional[RadarConfig] = None,
    move: float = 0.2,
    horizon: int = 3,
    base_window: int = 3,
    months: Optional[Iterable] = None,
) -> pd.DataFrame:
    """(segment_id, month, kpi)별 label_persistent, label_forward ('DROP' / 'SPIKE' / '', 정의 불가면 결측)."""
    cfg = cfg or RadarConfig()
    dn = np.log(1 - move)
    frames = []
    for kpi in kpis:
        v = pd.to_numeric(panel[kpi], errors="coerce")
        a = v.to_numpy(dtype="float64")
        prev = value_at_offset(panel, v, -1).to_numpy()
        fut = np.column_stack([value_at_offset(panel, v, k).to_numpy() for k in range(1, horizon + 1)])
        past = np.column_stack([value_at_offset(panel, v, -k).to_numpy() for k in range(1, base_window + 1)])
        F = fut.mean(axis=1)  # 하나라도 없으면 결측
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            B = np.nanmean(past, axis=1)  # 직전 달이 일부 없으면 있는 달만
            mv = np.log((a + 1) / (prev + 1))
            fu = np.log((F + 1) / (prev + 1))
            sh = np.log((F + 1) / (B + 1))
        floor = kpi_floor(kpi, cfg)
        pers = np.where((mv <= dn) & (fu <= dn) & (prev - F >= floor), "DROP",
                        np.where((mv >= -dn) & (fu >= -dn) & (F - prev >= floor), "SPIKE", ""))
        fwd = np.where((sh <= dn) & (B - F >= floor), "DROP", np.where((sh >= -dn) & (F - B >= floor), "SPIKE", ""))
        pers = pd.Series(pers, dtype=object).where(~(np.isnan(prev) | np.isnan(F)))
        fwd = pd.Series(fwd, dtype=object).where(~(np.isnan(B) | np.isnan(F)))
        frames.append(pd.DataFrame({
            "segment_id": panel["segment_id"].to_numpy(),
            "month": pd.to_datetime(panel["month"]).to_numpy(),
            "kpi": kpi,
            "label_persistent": pers.to_numpy(),
            "label_forward": fwd.to_numpy(),
        }))
    out = pd.concat(frames, ignore_index=True)
    if months is not None:
        out = out[out["month"].isin(pd.to_datetime(list(months)))]
    return out.reset_index(drop=True)


def mom_alerts(table: pd.DataFrame, cfg: Optional[RadarConfig] = None) -> pd.DataFrame:
    """같은 규칙을 전월 실적 기준(y_pred = y_prev, 지속성 예측)으로 적용한 경보."""
    t = table.assign(y_pred=table["y_prev"])
    if "model" in t.columns:
        t["model"] = "mom"
    return score_alerts(t, cfg)


def _hit(alert_type: pd.Series, label: pd.Series) -> pd.Series:
    return alert_type.isin(HITS) & (alert_type == label)


def _precision(df: pd.DataFrame, label_col: str) -> float:
    a = df[df["alert_type"].isin(HITS)]
    return float(_hit(a["alert_type"], a[label_col]).mean()) if len(a) else float("nan")


def evaluate_alerts(
    alerts: pd.DataFrame,
    labels: pd.DataFrame,
    top_n: int = 50,
    label: str = "persistent",
) -> Dict[str, pd.DataFrame]:
    """경보 표(score_alerts 출력, 여러 달 가능)를 라벨 하나로 평가한다.

    대상 행은 경보 표의 KPI 행(당월 관측)이고 라벨이 정의된 행만 쓴다. EMPTY는 따로 센다.
    반환: summary(한 행), monthly(월별), severity(등급별), empty(한 행).
    """
    col = f"label_{label}"
    keys = ["segment_id", "month", "kpi"]
    scored = alerts[alerts["alert_type"] != "EMPTY"].merge(labels[keys + [col]], on=keys, how="left")
    scored = scored[scored[col].notna()]
    is_alert = scored["alert_type"].isin(HITS)
    hit = _hit(scored["alert_type"], scored[col])
    n_events = int((scored[col] != "").sum())
    n_months = max(scored["month"].nunique(), 1)

    tops = []
    for _, g in scored.groupby("month", sort=True):
        tops.append(build_watchlist(g, top_n=top_n))
    top = pd.concat(tops, ignore_index=True) if tops else pd.DataFrame(columns=scored.columns)

    summary = {
        "label": label,
        "n_months": int(scored["month"].nunique()),
        "n_rows": int(len(scored)),
        "n_alerts": int(is_alert.sum()),
        "alerts_per_month": float(is_alert.sum() / n_months),
        "alert_rate": float(is_alert.mean()) if len(scored) else float("nan"),
        "n_events": n_events,
        "event_rate": float(n_events / len(scored)) if len(scored) else float("nan"),
        "precision": float(hit[is_alert].mean()) if is_alert.any() else float("nan"),
        "recall": float(hit.sum() / n_events) if n_events else float("nan"),
        "precision_drop": _precision(scored[scored["alert_type"] == "DROP"], col),
        "precision_spike": _precision(scored[scored["alert_type"] == "SPIKE"], col),
        f"top{top_n}_precision": _precision(top, col),
    }

    monthly = []
    for m, g in scored.groupby("month", sort=True):
        ga = g["alert_type"].isin(HITS)
        monthly.append({
            "label": label, "month": m, "n_rows": len(g), "n_alerts": int(ga.sum()),
            "alert_rate": float(ga.mean()), "precision": _precision(g, col),
            f"top{top_n}_precision": _precision(top[top["month"] == m], col),
        })

    sev = []
    for s in sorted(SEV_RANK, key=SEV_RANK.get, reverse=True):
        for t in HITS:
            g = scored[(scored["severity"] == s) & (scored["alert_type"] == t)]
            sev.append({"label": label, "alert_type": t, "severity": s, "n": len(g),
                        "per_month": len(g) / n_months, "precision": _precision(g, col)})

    empty_rows = alerts[alerts["alert_type"] == "EMPTY"]
    empty = {"label": label, "n_empty": int(len(empty_rows)), "empty_per_month": float(len(empty_rows) / n_months)}
    if len(empty_rows):
        # 하한을 넘은 KPI 중 하나라도 하락 라벨이면 사건
        ex = empty_rows[["segment_id", "month", "empty_kpis"]].assign(kpi=lambda d: d["empty_kpis"].str.split(","))
        ex = ex.explode("kpi").merge(labels[keys + [col]], on=keys, how="left")
        ev = ex.groupby(["segment_id", "month"])[col].apply(lambda s: bool((s == "DROP").any()))
        empty["empty_drop_label_share"] = float(ev.mean())
    else:
        empty["empty_drop_label_share"] = float("nan")

    return {
        "summary": pd.DataFrame([summary]),
        "monthly": pd.DataFrame(monthly),
        "severity": pd.DataFrame(sev),
        "empty": pd.DataFrame([empty]),
    }


def compare_bases(
    model_alerts: pd.DataFrame,
    mom: pd.DataFrame,
    labels: pd.DataFrame,
    label: str = "persistent",
) -> pd.DataFrame:
    """모델 기준 경보와 전월 대비 기준 경보를 (segment_id, month, kpi)로 맞춰 both / model_only / mom_only /
    opposite(서로 반대 방향)별 건수와 정밀도. both·model_only·opposite는 모델 경보 방향, mom_only는 전월 대비 방향으로 맞힌다."""
    col = f"label_{label}"
    keys = ["segment_id", "month", "kpi"]
    m = model_alerts[model_alerts["alert_type"] != "EMPTY"][keys + ["alert_type"]]
    p = mom[mom["alert_type"] != "EMPTY"][keys + ["alert_type"]].rename(columns={"alert_type": "mom_type"})
    j = m.merge(p, on=keys, how="outer").merge(labels[keys + [col]], on=keys, how="left")
    j = j[j[col].notna()]
    ma, pa = j["alert_type"].isin(HITS), j["mom_type"].isin(HITS)
    cats = {
        "both": ma & pa & (j["alert_type"] == j["mom_type"]),
        "model_only": ma & ~pa,
        "mom_only": pa & ~ma,
        "opposite": ma & pa & (j["alert_type"] != j["mom_type"]),
    }
    n_months = max(j["month"].nunique(), 1)
    rows = []
    for name, mask in cats.items():
        g = j[mask]
        typ = g["mom_type"] if name == "mom_only" else g["alert_type"]
        rows.append({
            "label": label, "basis": name, "n": int(mask.sum()), "per_month": float(mask.sum() / n_months),
            "precision": float(_hit(typ, g[col]).mean()) if len(g) else float("nan"),
        })
    return pd.DataFrame(rows)


def run_alert_backtest(
    tables: Dict[str, pd.DataFrame],
    labels: pd.DataFrame,
    cfg: Optional[RadarConfig] = None,
    top_n: int = 50,
    label_names: Iterable[str] = LABELS,
) -> Dict[str, pd.DataFrame]:
    """예측기별 경보 입력 테이블(alerting.harness_forecast_table 형식, 여러 달) → 평가 표들.

    각 예측기 결과와 함께 전월 대비 기준(mom)의 결과와 기준 비교(both/model_only/mom_only)를 낸다.
    """
    out: Dict[str, List[pd.DataFrame]] = {"summary": [], "monthly": [], "severity": [], "empty": [], "basis": []}
    mom_done = False
    for name, table in tables.items():
        alerts = score_alerts(table, cfg)
        mom = mom_alerts(table, cfg)
        for lab in label_names:
            res = evaluate_alerts(alerts, labels, top_n=top_n, label=lab)
            for k, df in res.items():
                out[k].append(df.assign(model=name))
            out["basis"].append(compare_bases(alerts, mom, labels, label=lab).assign(model=name))
            if not mom_done:
                for k, df in evaluate_alerts(mom, labels, top_n=top_n, label=lab).items():
                    out[k].append(df.assign(model="mom"))
        mom_done = True
    return {k: _front(pd.concat(v, ignore_index=True), "model") if v else pd.DataFrame() for k, v in out.items()}


def _front(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df[[col] + [c for c in df.columns if c != col]]
