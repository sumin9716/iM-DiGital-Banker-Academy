from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


def reference_edges(reference: np.ndarray, bins: int = 10, max_categories: int = 10) -> Optional[np.ndarray]:
    """기준 구간 값으로 정한 공통 경계(양끝 ±inf). 계산할 수 없으면 None.

    - 값 종류가 max_categories 이하면 값 자체를 구간으로(인접 값의 중간이 경계)
    - 아니면 기준 분위수 경계. 0 비중이 한 구간(1/bins) 이상이면 0 전용 구간을 두고 0이 아닌 값의 분위수를 쓴다
    """
    ref = np.asarray(reference, dtype="float64")
    ref = ref[np.isfinite(ref)]
    vals = np.unique(ref)
    if len(vals) < 2:
        return None
    if len(vals) <= max_categories:
        inner = (vals[:-1] + vals[1:]) / 2
    elif (ref == 0).mean() >= 1.0 / bins:
        nz = ref[ref != 0]
        q = np.unique(np.quantile(nz, np.linspace(0, 1, bins + 1))[1:-1]) if len(nz) else np.array([])
        tiny = 1e-12
        inner = np.unique(np.concatenate([q[q < -tiny], [-tiny, tiny], q[q > tiny]]))
    else:
        inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1])
    if len(inner) < 1:
        return None
    return np.concatenate([[-np.inf], inner, [np.inf]])


def _shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges[1:-1], values, side="right")
    counts = np.bincount(idx, minlength=len(edges) - 1).astype("float64")
    return counts / counts.sum()


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """PSI. 기준 구간 분위수로 정한 공통 경계(reference_edges)로 두 분포를 같은 구간에 넣는다."""
    ref = np.asarray(reference, dtype="float64")
    cur = np.asarray(current, dtype="float64")
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return np.nan
    edges = reference_edges(ref, bins)
    if edges is None:
        return np.nan
    r = np.clip(_shares(ref, edges), eps, None)
    c = np.clip(_shares(cur, edges), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def month_constant_columns(df: pd.DataFrame, cols: List[str], month_col: str) -> List[str]:
    """월 안에서 값이 하나뿐인 열(거시지표·달력·시간 인덱스). 세그먼트 분포가 없어 PSI 대상이 아니다."""
    present = [c for c in cols if c in df.columns]
    if not present:
        return []
    nun = df.groupby(month_col)[present].nunique(dropna=True).max()
    return [c for c in present if nun[c] <= 1]


def compute_numeric_drift(
    df: pd.DataFrame,
    current_mask: pd.Series,
    reference_mask: pd.Series,
    cols: List[str],
    bins: int = 10,
    month_col: Optional[str] = None,
    exclude: Iterable[str] = (),
) -> pd.DataFrame:
    """숫자 열의 드리프트(PSI)와 기준·현재 요약.

    status: ok(PSI 계산), month_constant(month_col을 주면 월 안에서 값이 하나뿐인 열),
    excluded(exclude, 예: 달마다 구조적으로 늘어나는 segment_age), degenerate(기준 값이 한 종류).
    """
    sel = df[current_mask | reference_mask]
    constant = set(month_constant_columns(sel, cols, month_col)) if month_col else set()
    exclude = set(exclude)
    rows = []
    for c in cols:
        if c not in df.columns:
            continue
        ref = pd.to_numeric(df.loc[reference_mask, c], errors="coerce").to_numpy(dtype="float64")
        cur = pd.to_numeric(df.loc[current_mask, c], errors="coerce").to_numpy(dtype="float64")
        edges = reference_edges(ref[np.isfinite(ref)], bins)
        if c in constant:
            status, psi = "month_constant", np.nan
        elif c in exclude:
            status, psi = "excluded", np.nan
        elif edges is None:
            status, psi = "degenerate", np.nan
        else:
            status, psi = "ok", compute_psi(ref, cur, bins=bins)
        rows.append({
            "column": c,
            "psi": psi,
            "status": status,
            "n_bins": 0 if edges is None else len(edges) - 1,
            "ref_mean": float(np.nanmean(ref)) if np.isfinite(ref).any() else np.nan,
            "cur_mean": float(np.nanmean(cur)) if np.isfinite(cur).any() else np.nan,
            "ref_std": float(np.nanstd(ref)) if np.isfinite(ref).any() else np.nan,
            "cur_std": float(np.nanstd(cur)) if np.isfinite(cur).any() else np.nan,
            "ref_count": int(np.isfinite(ref).sum()),
            "cur_count": int(np.isfinite(cur).sum()),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["psi", "column"], ascending=[False, True], na_position="last").reset_index(drop=True)


@dataclass
class MonitoringConfig:
    bins: int = 10
    psi_warn: float = 0.1
    psi_crit: float = 0.25


def summarize_drift(report: pd.DataFrame, cfg: Optional[MonitoringConfig] = None) -> Dict[str, float]:
    """PSI 요약. status 열이 있으면 ok 행만 센다. warn_count는 치명을 포함한 누적, warn_only_count는 경고만."""
    if cfg is None:
        cfg = MonitoringConfig()
    status = report["status"] if "status" in report.columns else pd.Series("ok", index=report.index)
    ok = report[status == "ok"]
    warn_cnt = int((ok["psi"] >= cfg.psi_warn).sum())
    crit_cnt = int((ok["psi"] >= cfg.psi_crit).sum())
    return {
        "n_columns": len(ok),
        "psi_warn": cfg.psi_warn,
        "psi_crit": cfg.psi_crit,
        "warn_count": warn_cnt,
        "crit_count": crit_cnt,
        "warn_only_count": warn_cnt - crit_cnt,
        "skipped_month_constant": int((status == "month_constant").sum()),
        "skipped_excluded": int((status == "excluded").sum()),
        "degenerate": int((status == "degenerate").sum()),
    }
