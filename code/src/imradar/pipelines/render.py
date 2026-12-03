"""출력 단계: HTML 대시보드, 경영 요약, 월간 1페이지 PDF."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from imradar.pipelines.dashboard import (
    save_fx_radar_dashboard,
    save_growth_dashboard,
    save_overview_dashboard,
    save_watchlist_dashboard,
)
from imradar.pipelines.executive_summary import generate_executive_summary_html
from imradar.pipelines.fx import FxResult
from imradar.pipelines.manifest import RunManifest
from imradar.pipelines.report_pdf import generate_monthly_onepager
from imradar.utils import month_add

OVERVIEW_KPIS = ("예금총잔액", "대출총잔액", "카드총사용", "디지털거래금액")


@dataclass
class RenderInputs:
    """출력 단계가 읽는 이번 실행의 결과(모두 메모리에 있는 값)."""

    panel_fe: pd.DataFrame
    segment_meta: pd.DataFrame
    month: pd.Timestamp  # 패널 마지막 달(리포트 기준월)
    forecasts: pd.DataFrame
    watchlist: pd.DataFrame
    drivers: pd.DataFrame
    actions: pd.DataFrame
    fx: Optional[FxResult] = None


def _top_growth(r: RenderInputs) -> pd.DataFrame:
    """다음 달 예금 예측 증가액 상위 10개 세그먼트."""
    fc = r.forecasts
    if fc.empty or "예금총잔액" not in fc.columns:
        return pd.DataFrame()
    fc1 = fc[fc["pred_month"] == month_add(r.month, 1)].copy()
    cur = r.panel_fe[r.panel_fe["month"] == r.month][["segment_id", "예금총잔액"]].copy()
    tmp = cur.merge(fc1[["segment_id", "예금총잔액"]], on="segment_id", how="left", suffixes=("", "__pred"))
    tmp["delta"] = tmp["예금총잔액__pred"] - tmp["예금총잔액"]
    tmp = tmp.merge(r.segment_meta, on="segment_id", how="left")
    return tmp.sort_values("delta", ascending=False).head(10)


def render_outputs(r: RenderInputs, out_dir: str, manifest: RunManifest) -> None:
    """대시보드 00~03·05와 PDF를 만든다. 01·03 실패는 실행을 멈추고, 나머지는 경고로 남긴다."""
    dash_dir = os.path.join(out_dir, "dashboard")
    kpi_cols_overview = [c for c in OVERVIEW_KPIS if c in r.panel_fe.columns]

    if not r.forecasts.empty and kpi_cols_overview:
        path = save_overview_dashboard(r.panel_fe, r.forecasts, dash_dir, kpi_cols_overview)
        print(f"Saved dashboard: {manifest.add_output(path)}")
        with manifest.soft("dashboard.growth"):
            path = save_growth_dashboard(r.panel_fe, r.forecasts, dash_dir, kpi="예금총잔액", horizon=1, top_n=50)
            print(f"Saved dashboard: {manifest.add_output(path)}")

    if not r.watchlist.empty:
        path = save_watchlist_dashboard(r.watchlist.head(100), dash_dir)
        print(f"Saved dashboard: {manifest.add_output(path)}")

    if r.fx is not None:
        with manifest.soft("dashboard.fx_radar"):
            path = save_fx_radar_dashboard(
                fx_scores=r.fx.scores, fx_regime_result=r.fx.regime, out_dir=dash_dir, top_n=30
            )
            print(f"Saved dashboard: {manifest.add_output(path)}")

    with manifest.soft("dashboard.executive_summary"):
        path = generate_executive_summary_html(
            panel=r.panel_fe,
            forecasts=r.forecasts,
            watchlist=r.watchlist,
            actions=r.actions,
            drivers=r.drivers,
            segment_meta=r.segment_meta,
            out_dir=dash_dir,
            current_month=r.month,
            fx_regime=r.fx.summary if r.fx is not None else None,
            fx_scores=r.fx.scores if r.fx is not None else None,
        )
        print(f"Saved dashboard: {manifest.add_output(path)}")

    with manifest.soft("report.pdf"):
        top_alerts = r.watchlist.head(10) if not r.watchlist.empty else pd.DataFrame()
        top_actions = r.actions.head(10) if r.actions is not None and not r.actions.empty else pd.DataFrame()
        pdf_path = os.path.join(out_dir, f"monthly_onepager_{r.month.strftime('%Y%m')}.pdf")
        generate_monthly_onepager(r.month.strftime("%Y-%m"), top_alerts, _top_growth(r), top_actions, pdf_path)
        print(f"Saved PDF report: {manifest.add_output(pdf_path)}")
