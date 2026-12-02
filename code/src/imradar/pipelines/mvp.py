"""run_mvp.py 전체 흐름. 단계 함수와 단계 사이 데이터 계약은 docs/PIPELINE.md에 있다."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from imradar.config import RadarConfig
from imradar.pipelines.actions import enrich_with_similarity, next_month_preds, recommend_enhanced, recommend_rule_actions
from imradar.pipelines.alerting import build_drivers, build_watchlist_for_month, score_alerts_for_month
from imradar.pipelines.build_panel import (
    FeaturePanel,
    build_base_panel_from_raw,
    build_feature_panel,
    resolve_external_dir,
)
from imradar.pipelines.forecasting import TrainResult, load_dl_predictions, predict_next, train_models
from imradar.pipelines.fx import FxResult, build_fx
from imradar.pipelines.manifest import RunManifest
from imradar.pipelines.render import RenderInputs, render_outputs
from imradar.data.panel_store import save_feature_panel
from imradar.utils import to_month_start

# src/imradar/pipelines/mvp.py → code/
CODE_ROOT = str(Path(__file__).resolve().parents[3])


@dataclass
class MvpOptions:
    """scripts/run_mvp.py 인자와 같다."""

    raw_csv: Optional[str] = None
    encoding: str = "cp949"
    out_dir: str = os.path.join(CODE_ROOT, "outputs")
    external_dir: Optional[str] = None
    use_external: bool = False
    train_end: Optional[str] = None
    test_start: Optional[str] = "202401"
    test_end: Optional[str] = "202412"
    topn_watchlist: int = 50
    skip_train: bool = False
    model_strategy: str = "lgbm"
    model_selection_csv: Optional[str] = os.path.join(CODE_ROOT, "outputs", "model_evaluation.csv")
    ensemble_tune: bool = False
    ensemble_trials: int = 30
    ensemble_timeout: int = 300
    ensemble_fs: bool = False
    ml_diff_threshold: float = 0.01
    prefer_dl_when_close: bool = False
    repo_root: str = CODE_ROOT


@dataclass
class MvpResult:
    features: FeaturePanel
    train: TrainResult
    month: pd.Timestamp
    forecasts: pd.DataFrame
    alerts: pd.DataFrame
    watchlist: pd.DataFrame
    drivers: pd.DataFrame
    actions: pd.DataFrame
    enhanced_actions: Optional[pd.DataFrame]
    fx: Optional[FxResult]
    manifest: RunManifest


def _month_window(opts: MvpOptions):
    train_end = to_month_start(opts.train_end) if opts.train_end else None
    test_start = to_month_start(opts.test_start) if opts.test_start else None
    test_end = to_month_start(opts.test_end) if opts.test_end else None
    if train_end is None and test_start is not None:
        # 평가 구간과 겹치지 않도록 학습은 test_start 직전 달까지
        train_end = test_start - pd.DateOffset(months=1)
    return train_end, test_start, test_end


def run_mvp(opts: MvpOptions) -> MvpResult:
    cfg = RadarConfig()
    out_dir = opts.out_dir
    for sub in ("models", "forecasts", "dashboard"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    manifest = RunManifest(out_dir, args=asdict(opts))

    # [1~5] 패널
    external_dir = resolve_external_dir(opts.external_dir, opts.use_external, opts.repo_root)
    if (opts.use_external or opts.external_dir) and external_dir is None:
        print("  외부 데이터 디렉토리를 찾을 수 없음")
    base = build_base_panel_from_raw(opts.raw_csv, cfg, encoding=opts.encoding, external_dir=external_dir)
    fp = build_feature_panel(base, cfg, source="raw")
    panel_fe = fp.panel_fe

    panel_path = save_feature_panel(panel_fe, os.path.join(out_dir, "segment_panel.parquet"), meta={"source": fp.source})
    print(f"Saved panel: {manifest.add_output(str(panel_path))}")

    # [6] 학습 또는 로드
    train_end, test_start, test_end = _month_window(opts)
    tr = train_models(
        panel_fe,
        fp.model_targets,
        cfg,
        model_dir=os.path.join(out_dir, "models"),
        skip_train=opts.skip_train,
        strategy=opts.model_strategy,
        train_end=train_end,
        test_start=test_start,
        test_end=test_end,
        model_selection_csv=opts.model_selection_csv,
        ensemble_tune=opts.ensemble_tune,
        ensemble_trials=opts.ensemble_trials,
        ensemble_timeout=opts.ensemble_timeout,
        ensemble_fs=opts.ensemble_fs,
        on_saved=manifest.add_output,
    )
    if not tr.metrics.empty:
        print(f"Saved metrics: {manifest.write_csv(tr.metrics, 'forecast_metrics.csv')}")

    # [7] 다음 1~3개월 예측
    last_month = panel_fe["month"].max()
    print(f"[7/8] Forecast next horizons from last observed month={last_month.date()}")
    dl_pred_maps, _ = load_dl_predictions(fp.panel_kpi, fp.model_targets, cfg, os.path.join(out_dir, "deep_learning"))
    fc = predict_next(
        panel_fe,
        tr.registry,
        fp.model_targets,
        cfg,
        segment_meta=fp.segment_meta,
        dl_pred_maps=dl_pred_maps,
        strategy=tr.strategy,
        ml_r2_map=tr.ml_r2_map,
        prefer_dl_when_close=opts.prefer_dl_when_close,
        ml_diff_threshold=opts.ml_diff_threshold,
    )
    if not fc.empty:
        print(f"Saved next forecasts: {manifest.write_csv(fc, os.path.join('forecasts', 'segment_forecasts_next.csv'))}")

    # 마지막 달 경보·워치리스트·설명
    alerts = score_alerts_for_month(panel_fe, tr.registry, fp.model_targets, last_month)
    watchlist = build_watchlist_for_month(alerts, fp.segment_meta, top_n=opts.topn_watchlist)
    if not watchlist.empty:
        print(f"Saved watchlist: {manifest.write_csv(watchlist, 'watchlist_alerts.csv')}")
    drivers = build_drivers(alerts, watchlist, panel_fe, tr.registry, fp.model_targets, last_month)
    if not drivers.empty:
        print(f"Saved drivers: {manifest.write_csv(drivers, 'watchlist_drivers.csv')}")

    # 액션 추천
    actions = pd.DataFrame()
    enhanced = None
    if not fc.empty:
        preds = next_month_preds(fc, last_month)
        actions = recommend_rule_actions(panel_fe, preds, alerts, last_month)
        print(f"Saved actions: {manifest.write_csv(actions, 'actions_top.csv')}")
        print("  └─ Generating enhanced actions with diverse action types...")
        with manifest.soft("actions.enhanced"):
            enhanced = recommend_enhanced(panel_fe, preds, alerts, last_month, cfg)
            print(f"     Saved enhanced actions: {manifest.write_csv(enhanced, 'actions_enhanced.csv')}")
        with manifest.soft("actions.similarity"):
            enriched, similarity = enrich_with_similarity(actions, panel_fe)
            print(f"Saved enriched actions: {manifest.write_csv(enriched, 'actions_with_similarity.csv')}")
            print(f"Saved similarity report: {manifest.write_csv(similarity, 'segment_similarity_report.csv')}")

    # FX 레짐과 FX 세그먼트 점수
    fx = None
    if opts.external_dir:
        with manifest.soft("fx"):
            fx = build_fx(panel_fe, opts.external_dir)
            if fx is not None:
                print(f"Saved FX scores: {manifest.write_csv(fx.scores, 'fx_segment_scores.csv')}")

    # [8] 대시보드·PDF
    render_outputs(
        RenderInputs(
            panel_fe=panel_fe,
            segment_meta=fp.segment_meta,
            month=last_month,
            forecasts=fc,
            watchlist=watchlist,
            drivers=drivers,
            actions=actions,
            fx=fx,
        ),
        out_dir,
        manifest,
    )
    print("DONE.")
    return MvpResult(
        features=fp, train=tr, month=last_month, forecasts=fc, alerts=alerts, watchlist=watchlist,
        drivers=drivers, actions=actions, enhanced_actions=enhanced, fx=fx, manifest=manifest,
    )
