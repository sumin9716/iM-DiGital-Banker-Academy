"""run_mvp.py 전체 흐름. 단계 함수와 단계 사이 데이터 계약은 docs/PIPELINE.md에 있다.

입력은 원천 CSV(raw_csv) 또는 저장 패널(panel_path) 중 하나다. 저장 패널은 KPI·피처 열을 지우고
기초 열에서 다시 계산하므로 두 입력은 BasePanel 이후 같은 코드를 탄다.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from imradar.config import RadarConfig
from imradar.data.panel_store import BasePanel, load_base_panel, panel_meta_path, read_panel_meta, save_feature_panel
from imradar.features.version import model_feature_version
from imradar.pipelines.actions import enrich_with_similarity, next_month_preds, recommend_enhanced, recommend_rule_actions
from imradar.pipelines.alerting import (
    attach_drivers,
    build_drivers,
    build_watchlist_for_month,
    registry_forecast_table,
    score_alerts_for_month,
)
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
from imradar.utils import to_month_start

# src/imradar/pipelines/mvp.py → code/
CODE_ROOT = str(Path(__file__).resolve().parents[3])


@dataclass
class MvpOptions:
    """scripts/run_mvp.py 인자와 같다. raw_csv와 panel_path 중 하나만 준다."""

    raw_csv: Optional[str] = None
    panel_path: Optional[str] = None
    encoding: str = "cp949"
    out_dir: str = os.path.join(CODE_ROOT, "outputs")
    model_dir: Optional[str] = None  # --skip_train에서 모델을 읽을 폴더(기본 out_dir/models)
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
    strict: bool = False  # 실패를 허용하던 단계(대시보드·PDF·FX 등)가 실패해도 멈춤
    overwrite_panel: bool = False  # 패널 모드에서 입력 패널 파일과 같은 경로에 패널을 다시 씀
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


def _same_file(a: str, b: str) -> bool:
    if os.path.exists(a) and os.path.exists(b):
        return os.path.samefile(a, b)
    return os.path.abspath(a) == os.path.abspath(b)


def _load_base(opts: MvpOptions, cfg: RadarConfig, external_dir: Optional[str], manifest: RunManifest) -> BasePanel:
    if bool(opts.raw_csv) == bool(opts.panel_path):
        raise ValueError("raw_csv와 panel_path 중 하나만 지정하세요.")
    if opts.panel_path:
        print(f"[1-3/8] Load saved panel (원천 집계 생략): {opts.panel_path}")
        manifest.set_input("panel", opts.panel_path, panel_meta=read_panel_meta(opts.panel_path))
        return load_base_panel(opts.panel_path, cfg)
    manifest.set_input("raw", opts.raw_csv)
    return build_base_panel_from_raw(opts.raw_csv, cfg, encoding=opts.encoding, external_dir=external_dir)


def run_mvp(opts: MvpOptions) -> MvpResult:
    out_dir = opts.out_dir
    for sub in ("models", "forecasts", "dashboard"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    manifest = RunManifest(out_dir, args=asdict(opts), strict=opts.strict, repo_root=opts.repo_root)
    try:
        result = _run(opts, manifest)
    except BaseException as e:
        manifest.finish("failed", error=e)
        raise
    manifest.finish()
    return result


def _run(opts: MvpOptions, manifest: RunManifest) -> MvpResult:
    cfg = RadarConfig()
    out_dir = opts.out_dir

    # [1~5] 패널. 패널 모드에서 external_dir는 FX 레짐의 일별 환율 파일에만 쓴다(거시지표는 패널의 값).
    external_dir = resolve_external_dir(opts.external_dir, opts.use_external, opts.repo_root)
    if (opts.use_external or opts.external_dir) and external_dir is None:
        print("  외부 데이터 디렉토리를 찾을 수 없음")
    base = _load_base(opts, cfg, external_dir, manifest)
    fp = build_feature_panel(base, cfg, source="panel" if opts.panel_path else "raw")
    panel_fe = fp.panel_fe

    panel_out = os.path.join(out_dir, "segment_panel.parquet")
    saved = True
    if opts.panel_path and not opts.overwrite_panel and _same_file(opts.panel_path, panel_out):
        saved = False
        manifest.note(f"입력 패널과 같은 경로라 패널을 덮어쓰지 않음: {panel_out} (덮어쓰려면 --overwrite_panel)")
    else:
        panel_out = str(save_feature_panel(
            panel_fe, panel_out, meta={"source": fp.source, "run_id": manifest.run_id, "input": manifest.data["input"]}
        ))
        manifest.add_output(panel_out)
        manifest.add_output(str(panel_meta_path(panel_out)))
        print(f"Saved panel: {panel_out}")
    manifest.update(
        "panel",
        feature_version=fp.feature_version,
        rows=int(len(panel_fe)),
        cols=int(panel_fe.shape[1]),
        n_segments=int(panel_fe["segment_id"].nunique()),
        first_month=panel_fe["month"].min().strftime("%Y-%m"),
        last_month=panel_fe["month"].max().strftime("%Y-%m"),
        has_macro=fp.has_macro,
        saved=saved,
        path=manifest.rel(panel_out),
    )

    # [6] 학습 또는 로드
    train_end, test_start, test_end = _month_window(opts)
    save_dir = os.path.join(out_dir, "models")
    load_dir = opts.model_dir or save_dir
    tr = train_models(
        panel_fe,
        fp.model_targets,
        cfg,
        save_dir=save_dir,
        load_dir=load_dir,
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
        panel_feature_version=fp.feature_version,
        on_saved=manifest.add_output,
    )
    manifest.update(
        "models",
        strategy=tr.strategy,
        load_dir=os.path.abspath(load_dir) if opts.skip_train else None,
        loaded=[os.path.abspath(p) for p in tr.loaded],
        trained=[manifest.rel(p) for p in tr.trained],
        feature_versions=sorted({model_feature_version(e["model"]) for e in tr.registry.values()}),
    )
    if not tr.metrics.empty:
        print(f"Saved metrics: {manifest.write_csv(tr.metrics, 'forecast_metrics.csv')}")

    # [7] 다음 1~3개월 예측
    last_month = panel_fe["month"].max()
    print(f"[7/8] Forecast next horizons from last observed month={last_month.date()}")
    if fp.source == "raw":
        dl_pred_maps, _ = load_dl_predictions(
            fp.panel_kpi, fp.model_targets, cfg, os.path.join(out_dir, "deep_learning")
        )
    else:
        # 딥러닝 아티팩트는 원천 경로 피처로 만든 것이라 패널 모드에서는 쓰지 않는다
        print("  └─ 패널 모드: 딥러닝 예측 건너뜀")
        dl_pred_maps = {}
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

    # 마지막 달 경보·워치리스트·설명. 경보 입력은 대상 월 예측 테이블(docs/PIPELINE.md)
    alert_fc = registry_forecast_table(panel_fe, tr.registry, fp.model_targets, last_month)
    alerts = score_alerts_for_month(alert_fc, panel_fe, last_month, cfg)
    watchlist = build_watchlist_for_month(alerts, fp.segment_meta, top_n=opts.topn_watchlist)
    drivers = build_drivers(watchlist, panel_fe, tr.registry, fp.model_targets, last_month)
    watchlist = attach_drivers(watchlist, drivers)
    if not watchlist.empty:
        print(f"Saved watchlist: {manifest.write_csv(watchlist, 'watchlist_alerts.csv')}")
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

    # FX 레짐(외부 일별 환율 파일, 없으면 패널 월별 환율. 패널 마지막 달까지로 자름)과 FX 세그먼트 점수
    fx = None
    with manifest.soft("fx"):
        fx = build_fx(panel_fe, external_dir, as_of=last_month)
        if fx is not None:
            print(f"FX regime source: {fx.regime.source}")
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
