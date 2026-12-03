"""패널 단계: 원천 CSV 또는 저장 패널 → 기초 패널 → KPI·피처 패널.

두 진입점(원천, 저장 패널)은 BasePanel에서 만나고, 그 뒤는 build_feature_panel 하나로 계산한다.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from imradar.config import RadarConfig
from imradar.data.external import add_macro_lag_features, load_all_external_data, merge_external_to_panel
from imradar.data.io import load_internal_csv
from imradar.data.panel_store import BasePanel
from imradar.data.preprocess import aggregate_to_segment_month, build_full_panel
from imradar.features.kpi import TARGET_COLS, compute_kpis
from imradar.features.lags import add_change_features, add_lag_features, add_rolling_features
from imradar.features.version import FEATURE_VERSION

# 파생 지표 중 lag·rolling·변화율 피처를 만드는 열(학습 대상 열 뒤에 붙는다)
EXTRA_VALUE_COLS = ("한도소진율", "디지털비중", "자동이체비중", "customer_count")


@dataclass
class FeaturePanel:
    """패널 단계의 출력(이후 단계의 입력 계약은 docs/PIPELINE.md 참고).

    panel_fe: 세그먼트 × 월 전체 격자, (segment_id, month) 정렬, RangeIndex.
              기초 열 + KPI 15열 + 외부지표 + 파생 피처.
    panel_kpi: 피처 계산 전 KPI 패널(원천 모드의 딥러닝 입력)
    model_targets: KPI 이름 → 학습 대상 열(TARGET_COLS 중 이 패널에서 쓰는 것)
    """

    panel_fe: pd.DataFrame
    panel_kpi: pd.DataFrame
    segment_meta: pd.DataFrame
    model_targets: Dict[str, str]
    value_cols: List[str]
    has_macro: bool
    source: str
    feature_version: str = FEATURE_VERSION


def resolve_external_dir(external_dir: Optional[str], use_external: bool, repo_root: str) -> Optional[str]:
    """--external_dir가 없고 --use_external이면 저장소 루트의 '외부 데이터', code/data/external 순으로 찾는다."""
    if external_dir:
        return external_dir
    if not use_external:
        return None
    for p in (os.path.join(os.path.dirname(repo_root), "외부 데이터"), os.path.join(repo_root, "data", "external")):
        if os.path.isdir(p):
            return p
    return None


def load_external_monthly(external_dir: str, cfg: RadarConfig) -> Optional[pd.DataFrame]:
    """외부지표 폴더를 읽어 월별 표로 만든다. 실패하면 None(파이프라인은 계속)."""
    if not os.path.isdir(external_dir):
        print(f"  외부 데이터 디렉토리를 찾을 수 없음: {external_dir}")
        return None
    print(f"  외부 데이터 디렉토리: {external_dir}")
    try:
        external = load_all_external_data(external_dir, file_config=cfg.external_data_files)
    except Exception as e:
        print(f"  외부 데이터 로드 실패 (계속 진행): {e}")
        return None
    if external is None or external.empty:
        return None
    return external


def build_base_panel_from_raw(
    raw_csv: str,
    cfg: RadarConfig,
    encoding: str = "cp949",
    external_dir: Optional[str] = None,
) -> BasePanel:
    """원천 CSV → 세그먼트-월 집계 → 전체 격자 패널. external_dir가 있으면 월별 외부지표도 읽는다."""
    print("[1/8] Load raw data")
    raw = load_internal_csv(raw_csv, encoding=encoding)

    print("[2/8] Aggregate to segment-month")
    segm = aggregate_to_segment_month(raw, cfg)

    print("[3/8] Build full panel")
    res = build_full_panel(segm, cfg)

    external = None
    if external_dir:
        print("[4.5/8] Load external macro data")
        external = load_external_monthly(external_dir, cfg)
    return BasePanel(panel=res.panel, segment_meta=res.segment_meta, external=external)


def select_model_targets(panel: pd.DataFrame) -> Dict[str, str]:
    """FX 열은 외환 실적이 없는 데이터에서는 만들어지지 않으므로 있을 때만 학습한다."""
    return {kpi: col for kpi, col in TARGET_COLS.items() if kpi != "FX총액" or col in panel.columns}


def build_feature_panel(base: BasePanel, cfg: RadarConfig, source: str) -> FeaturePanel:
    """KPI 계산 → 외부지표 병합 → lag·rolling·변화율 → 거시 lag."""
    print("[4/8] Compute KPIs")
    panel = compute_kpis(base.panel, cfg)

    has_macro = base.external is not None and not base.external.empty
    if has_macro:
        panel = merge_external_to_panel(panel, base.external, month_col="month")
        print(f"  외부 데이터 병합 완료: 패널 컬럼 수 {len(panel.columns)}")

    model_targets = select_model_targets(panel)
    value_cols = [c for c in [*model_targets.values(), *EXTRA_VALUE_COLS] if c in panel.columns]

    print("[5/8] Feature engineering (lags/rolling/change)")
    panel_fe = panel.copy()
    panel_fe = add_lag_features(panel_fe, group_col="segment_id", time_col="month", value_cols=value_cols)
    panel_fe = add_rolling_features(panel_fe, group_col="segment_id", time_col="month", value_cols=value_cols)
    panel_fe = add_change_features(panel_fe, group_col="segment_id", time_col="month", value_cols=value_cols)

    if has_macro:
        macro_cols_available = [c for c in cfg.macro_feature_cols if c in panel_fe.columns]
        if macro_cols_available:
            print("  거시경제 변수 Lag 피처 생성 중...")
            panel_fe = add_macro_lag_features(panel_fe, macro_cols=macro_cols_available, lags=cfg.macro_lag_periods)
            print(f"  거시경제 Lag 피처 추가 완료: {len(macro_cols_available)}개 변수 x {len(cfg.macro_lag_periods)}개 Lag")

    return FeaturePanel(
        panel_fe=panel_fe.reset_index(drop=True),
        panel_kpi=panel,
        segment_meta=base.segment_meta,
        model_targets=model_targets,
        value_cols=value_cols,
        has_macro=has_macro,
        source=source,
    )
