"""저장된 세그먼트 패널 읽기·쓰기.

load_base_panel은 저장 패널에서 KPI·파생 피처 열을 지우고 기초 열만 남긴다.
남은 열은 build_full_panel이 만드는 내부 기초 열과 월별 외부지표 열로 나뉘며,
이후 KPI·피처는 원천 경로와 같은 코드(pipelines.build_panel.build_feature_panel)로 다시 계산한다.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from imradar.config import RadarConfig
from imradar.features.eligibility import observed_flag
from imradar.features.kpi import TARGET_COLS
from imradar.features.version import FEATURE_VERSION, LEGACY_FEATURE_VERSION
from imradar.utils import library_versions

PathLike = Union[str, Path]

# features/lags.py와 add_macro_lag_features가 붙이는 열 이름 접미사
DERIVED_COL_PATTERN = re.compile(
    r"__(lag\d+|roll\d+_(mean|std|min|max)|ewm\d+|zscore\d+|mom|yoy|3m_change|accel|momentum_\d+_\d+|ma_signal)$"
)

# build_full_panel 출력 중 세그먼트 키, 기준년월, __sum/__mean 집계 열을 뺀 나머지
PANEL_CORE_COLS = (
    "segment_id", "month", "year", "month_num", "t",
    "customer_count", "first_month", "pre_birth", "is_observed", "segment_age",
)


@dataclass
class BasePanel:
    """KPI·피처 계산 전의 패널.

    panel: build_full_panel 출력과 같은 열(세그먼트 × 월 전체 격자)
    segment_meta: segment_id와 세그먼트 키 4개
    external: 월별 외부지표(month + 지표 열). 없으면 None
    """

    panel: pd.DataFrame
    segment_meta: pd.DataFrame
    external: Optional[pd.DataFrame] = None


def kpi_output_cols(cfg: RadarConfig) -> List[str]:
    """compute_kpis가 만드는 열."""
    return list(cfg.kpi_defs) + list(cfg.derived_kpis) + list(TARGET_COLS.values())


def is_derived_col(col: str, cfg: RadarConfig) -> bool:
    return bool(DERIVED_COL_PATTERN.search(col)) or col in kpi_output_cols(cfg)


def is_internal_base_col(col: str, cfg: RadarConfig) -> bool:
    return (
        col in PANEL_CORE_COLS
        or col in cfg.segment_keys
        or col == cfg.month_col
        or col.endswith("__sum")
        or col.endswith("__mean")
    )


def _read_panel_file(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, encoding="utf-8-sig")
    for c in ("month", "first_month"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def _validate_full_panel(df: pd.DataFrame, cfg: RadarConfig, path: Path) -> None:
    missing = [c for c in ["segment_id", "month", *cfg.segment_keys] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: 필수 열이 없습니다: {missing}")
    if df.duplicated(["segment_id", "month"]).any():
        raise ValueError(f"{path}: (segment_id, month) 중복 행이 있습니다.")
    periods = pd.PeriodIndex(df["month"].drop_duplicates(), freq="M").sort_values()
    expected = pd.period_range(periods.min(), periods.max(), freq="M")
    if len(periods) != len(expected):
        missing_months = sorted(set(expected.astype(str)) - set(periods.astype(str)))
        raise ValueError(f"{path}: 월이 연속되지 않습니다(빠진 달: {missing_months[:5]}).")
    n_months = df["month"].nunique()
    sizes = df.groupby("segment_id").size()
    if not (sizes == n_months).all():
        short = sizes[sizes != n_months]
        raise ValueError(
            f"{path}: 세그먼트마다 {n_months}개월이 있어야 하는데 {len(short)}개 세그먼트가 다릅니다 "
            f"(예: {short.index[0]} {int(short.iloc[0])}개월)."
        )


def load_base_panel(path: PathLike, cfg: Optional[RadarConfig] = None, legacy_order: bool = False) -> BasePanel:
    """저장 패널을 읽어 KPI·파생 피처 열을 지운 기초 패널을 돌려준다.

    운영 경로의 행 순서는 (segment_id, month) 정렬이다.
    legacy_order=True는 테스트 전용이다. 원천 경로의 build_full_panel 행 순서(세그먼트를 첫 관측 월,
    세그먼트 키 순으로 두고 월별로 나열)를 되살려, 피처 계산이 입력 행 순서와 무관한지 확인할 때 쓴다.
    """
    cfg = cfg or RadarConfig()
    path = Path(path)
    df = _read_panel_file(path)
    _validate_full_panel(df, cfg, path)

    base = df.drop(columns=[c for c in df.columns if is_derived_col(c, cfg)])
    internal_cols = [c for c in base.columns if is_internal_base_col(c, cfg)]
    external_cols = [c for c in base.columns if c not in internal_cols]

    if legacy_order:
        seg_order = (
            base.drop_duplicates("segment_id")
            .sort_values(["first_month", *cfg.segment_keys], kind="mergesort")["segment_id"]
        )
        rank = pd.Series(range(len(seg_order)), index=seg_order.to_numpy())
        base = base.assign(_seg_rank=base["segment_id"].map(rank))
        base = base.sort_values(["_seg_rank", "month"], kind="mergesort").drop(columns="_seg_rank")
    else:
        base = base.sort_values(["segment_id", "month"], kind="mergesort")
    base = base.reset_index(drop=True)

    external = None
    if external_cols:
        # 외부지표는 월마다 한 값이다. 세그먼트마다 다르면 목록에 없는 기초·KPI 열이므로 뭉개지 않고 멈춘다.
        n_values = base.groupby("month")[external_cols].nunique(dropna=False).max()
        varying = list(n_values[n_values > 1].index)
        if varying:
            raise ValueError(
                f"{path}: 월별 외부지표로 분류됐지만 세그먼트마다 값이 다른 열이 있습니다: {varying[:10]}. "
                "기초 열이면 PANEL_CORE_COLS에, KPI·파생 열이면 kpi_output_cols나 DERIVED_COL_PATTERN에 추가하세요."
            )
        external = base.groupby("month", sort=True)[external_cols].first().reset_index()

    panel = base[internal_cols].copy()
    if "is_observed" not in panel.columns:
        # v1 패널에는 관측 플래그가 없다. build_full_panel과 같은 정의로 되살린다(pre_birth 다음 위치)
        pos = panel.columns.get_loc("pre_birth") + 1 if "pre_birth" in panel.columns else len(panel.columns)
        panel.insert(pos, "is_observed", observed_flag(panel))
    segment_meta = panel[cfg.segment_keys + ["segment_id"]].drop_duplicates().reset_index(drop=True)
    return BasePanel(panel=panel, segment_meta=segment_meta, external=external)


def panel_meta_path(panel_path: PathLike) -> Path:
    """segment_panel.parquet → segment_panel.meta.json"""
    return Path(panel_path).with_suffix(".meta.json")


def read_panel_meta(panel_path: PathLike) -> Optional[Dict[str, Any]]:
    meta_path = panel_meta_path(panel_path)
    if not meta_path.exists():
        return None
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


def panel_feature_version(panel_path: PathLike) -> str:
    """패널 메타의 feature_version. 메타가 없으면 v1."""
    meta = read_panel_meta(panel_path) or {}
    return str(meta.get("feature_version") or LEGACY_FEATURE_VERSION)


def build_panel_meta(panel_fe: pd.DataFrame, feature_version: str = FEATURE_VERSION, **extra: Any) -> Dict[str, Any]:
    months = pd.to_datetime(panel_fe["month"]) if "month" in panel_fe.columns else pd.Series(dtype="datetime64[ns]")
    meta: Dict[str, Any] = {
        "feature_version": feature_version,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "rows": int(len(panel_fe)),
        "cols": int(panel_fe.shape[1]),
        "n_segments": int(panel_fe["segment_id"].nunique()) if "segment_id" in panel_fe.columns else None,
        "first_month": months.min().strftime("%Y-%m") if len(months) else None,
        "last_month": months.max().strftime("%Y-%m") if len(months) else None,
        "versions": library_versions(),
    }
    meta.update(extra)
    return meta


def save_feature_panel(
    panel_fe: pd.DataFrame,
    path: PathLike,
    meta: Optional[Dict[str, Any]] = None,
    feature_version: str = FEATURE_VERSION,
) -> Path:
    """피처 패널을 parquet로 저장하고(실패하면 같은 이름의 CSV) 옆에 메타 JSON을 쓴다. 실제 저장 경로를 돌려준다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        panel_fe.to_parquet(path, index=False)
    except Exception as e:  # pyarrow가 없는 환경
        print(f"Parquet not available ({e}). Saving panel as CSV.")
        path = path.with_suffix(".csv")
        panel_fe.to_csv(path, index=False, encoding="utf-8-sig")
    full_meta = build_panel_meta(panel_fe, feature_version=feature_version, **(meta or {}))
    with open(panel_meta_path(path), "w", encoding="utf-8") as f:
        json.dump(full_meta, f, ensure_ascii=False, indent=2)
    return path
