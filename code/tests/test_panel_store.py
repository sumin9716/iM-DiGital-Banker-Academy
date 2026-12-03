"""패널에서 시작하는 경로: 파생 열 제거, 외부지표 분리, 저장·메타, 원천 경로와의 동등성."""

import json

import numpy as np
import pandas as pd
import pytest

from imradar.data.panel_store import (
    BasePanel,
    load_base_panel,
    panel_feature_version,
    panel_meta_path,
    read_panel_meta,
    save_feature_panel,
)
from imradar.data.preprocess import aggregate_to_segment_month, build_full_panel
from imradar.features.version import FEATURE_VERSION, LEGACY_FEATURE_VERSION
from imradar.pipelines.build_panel import build_feature_panel


def _raw_base(raw: pd.DataFrame, cfg, external) -> BasePanel:
    res = build_full_panel(aggregate_to_segment_month(raw, cfg), cfg)
    return BasePanel(panel=res.panel, segment_meta=res.segment_meta, external=external)


@pytest.fixture
def raw_feature_panel(make_synth_raw, synth_external, cfg):
    base = _raw_base(make_synth_raw(), cfg, synth_external)
    return base, build_feature_panel(base, cfg, source="raw")


def test_feature_panel_round_trip_matches_raw_path(tmp_path, raw_feature_panel, cfg):
    _, fp = raw_feature_panel
    path = save_feature_panel(fp.panel_fe, tmp_path / "segment_panel.parquet", meta={})
    fp2 = build_feature_panel(load_base_panel(path, cfg), cfg, source="panel")
    pd.testing.assert_frame_equal(fp2.panel_fe, fp.panel_fe, check_exact=True)
    assert fp2.model_targets == fp.model_targets
    assert fp2.has_macro and fp.has_macro


def test_feature_panel_does_not_depend_on_input_row_order(tmp_path, raw_feature_panel, cfg):
    # 원천 경로 순서(legacy_order)와 운영 순서, 무작위 순서가 모두 같은 피처를 만든다
    base, fp = raw_feature_panel
    path = save_feature_panel(fp.panel_fe, tmp_path / "segment_panel.parquet", meta={})
    legacy = build_feature_panel(load_base_panel(path, cfg, legacy_order=True), cfg, source="panel")
    shuffled = BasePanel(base.panel.sample(frac=1.0, random_state=7), base.segment_meta, base.external)
    for other in (legacy, build_feature_panel(shuffled, cfg, source="raw")):
        pd.testing.assert_frame_equal(other.panel_fe, fp.panel_fe, check_exact=True)


def test_load_base_panel_splits_internal_and_external_columns(tmp_path, raw_feature_panel, synth_external, cfg):
    base, fp = raw_feature_panel
    path = save_feature_panel(fp.panel_fe, tmp_path / "segment_panel.parquet", meta={})
    loaded = load_base_panel(path, cfg)
    assert list(loaded.panel.columns) == list(base.panel.columns)
    assert list(loaded.external.columns) == list(synth_external.columns)
    assert len(loaded.external) == synth_external["month"].nunique()
    # 운영 경로는 (segment_id, month) 정렬과 RangeIndex
    keys = loaded.panel[["segment_id", "month"]]
    assert keys.equals(keys.sort_values(["segment_id", "month"]).reset_index(drop=True))
    assert set(loaded.segment_meta.columns) == set(cfg.segment_keys) | {"segment_id"}
    assert loaded.segment_meta["segment_id"].is_unique


def test_load_base_panel_restores_is_observed_for_v1_panel(tmp_path, raw_feature_panel, cfg):
    # v1 패널에는 is_observed 열이 없다. 고객 수·pre_birth에서 같은 값으로 되살린다
    base, fp = raw_feature_panel
    path = tmp_path / "v1.parquet"
    fp.panel_fe.drop(columns=["is_observed"]).to_parquet(path, index=False)
    loaded = load_base_panel(path, cfg)
    assert list(loaded.panel.columns) == list(base.panel.columns)
    expected = base.panel.sort_values(["segment_id", "month"])["is_observed"].to_numpy()
    np.testing.assert_array_equal(loaded.panel["is_observed"].to_numpy(), expected)
    assert loaded.panel["is_observed"].dtype == np.int8


def test_load_base_panel_without_external_columns(tmp_path, make_synth_raw, cfg):
    base = _raw_base(make_synth_raw(n_seg=3), cfg, None)
    fp = build_feature_panel(base, cfg, source="raw")
    path = save_feature_panel(fp.panel_fe, tmp_path / "p.parquet", meta={})
    loaded = load_base_panel(path, cfg)
    assert loaded.external is None
    assert not build_feature_panel(loaded, cfg, source="panel").has_macro


def test_load_base_panel_rejects_incomplete_panel(tmp_path, raw_feature_panel, cfg):
    _, fp = raw_feature_panel
    broken = fp.panel_fe.drop(index=[3])
    path = tmp_path / "broken.parquet"
    broken.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="개월"):
        load_base_panel(path, cfg)


def test_load_base_panel_rejects_unknown_segment_level_column(tmp_path, raw_feature_panel, cfg):
    # 기초 열 목록에 없는 세그먼트 수준 열을 월별 외부지표로 뭉개지 않는다
    _, fp = raw_feature_panel
    panel = fp.panel_fe.assign(active_flag=(fp.panel_fe["customer_count"] > 1).astype(int))
    path = save_feature_panel(panel, tmp_path / "segment_panel.parquet", meta={})
    with pytest.raises(ValueError, match="active_flag"):
        load_base_panel(path, cfg)


def test_load_base_panel_rejects_month_gap(tmp_path, raw_feature_panel, cfg):
    # lag는 행 단위 shift라 빠진 달이 있으면 lag1이 2개월 전 값이 된다
    _, fp = raw_feature_panel
    gap = fp.panel_fe[fp.panel_fe["month"] != pd.Timestamp("2023-06-01")]
    path = tmp_path / "gap.parquet"
    gap.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="연속"):
        load_base_panel(path, cfg)


def test_save_feature_panel_writes_meta_with_feature_version(tmp_path, raw_feature_panel):
    _, fp = raw_feature_panel
    path = save_feature_panel(fp.panel_fe, tmp_path / "segment_panel.parquet", meta={"source": "raw"})
    meta_path = panel_meta_path(path)
    assert meta_path.name == "segment_panel.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["feature_version"] == FEATURE_VERSION
    assert meta["rows"] == len(fp.panel_fe) and meta["cols"] == fp.panel_fe.shape[1]
    assert meta["source"] == "raw"
    assert meta["last_month"] == "2024-12"
    assert {"pandas", "lightgbm", "numpy"} <= set(meta["versions"])
    assert read_panel_meta(path)["feature_version"] == FEATURE_VERSION
    assert panel_feature_version(path) == FEATURE_VERSION


def test_panel_without_meta_is_legacy_version(tmp_path):
    path = tmp_path / "old.parquet"
    pd.DataFrame({"segment_id": ["a"], "month": [pd.Timestamp("2024-01-01")], "x": [np.nan]}).to_parquet(path)
    assert read_panel_meta(path) is None
    assert panel_feature_version(path) == LEGACY_FEATURE_VERSION == "v1"
