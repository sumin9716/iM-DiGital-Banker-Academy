"""피처 버전: 옛 pkl 호환과 모델-패널 버전 검사."""

import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from imradar.features.version import (
    FEATURE_VERSION,
    FeatureVersionMismatch,
    check_model_feature_cols,
    check_model_feature_version,
    model_feature_version,
)
from imradar.models.forecast_lgbm import ForecastModel


def _tiny_forecast_model() -> ForecastModel:
    X = pd.DataFrame({"x": np.arange(30, dtype=float)})
    model = lgb.LGBMRegressor(n_estimators=5, verbose=-1).fit(X, X["x"])
    return ForecastModel(kpi="log1p_예금총잔액", horizon=1, feature_cols=["x"], categorical_cols=[], model=model)


def test_pickle_without_feature_version_field_reads_as_v1():
    fm = _tiny_forecast_model()
    # 필드가 생기기 전에 저장된 pkl을 흉내 낸다
    del fm.__dict__["feature_version"]
    old = pickle.loads(pickle.dumps(fm))
    assert old.feature_version == "v1"
    assert model_feature_version(old) == "v1"


def test_model_feature_version_for_objects_without_field():
    assert model_feature_version(object()) == "v1"


def test_check_model_feature_version_raises_on_mismatch():
    fm = _tiny_forecast_model()
    fm.feature_version = "v2"
    with pytest.raises(FeatureVersionMismatch, match="v2.*v1"):
        check_model_feature_version(fm, "v1", label="lgbm_예금총잔액_h1.pkl")
    check_model_feature_version(fm, "v2")


def test_check_model_feature_cols_names_missing_columns():
    fm = _tiny_forecast_model()
    check_model_feature_cols(fm, ["x", "y"])
    with pytest.raises(FeatureVersionMismatch, match=r"lgbm_예금총잔액_h1.pkl: 모델 피처 열 1개가 패널에 없습니다.*'x'"):
        check_model_feature_cols(fm, ["y"], label="lgbm_예금총잔액_h1.pkl")


def test_train_lgbm_forecast_records_current_feature_version(make_synth_raw, cfg):
    from imradar.data.panel_store import BasePanel
    from imradar.data.preprocess import aggregate_to_segment_month, build_full_panel
    from imradar.models.forecast_lgbm import train_lgbm_forecast
    from imradar.pipelines.build_panel import build_feature_panel

    res = build_full_panel(aggregate_to_segment_month(make_synth_raw(n_seg=4), cfg), cfg)
    fp = build_feature_panel(BasePanel(res.panel, res.segment_meta, None), cfg, source="raw")
    fm = train_lgbm_forecast(fp.panel_fe, kpi_col="log1p_예금총잔액", horizon=1, categorical_cols=cfg.segment_keys)
    assert fm.feature_version == FEATURE_VERSION
