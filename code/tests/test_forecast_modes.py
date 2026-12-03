"""예측 모델 학습 대상 모드(level_log·delta_log·delta_raw_l1), 시간 기준 트리 수 선택, 엠바고, 옛 pkl 호환."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import imradar.models.forecast_lgbm as fl
from imradar.config import RadarConfig
from imradar.eval.frames import target_frame
from imradar.features.version import LEGACY_FEATURE_VERSION
from imradar.models.forecast_lgbm import (
    ForecastModel,
    predict_raw,
    predict_with_model,
    reconstruct_target,
    target_label,
    train_lgbm_forecast,
)

M = pd.Timestamp
LIGHT = RadarConfig(lgbm_n_estimators=20, lgbm_num_leaves=7, lgbm_min_child_samples=5,
                    lgbm_tree_checkpoints=(5, 10, 20))
KEYS = LIGHT.segment_keys
CODE_ROOT = Path(__file__).resolve().parents[1]


def test_target_label_by_mode(target_panel):
    f = target_frame(target_panel, "log1p_예금총잔액", 2)
    np.testing.assert_allclose(target_label(f, "level_log"), f["y_true"])
    np.testing.assert_allclose(target_label(f, "delta_log"), f["y_true"] - f["y_now"])
    np.testing.assert_allclose(target_label(f, "delta_raw_l1"), f["y_true_raw"] - f["y_now_raw"])
    with pytest.raises(ValueError, match="target_mode"):
        target_label(f, "level_raw")


def test_reconstruct_target_adds_change_to_current_value():
    now_t = np.log1p(np.array([5.0, 100.0]))
    np.testing.assert_allclose(reconstruct_target("level_log", "log1p_x", [1.0, 2.0], now_t), [1.0, 2.0])
    np.testing.assert_allclose(reconstruct_target("delta_log", "log1p_x", [0.1, -0.2], now_t), now_t + [0.1, -0.2])
    # 원 척도 변화량: 현재값 + 변화량. 잔액은 0 미만이 없고 순유입(signed log1p)은 음수를 유지한다
    got = reconstruct_target("delta_raw_l1", "log1p_x", [-10.0, 20.0], now_t)
    np.testing.assert_allclose(np.expm1(got), [0.0, 120.0])
    s_now = np.sign([5.0]) * np.log1p(np.abs([5.0]))
    got = reconstruct_target("delta_raw_l1", "slog1p_순유입", [-10.0], s_now)
    np.testing.assert_allclose(np.sign(got) * np.expm1(np.abs(got)), [-5.0])


def _constant_panel(target_panel):
    """세그먼트마다 KPI가 늘 같은 패널(모든 변화량 0)."""
    p = target_panel.copy()
    first = p.groupby("segment_id")["예금총잔액"].transform("max")
    p["예금총잔액"] = np.where(p["pre_birth"] == 1, np.nan, first + 10.0)
    p["log1p_예금총잔액"] = np.log1p(p["예금총잔액"])
    p["log1p_예금총잔액__lag1"] = p.groupby("segment_id")["log1p_예금총잔액"].shift(1)
    return p


@pytest.mark.parametrize("mode", ["delta_log", "delta_raw_l1"])
def test_change_models_equal_persistence_when_nothing_changes(target_panel, mode):
    p = _constant_panel(target_panel)
    fm = train_lgbm_forecast(p, "log1p_예금총잔액", 1, categorical_cols=KEYS, cfg=LIGHT, target_mode=mode,
                             train_end_month=M("2023-12-01"))
    rows = p[(p.month == M("2024-03-01"))]
    np.testing.assert_allclose(predict_with_model(fm, rows), rows["log1p_예금총잔액"], atol=1e-9)
    np.testing.assert_allclose(predict_raw(fm, rows), rows["예금총잔액"], rtol=1e-9)
    assert fm.target_mode == mode


def test_predict_with_model_reconstructs_from_current_value(target_panel):
    fm = train_lgbm_forecast(target_panel, "log1p_예금총잔액", 1, categorical_cols=KEYS, cfg=LIGHT,
                             target_mode="delta_log", train_end_month=M("2023-12-01"))
    rows = target_panel[target_panel.month == M("2024-02-01")]
    X = rows[fm.feature_cols].copy()
    for c in fm.categorical_cols:
        X[c] = X[c].astype("category")
    np.testing.assert_allclose(predict_with_model(fm, rows), rows["log1p_예금총잔액"] + fm.model.predict(X))
    np.testing.assert_allclose(predict_raw(fm, rows), np.expm1(np.maximum(predict_with_model(fm, rows), 0)))


@pytest.mark.parametrize("kpi_col", ["log1p_예금총잔액", "slog1p_순유입"])
def test_delta_raw_l1_uses_l1_objective_and_keeps_balances_nonnegative(target_panel, kpi_col):
    fm = train_lgbm_forecast(target_panel, kpi_col, 1, categorical_cols=KEYS, cfg=LIGHT,
                             target_mode="delta_raw_l1", train_end_month=M("2023-12-01"))
    assert fm.model.get_params()["objective"] == "l1"
    raw = predict_raw(fm, target_panel[target_panel.month >= M("2024-01-01")].dropna(subset=[kpi_col]))
    assert np.isfinite(raw).all()
    if kpi_col.startswith("log1p_"):
        assert (raw >= 0).all()


class _Recorder:
    """LGBMRegressor.fit 입력 행(인덱스)과 트리 수를 기록한다."""

    calls: list = []

    def __init__(self, cls):
        self.cls = cls

    def __call__(self, **params):
        model = self.cls(**params)
        orig = model.fit

        def fit(X, y, **kw):
            _Recorder.calls.append({"index": X.index, "n_estimators": params["n_estimators"]})
            return orig(X, y, **kw)

        model.fit = fit
        return model


@pytest.fixture
def recorder(monkeypatch):
    _Recorder.calls = []
    monkeypatch.setattr(fl.lgb, "LGBMRegressor", _Recorder(fl.lgb.LGBMRegressor))
    return _Recorder.calls


@pytest.mark.parametrize("h", [1, 3])
def test_tree_selection_validates_on_last_origin_months_then_refits_all_rows(target_panel, recorder, h):
    cut = M("2023-12-01")
    fm = train_lgbm_forecast(target_panel, "log1p_예금총잔액", h, categorical_cols=KEYS, cfg=LIGHT,
                             train_end_month=cut)
    frame = target_frame(target_panel, "log1p_예금총잔액", h)
    train = frame[(frame.month <= cut) & (frame.label_month <= cut + pd.DateOffset(months=1))]
    # 엠바고: 학습 라벨은 학습 종료 + 1개월까지
    assert train.label_month.max() == M("2024-01-01")
    assert train.month.max() == cut - pd.DateOffset(months=h - 1)
    last = train.month.max()
    want_val = [(last - pd.DateOffset(months=k)).strftime("%Y-%m") for k in (2, 1, 0)]
    assert list(fm.val_months) == want_val
    assert len(recorder) == 2
    fit_rows = frame.loc[recorder[0]["index"]]
    # 1단계 적합 행의 라벨은 첫 검증 원점월을 넘지 않는다
    assert fit_rows.label_month.max() <= M(want_val[0] + "-01")
    assert fit_rows.month.max() == M(want_val[0] + "-01") - pd.DateOffset(months=h)
    assert recorder[0]["n_estimators"] == LIGHT.lgbm_n_estimators
    # 2단계: 고른 트리 수로 학습 행 전체를 다시 적합
    final_rows = frame.loc[recorder[1]["index"]]
    assert len(final_rows) == len(train) == fm.n_train
    assert recorder[1]["n_estimators"] == fm.n_iter
    assert fm.n_iter == min(fm.val_wape, key=lambda k: (fm.val_wape[k], k))
    assert set(fm.val_wape) <= {5, 10, 20}
    assert fm.train_end == last.strftime("%Y-%m") and fm.label_end == "2024-01"


def test_train_end_none_uses_every_labelled_row(target_panel, recorder):
    fm = train_lgbm_forecast(target_panel, "log1p_예금총잔액", 2, categorical_cols=KEYS, cfg=LIGHT)
    assert fm.train_end == "2024-04" and fm.label_end == "2024-06"
    assert fm.n_train == len(target_frame(target_panel, "log1p_예금총잔액", 2))


def test_select_trees_off_fits_once_with_given_trees(target_panel, recorder):
    fm = train_lgbm_forecast(target_panel, "log1p_예금총잔액", 1, categorical_cols=KEYS, cfg=LIGHT,
                             select_trees=False, n_estimators=7)
    assert len(recorder) == 1 and fm.n_iter == 7 and fm.val_months is None


def _old_style_pickle(fm: ForecastModel) -> bytes:
    """새 필드가 생기기 전 pkl처럼 새 속성을 지우고 옛 속성(cv_scores, train_residual_std)을 남긴다."""
    old = ForecastModel.__new__(ForecastModel)
    state = {k: fm.__dict__[k] for k in ("kpi", "horizon", "feature_cols", "categorical_cols", "model",
                                         "feature_importance")}
    state.update(cv_scores=None, train_residual_std=0.5)
    old.__dict__.update(state)
    return pickle.dumps(old)


def test_old_pickle_loads_as_level_log_model(target_panel):
    fm = train_lgbm_forecast(target_panel, "log1p_예금총잔액", 1, categorical_cols=KEYS, cfg=LIGHT,
                             train_end_month=M("2023-12-01"))
    old = pickle.loads(_old_style_pickle(fm))
    assert old.target_mode == "level_log" and old.n_iter is None and old.train_end is None
    assert old.feature_version == LEGACY_FEATURE_VERSION
    rows = target_panel[target_panel.month == M("2024-03-01")]
    np.testing.assert_allclose(predict_with_model(old, rows), predict_with_model(fm, rows))


@pytest.mark.slow
def test_committed_v1_pickle_loads_and_predicts():
    path = CODE_ROOT / "outputs" / "models" / "lgbm_예금총잔액_h1.pkl"
    if not path.exists():
        pytest.skip("커밋 pkl 없음")
    fm = ForecastModel.load(path)
    assert fm.target_mode == "level_log" and fm.n_iter is None and fm.feature_version == LEGACY_FEATURE_VERSION
    panel = pd.read_parquet(CODE_ROOT / "outputs" / "segment_panel.parquet", columns=fm.feature_cols + ["month"])
    rows = panel[panel.month == panel.month.max()]
    X = rows[fm.feature_cols].copy()
    for c in fm.categorical_cols:
        X[c] = X[c].astype("category")
    np.testing.assert_allclose(predict_with_model(fm, rows), fm.model.predict(X))


def test_lgbm_threads_follow_config_then_omp_env(monkeypatch):
    # sklearn API의 n_jobs=-1/None은 OMP_NUM_THREADS를 무시해 모든 코어를 쓴다
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert fl.lgbm_n_jobs(RadarConfig()) == 2
    assert fl.lgbm_n_jobs(RadarConfig(lgbm_n_jobs=1)) == 1
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert fl.lgbm_n_jobs(RadarConfig()) == -1
