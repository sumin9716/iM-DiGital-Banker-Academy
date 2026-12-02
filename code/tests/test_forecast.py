"""예측 경로: train_lgbm_forecast, evaluate_forecast/evaluate_ensemble 지표, 예측 재구성."""

import numpy as np
import pandas as pd
import pytest

from imradar.config import RadarConfig
from imradar.eval.frames import LABEL_COLS, evaluate_predictions, value_at
from imradar.features.kpi import inverse_target_col
from imradar.features.version import FEATURE_VERSION
from imradar.models.forecast_ensemble import EnsembleModel, evaluate_ensemble
from imradar.models.forecast_lgbm import ForecastModel, evaluate_forecast, predict_with_model, train_lgbm_forecast

M = pd.Timestamp
# 테스트용 작은 LightGBM(다른 작업과 CPU를 나눠 써도 금방 끝나도록)
LIGHT = RadarConfig(lgbm_n_estimators=20, lgbm_num_leaves=7, lgbm_min_child_samples=5, lgbm_early_stopping_rounds=5)


class _ColumnModel:
    """첫 피처 열 값을 그대로 예측으로 내는 스텁."""

    def predict(self, X):
        return X.iloc[:, 0].to_numpy(dtype="float64")


def _stub(col, horizon=1, kpi="log1p_예금총잔액"):
    return ForecastModel(kpi=kpi, horizon=horizon, feature_cols=[col], categorical_cols=[], model=_ColumnModel())


def test_evaluate_forecast_with_current_value_matches_persistence(target_panel):
    m = evaluate_forecast(target_panel, _stub("log1p_예금총잔액"), test_start_month=M("2023-01-01"))
    assert m["skill"] == pytest.approx(0.0)
    assert m["r2"] == pytest.approx(m["r2_naive"])
    assert m["wape"] == pytest.approx(m["wape_naive"])
    assert m["pos_win_rate"] == 0.0
    assert m["pos_medae_log"] == pytest.approx(m["pos_medae_log_naive"])
    # 기존 키는 유지, 분모 0에서 깨지는 mape와 분수 SMAPE·wmape는 없다
    assert {"n", "mae", "rmse", "r2", "wape", "sum_ratio", "smape_pct", "r2_snaive", "wape_snaive"} <= set(m)
    assert not {"mape", "smape", "wmape"} & set(m)


def test_evaluate_forecast_perfect_prediction(target_panel):
    panel = target_panel.copy()
    panel["future"] = value_at(panel, "slog1p_순유입", 2)
    m = evaluate_forecast(panel, _stub("future", horizon=2, kpi="slog1p_순유입"))
    assert m["skill"] == 1.0
    assert m["wape"] == 0.0
    assert m["smape_pct"] == 0.0
    assert m["sum_ratio"] == pytest.approx(1.0)
    assert m["r2"] == 1.0


def test_evaluate_forecast_row_counts_by_subset(target_panel):
    m = evaluate_forecast(target_panel, _stub("log1p_예금총잔액"),
                          test_start_month=M("2023-03-01"), test_end_month=M("2023-08-01"))
    assert m["n"] == 36
    # s2는 2023-05~07 고객 0: 관측→관측은 2023-03, 2023-08 두 행만
    assert m["obs_n"] == 5 * 6 + 2
    # 예금이 늘 0인 s3은 빠지고 s2는 2023-03, 2023-08만 양수→양수
    assert m["pos_n"] == 4 * 6 + 2
    assert m["zero_frac"] == pytest.approx((6 + 3) / 36)


def test_evaluate_predictions_hides_label_columns_from_predict(target_panel):
    seen = []

    def predict(frame):
        seen.append(set(frame.columns))
        return frame["log1p_예금총잔액"].to_numpy()

    m = evaluate_predictions(target_panel, "log1p_예금총잔액", 1, predict, test_start_month=M("2024-01-01"))
    assert m["n"] == 6 * 5
    assert not set(LABEL_COLS) & seen[0]
    assert {"y_now", "y_snaive", "label_month"} <= seen[0]


def test_evaluate_predictions_predicts_one_origin_month_at_a_time(target_panel):
    months = []

    def predict(frame):
        months.append(sorted(frame["month"].unique()))
        return frame["log1p_예금총잔액"].to_numpy()

    m = evaluate_predictions(target_panel, "log1p_예금총잔액", 1, predict, test_start_month=M("2024-01-01"))
    # 2024-01~05 원점 5개, 호출마다 원점월 하나(뒤 원점월 행의 현재값이 앞 원점의 라벨이므로)
    assert [len(x) for x in months] == [1] * 5
    assert m["skill"] == pytest.approx(0.0)


def test_evaluate_forecast_empty_window(target_panel):
    m = evaluate_forecast(target_panel, _stub("log1p_예금총잔액"), test_start_month=M("2030-01-01"))
    assert m["n"] == 0
    assert np.isnan(m["r2"]) and np.isnan(m["wape"])


def test_evaluate_ensemble_uses_same_metric_block(target_panel):
    em = EnsembleModel(
        kpi="log1p_예금총잔액", horizon=1, feature_cols=["log1p_예금총잔액"], categorical_cols=[],
        models={k: _ColumnModel() for k in ("lgbm", "xgb", "catboost")},
        weights={"lgbm": 0.5, "xgb": 0.25, "catboost": 0.25}, best_params={},
    )
    kw = dict(test_start_month=M("2023-01-01"))
    m = evaluate_ensemble(em, target_panel, kpi_col="log1p_예금총잔액", horizon=1, **kw)
    assert m == pytest.approx(evaluate_forecast(target_panel, _stub("log1p_예금총잔액"), **kw), nan_ok=True)
    # pre_birth 행은 평가에서 빠진다
    assert m["n"] == 6 * 17
    assert evaluate_ensemble(em, target_panel, kpi_col="log1p_예금총잔액", horizon=1,
                             test_start_month=M("2030-01-01")) == {}


def test_train_lgbm_forecast_runs_without_external_columns(target_panel):
    fm = train_lgbm_forecast(target_panel, kpi_col="log1p_예금총잔액", horizon=1, cfg=LIGHT,
                             categorical_cols=LIGHT.segment_keys, train_end_month=M("2023-12-01"))
    assert not {"log1p_예금총잔액", "month", "segment_id", "target__h1"} & set(fm.feature_cols)
    assert fm.feature_version == FEATURE_VERSION
    m = evaluate_forecast(target_panel, fm, test_start_month=M("2024-01-01"))
    assert m["n"] == 6 * 5
    assert np.isfinite(m["r2"]) and np.isfinite(m["wape"]) and np.isfinite(m["skill"])
    # 예측 재구성: 학습 대상 척도 예측을 역변환하면 음수가 없는 원 척도
    pred = predict_with_model(fm, target_panel[target_panel.month == M("2024-06-01")])
    raw = inverse_target_col(fm.kpi, pred)
    assert len(raw) == 6 and (raw >= 0).all()
    np.testing.assert_allclose(np.log1p(raw), np.maximum(pred, 0.0))


def test_train_lgbm_cv_scores_have_no_smape(target_panel):
    fm = train_lgbm_forecast(target_panel, kpi_col="log1p_예금총잔액", horizon=1, cfg=LIGHT,
                             categorical_cols=LIGHT.segment_keys, use_cv=True, cv_folds=2)
    assert set(fm.cv_scores) == {"mae", "rmse", "r2"}


def test_train_lgbm_has_no_ineffective_subsample(target_panel):
    # bagging_freq=0이면 subsample은 쓰이지 않으므로 설정하지 않는다(설정해도 예측이 같음)
    fm = train_lgbm_forecast(target_panel, kpi_col="log1p_예금총잔액", horizon=1, cfg=LIGHT,
                             categorical_cols=LIGHT.segment_keys)
    params = fm.model.get_params()
    assert params["subsample"] == 1.0 and params["subsample_freq"] == 0
    assert not hasattr(RadarConfig(), "lgbm_subsample")
