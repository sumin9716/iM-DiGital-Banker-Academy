"""학습·예측 단계(pipelines.forecasting): 다음 달 예측은 모델 출력의 역변환 그대로다."""

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.models.forecast_lgbm import ForecastModel
from imradar.pipelines.forecasting import predict_next

M = pd.Timestamp


class _Shift:
    """현재값(학습 대상 척도)에 상수를 더해 내는 스텁."""

    def __init__(self, delta):
        self.delta = delta

    def predict(self, X):
        return X.iloc[:, 0].to_numpy(dtype="float64") + self.delta


def _fm(col, h, delta):
    return ForecastModel(kpi=col, horizon=h, feature_cols=[col], categorical_cols=[], model=_Shift(delta))


def test_predict_next_returns_inverse_of_model_output_without_post_hoc_scaling(target_panel):
    # 최근 평균의 30% 미만으로 크게 줄어드는 예측(예전에는 '6개월 평균 x 0.8'로 바꾸고 합계를 늘렸다)
    reg = {("예금총잔액", h): {"type": "lgbm", "model": _fm("log1p_예금총잔액", h, -3.0)} for h in (1, 2, 3)}
    reg[("순유입", 1)] = {"type": "lgbm", "model": _fm("slog1p_순유입", 1, 0.5)}
    fc = predict_next(target_panel, reg, {"예금총잔액": "log1p_예금총잔액", "순유입": "slog1p_순유입"},
                      RadarConfig(), segment_meta=pd.DataFrame())
    last = target_panel[target_panel.month == target_panel.month.max()].set_index("segment_id")
    assert list(fc.columns) == ["segment_id", "pred_month", "예금총잔액", "순유입"]
    assert not fc.duplicated(["segment_id", "pred_month"]).any()
    for h in (1, 2, 3):
        got = fc[fc.pred_month == M("2024-06-01") + pd.DateOffset(months=h)].set_index("segment_id")["예금총잔액"]
        want = np.expm1(np.maximum(last["log1p_예금총잔액"] - 3.0, 0.0))
        np.testing.assert_allclose(got.loc[want.index], want)
    got = fc[fc.pred_month == M("2024-07-01")].set_index("segment_id")["순유입"]
    y = last["slog1p_순유입"] + 0.5
    np.testing.assert_allclose(got.loc[y.index], np.sign(y) * np.expm1(np.abs(y)))
    assert fc.loc[fc.pred_month > M("2024-07-01"), "순유입"].isna().all()
