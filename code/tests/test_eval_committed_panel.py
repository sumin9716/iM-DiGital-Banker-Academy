"""커밋 패널 회귀: 기준선 지표가 평가 설계 때 독립 재현한 값과 같은지 확인한다.

평가 원점월 2024-01~(h=1은 2024-11까지), 평가 행은 pre_birth가 아니고 t+h 실적이 있는 행(팀 설정).
KPI 순서: 예금·대출·카드·디지털·순유입·FX.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imradar.eval.backtest import run_backtest
from imradar.eval.baselines import Persistence, SeasonalNaive
from imradar.features.kpi import TARGET_COLS
from imradar.models.forecast_lgbm import ForecastModel, evaluate_forecast

pytestmark = pytest.mark.slow

PANEL = Path(__file__).resolve().parents[1] / "outputs" / "segment_panel.parquet"
KPIS = list(TARGET_COLS)
TOL = 6e-4  # 기대값은 소수 셋째 자리 반올림

EXPECTED = {
    # (h, 지표, 모델): KPI 6개 값
    (1, "r2", "persistence"): [0.798, 0.777, 0.836, 0.751, -1.113, 0.742],
    (1, "wape", "persistence"): [0.202, 0.153, 0.437, 0.331, 0.531, 0.581],
    (1, "wape", "seasonal_naive"): [0.539, 0.392, 0.724, 0.401, 0.562, 0.740],
    (2, "r2", "persistence"): [0.723, 0.688, 0.799, 0.684, -0.867, 0.768],
    (2, "wape", "persistence"): [0.306, 0.205, 0.502, 0.444, 0.693, 0.555],
    (2, "wape", "seasonal_naive"): [0.532, 0.394, 0.733, 0.381, 0.578, 0.750],
    (3, "r2", "persistence"): [0.685, 0.637, 0.774, 0.641, -0.740, 0.742],
    (3, "wape", "persistence"): [0.357, 0.231, 0.466, 0.459, 0.669, 0.608],
    (3, "wape", "seasonal_naive"): [0.537, 0.397, 0.735, 0.384, 0.598, 0.717],
}


@pytest.fixture(scope="module")
def panel():
    if not PANEL.exists():
        pytest.skip("커밋 패널이 없습니다")
    cols = ["segment_id", "month", "pre_birth", "customer_count"] + list(TARGET_COLS.values())
    return pd.read_parquet(PANEL, columns=cols)


@pytest.fixture(scope="module")
def pooled(panel):
    res = run_backtest(panel, [Persistence(), SeasonalNaive()], train_ends=["2023-12"], window=12)
    return res.pooled.set_index(["subset", "model", "kpi", "horizon"])


@pytest.mark.parametrize(("h", "metric", "model"), list(EXPECTED))
def test_baseline_metrics_on_committed_panel(pooled, h, metric, model):
    got = [pooled.loc[("all", model, k, h), metric] for k in KPIS]
    np.testing.assert_allclose(got, EXPECTED[(h, metric, model)], atol=TOL)


def test_row_counts_and_subsets_on_committed_panel(pooled):
    assert [pooled.loc[("all", "persistence", "예금총잔액", h), "n"] for h in (1, 2, 3)] == [21151, 19149, 17162]
    assert pooled.loc[("obs", "persistence", "예금총잔액", 1), "n"] == 12839
    # 관측→관측 행 지속성 WAPE
    got = [pooled.loc[("obs", "persistence", k, 1), "wape"] for k in KPIS]
    np.testing.assert_allclose(got, [0.199, 0.135, 0.428, 0.325, 0.528, 0.575], atol=TOL)
    # 양수→양수 행 지속성의 중앙 |Δlog| (경보 대상 4개 KPI)
    got = [pooled.loc[("pos", "persistence", k, 1), "medae_log"] for k in KPIS[:4]]
    np.testing.assert_allclose(got, [0.348, 0.037, 0.294, 0.401], atol=TOL)
    # 순유입은 유입→유입 행만(부호 전환 행 제외)
    assert pooled.loc[("pos", "persistence", "순유입", 1), "n"] == 1897
    assert pooled.loc[("pos", "persistence", "순유입", 1), "medae_log"] == pytest.approx(0.966, abs=TOL)


class _Current:
    def predict(self, X):
        return X.iloc[:, 0].to_numpy(dtype="float64")


def test_evaluate_forecast_baselines_match_harness(panel, pooled):
    """evaluate_forecast의 기준선 열이 하네스의 기준선 후보와 같은 값이다."""
    for kpi, col in TARGET_COLS.items():
        fm = ForecastModel(kpi=col, horizon=1, feature_cols=[col], categorical_cols=[], model=_Current())
        m = evaluate_forecast(panel, fm, test_start_month=pd.Timestamp("2024-01-01"),
                              test_end_month=pd.Timestamp("2024-12-01"))
        p = pooled.loc[("all", "persistence", kpi, 1)]
        s = pooled.loc[("all", "seasonal_naive", kpi, 1)]
        assert m["n"] == p["n"]
        assert m["r2_naive"] == pytest.approx(p["r2"])
        assert m["wape_naive"] == pytest.approx(p["wape"])
        assert m["wape_snaive"] == pytest.approx(s["wape"])
        assert m["r2_snaive"] == pytest.approx(s["r2"])
        assert m["pos_medae_log_snaive"] == pytest.approx(pooled.loc[("pos", "seasonal_naive", kpi, 1), "medae_log"])
