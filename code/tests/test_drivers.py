"""경보 설명: (세그먼트, KPI) 결합, 작은 기여 항 제거, 기준선 예측기의 전월 대비 변화 분해."""

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from imradar.explain.lgbm_contrib import driver_sentence, local_feature_contrib
from imradar.models.forecast_lgbm import ForecastModel
from imradar.pipelines.alerting import DRIVER_COLS, attach_drivers, build_drivers, change_sentence

M = pd.Timestamp("2024-06-01")
PREV = pd.Timestamp("2024-05-01")


def _contrib(values):
    feats = [f"f{i}" for i in range(len(values))]
    df = pd.DataFrame({"feature": feats, "contribution": values})
    df["direction"] = np.where(df["contribution"] >= 0, "POS", "NEG")
    df["abs_contribution"] = df["contribution"].abs()
    return df


def test_driver_sentence_drops_terms_below_ten_percent_of_max():
    text = driver_sentence(_contrib([1.0, 0.2, 0.05, -0.5, -0.09]))
    assert "f0" in text and "f1" in text and "f3" in text
    assert "f2" not in text and "f4" not in text
    # 한쪽 방향만 남으면 그 방향만 쓴다
    assert driver_sentence(_contrib([1.0, -0.01])) == "상승 요인: f0"


def _model(kpi_target, feature):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x1": rng.normal(size=200), "x2": rng.normal(size=200)})
    est = lgb.LGBMRegressor(n_estimators=20, min_child_samples=5, verbose=-1, n_jobs=1).fit(X, 3 * X[feature])
    return ForecastModel(kpi=kpi_target, horizon=1, feature_cols=["x1", "x2"], categorical_cols=[], model=est)


@pytest.fixture
def setup():
    registry = {
        ("예금총잔액", 1): {"type": "lgbm", "model": _model("log1p_예금총잔액", "x1")},
        ("대출총잔액", 1): {"type": "lgbm", "model": _model("log1p_대출총잔액", "x2")},
    }
    targets = {"예금총잔액": "log1p_예금총잔액", "대출총잔액": "log1p_대출총잔액", "카드총사용": "log1p_카드총사용"}
    panel = pd.DataFrame({
        "segment_id": ["s", "s", "t", "t"], "month": [PREV, M, PREV, M],
        "x1": [2.0, 0.0, 0.1, 0.0], "x2": [-2.0, 0.0, 0.1, 0.0],
    })
    watchlist = pd.DataFrame({
        "segment_id": ["s", "s", "t"], "month": M, "kpi": ["예금총잔액", "대출총잔액", "카드총사용"],
        "alert_type": ["SPIKE", "DROP", "DROP"], "residual_pct": [0.8, -0.6, -0.4],
        "actual": [900.0, 400.0, 60.0], "prev_actual": [500.0, 1000.0, 100.0],
        "customer_count": [5.0, 5.0, 3.0], "prev_customer_count": [5.0, 5.0, 5.0],
        "model": ["lgbm", "lgbm", "persistence"],
    })
    return registry, targets, panel, watchlist


def test_drivers_are_keyed_by_segment_and_kpi(setup):
    registry, targets, panel, watchlist = setup
    drivers = build_drivers(watchlist, panel, registry, targets, M)
    assert list(drivers.columns) == DRIVER_COLS
    d = drivers.set_index(["segment_id", "kpi"])
    # 같은 세그먼트라도 KPI마다 그 KPI 모델의 기여도를 쓴다
    assert d.loc[("s", "예금총잔액"), "driver_kind"] == "contrib"
    assert "x1" in d.loc[("s", "예금총잔액"), "driver"] and "x2" not in d.loc[("s", "예금총잔액"), "driver"]
    assert "x2" in d.loc[("s", "대출총잔액"), "driver"] and "x1" not in d.loc[("s", "대출총잔액"), "driver"]

    wl = attach_drivers(watchlist, drivers)
    assert list(wl["segment_id"]) == list(watchlist["segment_id"]) and list(wl["kpi"]) == list(watchlist["kpi"])
    w = wl.set_index(["segment_id", "kpi"])
    assert w.loc[("s", "예금총잔액"), "driver_summary"] == d.loc[("s", "예금총잔액"), "driver"]
    assert w.loc[("s", "대출총잔액"), "driver_summary"] == d.loc[("s", "대출총잔액"), "driver"]


def test_baseline_predictor_gets_month_over_month_change_line(setup):
    registry, targets, panel, watchlist = setup
    drivers = build_drivers(watchlist, panel, registry, targets, M).set_index(["segment_id", "kpi"])
    row = drivers.loc[("t", "카드총사용")]
    assert row["driver_kind"] == "mom_change"
    assert row["driver"] == change_sentence(100.0, 60.0, 5, 3)
    # 모델 이름이 기준선이면 레지스트리에 모델이 있어도 기여도를 쓰지 않는다
    wl = watchlist.assign(model=["persistence", "lgbm", "persistence"])
    d2 = build_drivers(wl, panel, registry, targets, M).set_index(["segment_id", "kpi"])
    assert d2.loc[("s", "예금총잔액"), "driver_kind"] == "mom_change"
    # 운영 경보 표의 model 열은 레지스트리 라벨(forecasting.model_label)이라 기준선은 naive·seasonal_naive
    for label in ("naive", "seasonal_naive"):
        d3 = build_drivers(watchlist.assign(model=label), panel, registry, targets, M).set_index(["segment_id", "kpi"])
        assert (d3["driver_kind"] == "mom_change").all()
    d4 = build_drivers(watchlist.assign(model="lgbm_delta_log"), panel, registry, targets, M)
    assert d4.set_index(["segment_id", "kpi"]).loc[("s", "예금총잔액"), "driver_kind"] == "contrib"


def test_change_sentence_splits_customers_and_amount_per_customer():
    text = change_sentence(1000.0, 400.0, 5, 2)
    assert text == "전월 대비 -60%: 고객 5→2명(-60%), 고객당 200.0→200.0백만원(+0%)"
    assert change_sentence(0.0, 300.0, 0, 2) == "전월 고객 없음 → 당월 300.0백만원(고객 2명, 신규 관측)"
    assert change_sentence(0.0, 300.0, 1, 2) == "전월 0 → 당월 300.0백만원(고객 1→2명)"
    assert change_sentence(np.nan, 300.0, np.nan, 2) == "전월 값 없음"


def test_local_feature_contrib_output_is_unchanged(setup):
    registry, _, panel, _ = setup
    fm = registry[("예금총잔액", 1)]["model"]
    out = local_feature_contrib(fm, panel.iloc[[0]], top_k=8)
    # 표시 단계에서만 작은 항을 거르므로 기여도 표는 그대로 양·음 상위 항을 모두 낸다
    assert set(out["feature"]) == {"x1", "x2"}


def test_executive_summary_driver_lookup_uses_kpi():
    from imradar.pipelines.executive_summary import driver_text_for

    drivers = pd.DataFrame({"segment_id": ["s", "s"], "kpi": ["예금총잔액", "대출총잔액"], "driver": ["예금 근거", "대출 근거"]})
    assert driver_text_for(drivers, "s", "대출총잔액") == "대출 근거"
    assert driver_text_for(drivers, "s", "카드총사용") == ""
    assert driver_text_for(pd.DataFrame(), "s", "대출총잔액") == ""
