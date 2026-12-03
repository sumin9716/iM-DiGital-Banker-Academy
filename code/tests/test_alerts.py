"""경보 규칙: 대상(연속 무거래 제외·신규 공백 EMPTY), 실질성 하한, 대칭 log 비율 척도와 심각도, 워치리스트 정렬."""

import numpy as np
import pandas as pd
import pytest

from imradar.config import RadarConfig
from imradar.models.residual_alerts import (
    ALERT_INPUT_COLS,
    SEV_RANK,
    build_watchlist,
    get_alert_summary,
    score_alerts,
)

M = pd.Timestamp("2024-06-01")


def _table(rows):
    """rows: (segment_id, kpi, y_prev, y_true, y_pred, customer_count, prev_customer_count)"""
    df = pd.DataFrame(rows, columns=["segment_id", "kpi", "y_prev", "y_true", "y_pred",
                                     "customer_count", "prev_customer_count"])
    df["month"] = M
    return df[list(ALERT_INPUT_COLS) + ["customer_count", "prev_customer_count"]]


def _one(kpi, prev, true, pred, cc=5, pcc=5):
    out = score_alerts(_table([("s", kpi, prev, true, pred, cc, pcc)]))
    assert len(out) == 1
    return out.iloc[0]


def test_dormant_rows_are_dropped_and_new_empty_is_one_row_per_segment():
    rows = []
    for kpi in ("예금총잔액", "대출총잔액", "카드총사용", "디지털거래금액"):
        rows.append(("dormant", kpi, 0.0, 0.0, 50.0, 0, 0))       # 연속 무거래
        rows.append(("empty", kpi, 800.0, 0.0, 700.0, 0, 3))     # 신규 공백
        rows.append(("active", kpi, 1000.0, 1000.0, 1000.0, 4, 4))
    out = score_alerts(_table(rows))
    assert "dormant" not in set(out["segment_id"])
    empty = out[out["segment_id"] == "empty"]
    assert len(empty) == 1 and empty.iloc[0]["alert_type"] == "EMPTY"
    assert empty.iloc[0]["prev_customer_count"] == 3 and empty.iloc[0]["customer_count"] == 0
    assert set(empty.iloc[0]["empty_kpis"].split(",")) == {"예금총잔액", "대출총잔액", "카드총사용", "디지털거래금액"}
    assert (out[out["segment_id"] == "active"]["alert_type"] == "NORMAL").all()
    summary = get_alert_summary(out)
    assert summary["total_alerts"] == 0 and summary["empty_count"] == 1


def test_empty_needs_a_material_kpi():
    out = score_alerts(_table([("tiny", "예금총잔액", 0.5, 0.0, 0.4, 0, 1)]))
    assert out.empty


def test_materiality_floor_uses_max_of_pred_prev_actual():
    # 예측 0.3·실적 0·전월 0.5: 하한 미달이라 경보 아님
    r = _one("예금총잔액", 0.5, 0.0, 0.3)
    assert r["alert_type"] == "NORMAL" and not r["material"]
    # 작은 기반에서 커진 급증은 당월 실적이 하한을 넘으므로 잡는다
    r = _one("예금총잔액", 20.0, 300.0, 20.0)
    assert r["material"] and r["alert_type"] == "SPIKE"
    # 카드 하한은 10백만원
    r = _one("카드총사용", 30.0, 5.0, 30.0)
    assert r["material"] and r["alert_type"] == "DROP"
    r = _one("예금총잔액", 30.0, 5.0, 30.0)
    assert not r["material"] and r["alert_type"] == "NORMAL"


def test_customer_count_has_no_floor_and_is_reported():
    r = _one("예금총잔액", 1000.0, 400.0, 1000.0, cc=1, pcc=1)
    assert r["alert_type"] == "DROP" and r["customer_count"] == 1


def test_log_ratio_scale_and_drop_can_be_critical():
    r = _one("예금총잔액", 1000.0, 0.0, 1000.0)
    assert r["log_ratio"] == pytest.approx(np.log(100 / 1100))
    assert r["alert_type"] == "DROP" and r["severity"] == "CRITICAL"
    assert r["residual_pct"] == pytest.approx(-1.0)
    assert r["impact"] == pytest.approx(1000.0)
    assert r["prev_actual"] == pytest.approx(1000.0)


def test_residual_pct_is_finite_when_prediction_is_zero():
    r = _one("예금총잔액", 0.0, 500.0, 0.0)
    assert r["residual_pct"] == pytest.approx(5.0)  # 분모 max(예측, 하한 100)
    assert r["alert_type"] == "SPIKE"


def test_severity_is_monotone_and_symmetric_in_log_ratio():
    pred, c = 1000.0, 100.0
    ratios = [1.1, 1.2, 1.4, 1.6, 2.2, 2.9, 3.5, 6.0]
    ups = [_one("예금총잔액", pred, (pred + c) * k - c, pred) for k in ratios]
    downs = [_one("예금총잔액", pred, (pred + c) / k - c, pred) for k in ratios]
    for side in (ups, downs):
        ranks = [SEV_RANK.get(r["severity"], 0) for r in side]
        assert ranks == sorted(ranks)
    # 탐지된 같은 배율의 하락과 상승은 같은 등급
    for u, d in zip(ups, downs):
        if u["alert_type"] == "SPIKE" and d["alert_type"] == "DROP":
            assert u["severity"] == d["severity"]
    assert [r["severity"] for r in ups[-4:]] == ["HIGH", "HIGH", "CRITICAL", "CRITICAL"]
    assert downs[3]["severity"] == "MEDIUM"  # 1/1.6: 기본 임계 넘고 ×1.5 이상


def test_thresholds_come_from_config():
    rows = [("s", "예금총잔액", 1000.0, 820.0, 1000.0, 3, 3)]
    assert score_alerts(_table(rows)).iloc[0]["alert_type"] == "DROP"  # log(920/1100) < log(0.85)
    loose = RadarConfig(alert_thresholds={"예금총잔액": (-0.30, 0.30)})
    assert score_alerts(_table(rows), cfg=loose).iloc[0]["alert_type"] == "NORMAL"
    high_floor = RadarConfig(alert_min_scale={"예금총잔액": 5000.0})
    assert not score_alerts(_table(rows), cfg=high_floor).iloc[0]["material"]


def test_score_alerts_ignores_input_row_order():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(40):
        for kpi in ("예금총잔액", "카드총사용"):
            pred = float(rng.uniform(0, 3000))
            rows.append((f"s{i:02d}", kpi, pred * rng.uniform(0.5, 1.5), pred * rng.uniform(0, 3), pred,
                         int(rng.integers(0, 3)), int(rng.integers(0, 3))))
    t = _table(rows)
    a = score_alerts(t)
    b = score_alerts(t.sample(frac=1, random_state=3).reset_index(drop=True))
    pd.testing.assert_frame_equal(a, b)


def test_missing_count_columns_raise():
    t = _table([("s", "예금총잔액", 1.0, 1.0, 1.0, 1, 1)]).drop(columns="prev_customer_count")
    with pytest.raises(ValueError, match="prev_customer_count"):
        score_alerts(t)


def _alert_rows(n=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for kpi in ("예금총잔액", "대출총잔액", "카드총사용", "디지털거래금액"):
            pred = float(rng.choice([200.0, 1000.0, 5000.0]))
            rows.append((f"seg{i:03d}", kpi, pred, pred * float(rng.choice([0.0, 0.3, 0.6, 1.0, 1.8, 3.5])), pred, 2, 2))
    return score_alerts(_table(rows))


def test_watchlist_orders_by_severity_then_impact_without_quotas():
    alerts = _alert_rows()
    wl = build_watchlist(alerts, top_n=25)
    assert set(wl["alert_type"]) <= {"DROP", "SPIKE"}
    key = list(zip(-wl["severity"].map(SEV_RANK), -wl["impact"], wl["segment_id"], wl["kpi"]))
    assert key == sorted(key)
    # 쿼터가 없으면 최고 심각도가 먼저 다 찬다(심각도 40/30/20/10 할당 없음)
    n_crit = int(((alerts["severity"] == "CRITICAL") & alerts["alert_type"].isin(["DROP", "SPIKE"])).sum())
    assert (wl["severity"].head(min(n_crit, 25)) == "CRITICAL").all()
    assert len(wl) == 25 and wl["alert_score"].ge(0).all()


def test_watchlist_is_deterministic_under_row_shuffle_and_ties():
    alerts = _alert_rows(seed=4)
    wl = build_watchlist(alerts, top_n=40)
    for seed in range(5):
        shuffled = alerts.sample(frac=1, random_state=seed).reset_index(drop=True)
        pd.testing.assert_frame_equal(build_watchlist(shuffled, top_n=40), wl)
    # 같은 심각도·영향이면 segment_id, kpi 순
    tied = wl.groupby(["severity", "impact"]).filter(lambda g: len(g) > 1)
    assert not tied.empty
    for _, g in tied.groupby(["severity", "impact"]):
        assert list(zip(g["segment_id"], g["kpi"])) == sorted(zip(g["segment_id"], g["kpi"]))


def test_watchlist_excludes_empty_and_normal():
    rows = [("e", "예금총잔액", 900.0, 0.0, 900.0, 0, 2), ("n", "예금총잔액", 900.0, 900.0, 900.0, 2, 2),
            ("d", "예금총잔액", 900.0, 100.0, 900.0, 2, 2)]
    wl = build_watchlist(score_alerts(_table(rows)), top_n=10)
    assert list(wl["segment_id"]) == ["d"]


def test_harness_forecast_table_maps_h1_rows_to_alert_input():
    from imradar.pipelines.alerting import harness_forecast_table

    origin = pd.Timestamp("2024-05-01")
    table = pd.DataFrame({
        "model": ["persistence", "persistence"], "kpi": ["예금총잔액"] * 2, "target_col": ["log1p_예금총잔액"] * 2,
        "horizon": [1, 2], "train_end": [pd.Timestamp("2024-03-01")] * 2, "segment_id": ["s", "s"],
        "month": [origin] * 2, "target_month": [M, pd.Timestamp("2024-07-01")],
        "y_now": [900.0] * 2, "y_true": [100.0, 50.0], "y_pred": [900.0] * 2,
        "y_now_t": [0.0] * 2, "y_true_t": [0.0] * 2, "y_pred_t": [0.0] * 2, "cc_now": [3.0] * 2, "cc_true": [2.0] * 2,
    })
    t = harness_forecast_table(table)
    assert len(t) == 1
    r = t.iloc[0]
    assert r["month"] == M and r["y_prev"] == 900.0 and r["y_true"] == 100.0 and r["y_pred"] == 900.0
    assert r["customer_count"] == 2.0 and r["prev_customer_count"] == 3.0 and r["model"] == "persistence"
    out = score_alerts(t)
    assert out.iloc[0]["alert_type"] == "DROP" and out.iloc[0]["model"] == "persistence"


def test_forecast_alert_table_maps_model_stage_out_of_sample_forecasts():
    # 예측 단계의 표본 외 예측(forecasting.forecasts_for_month, FORECAST_COLS)을 경보 입력으로 바꾼다
    from imradar.pipelines.alerting import forecast_alert_table, score_alerts_for_month
    from imradar.pipelines.forecasting import baseline_entry, forecasts_for_month

    prev = pd.Timestamp("2024-05-01")
    panel = pd.DataFrame({
        "segment_id": ["a", "a", "b", "b", "n", "n"], "month": [prev, M] * 3,
        "pre_birth": [0, 0, 0, 0, 1, 0], "customer_count": [3, 3, 2, 0, 0, 1],
        "예금총잔액": [500.0, 200.0, 300.0, 0.0, np.nan, 50.0],
    })
    panel["log1p_예금총잔액"] = np.log1p(panel["예금총잔액"])
    reg = {("예금총잔액", 1): baseline_entry("naive", "예금총잔액", "log1p_예금총잔액", 1)}
    fc = forecasts_for_month(panel, reg, M, kpis=["예금총잔액"])
    t = forecast_alert_table(fc, panel, M).set_index("segment_id")
    # 전월이 첫 관측 전인 n은 뺀다
    assert sorted(t.index) == ["a", "b"]
    assert t.loc["a", "y_prev"] == 500.0 and t.loc["a", "y_true"] == 200.0
    assert t.loc["a", "y_pred"] == pytest.approx(500.0) and t.loc["a", "model"] == "naive"
    out = score_alerts_for_month(t.reset_index(), panel, M)
    assert out.set_index("segment_id").loc["a", "alert_type"] == "DROP"
    # 다른 대상 월이나 h > 1 행은 쓰지 않는다
    assert forecast_alert_table(fc, panel, prev).empty
    assert forecast_alert_table(fc.assign(horizon=2), panel, M).empty


def test_registry_forecast_table_skips_origins_before_first_observation():
    # 전월이 첫 관측 전(pre_birth, KPI·피처 결측)이면 그 행으로 낸 예측은 표본 외 예측이 아니다.
    # 하네스(eval.frames.target_frame)처럼 예측 테이블에서 뺀다
    import lightgbm as lgb

    from imradar.models.forecast_lgbm import ForecastModel
    from imradar.pipelines.alerting import registry_forecast_table

    prev = pd.Timestamp("2024-05-01")
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x1": rng.normal(size=100)})
    est = lgb.LGBMRegressor(n_estimators=5, min_child_samples=5, verbose=-1, n_jobs=1).fit(X, 6 + X["x1"])
    fm = ForecastModel(kpi="log1p_예금총잔액", horizon=1, feature_cols=["x1"], categorical_cols=[], model=est)
    panel = pd.DataFrame({
        "segment_id": ["old", "old", "new", "new"], "month": [prev, M, prev, M],
        "pre_birth": [0, 0, 1, 0], "customer_count": [3, 3, 0, 2],
        "예금총잔액": [500.0, 450.0, np.nan, 800.0], "x1": [0.5, 0.4, np.nan, 0.3],
    })
    reg = {("예금총잔액", 1): {"type": "lgbm", "model": fm}}
    t = registry_forecast_table(panel, reg, {"예금총잔액": "log1p_예금총잔액"}, M)
    assert list(t["segment_id"]) == ["old"]
    assert t.iloc[0]["y_prev"] == 500.0 and t.iloc[0]["y_true"] == 450.0 and np.isfinite(t.iloc[0]["y_pred"])


def test_score_alerts_for_month_takes_counts_from_panel():
    from imradar.pipelines.alerting import score_alerts_for_month

    prev = pd.Timestamp("2024-05-01")
    panel = pd.DataFrame({
        "segment_id": ["a", "a", "b", "b", "c", "c"],
        "month": [prev, M] * 3,
        "customer_count": [2, 3, 4, 0, 0, 0],
        "pre_birth": 0,
    })
    fc = pd.DataFrame({
        "segment_id": ["a", "b", "c"], "month": M, "kpi": "예금총잔액",
        "y_prev": [1000.0, 1000.0, 0.0], "y_true": [300.0, 0.0, 0.0], "y_pred": [1000.0, 1000.0, 0.0],
    })
    out = score_alerts_for_month(fc, panel, M).set_index("segment_id")
    assert out.loc["a", "alert_type"] == "DROP" and out.loc["a", "customer_count"] == 3
    assert out.loc["b", "alert_type"] == "EMPTY" and out.loc["b", "prev_customer_count"] == 4
    assert "c" not in out.index
