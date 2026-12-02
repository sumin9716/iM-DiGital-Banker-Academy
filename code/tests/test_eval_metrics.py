"""imradar.eval.metrics: 평가 지표와 지표 블록."""

import numpy as np
import pytest

from imradar.eval.metrics import (
    BLOCK_KEYS,
    forecast_metric_block,
    metric_blocks,
    r2,
    skill,
    smape_pct,
    subset_masks,
    sum_ratio,
    wape,
    win_rate,
)


def test_smape_pct_counts_zero_over_zero_as_no_error():
    assert smape_pct([0.0, 0.0], [0.0, 0.0]) == 0.0
    assert smape_pct([0.0], [1e-6]) == pytest.approx(200.0)
    assert smape_pct([100.0], [100.0]) == 0.0
    rng = np.random.default_rng(0)
    y, p = rng.lognormal(3, 1, 200), rng.lognormal(3, 1, 200)
    assert 0.0 < smape_pct(y, p) < 200.0


def test_basic_metrics_values_and_degenerate_cases():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.0, 2.0, 3.0, 5.0])
    assert wape(y, p) == pytest.approx(0.1)
    assert sum_ratio(y, p) == pytest.approx(1.1)
    assert skill(y, p, np.zeros(4)) == pytest.approx(1 - 0.25 / 7.5)
    assert r2(y, p) == pytest.approx(0.8)
    assert win_rate(y, p, np.zeros(4)) == pytest.approx(1.0)
    # 분모가 0이면 NaN
    assert np.isnan(wape([0.0, 0.0], [1.0, 1.0]))
    assert np.isnan(sum_ratio([0.0], [1.0]))
    assert np.isnan(skill(y, p, y))
    assert np.isnan(r2([2.0, 2.0], [1.0, 2.0]))
    assert np.isnan(wape([], []))


@pytest.fixture
def log_rows():
    rng = np.random.default_rng(0)
    cur = np.log1p(np.concatenate([np.zeros(50), rng.lognormal(5, 2, 150)]))
    y = cur.copy()
    y[50:] += rng.normal(0, 0.1, 150)
    return y, cur


def test_block_prediction_equal_to_current_matches_persistence(log_rows):
    y, cur = log_rows
    b = forecast_metric_block(y, cur.copy(), cur, np.expm1)
    assert abs(b["skill"]) < 1e-12
    assert b["r2"] == pytest.approx(b["r2_naive"])
    assert b["wape"] == pytest.approx(b["wape_naive"])
    assert b["medae_log"] == pytest.approx(b["medae_log_naive"])
    assert b["win_rate"] == 0.0
    assert b["sum_ratio"] == pytest.approx(b["sum_ratio_naive"])
    assert b["n"] == 200


def test_block_perfect_prediction(log_rows):
    y, cur = log_rows
    b = forecast_metric_block(y, y.copy(), cur, np.expm1)
    assert b["skill"] == 1.0
    assert b["wape"] == 0.0
    assert b["smape_pct"] == 0.0
    assert b["sum_ratio"] == pytest.approx(1.0)
    # 0→0 행 50개는 지속성도 정확하므로 '지속성보다 나은 행'이 아니다
    assert b["win_rate"] == pytest.approx(150 / 200)
    assert b["zero_frac"] == pytest.approx(50 / 200)


def test_block_log_shrink_has_high_log_r2_but_underestimates_sum(log_rows):
    y, cur = log_rows
    b = forecast_metric_block(y, cur * 0.9, cur, np.expm1)
    assert b["r2"] > 0.9
    assert b["sum_ratio"] < 0.6
    assert b["wape"] > b["wape_naive"]


def test_block_seasonal_keys_only_when_given(log_rows):
    y, cur = log_rows
    assert "wape_snaive" not in forecast_metric_block(y, cur, cur, np.expm1)
    b = forecast_metric_block(y, cur, cur, np.expm1, y_seasonal=y)
    assert b["wape_snaive"] == 0.0 and b["r2_snaive"] == 1.0 and b["sum_ratio_snaive"] == pytest.approx(1.0)
    # 세그먼트 상대오차도 계절 나이브와 함께 본다
    assert b["medae_log_snaive"] == 0.0
    assert b["medae_log_naive"] == pytest.approx(np.median(np.abs(y - cur)))


def test_block_mask_and_empty():
    y = np.log1p(np.array([0.0, 10.0, 100.0]))
    b = forecast_metric_block(y, y, y, np.expm1, mask=np.array([False, True, True]))
    assert b["n"] == 2
    e = forecast_metric_block(y, y, y, np.expm1, mask=np.zeros(3, dtype=bool))
    assert e["n"] == 0 and np.isnan(e["r2"]) and np.isnan(e["wape"])
    assert set(BLOCK_KEYS) <= set(e)


def test_subset_masks_split_observed_and_positive_rows():
    y_now = np.array([0.0, 0.0, 5.0, 5.0, 5.0, -3.0, -3.0, 4.0])
    y_true = np.array([0.0, 4.0, 0.0, 6.0, 6.0, 2.0, -2.0, -1.0])
    cc_now = np.array([0.0, 0.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    cc_true = np.array([0.0, 3.0, 0.0, 2.0, np.nan, 1.0, 1.0, 1.0])
    m = subset_masks(y_now, y_true, cc_now, cc_true)
    assert m["all"].tolist() == [True] * 8
    assert m["obs"].tolist() == [False, False, False, True, False, True, True, True]
    # 양수 → 양수만. 순유입의 부호 전환·음수→음수 행은 빠진다(부호가 바뀌는 행은 지속성 오차가 커서 승률을 왜곡)
    assert m["pos"].tolist() == [False, False, False, True, True, False, False, False]
    assert subset_masks(y_now, y_true)["obs"] is None


def test_metric_blocks_prefix_and_relative_error_on_pos_rows():
    # 양수→양수 4행: 모델 오차 0.1, 0.1, 0.5, 0.0 / 지속성 오차 0.2, 0.05, 0.3, 0.4
    y_now = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y_true = np.array([0.0, 1.2, 2.05, 3.3, 4.4])
    y_pred = np.array([0.3, 1.1, 2.15, 3.8, 4.4])
    raw = np.expm1
    masks = subset_masks(raw(y_now), raw(y_true))
    out = metric_blocks(y_true, y_pred, y_now, raw, masks)
    assert out["n"] == 5 and out["pos_n"] == 4
    assert out["pos_medae_log"] == pytest.approx(0.1)
    assert out["pos_medae_log_naive"] == pytest.approx(0.25)
    assert out["pos_win_rate"] == pytest.approx(2 / 4)
    # 고객 수가 없으면 관측 블록은 NaN
    assert np.isnan(out["obs_n"]) and np.isnan(out["obs_wape"])
    assert "smape" not in out and "mape" not in out and "wmape" not in out
