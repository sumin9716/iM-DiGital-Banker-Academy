"""PSI: 기준 구간 분위수 공통 경계, 0 전용 구간, 월 상수 열 분리."""

import numpy as np
import pandas as pd

from imradar.ops.monitoring import compute_numeric_drift, compute_psi, reference_edges, summarize_drift

rng = np.random.default_rng(0)


def test_psi_detects_one_sigma_mean_shift():
    ref = rng.normal(0, 1, 5000)
    assert compute_psi(ref, rng.normal(1, 1, 5000)) >= 0.25
    assert compute_psi(ref, rng.normal(3, 1, 5000)) > compute_psi(ref, rng.normal(1, 1, 5000))


def test_psi_is_insensitive_to_a_single_outlier_and_resampling():
    ref = rng.normal(0, 1, 5000)
    cur = rng.normal(0, 1, 5000)
    assert compute_psi(ref, cur) < 0.1
    cur_out = cur.copy()
    cur_out[0] = 1e6
    assert compute_psi(ref, cur_out) < 0.1


def test_zero_heavy_column_gets_zero_bin():
    ref = np.where(rng.random(5000) < 0.9, 0.0, rng.lognormal(0, 1, 5000))
    edges = reference_edges(ref)
    assert edges is not None and edges[0] == -np.inf and edges[-1] == np.inf
    assert np.isfinite(compute_psi(ref, ref[::-1].copy()))
    # 0 비중이 90% → 60%로 줄면 잡는다
    cur = np.where(rng.random(5000) < 0.6, 0.0, rng.lognormal(0, 1, 5000))
    assert compute_psi(ref, cur) >= 0.25


def test_low_cardinality_column_uses_values_as_bins():
    ref = rng.integers(0, 3, 3000).astype(float)
    assert compute_psi(ref, ref.copy()) < 1e-6
    assert compute_psi(ref, np.full(3000, 2.0)) >= 0.25


def test_numeric_drift_separates_month_constant_columns():
    months = pd.date_range("2024-01-01", periods=7, freq="MS")
    df = pd.DataFrame({
        "month": np.repeat(months, 200),
        "x": rng.normal(0, 1, 1400),
        "macro": np.repeat(np.arange(7.0), 200),  # 월마다 한 값
    })
    cur = df["month"] == months[-1]
    ref = df["month"] < months[-1]
    rep = compute_numeric_drift(df, cur, ref, ["x", "macro"], month_col="month").set_index("column")
    assert rep.loc["macro", "status"] == "month_constant" and np.isnan(rep.loc["macro", "psi"])
    assert rep.loc["x", "status"] == "ok" and rep.loc["x", "n_bins"] >= 3
    s = summarize_drift(rep.reset_index())
    assert s["n_columns"] == 1 and s["skipped_month_constant"] == 1


def test_summarize_drift_counts_are_cumulative_and_warn_only():
    report = pd.DataFrame({"column": ["a", "b", "c"], "psi": [0.05, 0.15, 0.30]})
    s = summarize_drift(report)
    assert s["warn_count"] == 2 and s["crit_count"] == 1 and s["warn_only_count"] == 1
