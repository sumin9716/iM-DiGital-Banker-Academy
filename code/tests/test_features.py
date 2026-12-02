import numpy as np
import pandas as pd
import pytest

from imradar.features.kpi import TARGET_COLS, compute_kpis, format_util_rate, inverse_target_transform
from imradar.features.lags import add_change_features, add_lag_features, add_rolling_features


def test_compute_kpis_builds_totals_and_signed_net_flow(kpi_panel, cfg):
    out = compute_kpis(kpi_panel, cfg)
    assert out["예금총잔액"].tolist() == [175.0, 0.0]
    assert out["대출총잔액"].tolist() == [100.0, 10.0]
    assert out["순유입"].tolist() == [-50.0, 4.0]
    # 한도가 0이면 소진율은 0으로 둔다
    assert out["한도소진율"].tolist() == [0.5, 0.0]
    np.testing.assert_allclose(out["log1p_예금총잔액"], np.log1p([175.0, 0.0]))
    np.testing.assert_allclose(out["slog1p_순유입"], [-np.log1p(50.0), np.log1p(4.0)])


def test_channel_shares_are_shares_of_four_channel_total(cfg):
    # 디지털비중 = 디지털/(창구+ATM+자동이체+디지털), 자동이체비중 = 자동이체/(같은 합). 디지털은 인터넷+스마트+폰
    panel = pd.DataFrame({
        "창구거래금액__sum": [10.0, 0.0],
        "ATM거래금액__sum": [20.0, 0.0],
        "자동이체금액__sum": [30.0, 0.0],
        "인터넷뱅킹거래금액__sum": [15.0, 0.0],
        "스마트뱅킹거래금액__sum": [20.0, 0.0],
        "폰뱅킹거래금액__sum": [5.0, 0.0],
    })
    out = compute_kpis(panel, cfg)
    assert out["디지털거래금액"].tolist() == [40.0, 0.0]
    np.testing.assert_allclose(out["디지털비중"], [40.0 / 100.0, 0.0])
    np.testing.assert_allclose(out["자동이체비중"], [30.0 / 100.0, 0.0])
    # 채널 거래가 모두 0이면 두 비중은 0으로 둔다(관측 여부는 is_observed로 구분)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.5, "50%"), (1.0, "100%"), (1.3, "100% 초과"), (5.0, "100% 초과"), (np.nan, "-"), (None, "-")],
)
def test_format_util_rate_caps_display_at_100_percent(value, expected):
    assert format_util_rate(value) == expected


def test_target_cols_exist_after_compute_kpis(kpi_panel, cfg):
    out = compute_kpis(kpi_panel, cfg)
    for kpi in ("예금총잔액", "대출총잔액", "순유입"):
        assert TARGET_COLS[kpi] in out.columns


@pytest.mark.parametrize("kpi", list(TARGET_COLS))
def test_inverse_target_transform_restores_kpi_scale(kpi, kpi_panel, cfg):
    values = np.array([0.0, 12.0, 3456.0]) if kpi != "순유입" else np.array([-3456.0, 0.0, 12.0])
    transformed = np.sign(values) * np.log1p(np.abs(values))
    np.testing.assert_allclose(inverse_target_transform(kpi, transformed), values)


def test_add_lag_features_does_not_cross_segments():
    df = pd.DataFrame({
        "segment_id": ["b", "b", "a", "a"],
        "month": pd.to_datetime(["2024-02-01", "2024-01-01", "2024-02-01", "2024-01-01"]),
        "v": [20.0, 10.0, 2.0, 1.0],
    })
    out = add_lag_features(df, "segment_id", "month", ["v"], lags=(1,))
    lag = out.set_index(["segment_id", "month"])["v__lag1"]
    assert np.isnan(lag[("b", pd.Timestamp("2024-01-01"))])
    assert lag[("b", pd.Timestamp("2024-02-01"))] == 10.0
    assert lag[("a", pd.Timestamp("2024-02-01"))] == 1.0


def _messy_panel(index_kind: str) -> pd.DataFrame:
    """세그먼트 3개 × 8개월, 결측 포함. 행을 섞고 인덱스를 섞거나 중복시킨다."""
    rng = np.random.default_rng(0)
    months = pd.date_range("2023-01-01", periods=8, freq="MS")
    df = pd.DataFrame(
        [{"segment_id": s, "month": m, "v": float(rng.normal(10, 3))} for s in ("b", "a", "c") for m in months]
    )
    df.loc[[3, 10, 11, 17], "v"] = np.nan
    df = df.sample(frac=1.0, random_state=1)
    if index_kind == "range":
        df = df.reset_index(drop=True)
    elif index_kind == "duplicate":
        df.index = [i % 5 for i in range(len(df))]
    return df


def _expected_rolling(df: pd.DataFrame, window: int, stat: str) -> dict:
    """세그먼트마다 따로 정렬해 계산한 정답: 직전 window개월(lag1..lagW) 값의 통계."""
    out = {}
    for seg, g in df.groupby("segment_id"):
        g = g.sort_values("month")
        r = getattr(g["v"].shift(1).rolling(window, min_periods=1), stat)()
        out.update({(seg, m): val for m, val in zip(g["month"], r)})
    return out


@pytest.mark.parametrize("index_kind", ["range", "shuffled", "duplicate"])
@pytest.mark.parametrize("window", [3, 6])
def test_add_rolling_features_stays_within_segment_for_any_row_order(index_kind, window):
    df = _messy_panel(index_kind)
    out = add_rolling_features(df, "segment_id", "month", ["v"], windows=(window,))
    assert len(out) == len(df)
    for stat in ("mean", "std"):
        expected = _expected_rolling(df, window, stat)
        got = dict(zip(zip(out["segment_id"], out["month"]), out[f"v__roll{window}_{stat}"]))
        assert got.keys() == expected.keys()
        for key, val in expected.items():
            assert (np.isnan(val) and np.isnan(got[key])) or got[key] == pytest.approx(val), (stat, key)


def test_add_rolling_features_first_month_of_segment_is_nan():
    out = add_rolling_features(_messy_panel("range"), "segment_id", "month", ["v"], windows=(3,))
    first = out.groupby("segment_id")["month"].transform("min") == out["month"]
    assert out.loc[first, "v__roll3_mean"].isna().all()
    assert out.loc[first, "v__roll3_std"].isna().all()


def test_rolling_mean_equals_nanmean_of_lags_on_panel(make_synth_raw, cfg):
    from imradar.data.panel_store import BasePanel
    from imradar.data.preprocess import aggregate_to_segment_month, build_full_panel
    from imradar.pipelines.build_panel import build_feature_panel

    res = build_full_panel(aggregate_to_segment_month(make_synth_raw(), cfg), cfg)
    # 행 순서를 섞어도 결과는 같아야 한다
    shuffled = res.panel.sample(frac=1.0, random_state=3)
    fe = build_feature_panel(BasePanel(shuffled, res.segment_meta, None), cfg, source="raw").panel_fe
    for col in ("log1p_예금총잔액", "slog1p_순유입", "customer_count"):
        lags = fe[[f"{col}__lag{k}" for k in (1, 2, 3)]].to_numpy(float)
        n = (~np.isnan(lags)).sum(axis=1)
        expected = np.where(n > 0, np.nansum(lags, axis=1) / np.maximum(n, 1), np.nan)
        np.testing.assert_allclose(fe[f"{col}__roll3_mean"].to_numpy(float), expected, rtol=1e-12, atol=1e-12)


def test_add_change_features_uses_differences_without_inf_or_gap_nan():
    v = np.log1p([100.0, 50.0, 0.0, 20.0, 40.0])
    df = pd.DataFrame({
        "segment_id": "a",
        "month": pd.date_range("2024-01-01", periods=5, freq="MS"),
        "log1p_x": v,
        "share": [0.5, 0.25, 0.0, 0.1, 0.4],
    })
    out = add_change_features(df.sample(frac=1.0, random_state=0), "segment_id", "month", ["log1p_x", "share"])
    np.testing.assert_allclose(out["log1p_x__mom"], np.r_[np.nan, np.diff(v)], equal_nan=True)
    np.testing.assert_allclose(out["log1p_x__3m_change"], np.r_[[np.nan] * 3, v[3:] - v[:-3]], equal_nan=True)
    assert out["log1p_x__yoy"].isna().all()
    # 0에서 다시 생긴 달도 값이 있고 inf가 없다
    assert out["log1p_x__mom"].iloc[3] == pytest.approx(np.log1p(20.0))
    assert np.isfinite(out["log1p_x__mom"].iloc[1:]).all()
    # 로그 차분의 expm1은 실제 증감률: 100 → 50 은 약 -50%
    assert np.expm1(out["log1p_x__mom"].iloc[1]) == pytest.approx(51.0 / 101.0 - 1)
    # 비율 열은 %p 변화
    np.testing.assert_allclose(out["share__mom"], [np.nan, -0.25, -0.25, 0.1, 0.3], equal_nan=True)


def test_add_change_features_yoy_is_twelve_month_difference():
    df = pd.DataFrame({
        "segment_id": ["a"] * 14 + ["b"] * 14,
        "month": list(pd.date_range("2023-01-01", periods=14, freq="MS")) * 2,
        "v": np.r_[np.arange(14.0), 100 + np.arange(14.0) * 2],
    })
    out = add_change_features(df, "segment_id", "month", ["v"]).set_index(["segment_id", "month"])["v__yoy"]
    assert out.loc[("a", pd.Timestamp("2024-01-01"))] == 12.0
    assert out.loc[("b", pd.Timestamp("2024-02-01"))] == 24.0
    assert out.loc[("b", pd.Timestamp("2023-12-01"))] != out.loc[("b", pd.Timestamp("2023-12-01"))]  # NaN
