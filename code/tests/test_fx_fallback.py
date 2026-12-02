"""외부 일별 환율 파일이 없을 때 패널의 월별 환율 열로 FX 레짐을 만든다."""

import pandas as pd

from imradar.models.fx_regime import compute_fx_regime_from_external, fx_monthly_from_panel


def _panel_with_fx(synth_external):
    seg = pd.DataFrame({"segment_id": ["a", "b"]})
    panel = seg.merge(synth_external, how="cross")
    panel["FX총액"] = 1.0
    return panel


def test_fx_monthly_from_panel_renames_columns(synth_external):
    monthly = fx_monthly_from_panel(_panel_with_fx(synth_external))
    assert list(monthly.columns) == ["month", "usdkrw_avg", "usdkrw_std", "usdkrw_min", "usdkrw_max", "usdkrw_eom"]
    assert len(monthly) == 36
    last = synth_external.iloc[-1]
    assert monthly.iloc[-1]["usdkrw_avg"] == last["usd_krw_mean"]
    assert monthly.iloc[-1]["usdkrw_eom"] == last["usd_krw_eom"]


def test_regime_falls_back_to_panel_without_external_dir(synth_external, tmp_path):
    panel = _panel_with_fx(synth_external)
    for external_dir in (None, str(tmp_path)):
        res = compute_fx_regime_from_external(panel, external_dir)
        assert res is not None
        assert res.source == "panel"
        assert res.fx_monthly["month"].max() == panel["month"].max()


def test_regime_prefers_external_daily_file(synth_external, tmp_path, write_usd_krw_daily):
    write_usd_krw_daily(tmp_path)
    res = compute_fx_regime_from_external(_panel_with_fx(synth_external), str(tmp_path))
    assert res.source == "external"
    assert res.fx_monthly["month"].max() == pd.Timestamp("2025-06-01")


def test_regime_is_none_without_any_fx_source():
    panel = pd.DataFrame({"segment_id": ["a"], "month": [pd.Timestamp("2024-01-01")], "FX총액": [1.0]})
    assert fx_monthly_from_panel(panel) is None
    assert compute_fx_regime_from_external(panel, None) is None
