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


def test_regime_prefers_external_daily_file_cut_at_panel_last_month(synth_external, tmp_path, write_usd_krw_daily):
    # 일별 파일은 2025-06까지 있지만 레짐·점수·화면은 패널 마지막 달(2024-12) 기준이어야 한다
    write_usd_krw_daily(tmp_path)
    panel = _panel_with_fx(synth_external)
    res = compute_fx_regime_from_external(panel, str(tmp_path))
    assert res.source == "external"
    assert res.fx_monthly["month"].max() == panel["month"].max() == pd.Timestamp("2024-12-01")
    assert res.as_of == pd.Timestamp("2024-12-01")
    # 기준월을 따로 주면 그 달까지
    res = compute_fx_regime_from_external(panel, str(tmp_path), as_of=pd.Timestamp("2024-06-01"))
    assert res.fx_monthly["month"].max() == pd.Timestamp("2024-06-01")


def test_volatility_regime_uses_history_up_to_as_of(synth_external, tmp_path, write_usd_krw_daily):
    # 변동성 분위수는 자른 시점까지의 가용 이력으로 정한다: 뒤 달 데이터가 앞 달 라벨을 바꾸지 않는다
    write_usd_krw_daily(tmp_path)
    panel = _panel_with_fx(synth_external)
    cut = compute_fx_regime_from_external(panel, str(tmp_path), as_of=pd.Timestamp("2024-06-01"))
    from imradar.models.fx_regime import compute_fx_regime, load_fx_data_from_external

    full = load_fx_data_from_external(str(tmp_path))
    manual = compute_fx_regime(full[full["month"] <= pd.Timestamp("2024-06-01")])
    assert list(cut.regime_labels) == list(manual.regime_labels)


def test_fx_summary_reports_reference_month(synth_external, tmp_path, write_usd_krw_daily):
    from imradar.pipelines.fx import build_fx

    write_usd_krw_daily(tmp_path)
    panel = _panel_with_fx(synth_external)
    fx = build_fx(panel, str(tmp_path))
    assert fx.summary["month"] == "2024-12"
    last = fx.regime.fx_monthly.iloc[-1]
    assert fx.summary["fx_level"] == last["fx_level"]
    assert (fx.scores["month"] == pd.Timestamp("2024-12-01")).all() if len(fx.scores) else True


def test_build_fx_scores_use_the_same_reference_month(synth_external, tmp_path, write_usd_krw_daily):
    # 기준월을 패널 마지막 달보다 앞으로 주면 레짐과 세그먼트 점수가 모두 그 달이어야 한다
    from imradar.pipelines.fx import build_fx

    write_usd_krw_daily(tmp_path)
    panel = _panel_with_fx(synth_external)
    as_of = pd.Timestamp("2024-06-01")
    fx = build_fx(panel, str(tmp_path), as_of=as_of)
    assert fx.summary["month"] == "2024-06" and fx.regime.as_of == as_of
    assert len(fx.scores) and (fx.scores["month"] == as_of).all()


def test_regime_is_none_without_any_fx_source():
    panel = pd.DataFrame({"segment_id": ["a"], "month": [pd.Timestamp("2024-01-01")], "FX총액": [1.0]})
    assert fx_monthly_from_panel(panel) is None
    assert compute_fx_regime_from_external(panel, None) is None
