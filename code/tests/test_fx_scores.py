"""FX 기회·리스크 점수: 결측 입력 처리와 변화 피처 해석."""

import numpy as np
import pandas as pd
import pytest

from imradar.models.fx_regime import compute_fx_opportunity_score, compute_fx_risk_score

REGIME, VOL = "Range_MedVol", "MedVol"


def _row(**kw) -> pd.Series:
    base = {
        "segment_id": "s", "FX총액": 100.0, "순유입": 10.0, "한도소진율": 0.3, "디지털비중": 0.5,
        "log1p_FX총액__mom": 0.0, "log1p_FX총액__yoy": 0.0, "log1p_대출총잔액__mom": 0.0,
        "log1p_예금총잔액__mom": 0.0, "slog1p_순유입__mom": 0.0,
    }
    base.update(kw)
    return pd.Series(base)


def test_missing_fx_momentum_scores_as_no_change():
    # 결측(FX가 0에서 처음 생긴 달 등)을 최저점(0)이 아니라 변화 없음으로 본다
    _, flat = compute_fx_opportunity_score(_row(), REGIME, VOL)
    _, missing = compute_fx_opportunity_score(_row(**{"log1p_FX총액__mom": np.nan, "log1p_FX총액__yoy": np.nan}), REGIME, VOL)
    assert flat["momentum"] == pytest.approx(50.0)
    assert missing["momentum"] == pytest.approx(flat["momentum"])


def test_missing_ratios_do_not_become_maximum_scores():
    _, zero = compute_fx_opportunity_score(_row(한도소진율=0.0, 디지털비중=1.0), REGIME, VOL)
    _, missing = compute_fx_opportunity_score(_row(한도소진율=np.nan, 디지털비중=np.nan), REGIME, VOL)
    # 한도소진율 결측 → 0(신호 없음), 디지털비중 결측 → 전환 기회 신호 없음
    assert missing["cross_sell"] == pytest.approx(zero["cross_sell"])


def test_risk_score_with_all_inputs_missing():
    row = _row(**{k: np.nan for k in _row().index if k != "segment_id"})
    score, comps, factors = compute_fx_risk_score(row, REGIME, VOL)
    assert comps["fx_decline"] == 0 and comps["stress_signal"] == 0
    assert factors == []
    assert np.isfinite(score)


def test_log_change_features_are_read_as_real_percent():
    # 로그 차분 -0.21은 실제 -18.9%: 감소(-10% 이하)이지 급감(-20% 이하)이 아니다
    _, comps, factors = compute_fx_risk_score(_row(**{"log1p_FX총액__mom": -0.21}), REGIME, VOL)
    assert comps["fx_decline"] == 30
    assert "FX 월간 감소 (-18.9%)" in factors
    # 실제 -50%(로그 차분 log 0.5)는 급감으로, 표시도 -50%다
    _, comps, factors = compute_fx_risk_score(_row(**{"log1p_FX총액__mom": np.log(0.5)}), REGIME, VOL)
    assert comps["fx_decline"] == 50
    assert "FX 월간 급감 (-50.0%)" in factors
    _, opp = compute_fx_opportunity_score(_row(**{"log1p_FX총액__mom": np.log(1.2), "log1p_FX총액__yoy": 0.0}), REGIME, VOL)
    assert opp["momentum"] == pytest.approx((20.0 + 50) * 0.6 + 100 * 0.5 * 0.4)


def test_deposit_decline_threshold_uses_real_percent():
    # 로그 차분 -0.105는 실제 -9.97%라 -10% 임계에 걸리지 않는다(×100 근사로는 -10.5%)
    _, comps, _ = compute_fx_risk_score(_row(**{"log1p_예금총잔액__mom": -0.105}), REGIME, VOL)
    assert comps["stress_signal"] == 0
    _, comps, factors = compute_fx_risk_score(_row(**{"log1p_예금총잔액__mom": -0.12}), REGIME, VOL)
    assert comps["stress_signal"] == 20
    assert "예금 감소 (-11.3%)" in factors


def test_net_flow_change_uses_sign_and_size_without_percent():
    # slog1p 순유입 차분은 % 해석을 하지 않는다: 순유출 중 차분 -0.2 이하면 급락
    _, comps, factors = compute_fx_risk_score(_row(순유입=-50.0, **{"slog1p_순유입__mom": -0.25}), REGIME, VOL)
    assert comps["stress_signal"] >= 40
    assert "순유입 급락" in factors and not any("%" in f for f in factors if "순유입" in f)
    _, comps, factors = compute_fx_risk_score(_row(순유입=-50.0, **{"slog1p_순유입__mom": -0.1}), REGIME, VOL)
    assert comps["stress_signal"] == 25 and "순유입 급락" not in factors


def test_recommended_actions_round_trip_and_urgency():
    from imradar.models.fx_regime import FX_LIST_SEP, generate_fx_recommended_actions, split_fx_list
    from imradar.pipelines.dashboard import fx_action_urgency

    actions = generate_fx_recommended_actions(90, 85, "Uptrend_HighVol", "HighVol", _row(), ["한도소진율 위험 (90%)"])
    joined = FX_LIST_SEP.join(actions)
    assert split_fx_list(joined) == actions and len(actions) == 3
    assert fx_action_urgency(actions[0]) == "urgency-critical"  # '🔴 긴급: 담당 RM 즉시 컨택'
    assert fx_action_urgency("📋 정기 FX 거래 현황 리뷰") == "urgency-low"
    assert all("�" not in a for a in generate_fx_recommended_actions(80, 10, "Downtrend_LowVol", "LowVol", _row(), []))
