"""FX 기회·리스크 점수: 결측 입력, 변화율(KPI별), 단위(백만원), 포화 없는 점수, 최소 금액, 분위수 등급."""

import numpy as np
import pandas as pd
import pytest

from imradar.models.fx_regime import compute_fx_opportunity_score, compute_fx_risk_score

REGIME, VOL = "Range_MedVol", "MedVol"


def _row(**kw) -> pd.Series:
    base = {
        "segment_id": "s", "FX총액": 100.0, "순유입": 10.0, "예금총잔액": 1000.0, "한도소진율": 0.3, "디지털비중": 0.5,
        "log1p_FX총액__lag1": np.log1p(100.0), "log1p_FX총액__lag12": np.log1p(100.0),
        "log1p_대출총잔액__mom": 0.0, "log1p_예금총잔액__mom": 0.0, "slog1p_순유입__mom": 0.0,
    }
    base.update(kw)
    return pd.Series(base)


def test_missing_fx_momentum_scores_as_no_change():
    # 전월·전년 값이 없으면(세그먼트 첫 달 등) 최저점(0)이 아니라 변화 없음으로 본다
    _, flat = compute_fx_opportunity_score(_row(), REGIME, VOL)
    _, missing = compute_fx_opportunity_score(_row(**{"log1p_FX총액__lag1": np.nan, "log1p_FX총액__lag12": np.nan}), REGIME, VOL)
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


def test_fx_change_uses_raw_amounts_not_log1p_difference():
    # FX 금액은 1백만원 안팎이라 log1p 차분이 실제 변화율을 크게 줄인다(0.8→0.3: log1p 차분 -0.32는 -27%).
    # 원값 변화율 (당월 - 전월) / max(전월, 하한 1백만원)을 쓴다
    no_yoy = {"log1p_FX총액__lag12": np.nan}
    _, comps, factors = compute_fx_risk_score(_row(FX총액=1.25, **{"log1p_FX총액__lag1": np.log1p(1.5)}, **no_yoy), REGIME, VOL)
    assert comps["fx_decline"] == 30 and "FX 월간 감소 (-16.7%)" in factors
    _, comps, factors = compute_fx_risk_score(_row(FX총액=1.0, **{"log1p_FX총액__lag1": np.log1p(2.0)}, **no_yoy), REGIME, VOL)
    assert comps["fx_decline"] == 50 and "FX 월간 급감 (-50.0%)" in factors
    # 전월이 하한보다 작으면 하한으로 나눈다: 0.2 → 1.4는 +120%
    row = _row(FX총액=1.4, **{"log1p_FX총액__lag1": np.log1p(0.2), "log1p_FX총액__lag12": np.nan})
    _, opp = compute_fx_opportunity_score(row, REGIME, VOL)
    assert opp["momentum"] == pytest.approx(100 * 0.6 + 50 * 0.4)
    _, opp = compute_fx_opportunity_score(_row(FX총액=120.0), REGIME, VOL)
    assert opp["momentum"] == pytest.approx((20.0 + 50) * 0.6 + (20.0 + 100) * 0.5 * 0.4)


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


def test_fx_size_score_uses_million_won_and_does_not_saturate():
    # FX총액 단위는 백만원: 1백만원 50점, 10백만원 75점, 100백만원 100점(데이터 최대 약 60백만원은 포화 안 됨)
    def size(v):
        _, c = compute_fx_opportunity_score(_row(FX총액=v, **{"log1p_FX총액__roll3_mean": np.log1p(v)}), REGIME, VOL)
        return c["fx_size"]

    assert size(1.0) == pytest.approx(50.0)
    assert size(10.0) == pytest.approx(75.0)
    assert 90 < size(60.0) < 100
    assert size(0.1) == pytest.approx(25.0)


def test_net_inflow_score_is_relative_to_deposits_and_bounded():
    def cross(net):
        _, c = compute_fx_opportunity_score(_row(순유입=net, 예금총잔액=1000.0), REGIME, VOL)
        return c["cross_sell"]

    # 예전 식(순유입 / 1e8 × 10)은 백만원 단위에서 사실상 상수였다
    assert cross(300.0) > cross(0.0) > cross(-300.0)
    assert cross(300.0) - cross(-300.0) > 5
    assert cross(1e9) < cross(0.0) + 0.2 * 50 + 1e-9  # 상한(50 + 50) 안


def test_util_over_100_percent_is_no_signal_until_definition_is_confirmed():
    _, zero = compute_fx_opportunity_score(_row(한도소진율=0.0), REGIME, VOL)
    _, over = compute_fx_opportunity_score(_row(한도소진율=3.2), REGIME, VOL)
    assert over["cross_sell"] == pytest.approx(zero["cross_sell"])
    _, comps, factors = compute_fx_risk_score(_row(한도소진율=3.2), REGIME, VOL)
    assert comps["stress_signal"] == 0 and not any("한도소진율" in f for f in factors)
    _, comps, factors = compute_fx_risk_score(_row(한도소진율=0.9), REGIME, VOL)
    assert comps["stress_signal"] == 30 and "한도소진율 위험 (90%)" in factors


def _fx_panel(n=12, month="2024-12-01"):
    m = pd.Timestamp(month)
    rows = []
    for i in range(n):
        fx = 0.5 if i < 2 else float(i)  # 앞 두 세그먼트는 최소 금액(1백만원) 미만
        for mm, v in ((m - pd.DateOffset(months=1), fx * (1 + 0.1 * i)), (m, fx)):
            rows.append({"segment_id": f"s{i:02d}", "month": mm, "FX총액": v, "순유입": float(i - 5),
                         "예금총잔액": 100.0, "한도소진율": 0.1 * (i % 10), "디지털비중": 0.5,
                         "log1p_FX총액__lag1": np.log1p(v / (1 + 0.1 * i)), "log1p_FX총액__lag12": np.nan,
                         "log1p_대출총잔액__mom": 0.0, "log1p_예금총잔액__mom": 0.0, "slog1p_순유입__mom": 0.0})
    return pd.DataFrame(rows)


def test_segment_scores_apply_min_amount_and_quantile_grades():
    from imradar.models.fx_regime import FXRegimeResult, compute_fx_segment_scores

    regime = FXRegimeResult(fx_monthly=pd.DataFrame(), regime_labels=pd.Series(["Uptrend_LowVol"]))
    scores = compute_fx_segment_scores(_fx_panel(), regime)
    assert len(scores) == 10 and scores["FX총액"].min() >= 1.0
    assert scores["priority_grade"].value_counts().to_dict() == {"A": 2, "B": 3, "C": 3, "D": 2}
    # 등급은 combined_priority 순위를 따른다
    order = scores.sort_values("combined_priority", ascending=False)["priority_grade"].tolist()
    assert order == sorted(order)
    assert scores[["opportunity_score", "risk_score"]].notna().all().all()


def test_tied_priorities_get_the_same_grade():
    from imradar.models.fx_regime import assign_fx_grades

    # 순위 비율(높은 순, 동점은 최상위 순위): 0, 0.2, 0.2, 0.6, 0.8 → A, B, B, C, D
    assert assign_fx_grades([9.0, 5.0, 5.0, 3.0, 1.0]) == ["A", "B", "B", "C", "D"]
    # 정렬하지 않은 입력도 값의 순위로 정한다
    assert assign_fx_grades([1.0, 5.0, 9.0, 5.0, 3.0]) == ["D", "B", "A", "B", "C"]
    assert assign_fx_grades([2.0, 2.0]) == ["A", "A"]
    assert assign_fx_grades([]) == []
