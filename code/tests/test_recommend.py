"""추천 엔진(recommend.enhanced_rules)과 추천 단계(pipelines.actions). 금액 단위 백만원."""

import math

import numpy as np
import pandas as pd
import pytest

from imradar.config import RadarConfig
from imradar.features.kpi import format_amount
from imradar.pipelines.actions import alerts_for_actions, recommend_actions
from imradar.recommend.enhanced_rules import (
    ROUTINE,
    TOP_BASE_COLS,
    action_coverage,
    classify_tier,
    generate_enhanced_actions,
    priority_score,
    recommend_enhanced_actions,
    select_top_actions,
)

M = pd.Timestamp("2024-12-01")


def _row(**kw) -> dict:
    base = {
        "segment_id": "s", "month": M, "법인_고객등급": "일반", "전담고객여부": "N", "업종_중분류": "도매업",
        "사업장_시도": "대구광역시", "customer_count": 1, "예금총잔액": 20.0, "대출총잔액": 0.0, "카드총사용": 10.0,
        "디지털거래금액": 5.0, "FX총액": 0.0, "순유입": 1.0, "한도소진율": 0.0, "디지털비중": 0.5, "자동이체비중": 0.2,
    }
    base.update(kw)
    return base


def _by_type(actions) -> dict:
    return {a.action_type: a for a in actions}


def test_format_amount_picks_unit_and_never_prints_zero_eok():
    assert format_amount(30) == "30백만원"
    assert format_amount(250) == "2.5억원"
    assert format_amount(1_234_567) == "1.2조원"
    assert format_amount(0.37) == "37만원"
    assert format_amount(-150) == "-1.5억원"
    assert format_amount(12, signed=True) == "+12백만원"
    assert format_amount(0) == "0원"
    assert format_amount(np.nan) == "-"
    # 반올림 경계에서 '100백만원'이나 '0.0억원'을 쓰지 않는다
    assert format_amount(99.96) == "1.0억원"
    for v in np.linspace(0.001, 99.9, 500):
        assert "0.0억원" not in format_amount(v)


def test_priority_score_is_directional_and_common_scale():
    assert priority_score(-0.3, 1000) == 0.0
    assert priority_score(0.1, -5) == 0.0
    assert priority_score(0.1, 1000) == pytest.approx(20 * 0.1 * math.log10(1001))
    # 변화율은 100%에서 자른다
    assert priority_score(3.0, 1000) == priority_score(1.0, 1000)
    assert priority_score(0.1, 1000, weight=1.5) == pytest.approx(1.5 * priority_score(0.1, 1000))


def test_tier_is_per_customer():
    cfg = RadarConfig()
    assert classify_tier(2000, 1, cfg) == "VVIP"
    assert classify_tier(2000, 50, cfg) == "일반"  # 1인당 40백만원
    assert classify_tier(150, 1, cfg) == "VIP"
    assert classify_tier(60, 1, cfg) == "우수"


def test_deposit_drop_triggers_defense_with_directional_score():
    acts = _by_type(generate_enhanced_actions(_row(예금총잔액=1000.0, 순유입=5.0), {"예금총잔액": 900.0}, top_k=20))
    a = acts["DEPOSIT_DEFENSE"]
    assert a.score == pytest.approx(priority_score(0.1, 100.0))
    assert "▼1.0억원" in a.rationale and "DEPOSIT_GROWTH" not in acts
    # 증가 예측은 방어가 아니라 성장
    acts = _by_type(generate_enhanced_actions(_row(예금총잔액=1000.0), {"예금총잔액": 1100.0}, top_k=20))
    assert "DEPOSIT_DEFENSE" not in acts and "CHURN_PREVENTION" not in acts
    assert acts["DEPOSIT_GROWTH"].score == pytest.approx(priority_score(0.1, 100.0))
    # 임계(2%) 이하 변화는 아무것도 아님
    acts = _by_type(generate_enhanced_actions(_row(예금총잔액=1000.0), {"예금총잔액": 990.0}, top_k=20))
    assert not {"DEPOSIT_DEFENSE", "DEPOSIT_GROWTH", "CHURN_PREVENTION"} & set(acts)


def test_net_outflow_turns_defense_into_churn_prevention():
    acts = _by_type(generate_enhanced_actions(_row(예금총잔액=1000.0, 순유입=-50.0), {"예금총잔액": 900.0}, top_k=20))
    assert "CHURN_PREVENTION" in acts and "DEPOSIT_DEFENSE" not in acts
    assert "순유출 50백만원" in acts["CHURN_PREVENTION"].rationale


def test_deposit_min_base_damps_small_balances():
    # 예금 변화율 분모 하한 100백만원: 10 → 8은 -2%라 방어가 아니다
    acts = _by_type(generate_enhanced_actions(_row(예금총잔액=10.0), {"예금총잔액": 8.0}, top_k=20))
    assert "DEPOSIT_DEFENSE" not in acts
    # 10 → 4는 트리거 변화율 -6%(분모 100)라 방어이고, 점수는 트리거 변화율로, 문구는 실제 변화율(-60%)로 쓴다
    a = _by_type(generate_enhanced_actions(_row(예금총잔액=10.0), {"예금총잔액": 4.0}, top_k=20))["DEPOSIT_DEFENSE"]
    assert a.score == pytest.approx(priority_score(0.06, 6.0)) and "예금 60.0% 감소 예측(▼6백만원)" in a.rationale
    # 카드는 하한이 기본(1)이라 작은 금액에서도 감소율을 쓴다
    acts = _by_type(generate_enhanced_actions(_row(카드총사용=5.0), {"카드총사용": 4.0}, top_k=20))
    assert acts["CARD_DROP"].score == pytest.approx(priority_score(0.2, 1.0))


def test_lag_is_used_only_in_rationale():
    preds = {"예금총잔액": 900.0}
    with_lag = _by_type(generate_enhanced_actions(_row(예금총잔액=1000.0, 예금총잔액_lag1=1500.0), preds, top_k=20))
    no_lag = _by_type(generate_enhanced_actions(_row(예금총잔액=1000.0, 예금총잔액_lag1=np.nan), preds, top_k=20))
    assert with_lag["DEPOSIT_DEFENSE"].score == no_lag["DEPOSIT_DEFENSE"].score
    assert "전월 대비 -33.3%" in with_lag["DEPOSIT_DEFENSE"].rationale
    assert "전월 대비" not in no_lag["DEPOSIT_DEFENSE"].rationale
    # 과거 하락만 있고 예측 변화가 없으면 방어가 아니다
    flat = _by_type(generate_enhanced_actions(_row(예금총잔액=1000.0, 예금총잔액_lag1=1500.0), {"예금총잔액": 1000.0}, top_k=20))
    assert "DEPOSIT_DEFENSE" not in flat


def test_rationale_shows_capped_change_as_over_cap_not_exact():
    # 변화율 계산 상한(500%)에 닿은 값을 '+500.0%'처럼 정확한 값으로 쓰지 않는다
    acts = _by_type(generate_enhanced_actions(_row(예금총잔액=1000.0, 예금총잔액_lag1=50.0), {"예금총잔액": 900.0}, top_k=20))
    r = acts["DEPOSIT_DEFENSE"].rationale
    assert "전월 대비 +500% 초과" in r and "500.0%" not in r
    r = _by_type(generate_enhanced_actions(_row(예금총잔액=10.0), {"예금총잔액": 400.0}, top_k=20))["DEPOSIT_GROWTH"].rationale
    assert "예금 500% 초과 증가 예측" in r and "500.0%" not in r
    r = _by_type(generate_enhanced_actions(_row(대출총잔액=2.0), {"대출총잔액": 50.0}, top_k=20))["LOAN_EXPANSION"].rationale
    assert "대출 500% 초과 증가 예측" in r


def test_alerts_only_flag_matching_kpi_and_never_change_scores():
    row = _row(예금총잔액=1000.0, 카드총사용=10.0)
    preds = {"예금총잔액": 900.0, "카드총사용": 5.0}
    base = _by_type(generate_enhanced_actions(row, preds, top_k=20))
    alerts = pd.DataFrame({
        "segment_id": ["s", "s", "s"], "kpi": ["카드총사용", "예금총잔액", "대출총잔액"],
        "alert_type": ["DROP", "NORMAL", "SPIKE"], "residual_pct": [-0.4, -1.0, 0.5],
    })
    flagged = _by_type(generate_enhanced_actions(row, preds, alerts=alerts, top_k=20))
    assert set(flagged) == set(base)
    assert all(flagged[t].score == base[t].score for t in base)
    # 카드 경보는 카드 액션에만, NORMAL 경보는 어디에도 붙지 않는다
    assert flagged["CARD_DROP"].alert_flag == "카드 DROP 실적 예측대비 -40%"
    assert "[당월 경보: 카드 DROP" in flagged["CARD_DROP"].rationale
    assert flagged["DEPOSIT_DEFENSE"].alert_flag == "" and "경보" not in flagged["DEPOSIT_DEFENSE"].rationale
    # 예금 하락 경보만 있고 예측이 평이하면 방어가 생기지 않는다(경보는 트리거가 아님)
    drop_alert = pd.DataFrame({"segment_id": ["s"], "kpi": ["예금총잔액"], "alert_type": ["DROP"], "residual_pct": [-0.6]})
    acts = _by_type(generate_enhanced_actions(row, {"예금총잔액": 1000.0}, alerts=drop_alert, top_k=20))
    assert not {"DEPOSIT_DEFENSE", "CHURN_PREVENTION"} & set(acts)


def test_loan_rules_growth_vs_credit_risk():
    acts = _by_type(generate_enhanced_actions(_row(대출총잔액=100.0), {"대출총잔액": 105.0}, top_k=20))
    assert "LOAN_EXPANSION" in acts and "CREDIT_RISK" not in acts
    acts = _by_type(generate_enhanced_actions(_row(대출총잔액=100.0, 순유입=-5.0), {"대출총잔액": 120.0}, top_k=20))
    assert "CREDIT_RISK" in acts and "LOAN_EXPANSION" not in acts
    # 대출이 없으면 대출 규칙은 발동하지 않는다
    acts = _by_type(generate_enhanced_actions(_row(대출총잔액=0.0), {"대출총잔액": 50.0}, top_k=20))
    assert not {"LOAN_EXPANSION", "CREDIT_RISK"} & set(acts)


def test_cross_sell_uses_per_customer_amounts_and_fx_rules_are_off_by_default():
    rich = _row(예금총잔액=2000.0, 대출총잔액=0.0, 카드총사용=1.0, FX총액=0.0, customer_count=1)
    types = set(_by_type(generate_enhanced_actions(rich, {}, top_k=20)))
    assert {"CROSS_SELL_LOAN", "CROSS_SELL_CARD"} <= types and "CROSS_SELL_FX" not in types
    on = RadarConfig(nba_enable_cross_sell_fx=True, nba_max_per_category=5)
    assert "CROSS_SELL_FX" in _by_type(generate_enhanced_actions(rich, {}, top_k=20, cfg=on))
    # 같은 합계라도 고객이 많으면 1인당 기준에 못 미친다
    crowd = dict(rich, customer_count=100)
    assert not {"CROSS_SELL_LOAN", "CROSS_SELL_CARD"} & set(_by_type(generate_enhanced_actions(crowd, {}, top_k=20)))
    fx_row = _row(FX총액=50.0)
    preds = {"FX총액": 80.0}
    assert "FX_EXPANSION" not in _by_type(generate_enhanced_actions(fx_row, preds, fx_regime="Up_HighVol", top_k=20))
    fx_on = _by_type(generate_enhanced_actions(fx_row, preds, fx_regime="Up_HighVol", top_k=20,
                                               cfg=RadarConfig(nba_enable_fx_rules=True)))
    assert {"FX_EXPANSION", "FX_RISK"} <= set(fx_on)


def test_digital_rules_skip_segments_without_channel_transactions():
    row = _row(디지털비중=0.0, **{"창구거래금액__sum": 0.0, "ATM거래금액__sum": 0.0, "자동이체금액__sum": 0.0}, 디지털거래금액=0.0)
    assert "DIGITAL_ONBOARD" not in _by_type(generate_enhanced_actions(row, {}, top_k=20))
    row = _row(디지털비중=0.1, **{"창구거래금액__sum": 9.0, "ATM거래금액__sum": 0.0, "자동이체금액__sum": 0.0}, 디지털거래금액=1.0)
    assert "DIGITAL_ONBOARD" in _by_type(generate_enhanced_actions(row, {}, top_k=20))


def test_auto_transfer_rule_is_kept_and_skips_segments_without_channel_transactions():
    # 통합 전 규칙 엔진의 자동이체 규칙을 옮긴다(채널 거래가 없으면 비중을 알 수 없어 내지 않음)
    chans = {"창구거래금액__sum": 9.0, "ATM거래금액__sum": 0.0, "자동이체금액__sum": 0.5}
    a = _by_type(generate_enhanced_actions(_row(자동이체비중=0.05, 디지털거래금액=5.0, **chans), {}, top_k=20))["AUTO_TRANSFER"]
    assert a.urgency == "LOW" and a.category == "DIGITAL" and "자동이체비중 5%" in a.rationale
    zero = {k: 0.0 for k in chans}
    assert "AUTO_TRANSFER" not in _by_type(generate_enhanced_actions(_row(자동이체비중=0.0, 디지털거래금액=0.0, **zero), {}, top_k=20))
    assert "AUTO_TRANSFER" not in _by_type(generate_enhanced_actions(_row(자동이체비중=0.3, **chans), {}, top_k=20))


def test_static_types_rank_below_comparable_predicted_changes():
    row = _row(예금총잔액=2000.0, 카드총사용=1.0)
    acts = generate_enhanced_actions(row, {"예금총잔액": 1900.0}, top_k=20)
    assert acts[0].action_type == "DEPOSIT_DEFENSE"
    assert all(a.score < acts[0].score for a in acts[1:])


def test_routine_review_when_nothing_fires():
    (a,) = generate_enhanced_actions(_row(예금총잔액=5.0, 디지털비중=np.nan), {}, top_k=20)
    assert a.action_type == ROUTINE and a.score == 0.0 and a.category == "MONITOR"


def _panel() -> pd.DataFrame:
    rows = []
    for seg, cc_prev, cc, dep in [("A", 2, 2, 1000.0), ("B", 1, 0, 0.0), ("C", 0, 0, 0.0), ("D", 0, 3, 50.0)]:
        for month, n in [(M - pd.DateOffset(months=1), cc_prev), (M, cc)]:
            rows.append({
                "segment_id": seg, "month": month, "customer_count": n, "pre_birth": 0, "예금총잔액": dep * 1.5 if month < M else dep,
                "대출총잔액": 0.0, "카드총사용": 1.0, "디지털거래금액": 1.0, "순유입": 1.0, "FX총액": 0.0, "한도소진율": 0.0,
                "디지털비중": 0.5, "자동이체비중": 0.1, "업종_중분류": "도매업", "사업장_시도": "대구광역시",
                "법인_고객등급": "일반", "전담고객여부": "N",
            })
    return pd.DataFrame(rows)


def test_engine_targets_only_observed_segments_and_reads_lag_by_month():
    panel = _panel().sample(frac=1.0, random_state=0)  # 행 순서와 무관
    preds = pd.DataFrame({"segment_id": ["A", "B", "C", "D"], "예금총잔액__pred": [900.0, 50.0, 50.0, 50.0]})
    out = recommend_enhanced_actions(panel, preds, month=M)
    assert set(out["segment_id"]) == {"A", "D"}  # 고객 0명(B: 신규 공백, C: 연속 무거래)은 제외
    a = out[(out.segment_id == "A") & (out.action_type == "DEPOSIT_DEFENSE")].iloc[0]
    assert "전월 대비 -33.3%" in a["rationale"]
    assert {"업종_중분류", "alert_flag", "urgency"} <= set(out.columns)
    cov = action_coverage(out, panel, M)
    assert cov["n_active"] == 2 and cov["coverage"] == 1.0
    # 고객 수 하한은 설정을 따른다
    out3 = recommend_enhanced_actions(panel, preds, month=M, cfg=RadarConfig(nba_min_customers=3))
    assert set(out3["segment_id"]) == {"D"}


def test_select_top_actions_caps_type_share_and_keeps_top_schema():
    cfg = RadarConfig()
    n = 30
    actions = pd.DataFrame({
        "segment_id": [f"s{i:02d}" for i in range(n)], "month": M,
        "action_type": ["DEPOSIT_DEFENSE"] * 20 + ["CARD_DROP"] * 5 + [ROUTINE] * 5,
        "title": "t", "rationale": "r", "cause_summary": "c",
        "score": list(np.linspace(50, 31, 20)) + [10, 9, 8, 7, 6] + [0.0] * 5,
        "urgency": "HIGH", "category": "RETENTION", "alert_flag": "",
        "업종_중분류": "x", "사업장_시도": "y", "법인_고객등급": "일반", "전담고객여부": "N",
    })
    top = select_top_actions(actions, top_n=10, max_type_share=0.4, cfg=cfg)
    assert list(top.columns) == TOP_BASE_COLS + list(cfg.segment_keys)
    assert (top["action_type"] == "DEPOSIT_DEFENSE").sum() == 4 and (top["action_type"] == "CARD_DROP").sum() == 4
    assert ROUTINE not in set(top["action_type"])
    assert top["score"].is_monotonic_decreasing


def test_alerts_for_actions_keeps_non_normal_observed_rows_of_the_month():
    panel = _panel()
    alerts = pd.DataFrame({
        "segment_id": ["A", "A", "B", "D", "A"], "month": [M, M, M, M, M - pd.DateOffset(months=1)],
        "kpi": ["예금총잔액", "카드총사용", None, "예금총잔액", "예금총잔액"],
        "alert_type": ["DROP", "NORMAL", "EMPTY", "SPIKE", "DROP"], "residual_pct": [-0.5, -1.0, np.nan, 0.6, -0.9],
    })
    a = alerts_for_actions(alerts, panel, M)
    assert sorted(zip(a["segment_id"], a["alert_type"])) == [("A", "DROP"), ("D", "SPIKE")]
    assert alerts_for_actions(None, panel, M) is None


def test_recommend_actions_step_uses_given_config():
    panel = _panel()
    preds = pd.DataFrame({"segment_id": ["A", "D"], "예금총잔액__pred": [900.0, 50.0]})
    res = recommend_actions(panel, preds, None, M, RadarConfig(nba_top_n_global=1))
    assert len(res.top) == 1 and res.top.iloc[0]["segment_id"] == "A"
    assert res.coverage["n_active"] == 2
