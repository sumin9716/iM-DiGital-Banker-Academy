"""규칙 엔진 입력: 결측 지표가 규칙을 잘못 발동하지 않는지."""

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.models.fx_regime import compute_fx_risk_score

from imradar.recommend.enhanced_rules import generate_enhanced_actions


def _row(**kw) -> pd.Series:
    base = {
        "segment_id": "s", "month": pd.Timestamp("2024-12-01"), "법인_고객등급": "일반", "전담고객여부": "N",
        "업종_중분류": "도매업", "사업장_시도": "대구광역시", "예금총잔액": 50.0, "대출총잔액": 10.0,
        "카드총사용": 1.0, "FX총액": 1.0, "순유입": -1.0, "한도소진율": 0.5, "디지털비중": 0.9, "자동이체비중": 0.5,
    }
    base.update(kw)
    return pd.Series(base)


def _types(actions) -> set:
    return {a.action_type for a in actions}


def test_missing_shares_do_not_trigger_low_share_rules():
    row = _row(디지털비중=np.nan, 자동이체비중=np.nan, 한도소진율=np.nan)
    assert not {"DIGITAL_ONBOARD", "AUTO_TRANSFER", "LIQUIDITY_STRESS"} & _types(generate_enhanced_actions(row, {}, top_k=20))


def test_missing_amounts_are_treated_as_zero():
    row = _row(순유입=np.nan, FX총액=np.nan, 한도소진율=0.9)
    # 순유입 결측은 0(순유출 아님)이라 유동성 규칙(한도소진율 + 순유출)이 발동하지 않는다
    assert "LIQUIDITY_STRESS" not in _types(generate_enhanced_actions(row, {}, top_k=20))


def _liquidity(actions):
    return [a for a in actions if a.action_type == "LIQUIDITY_STRESS"]


def test_util_rate_over_100_percent_fires_neither_liquidity_nor_fx_risk():
    row = _row(한도소진율=3.2, 순유입=-500.0)
    # 1을 넘는 한도소진율은 정의 문제 구간이라 한도 사용 점검을 내지 않는다(표시 상한은 test_features)
    assert not _liquidity(generate_enhanced_actions(row, {}, top_k=20))
    # FX 리스크 점수도 1을 넘는 한도소진율을 정의 확인 전까지 신호로 쓰지 않는다(위험 문구도 없음)
    _, _, factors = compute_fx_risk_score(row, "Range_MedVol", "MedVol")
    assert not any("한도소진율" in f for f in factors)


def test_liquidity_rule_is_informational_and_uses_one_config_threshold():
    # 한도 사용 점검은 한도소진율 ≥ cfg.liquidity_stress_util_threshold(0.70) + 순유출에서만, 정보성(LOW)
    assert not _liquidity(generate_enhanced_actions(_row(한도소진율=0.95, 순유입=1.0), {}, top_k=20))
    assert not _liquidity(generate_enhanced_actions(_row(한도소진율=0.65, 순유입=-1.0), {}, top_k=20))
    (a,) = _liquidity(generate_enhanced_actions(_row(한도소진율=0.85, 순유입=-1.0), {}, top_k=20))
    assert a.urgency == "LOW" and "정보성" in a.title and "정의 확인 필요" in a.rationale
    strict = RadarConfig(liquidity_stress_util_threshold=0.9)
    assert not _liquidity(generate_enhanced_actions(_row(한도소진율=0.85, 순유입=-1.0), {}, top_k=20, cfg=strict))
    # 순유출 금액이 커도 점수는 상한 이하
    cfg = RadarConfig()
    (big,) = _liquidity(generate_enhanced_actions(_row(한도소진율=1.0, 순유입=-1e9), {}, top_k=20))
    assert 0 < big.score <= cfg.nba_info_score_cap
    # 1을 넘으면(정의 문제 구간) 발동하지 않는다
    assert not _liquidity(generate_enhanced_actions(_row(한도소진율=1.01, 순유입=-1e9), {}, top_k=20))


def test_liquidity_stress_rationale_flags_unconfirmed_util_definition():
    # 한도소진율 정의를 확인하기 전까지 유동성 액션 근거의 값 옆에 확인 중임을 표기한다(요약 화면은 80자에서 자른다)
    from imradar.features.kpi import UTIL_RATE_CAVEAT

    row = _row(한도소진율=0.85, 순유입=-500.0)
    (a,) = _liquidity(generate_enhanced_actions(row, {}, top_k=20))
    assert f"한도소진율 85%({UTIL_RATE_CAVEAT})" in a.rationale[:80]
