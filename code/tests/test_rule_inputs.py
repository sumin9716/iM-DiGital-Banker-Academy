"""규칙 엔진 입력: 결측 지표가 규칙을 잘못 발동하지 않는지."""

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.models.fx_regime import compute_fx_risk_score

from imradar.recommend.enhanced_rules import generate_enhanced_actions
from imradar.recommend.rules import generate_actions_for_row, generate_fx_actions_for_regime


def _row(**kw) -> pd.Series:
    base = {
        "segment_id": "s", "month": pd.Timestamp("2024-12-01"), "법인_고객등급": "일반", "전담고객여부": "N",
        "업종_중분류": "도매업", "사업장_시도": "대구광역시", "예금총잔액": 5e7, "대출총잔액": 1e7,
        "카드총사용": 1e6, "FX총액": 1e6, "순유입": -1e6, "한도소진율": 0.5, "디지털비중": 0.9, "자동이체비중": 0.5,
    }
    base.update(kw)
    return pd.Series(base)


def _types(actions) -> set:
    return {a.action_type for a in actions}


def test_missing_shares_do_not_trigger_low_share_rules():
    row = _row(디지털비중=np.nan, 자동이체비중=np.nan, 한도소진율=np.nan)
    assert not {"DIGITAL_ONBOARD", "AUTO_TRANSFER", "LIQUIDITY_STRESS"} & _types(generate_actions_for_row(row, {}, top_k=20))
    assert not {"DIGITAL_ONBOARD", "LIQUIDITY_STRESS"} & _types(generate_enhanced_actions(row, {}, top_k=20))
    fx = generate_fx_actions_for_regime(row, "Range_LowVol", "LowVol")
    assert "FX_DIGITAL_ONBOARD" not in _types(fx)


def test_missing_amounts_are_treated_as_zero():
    row = _row(순유입=np.nan, FX총액=np.nan, 한도소진율=0.9)
    # 순유입 결측은 0(순유출 아님)이라 유동성 규칙(한도소진율 + 순유출)이 발동하지 않는다
    assert "LIQUIDITY_STRESS" not in _types(generate_actions_for_row(row, {}, top_k=20))
    fx = generate_fx_actions_for_regime(row, "Uptrend_LowVol", "LowVol")
    assert all(np.isfinite(a.score) for a in fx)


def _liquidity(actions):
    return [a for a in actions if a.action_type == "LIQUIDITY_STRESS"]


def test_util_rate_over_100_percent_is_displayed_as_capped():
    row = _row(한도소진율=3.2, 순유입=-5e8)
    for actions in (generate_actions_for_row(row, {}, top_k=20), generate_enhanced_actions(row, {}, top_k=20)):
        (a,) = _liquidity(actions)
        assert "100% 초과" in a.rationale and "320%" not in a.rationale
    # FX 리스크 점수는 1을 넘는 한도소진율을 정의 확인 전까지 신호로 쓰지 않는다(위험 문구도 없음)
    _, _, factors = compute_fx_risk_score(row, "Range_MedVol", "MedVol")
    assert not any("한도소진율" in f for f in factors)


def test_enhanced_liquidity_thresholds_come_from_config():
    row = _row(한도소진율=0.65, 순유입=1e6)
    assert _liquidity(generate_enhanced_actions(row, {}, top_k=20))
    strict = RadarConfig(enhanced_liquidity_util_threshold=0.9)
    assert not _liquidity(generate_enhanced_actions(row, {}, top_k=20, cfg=strict))
    # 순유출이면 더 낮은 임계에서 발동한다
    outflow = _row(한도소진율=0.45, 순유입=-1e6)
    assert _liquidity(generate_enhanced_actions(outflow, {}, top_k=20))
    assert not _liquidity(generate_enhanced_actions(
        outflow, {}, top_k=20, cfg=RadarConfig(enhanced_liquidity_util_outflow_threshold=0.5)))
    (a,) = _liquidity(generate_enhanced_actions(_row(한도소진율=0.85, 순유입=-1e6), {}, top_k=20))
    assert a.urgency == "CRITICAL"
    (a,) = _liquidity(generate_enhanced_actions(
        _row(한도소진율=0.85, 순유입=-1e6), {}, top_k=20, cfg=RadarConfig(liquidity_critical_util_threshold=0.9)))
    assert a.urgency == "HIGH"


def test_liquidity_stress_rationale_flags_unconfirmed_util_definition():
    # 한도소진율 정의를 확인하기 전까지 유동성 액션 근거의 값 옆에 확인 중임을 표기한다(요약 화면은 80자에서 자른다)
    from imradar.features.kpi import UTIL_RATE_CAVEAT

    row = _row(한도소진율=3.0, 순유입=-5e8)
    for actions in (generate_actions_for_row(row, {}, top_k=20), generate_enhanced_actions(row, {}, top_k=20)):
        (a,) = _liquidity(actions)
        assert f"한도소진율 100% 초과({UTIL_RATE_CAVEAT})" in a.rationale[:80]
