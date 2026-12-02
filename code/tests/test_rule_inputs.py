"""규칙 엔진 입력: 결측 지표가 규칙을 잘못 발동하지 않는지."""

import numpy as np
import pandas as pd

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
