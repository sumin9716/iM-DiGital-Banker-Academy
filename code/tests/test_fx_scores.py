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
