"""추천 엔진(recommend.enhanced_rules)과 추천 단계(pipelines.actions). 금액 단위 백만원."""

import numpy as np

from imradar.features.kpi import format_amount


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
