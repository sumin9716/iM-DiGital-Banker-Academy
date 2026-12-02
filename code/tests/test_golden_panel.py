"""골든 테스트: 커밋 패널의 기초 열만으로 현재 코드가 커밋 패널 전체를 다시 만드는지 확인한다.

원천 CSV 없이 '패널 경로 = 원천 경로'를 보이는 근거다. 커밋 패널(v1)의 rolling 피처는 원천 경로의
행 순서에 의존하므로 legacy_order=True로 그 순서를 되살린다.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imradar.config import RadarConfig
from imradar.data.panel_store import load_base_panel, panel_feature_version
from imradar.features.version import FEATURE_VERSION
from imradar.pipelines.build_panel import build_feature_panel

PANEL_PATH = Path(__file__).resolve().parents[1] / "outputs" / "segment_panel.parquet"


@pytest.mark.slow
def test_committed_panel_is_reproduced_from_base_columns():
    if not PANEL_PATH.exists():
        pytest.skip(f"커밋 패널 없음: {PANEL_PATH}")
    if panel_feature_version(PANEL_PATH) != FEATURE_VERSION:
        pytest.skip("커밋 패널과 코드의 피처 버전이 달라 골든 비교 대상이 아님")

    cfg = RadarConfig()
    committed = pd.read_parquet(PANEL_PATH)
    fp = build_feature_panel(load_base_panel(PANEL_PATH, cfg, legacy_order=True), cfg, source="panel")
    regen = fp.panel_fe

    assert list(regen.columns) == list(committed.columns)
    assert regen.shape == committed.shape == (73368, 383)
    assert regen[["segment_id", "month"]].equals(committed[["segment_id", "month"]])

    bad = {}
    for c in committed.columns:
        a, b = regen[c], committed[c]
        if pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b):
            atol = 1e-9
            if "__roll" in c and c.endswith("_std"):
                # pandas rolling 분산은 시리즈 전체를 따라 누적하는 온라인 알고리즘이라 플랫폼마다 반올림이 조금 다르다.
                # 오차가 열 척도에 비례하므로 원 열 최댓값의 1e-7까지 허용한다(측정 최대 2e-8, 결측 위치는 그대로 비교).
                atol = max(1e-9, 1e-7 * float(np.nanmax(np.abs(committed[c.split("__")[0]].to_numpy(float)))))
            ok = np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-9, atol=atol, equal_nan=True)
        else:
            ok = (a.astype(str) == b.astype(str)).to_numpy()
        if not ok.all():
            bad[c] = int((~ok).sum())
    assert not bad, f"재현되지 않은 열(불일치 행 수): {bad}"
