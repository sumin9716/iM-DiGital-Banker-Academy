"""골든 테스트: 커밋 패널(v1)의 기초 열만으로 현재 코드가 패널을 다시 만드는지 확인한다.

원천 CSV 없이 '패널 경로 = 원천 경로'를 보이는 근거다. 커밋 패널은 v1 피처로 만들었으므로
v2에서 정의가 바뀐 열(rolling, 변화 피처)은 새 정의를 따르는지 기초 열에서 직접 계산해 확인하고, 나머지 열은
커밋 패널과 값이 같아야 한다. 결과는 입력 행 순서(원천 경로 순서, 운영 순서)와 무관해야 한다.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imradar.config import RadarConfig
from imradar.data.panel_store import load_base_panel, panel_feature_version
from imradar.features.version import FEATURE_VERSION, LEGACY_FEATURE_VERSION
from imradar.pipelines.build_panel import build_feature_panel

PANEL_PATH = Path(__file__).resolve().parents[1] / "outputs" / "segment_panel.parquet"

# v1 → v2에서 값 정의가 바뀐 열과 새로 생긴 열
ROLLING = re.compile(r"^(?P<base>.+)__roll(?P<w>\d+)_(?P<stat>mean|std)$")
CHANGE = re.compile(r"^(?P<base>.+)__(?P<kind>mom|yoy|3m_change)$")
CHANGE_LAG = {"mom": 1, "yoy": 12, "3m_change": 3}
V2_NEW_COLS = {"is_observed"}


def _expected_rolling(panel: pd.DataFrame, base: str, window: int) -> tuple:
    """세그먼트 안에서 lag1..lagW의 평균·표본표준편차(결측 제외)."""
    g = panel.groupby("segment_id", sort=False)[base]
    lags = np.column_stack([g.shift(k).to_numpy(float) for k in range(1, window + 1)])
    n = (~np.isnan(lags)).sum(axis=1)
    mean = np.where(n > 0, np.nansum(lags, axis=1) / np.maximum(n, 1), np.nan)
    sq = np.nansum((lags - mean[:, None]) ** 2, axis=1)
    std = np.where(n > 1, np.sqrt(sq / np.maximum(n - 1, 1)), np.nan)
    return mean, std


@pytest.mark.slow
def test_committed_panel_is_reproduced_from_base_columns():
    if not PANEL_PATH.exists():
        pytest.skip(f"커밋 패널 없음: {PANEL_PATH}")
    if panel_feature_version(PANEL_PATH) != LEGACY_FEATURE_VERSION or FEATURE_VERSION != "v2":
        pytest.skip("이 골든 테스트는 커밋 패널 v1 → 코드 v2 비교용")

    cfg = RadarConfig()
    committed = pd.read_parquet(PANEL_PATH).sort_values(["segment_id", "month"], kind="mergesort")
    committed = committed.reset_index(drop=True)
    regen = build_feature_panel(load_base_panel(PANEL_PATH, cfg), cfg, source="panel").panel_fe
    regen_legacy = build_feature_panel(load_base_panel(PANEL_PATH, cfg, legacy_order=True), cfg, source="panel").panel_fe

    # 입력 행 순서와 무관
    pd.testing.assert_frame_equal(regen_legacy, regen, check_exact=True)

    assert set(regen.columns) == set(committed.columns) | V2_NEW_COLS
    assert regen.shape == (73368, 383 + len(V2_NEW_COLS))
    assert regen[["segment_id", "month"]].equals(committed[["segment_id", "month"]])

    # 관측 플래그는 원천에서 관측된 달(기준년월 값이 있는 달)과 같다
    np.testing.assert_array_equal(regen["is_observed"].to_numpy(), committed["기준년월"].notna().to_numpy().astype("int8"))

    bad = {}
    for c in committed.columns:
        a = regen[c]
        m = ROLLING.match(c)
        ch = CHANGE.match(c)
        if ch:
            # v2 변화 피처: 세그먼트 안 k개월 전 값과의 차분
            prev = regen.groupby("segment_id", sort=False)[ch["base"]].shift(CHANGE_LAG[ch["kind"]])
            b = (regen[ch["base"]] - prev).to_numpy(float)
            ok = np.isclose(a.to_numpy(float), b, rtol=1e-12, atol=1e-12, equal_nan=True)
        elif m:
            mean, std = _expected_rolling(regen, m["base"], int(m["w"]))
            b = mean if m["stat"] == "mean" else std
            # pandas rolling 분산은 온라인 알고리즘이라 같은 값이 이어질 때 0 대신 열 척도 1e-9 수준 잔차가 남는다
            scale = float(np.nanmax(np.abs(regen[m["base"]].to_numpy(float))))
            ok = np.isclose(a.to_numpy(float), b, rtol=1e-9, atol=max(1e-9, 1e-7 * scale), equal_nan=True)
        elif pd.api.types.is_numeric_dtype(committed[c]) and not pd.api.types.is_bool_dtype(committed[c]):
            ok = np.isclose(a.to_numpy(float), committed[c].to_numpy(float), rtol=1e-9, atol=1e-9, equal_nan=True)
        else:
            ok = (a.astype(str) == committed[c].astype(str)).to_numpy()
        if not ok.all():
            bad[c] = int((~ok).sum())
    assert not bad, f"재현되지 않은 열(불일치 행 수): {bad}"
