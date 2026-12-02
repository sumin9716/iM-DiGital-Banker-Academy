"""모델 피처 선택: 식별·날짜 열과 발표 시차가 있는 외부지표의 같은 달 값은 피처가 아니다."""

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.features.selection import non_feature_cols
from imradar.models.forecast_lgbm import train_lgbm_forecast


def _panel(n_seg: int = 6, n_month: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    months = pd.date_range("2022-01-01", periods=n_month, freq="MS")
    rows = []
    for s in range(n_seg):
        level = rng.normal(5, 1)
        for i, m in enumerate(months):
            rows.append({"segment_id": f"s{s}", "month": m, "first_month": months[0], "pre_birth": 0,
                         "기준년월": float(m.year * 100 + m.month), "is_observed": 1,
                         "log1p_예금총잔액": level + 0.01 * i + rng.normal(0, 0.1)})
    df = pd.DataFrame(rows)
    df["log1p_예금총잔액__lag1"] = df.groupby("segment_id")["log1p_예금총잔액"].shift(1)
    monthly = pd.DataFrame({"month": months, "ESI": rng.normal(100, 3, n_month),
                            "export_amt": rng.normal(500, 20, n_month),
                            "housing_price_mom": rng.normal(0, 1, n_month)})
    monthly["export_amt__lag1"] = monthly["export_amt"].shift(1)
    monthly["housing_price_mom__lag1"] = monthly["housing_price_mom"].shift(1)
    return df.merge(monthly, on="month")


def test_late_macro_same_month_values_are_not_features():
    cfg = RadarConfig(lgbm_n_estimators=5)
    fm = train_lgbm_forecast(_panel(), "log1p_예금총잔액", horizon=1, cfg=cfg, use_early_stopping=False)
    feats = set(fm.feature_cols)
    # 같은 달 값은 빼고 lag는 남긴다
    assert not {"export_amt", "housing_price_mom"} & feats
    assert {"export_amt__lag1", "housing_price_mom__lag1", "ESI"} <= feats
    # 기준년월은 관측 여부의 대용이라 빼고, 관측 여부는 is_observed로 쓴다
    assert "기준년월" not in feats and "first_month" not in feats
    assert "is_observed" in feats


def test_non_feature_cols_covers_config_late_macros():
    cfg = RadarConfig()
    excluded = non_feature_cols(cfg)
    assert set(cfg.macro_late_cols) <= excluded
    assert {"segment_id", "month", "first_month", cfg.month_col} <= excluded
    assert len(cfg.macro_late_cols) == 20
    # 실시간에 가까운 시장 지표와 달력은 같은 달 값을 쓴다
    assert not {"usd_krw_mean", "ESI", "call_rate", "business_cnt"} & excluded
