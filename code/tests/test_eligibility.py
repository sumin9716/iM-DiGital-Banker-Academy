"""적격성 헬퍼: 관측 여부, 활동 상태, 대상 행 마스크."""

import numpy as np
import pandas as pd
import pytest

from imradar.features.eligibility import (
    ACTIVE,
    DORMANT,
    EMPTY,
    NEW,
    PRE_BIRTH,
    activity_frame,
    classify_activity,
    eligible_mask,
    observed_flag,
    observed_segments,
    observed_to_observed,
    restrict_to_observed,
    value_at_offset,
)

MONTHS = pd.date_range("2024-01-01", periods=6, freq="MS")
# 세그먼트 a: 첫 관측 전 → 관측 → 관측 → 공백 → 무거래 → 재등장
# 세그먼트 b: 패널 첫 달부터 관측, 3월에 고객 1명, 6월에 공백
CUSTOMERS = {
    "a": [np.nan, 2, 3, 0, 0, 1],
    "b": [5, 4, 1, 2, 6, 0],
}
EXPECTED = {
    "a": [PRE_BIRTH, NEW, ACTIVE, EMPTY, DORMANT, NEW],
    "b": [ACTIVE, ACTIVE, ACTIVE, ACTIVE, ACTIVE, EMPTY],
}


def _panel() -> pd.DataFrame:
    rows = []
    for seg, counts in CUSTOMERS.items():
        for i, (m, n) in enumerate(zip(MONTHS, counts)):
            rows.append({"segment_id": seg, "month": m, "customer_count": n,
                         "pre_birth": int(np.isnan(n)), "expected": EXPECTED[seg][i]})
    return pd.DataFrame(rows)


def _messy(df: pd.DataFrame) -> pd.DataFrame:
    """행을 섞고 인덱스를 중복시킨다."""
    out = df.sample(frac=1.0, random_state=3)
    out.index = [i % 4 for i in range(len(out))]
    return out


@pytest.mark.parametrize("messy", [False, True])
def test_classify_activity_matches_definition_for_any_row_order(messy):
    df = _messy(_panel()) if messy else _panel()
    state = classify_activity(df)
    assert list(state.index) == list(df.index)
    assert (state.to_numpy() == df["expected"].to_numpy()).all()


def test_observed_flag_excludes_zero_fill_and_pre_birth():
    df = _panel()
    obs = observed_flag(df)
    assert obs.dtype == np.int8
    np.testing.assert_array_equal(obs.to_numpy(), (df["customer_count"].fillna(0) > 0).astype(int).to_numpy())
    assert obs[df["pre_birth"] == 1].eq(0).all()


def test_eligible_mask_bases():
    df = _panel()
    st = df["expected"]
    np.testing.assert_array_equal(eligible_mask(df, "current"), st.isin([ACTIVE, NEW]))
    np.testing.assert_array_equal(eligible_mask(df, "either"), st.isin([ACTIVE, NEW, EMPTY]))
    np.testing.assert_array_equal(eligible_mask(df, "both"), st.eq(ACTIVE))
    with pytest.raises(ValueError):
        eligible_mask(df, "all")


def test_eligible_mask_min_customers_uses_prev_or_current_by_basis():
    df = _panel().set_index(["segment_id", "month"], drop=False)
    mar, apr = MONTHS[2], MONTHS[3]
    # b 3월(고객 1, 전월 4): current는 3명 미만이라 제외, either는 max(4, 1)이라 포함, both는 min이라 제외
    assert not eligible_mask(df, "current", min_customers=3)[("b", mar)]
    assert eligible_mask(df, "either", min_customers=3)[("b", mar)]
    assert not eligible_mask(df, "both", min_customers=3)[("b", mar)]
    # a 4월 공백(전월 3명)은 either에서 전월 고객 수로 남는다
    assert eligible_mask(df, "either", min_customers=3)[("a", apr)]
    # 패널 첫 달(b 1월)은 전월이 없어 당월 고객 수로 판단
    assert eligible_mask(df, "both", min_customers=5)[("b", MONTHS[0])]


def test_eligible_mask_month_filter():
    df = _panel()
    m = eligible_mask(df, "current", month=MONTHS[5])
    assert set(df.loc[m, "segment_id"]) == {"a"}


def test_observed_to_observed_looks_ahead_within_segment():
    df = _messy(_panel())
    got = observed_to_observed(df, horizon=1)
    obs = df["customer_count"].fillna(0) > 0
    key = df.set_index(["segment_id", "month"])["customer_count"].fillna(0) > 0
    nxt = [bool(key.get((s, m + pd.offsets.MonthBegin(1)), False)) for s, m in zip(df["segment_id"], df["month"])]
    np.testing.assert_array_equal(got.to_numpy(), obs.to_numpy() & np.array(nxt))


def test_activity_frame_and_restrict_to_observed():
    df = _messy(_panel())
    fr = activity_frame(df, MONTHS[3]).set_index("segment_id")
    assert fr.loc["a", "activity"] == EMPTY and fr.loc["a", "prev_customer_count"] == 3
    assert fr.loc["b", "activity"] == ACTIVE and fr.loc["b", "customer_count"] == 2
    assert list(observed_segments(df, MONTHS[3])) == ["b"]
    preds = pd.DataFrame({"segment_id": ["a", "b", "c"], "pred": [1.0, 2.0, 3.0]})
    assert restrict_to_observed(preds, df, MONTHS[3])["segment_id"].tolist() == ["b"]


def test_duplicate_segment_month_is_rejected():
    df = pd.concat([_panel(), _panel().head(1)])
    with pytest.raises(ValueError, match="중복"):
        classify_activity(df)


def test_value_at_offset_aligns_values_by_label_not_position():
    df = _panel()
    values = df["customer_count"].iloc[::-1]  # 같은 라벨, 다른 순서
    got = value_at_offset(df, values, -1)
    expected = value_at_offset(df, df["customer_count"], -1)
    np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())
    # 중복 인덱스에서는 라벨로 맞출 수 없으니 순서가 다르면 멈춘다
    messy = _messy(df)
    with pytest.raises(ValueError, match="인덱스"):
        value_at_offset(messy, messy["customer_count"].iloc[::-1], -1)


@pytest.mark.parametrize("h", [1, 3])
def test_eval_obs_subset_equals_observed_to_observed(make_synth_raw, cfg, h):
    """평가 지표의 obs_ 행(t, t+h 고객 수 > 0)은 적격성 헬퍼의 관측→관측 행과 같다(두 정의가 갈라지지 않게)."""
    from imradar.data.preprocess import aggregate_to_segment_month, build_full_panel
    from imradar.eval.frames import target_frame
    from imradar.eval.metrics import subset_masks
    from imradar.features.kpi import compute_kpis

    panel = compute_kpis(build_full_panel(aggregate_to_segment_month(make_synth_raw(), cfg), cfg).panel, cfg)
    # 첫 관측 뒤 0으로 채운 달과 첫 관측 전 달이 모두 있어야 두 정의의 차이를 잡는다
    assert ((panel["is_observed"] == 0) & (panel["pre_birth"] == 0)).any() and (panel["pre_birth"] == 1).any()
    f = target_frame(panel, "log1p_예금총잔액", h)
    obs = np.asarray(subset_masks(f["y_now_raw"], f["y_true_raw"], f["cc_now"], f["cc_true"])["obs"], dtype=bool)
    got = set(map(tuple, f.loc[obs, ["segment_id", "month"]].to_numpy()))
    want = set(map(tuple, panel.loc[observed_to_observed(panel, h).to_numpy(), ["segment_id", "month"]].to_numpy()))
    assert got == want and len(got)
