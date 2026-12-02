"""추천 사후 검증 하네스(eval.reco_backtest): 오라클은 맞히고 무작위는 기저율 근처인지."""

import numpy as np
import pandas as pd
import pytest

from imradar.config import RadarConfig
from imradar.eval.reco_backtest import (
    momentum_preds,
    month_range,
    outcomes,
    persistence_preds,
    run_reco_backtest,
    summary_dict,
    table_to_preds,
)

MONTHS = month_range("2024-01", "2024-04")


def _panel(n=40) -> pd.DataFrame:
    """짝수 세그먼트는 매달 예금 20% 감소, 홀수는 20% 증가(모두 1,000백만원에서 시작)."""
    rows = []
    for i in range(n):
        dep = 1000.0
        for m in MONTHS:
            rows.append({
                "segment_id": f"s{i:02d}", "month": m, "customer_count": 2, "pre_birth": 0, "예금총잔액": dep,
                "대출총잔액": 0.0, "카드총사용": 0.0, "디지털거래금액": 0.0, "순유입": 1.0, "FX총액": 0.0,
                "한도소진율": 0.0, "디지털비중": np.nan, "자동이체비중": np.nan, "업종_중분류": "도매업",
                "사업장_시도": "대구광역시", "법인_고객등급": "일반", "전담고객여부": "N",
            })
            dep *= 0.8 if i % 2 == 0 else 1.2
    return pd.DataFrame(rows)


def _oracle(panel: pd.DataFrame, months) -> pd.DataFrame:
    nxt = panel.assign(month=panel["month"] - pd.DateOffset(months=1))
    nxt = nxt[nxt["month"].isin(months)]
    return pd.DataFrame({"model": "oracle", "segment_id": nxt["segment_id"], "month": nxt["month"],
                         "kpi": "예금총잔액", "y_pred": nxt["예금총잔액"]})


def test_oracle_hits_every_directional_action_and_random_matches_base_rate():
    panel = _panel()
    months = MONTHS[1:3]
    preds = pd.concat([_oracle(panel, MONTHS[:3]), persistence_preds(panel, months)], ignore_index=True)
    res = run_reco_backtest(panel, preds, months, n_random=200, seed=1)
    bt = res.pooled_by_type().set_index(["model", "action_type"])
    for t in ("DEPOSIT_DEFENSE", "DEPOSIT_GROWTH"):
        r = bt.loc[("oracle", t)]
        assert r["n"] == 40 and r["precision"] == 1.0 and r["base_rate"] == 0.5 and r["lift"] == 2.0
        assert r["cond_base_rate"] == 0.5  # 예금 규칙은 모든 세그먼트가 전제를 만족
    # 지속성은 변화율 트리거를 내지 않는다
    assert not {"DEPOSIT_DEFENSE", "DEPOSIT_GROWTH"} & set(bt.loc["persistence"].index)
    topk = res.pooled_topk().set_index(["model", "k"])
    o = topk.loc[("oracle", 10)]
    assert o["hit"] == 1.0 and o["capture"] == pytest.approx(o["oracle_capture"])
    assert o["random_hit"] == pytest.approx(0.5, abs=0.1)
    # 오라클 예측이 앞 달에도 있으면 경보 경로를 계산한다
    paths = res.pooled_paths().set_index(["model", "path"])
    assert paths.loc[("oracle", "예측 하락"), "precision"] == 1.0
    assert paths.loc[("oracle", "예측 하락"), "cond_base_rate"] == 0.5
    assert ("oracle", "경보 하락") in paths.index
    s = summary_dict(res, {"note": "x"})
    assert s["notes"] == {"note": "x"} and s["by_type"] and s["retention_topk"]


def test_conditional_base_rate_removes_precondition_effect():
    # 카드가 0인 세그먼트는 카드 감소 적중이 불가능하므로, 전체 기저율은 낮고 발동 전제(카드 > 0) 기저율은 높다
    panel = _panel()
    even = panel["segment_id"].str[1:].astype(int) % 2 == 0
    panel["카드총사용"] = np.where(even, 100.0 * 0.5 ** panel.groupby("segment_id").cumcount(), 0.0)
    months = MONTHS[1:3]
    nxt = panel.assign(month=panel["month"] - pd.DateOffset(months=1))
    nxt = nxt[nxt["month"].isin(months)]
    oracle = pd.DataFrame({"model": "oracle", "segment_id": nxt["segment_id"], "month": nxt["month"],
                           "kpi": "카드총사용", "y_pred": nxt["카드총사용"]})
    r = run_reco_backtest(panel, oracle, months, n_random=1).pooled_by_type().set_index("action_type").loc["CARD_DROP"]
    assert r["precision"] == 1.0 and r["base_rate"] == 0.5 and r["lift"] == 2.0
    assert r["cond_n"] == 40 and r["cond_base_rate"] == 1.0 and r["cond_lift"] == 1.0


def test_outcomes_hit_rule_and_active_rows():
    panel = _panel(4)
    panel.loc[(panel.segment_id == "s03") & (panel.month == MONTHS[1]), "customer_count"] = 0
    out = outcomes(panel, MONTHS[1], RadarConfig())
    assert "s03" not in out.index  # 당월 고객 0명은 대상이 아님
    assert bool(out.loc["s00", "hit_DEPOSIT_DEFENSE"]) and not bool(out.loc["s01", "hit_DEPOSIT_DEFENSE"])
    assert bool(out.loc["s01", "hit_DEPOSIT_GROWTH"])
    assert out.loc["s00", "outflow"] == pytest.approx(800 * 0.2)


def test_growth_opportunity_hit_follows_net_inflow_not_deposit():
    # 성장 기회는 순유입 증가 예측이 트리거이므로 적중도 다음 달 순유입 증가로 본다
    panel = _panel(4)
    panel.loc[(panel.segment_id == "s00") & (panel.month == MONTHS[2]), "순유입"] = 10.0
    out = outcomes(panel, MONTHS[1], RadarConfig())
    assert bool(out.loc["s00", "hit_GROWTH_OPPORTUNITY"])  # 예금은 감소하지만 순유입은 1 → 10
    assert not bool(out.loc["s01", "hit_GROWTH_OPPORTUNITY"])  # 예금은 증가하지만 순유입은 그대로


def test_prediction_builders():
    panel = _panel(2)
    m = MONTHS[1:2]
    mom = momentum_preds(panel, m, kpis=["예금총잔액"]).set_index("segment_id")["y_pred"]
    assert mom["s00"] == pytest.approx(800 + (800 - 1000))
    per = persistence_preds(panel, m, kpis=["예금총잔액"]).set_index("segment_id")["y_pred"]
    assert per["s01"] == pytest.approx(1200)
    table = pd.DataFrame({
        "model": "lgbm", "kpi": "예금총잔액", "horizon": [1, 1, 2], "segment_id": "s00",
        "month": pd.Timestamp("2024-02-01"), "train_end": pd.to_datetime(["2023-12-01", "2024-01-01", "2024-01-01"]),
        "y_pred": [1.0, 2.0, 3.0],
    })
    p = table_to_preds(table)
    assert len(p) == 1 and p.iloc[0]["y_pred"] == 2.0
