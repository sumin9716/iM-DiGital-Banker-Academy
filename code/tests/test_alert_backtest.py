"""경보 백테스트: 사후 라벨 두 가지와 정밀도·재현율·기준 비교."""

import numpy as np
import pandas as pd
import pytest

from imradar.eval.alert_backtest import compare_bases, evaluate_alerts, mom_alerts, run_alert_backtest, shift_labels
from imradar.models.residual_alerts import score_alerts

MONTHS = pd.date_range("2024-01-01", periods=8, freq="MS")
M = MONTHS[4]  # 2024-05: 이 달의 경보를 평가(이후 3개월 존재)


def _panel():
    series = {
        "persist": [1000] * 4 + [500] * 4,           # 지속 하락
        "rebound": [1000] * 4 + [500] + [1000] * 3,  # 한 달 뒤 반등
        "flat": [1000] * 8,                          # 무변동
        "slide": [1000, 900, 800, 700, 600, 500, 450, 400],  # 당월 이동은 작지만 서서히 감소
    }
    rows = []
    for seg, vals in series.items():
        for m, v in zip(MONTHS, vals):
            rows.append({"segment_id": seg, "month": m, "예금총잔액": float(v), "customer_count": 3, "pre_birth": 0})
    return pd.DataFrame(rows)


def _table(panel, pred):
    cur = panel[panel["month"] == M].set_index("segment_id")
    prev = panel[panel["month"] == MONTHS[3]].set_index("segment_id")
    return pd.DataFrame({
        "segment_id": cur.index, "month": M, "kpi": "예금총잔액",
        "y_prev": prev.loc[cur.index, "예금총잔액"].to_numpy(), "y_true": cur["예금총잔액"].to_numpy(),
        "y_pred": [pred[s] for s in cur.index], "customer_count": 3, "prev_customer_count": 3, "model": "m",
    })


def test_shift_labels_persistent_and_forward():
    lab = shift_labels(_panel(), ["예금총잔액"], months=[M]).set_index("segment_id")
    assert lab.loc["persist", "label_persistent"] == "DROP" and lab.loc["persist", "label_forward"] == "DROP"
    assert lab.loc["rebound", "label_persistent"] == "" and lab.loc["rebound", "label_forward"] == ""
    assert lab.loc["flat", "label_persistent"] == "" and lab.loc["flat", "label_forward"] == ""
    # 당월 이동(700→600, -14%)이 작아 이동 지속성은 아니지만 직전 3개월 평균 800 → 이후 450은 전향 하락
    assert lab.loc["slide", "label_persistent"] == "" and lab.loc["slide", "label_forward"] == "DROP"
    # 이후 3개월이 없는 달은 라벨 결측
    late = shift_labels(_panel(), ["예금총잔액"], months=[MONTHS[-1]])
    assert late["label_persistent"].isna().all() and late["label_forward"].isna().all()


def test_label_floor_matches_alert_floor():
    p = _panel()
    p["예금총잔액"] = p["예금총잔액"] / 20  # 이동 금액 25백만원 < 하한 100
    lab = shift_labels(p, ["예금총잔액"], months=[M]).set_index("segment_id")
    assert lab.loc["persist", "label_persistent"] == ""


def test_evaluate_alerts_precision_recall_and_top():
    p = _panel()
    labels = shift_labels(p, ["예금총잔액"], months=[M])
    # 지속성 예측: 전월값. persist·rebound가 DROP, flat·slide는 정상
    t = _table(p, {"persist": 1000.0, "rebound": 1000.0, "flat": 1000.0, "slide": 700.0})
    alerts = score_alerts(t)
    res = evaluate_alerts(alerts, labels, top_n=1, label="persistent")
    s = res["summary"].iloc[0]
    assert s["n_rows"] == 4 and s["n_alerts"] == 2 and s["alert_rate"] == pytest.approx(0.5)
    assert s["precision"] == pytest.approx(0.5) and s["recall"] == pytest.approx(1.0)
    fwd = evaluate_alerts(alerts, labels, label="forward")["summary"].iloc[0]
    assert fwd["n_events"] == 2 and fwd["recall"] == pytest.approx(0.5)
    sev = res["severity"].set_index(["alert_type", "severity"])
    assert sev["n"].sum() == 2


def test_compare_bases_splits_model_and_mom_alerts():
    p = _panel()
    labels = shift_labels(p, ["예금총잔액"], months=[M])
    # 모델은 slide가 계속 오른다고 예측(→ DROP), persist는 이미 하락을 예측(→ 정상)
    t = _table(p, {"persist": 500.0, "rebound": 1000.0, "flat": 1000.0, "slide": 900.0})
    model = score_alerts(t)
    mom = mom_alerts(t)
    cmp = compare_bases(model, mom, labels, label="forward").set_index("basis")
    assert cmp.loc["both", "n"] == 1          # rebound
    assert cmp.loc["model_only", "n"] == 1    # slide
    assert cmp.loc["mom_only", "n"] == 1      # persist
    assert cmp.loc["model_only", "precision"] == pytest.approx(1.0)
    assert cmp.loc["mom_only", "precision"] == pytest.approx(1.0)
    assert cmp.loc["both", "precision"] == pytest.approx(0.0)


def test_run_alert_backtest_reports_model_and_mom():
    p = _panel()
    labels = shift_labels(p, ["예금총잔액"], months=[M])
    t = _table(p, {"persist": 500.0, "rebound": 1000.0, "flat": 1000.0, "slide": 900.0})
    res = run_alert_backtest({"m": t}, labels, top_n=5)
    assert set(res["summary"]["model"]) == {"m", "mom"}
    assert set(res["summary"]["label"]) == {"persistent", "forward"}
    assert set(res["basis"]["basis"]) == {"both", "model_only", "mom_only", "opposite"}
    assert np.isfinite(res["summary"]["precision"]).all()


def test_backtest_alerts_script_writes_summary(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    from imradar.features.kpi import TARGET_COLS

    rng = np.random.default_rng(0)
    months = pd.date_range("2023-01-01", "2024-12-01", freq="MS")
    rows = []
    for i in range(12):
        level = float(rng.uniform(200, 3000))
        for m in months:
            level *= float(rng.choice([1.0, 1.0, 0.6, 1.5]))
            cc = 0 if (i == 0 and m >= pd.Timestamp("2024-05-01")) else 3
            r = {"segment_id": f"s{i}", "month": m, "pre_birth": 0, "customer_count": cc}
            for k in ("예금총잔액", "대출총잔액", "카드총사용", "디지털거래금액"):
                r[k] = level if cc else 0.0
                r[TARGET_COLS[k]] = np.log1p(r[k])
            rows.append(r)
    panel_path = tmp_path / "panel.parquet"
    pd.DataFrame(rows).to_parquet(panel_path)
    script = Path(__file__).resolve().parents[1] / "scripts" / "backtest_alerts.py"
    spec = importlib.util.spec_from_file_location("backtest_alerts_script", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "out"
    mod.main(["--panel_path", str(panel_path), "--out_dir", str(out), "--top_n", "5"])
    summary = json.loads((out / "alert_backtest_summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["alert_months"] == ["2024-02", "2024-09"]
    assert {r["model"] for r in summary["summary"]} == {"persistence", "mom"}
    assert {r["basis"] for r in summary["basis"]} == {"both", "model_only", "mom_only", "opposite"}
    assert any("기계적" in n for n in summary["notes"])
    assert summary["empty"][0]["n_empty"] >= 1
    assert (out / "alert_backtest.md").exists()
