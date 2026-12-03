"""06 성과 대시보드: forecast_metrics.csv의 지표 열을 그대로 보여 준다."""

import re

import pandas as pd

from imradar.pipelines.performance_dashboard import generate_performance_summary_html


def _lgbm_table(html: str) -> str:
    return re.search(r"LightGBM 기본 모델.*?</table>", html, re.S).group(0)


def test_lgbm_table_shows_wape_against_persistence(tmp_path):
    metrics = pd.DataFrame([
        {"kpi": "예금총잔액", "horizon": 1, "r2": 0.84, "wape": 0.546, "wape_naive": 0.202, "rmse": 1.2},
    ])
    path = generate_performance_summary_html(str(tmp_path), forecast_metrics=metrics)
    table = _lgbm_table(open(path, encoding="utf-8").read())
    assert "WAPE" in table and "0.546 / 0.202" in table
    # evaluate_forecast는 smape 키를 내지 않으므로 SMAPE 열(빈 값이 0.00으로 보이던 열)이 없다
    assert "SMAPE" not in table


def test_lgbm_table_without_wape_columns_shows_dash(tmp_path):
    metrics = pd.DataFrame([{"kpi": "예금총잔액", "horizon": 1, "r2": 0.84, "rmse": 1.2}])
    path = generate_performance_summary_html(str(tmp_path), forecast_metrics=metrics)
    table = _lgbm_table(open(path, encoding="utf-8").read())
    assert "<td>-</td>" in table and "0.00<" not in table
