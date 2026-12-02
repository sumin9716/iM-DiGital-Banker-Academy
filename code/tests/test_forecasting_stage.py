"""학습·예측 단계(pipelines.forecasting): 선택표대로 모델 세 벌(eval·asof·prod), 기준선 항목, 다음 달 예측."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imradar.config import RadarConfig
from imradar.models.forecast_lgbm import ForecastModel
from imradar.models.selection import fixed_selection
from imradar.pipelines.forecasting import (
    FORECAST_COLS,
    baseline_entry,
    forecasts_for_month,
    forecasts_wide,
    model_path,
    predict_for_month,
    predict_model,
    predict_next,
    train_models,
)

M = pd.Timestamp
TARGETS = {"예금총잔액": "log1p_예금총잔액", "순유입": "slog1p_순유입"}


class _Shift:
    """현재값(학습 대상 척도)에 상수를 더해 내는 스텁."""

    def __init__(self, delta):
        self.delta = delta

    def predict(self, X):
        return X.iloc[:, 0].to_numpy(dtype="float64") + self.delta


def _fm(col, h, delta):
    return ForecastModel(kpi=col, horizon=h, feature_cols=[col], categorical_cols=[], model=_Shift(delta))


def test_predict_next_returns_inverse_of_model_output_without_post_hoc_scaling(target_panel):
    # 최근 평균의 30% 미만으로 크게 줄어드는 예측(예전에는 '6개월 평균 x 0.8'로 바꾸고 합계를 늘렸다)
    reg = {("예금총잔액", h): {"type": "lgbm", "model": _fm("log1p_예금총잔액", h, -3.0)} for h in (1, 2, 3)}
    reg[("순유입", 1)] = {"type": "lgbm", "model": _fm("slog1p_순유입", 1, 0.5)}
    fc = predict_next(target_panel, reg, TARGETS, RadarConfig(), observed_only=False)
    last = target_panel[target_panel.month == target_panel.month.max()].set_index("segment_id")
    assert list(fc.columns) == FORECAST_COLS
    assert not fc.duplicated(["segment_id", "kpi", "horizon"]).any()
    assert (fc["base_month"] == M("2024-06-01")).all()
    months = (fc["target_month"].dt.year - 2024) * 12 + fc["target_month"].dt.month - 6
    assert (months == fc["horizon"]).all()
    assert set(fc["model_type"]) == {"lgbm_level_log"}
    for h in (1, 2, 3):
        got = fc[(fc.kpi == "예금총잔액") & (fc.horizon == h)].set_index("segment_id")["pred"]
        want = np.expm1(np.maximum(last["log1p_예금총잔액"] - 3.0, 0.0))
        np.testing.assert_allclose(got.loc[want.index], want)
    got = fc[fc.kpi == "순유입"].set_index("segment_id")["pred"]
    y = last["slog1p_순유입"] + 0.5
    np.testing.assert_allclose(got.loc[y.index], np.sign(y) * np.expm1(np.abs(y)))
    assert set(fc.loc[fc.kpi == "순유입", "horizon"]) == {1}


def test_predict_next_keeps_only_segments_observed_in_base_month(target_panel):
    reg = {("예금총잔액", 1): baseline_entry("naive", "예금총잔액", "log1p_예금총잔액", 1),
           ("예금총잔액", 3): baseline_entry("seasonal_naive", "예금총잔액", "log1p_예금총잔액", 3)}
    # 2023-06 기준: s2는 2023-05~07 고객 0(미관측)
    fc = predict_next(target_panel, reg, TARGETS, RadarConfig(), base_month=M("2023-06-01"))
    assert set(fc["segment_id"]) == {"s0", "s1", "s3", "s4", "s5"}
    assert set(fc["model_type"]) == {"naive", "seasonal_naive"}
    s0 = fc[fc.segment_id == "s0"].set_index("horizon")
    assert s0.loc[1, "pred"] == pytest.approx(_val(target_panel, "s0", "2023-06-01", "예금총잔액"))
    assert s0.loc[3, "pred"] == pytest.approx(_val(target_panel, "s0", "2022-09-01", "예금총잔액"))
    assert s0.loc[3, "target_month"] == M("2023-09-01")
    wide = forecasts_wide(fc)
    assert list(wide.columns) == ["segment_id", "pred_month", "예금총잔액"]
    assert len(wide) == 5 * 2 and not wide.duplicated(["segment_id", "pred_month"]).any()
    assert forecasts_wide(fc.iloc[0:0]).columns.tolist() == ["segment_id", "pred_month"]


# --- 기준선 레지스트리 타입과 모델 세 벌 ---

LIGHT = RadarConfig(lgbm_n_estimators=10, lgbm_num_leaves=4, lgbm_min_child_samples=3, lgbm_n_jobs=1,
                    lgbm_tree_checkpoints=(5, 10))


def _val(panel, seg, month, col="log1p_예금총잔액"):
    return panel.loc[(panel.segment_id == seg) & (panel.month == M(month)), col].item()


def test_baseline_entries_predict_persistence_and_last_year(target_panel):
    rows = target_panel[target_panel.month == M("2024-03-01")]
    naive = baseline_entry("naive", "예금총잔액", "log1p_예금총잔액", 1)
    np.testing.assert_array_equal(predict_model(naive, rows), rows["log1p_예금총잔액"].to_numpy())
    sn = baseline_entry("seasonal_naive", "예금총잔액", "log1p_예금총잔액", 2)
    with pytest.raises(ValueError, match="panel"):
        predict_model(sn, rows)
    got = pd.Series(predict_model(sn, rows, panel=target_panel), index=rows.segment_id)
    # t+h-12 = 2023-05. s2는 2023-05~07 고객 0(값 0)이라 그 0을 쓴다
    assert got["s0"] == pytest.approx(_val(target_panel, "s0", "2023-05-01"))
    assert got["s2"] == 0.0
    # 1년 전 값이 없으면(패널 시작 전) 지속성
    early = target_panel[target_panel.month == M("2022-06-01")]
    np.testing.assert_array_equal(predict_model(sn, early, panel=target_panel), early["log1p_예금총잔액"].to_numpy())


def test_predict_for_month_uses_previous_month_or_last_year(target_panel):
    reg = {("예금총잔액", 1): baseline_entry("naive", "예금총잔액", "log1p_예금총잔액", 1)}
    out = predict_for_month(target_panel, reg, "예금총잔액", M("2024-05-01")).set_index("segment_id")
    assert out.loc["s0", "pred_예금총잔액"] == pytest.approx(_val(target_panel, "s0", "2024-04-01", "예금총잔액"))
    assert (out["month"] == M("2024-05-01")).all()
    reg = {("예금총잔액", 1): baseline_entry("seasonal_naive", "예금총잔액", "log1p_예금총잔액", 1)}
    out = predict_for_month(target_panel, reg, "예금총잔액", M("2024-05-01")).set_index("segment_id")
    assert out.loc["s0", "pred_예금총잔액"] == pytest.approx(_val(target_panel, "s0", "2023-05-01", "예금총잔액"))
    assert predict_for_month(target_panel, reg, "순유입", M("2024-05-01")) is None


def test_forecasts_for_month_is_long_and_refuses_in_sample_models(target_panel):
    fm = _fm("log1p_예금총잔액", 1, 0.0)
    fm.label_end = "2024-04"
    reg = {("예금총잔액", 1): {"type": "lgbm", "model": fm},
           ("순유입", 1): baseline_entry("seasonal_naive", "순유입", "slog1p_순유입", 1)}
    out = forecasts_for_month(target_panel, reg, M("2024-05-01"), kpis=list(TARGETS))
    assert list(out.columns) == FORECAST_COLS
    assert (out["base_month"] == M("2024-04-01")).all() and (out["target_month"] == M("2024-05-01")).all()
    assert set(out["horizon"]) == {1} and set(out["model_type"]) == {"lgbm_level_log", "seasonal_naive"}
    dep = out[out.kpi == "예금총잔액"].set_index("segment_id")["pred"]
    assert dep["s0"] == pytest.approx(_val(target_panel, "s0", "2024-04-01", "예금총잔액"))
    nf = out[out.kpi == "순유입"].set_index("segment_id")["pred"]
    assert nf["s0"] == pytest.approx(_val(target_panel, "s0", "2023-05-01", "순유입"))
    # 대상 월의 라벨을 학습한 모델(운영 모델 등)은 표본 외 예측이 아니다
    with pytest.raises(ValueError, match="표본 외"):
        forecasts_for_month(target_panel, reg, M("2024-04-01"), kpis=list(TARGETS))
    with pytest.raises(ValueError, match="표본 외"):
        predict_for_month(target_panel, reg, "예금총잔액", M("2024-04-01"))
    # 학습 범위를 모르는 옛 모델은 검사하지 않는다
    fm.label_end = None
    assert len(predict_for_month(target_panel, reg, "예금총잔액", M("2024-04-01"))) == 6


def _selection(tmp_path):
    reg = fixed_selection({
        ("예금총잔액", 1): "lgbm_delta_raw_l1", ("예금총잔액", 2): "lgbm_level_log", ("예금총잔액", 3): "persistence",
        ("순유입", 1): "seasonal_naive", ("순유입", 2): "lgbm_delta_log", ("순유입", 3): "seasonal_naive",
    })
    path = tmp_path / "sel" / "model_registry.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def trained(target_panel, tmp_path):
    sel = _selection(tmp_path)
    tr = train_models(target_panel, TARGETS, LIGHT, selection=str(sel), save_dir=str(tmp_path / "models"),
                      train_end=M("2023-12-01"), test_start=M("2024-01-01"), test_end=M("2024-06-01"))
    return tr, tmp_path / "models", sel


def test_train_models_builds_eval_asof_prod_from_selection(trained):
    tr, models, _ = trained
    last = M("2024-06-01")
    assert tr.alert_month == last
    # 학습 모델로 선택된 항목만 pkl: eval·prod 3개씩, asof는 h=1 학습 모델(예금)만
    rel = sorted(str(Path(p).relative_to(models)) for p in tr.trained)
    assert rel == sorted([
        "eval/lgbm_예금총잔액_h1.pkl", "eval/lgbm_예금총잔액_h2.pkl", "eval/lgbm_순유입_h2.pkl",
        "prod/lgbm_예금총잔액_h1.pkl", "prod/lgbm_예금총잔액_h2.pkl", "prod/lgbm_순유입_h2.pkl",
        "asof/lgbm_예금총잔액_h1.pkl",
    ])
    assert (models / "model_registry.json").exists()
    ev, asof, prod = tr.eval[("예금총잔액", 1)]["model"], tr.asof[("예금총잔액", 1)]["model"], tr.prod[("예금총잔액", 1)]["model"]
    assert ev.target_mode == asof.target_mode == prod.target_mode == "delta_raw_l1"
    # 평가용: 학습 <= 2023-12(라벨 <= 2024-01). as-of: 경보 대상 월(마지막 달)의 라벨을 보지 않음. 운영: 라벨 있는 모든 행
    assert (ev.train_end, ev.label_end) == ("2023-12", "2024-01")
    assert (asof.train_end, asof.label_end) == ("2024-04", "2024-05")
    assert (prod.train_end, prod.label_end) == ("2024-05", "2024-06")
    h2 = tr.prod[("예금총잔액", 2)]["model"]
    assert (h2.train_end, h2.label_end) == ("2024-04", "2024-06")
    assert tr.eval[("예금총잔액", 2)]["model"].label_end == "2024-01"  # h=2 엠바고
    # 기준선은 pkl 없이 항목만, asof는 h=1만
    assert tr.prod[("예금총잔액", 3)]["type"] == "naive" and tr.prod[("예금총잔액", 3)]["model"] is None
    assert tr.asof[("순유입", 1)]["type"] == "seasonal_naive"
    assert set(tr.asof) == {("예금총잔액", 1), ("순유입", 1)}
    assert set(tr.eval) == set(tr.prod) == {(k, h) for k in TARGETS for h in (1, 2, 3)}
    # 평가 지표: 학습 모델과 기준선 모두, 원점월 2024-01~
    met = tr.metrics.set_index(["kpi", "horizon"])
    assert met.loc[("예금총잔액", 3), "model_type"] == "naive"
    assert met.loc[("예금총잔액", 1), "model_type"] == "lgbm_delta_raw_l1"
    assert met.loc[("예금총잔액", 3), "wape"] == pytest.approx(met.loc[("예금총잔액", 3), "wape_naive"])
    assert met.loc[("순유입", 1), "wape"] == pytest.approx(met.loc[("순유입", 1), "wape_snaive"])


def test_skip_train_reloads_same_models_and_checks_selection(trained, target_panel, tmp_path):
    tr, models, sel = trained
    tr2 = train_models(target_panel, TARGETS, LIGHT, selection=str(models / "model_registry.json"),
                       save_dir=str(tmp_path / "unused"), load_dir=str(models), skip_train=True,
                       train_end=M("2023-12-01"))
    assert len(tr2.loaded) == 7 and tr2.trained == [] and tr2.metrics.empty
    rows = target_panel[target_panel.month == M("2024-06-01")]
    for role in ("eval", "asof", "prod"):
        a, b = getattr(tr, role)[("예금총잔액", 1)], getattr(tr2, role)[("예금총잔액", 1)]
        np.testing.assert_allclose(predict_model(a, rows), predict_model(b, rows))
    # 선택표와 학습 대상 모드가 다른 pkl은 쓰지 않는다
    reg = json.loads(sel.read_text(encoding="utf-8"))
    reg["models"][0]["target_mode"] = "level_log"
    sel.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="학습 대상 모드"):
        train_models(target_panel, TARGETS, LIGHT, selection=str(sel), save_dir=str(tmp_path / "unused"),
                     load_dir=str(models), skip_train=True)
    # 경보 대상 월보다 앞선 패널(as-of 모델이 그 달 라벨을 학습)에는 as-of 모델을 쓰지 않는다
    with pytest.raises(ValueError, match="표본 외"):
        train_models(target_panel, TARGETS, LIGHT, selection=str(models / "model_registry.json"),
                     save_dir=str(tmp_path / "unused"), load_dir=str(models), skip_train=True,
                     alert_month=M("2024-05-01"))


def test_skip_train_requires_selection_and_model_files(target_panel, tmp_path):
    with pytest.raises(FileNotFoundError, match="--model_dir"):
        train_models(target_panel, TARGETS, LIGHT, selection=str(tmp_path / "none.json"),
                     save_dir=str(tmp_path), skip_train=True)
    sel = _selection(tmp_path)
    with pytest.raises(FileNotFoundError, match="모델 파일"):
        train_models(target_panel, TARGETS, LIGHT, selection=str(sel), save_dir=str(tmp_path), skip_train=True)
    assert model_path("m", "prod", "순유입", 2) == str(Path("m") / "prod" / "lgbm_순유입_h2.pkl")
    with pytest.raises(KeyError, match="h=3"):
        partial = fixed_selection({("예금총잔액", 1): "persistence", ("예금총잔액", 2): "persistence"})
        train_models(target_panel, {"예금총잔액": "log1p_예금총잔액"}, LIGHT,
                     selection={(m["kpi"], m["horizon"]): m for m in partial["models"]}, save_dir=str(tmp_path))


def test_eval_models_must_end_before_holdout_window(target_panel, tmp_path):
    """평가용 모델 학습 종료가 평가 시작 원점월 이후면 홀드아웃 지표가 표본 내 값이 되므로 멈춘다."""
    sel = _selection(tmp_path)
    with pytest.raises(ValueError, match="test_start"):
        train_models(target_panel, TARGETS, LIGHT, selection=str(sel), save_dir=str(tmp_path / "models"),
                     train_end=M("2024-01-01"), test_start=M("2024-01-01"))
    assert not (tmp_path / "models").exists()
