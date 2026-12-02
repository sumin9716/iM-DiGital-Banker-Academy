"""평가 행(target_frame), 기준선 예측기, 롤링 원점 백테스트 하네스."""

import importlib.util
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from imradar.eval.backtest import (
    HARNESS_COLS,
    LABEL_COLS,
    FunctionForecaster,
    RegistryForecaster,
    forecast_table,
    run_backtest,
    select_models,
    split_origin,
)
from imradar.eval.baselines import Persistence, SeasonalNaive
from imradar.eval.frames import Task, default_tasks, feature_columns, target_frame
from imradar.features.version import FEATURE_VERSION, LEGACY_FEATURE_VERSION, FeatureVersionMismatch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backtest_models.py"
M = pd.Timestamp


def _val(panel, seg, month, col="log1p_예금총잔액"):
    return panel.loc[(panel.segment_id == seg) & (panel.month == M(month)), col].item()


def test_target_frame_labels_and_rows(target_panel):
    f = target_frame(target_panel, "log1p_예금총잔액", 2)
    # 세그먼트마다 마지막 2개월은 라벨이 없고, s1의 pre_birth 6개월은 빠진다
    assert len(f) == 5 * 28 + 22
    assert not ((f.segment_id == "s1") & (f.month < M("2022-07-01"))).any()
    row = f[(f.segment_id == "s0") & (f.month == M("2022-03-01"))].iloc[0]
    assert row.label_month == M("2022-05-01")
    assert row.y_true == pytest.approx(_val(target_panel, "s0", "2022-05-01"))
    assert row.y_now == pytest.approx(_val(target_panel, "s0", "2022-03-01"))
    assert row.y_true_raw == pytest.approx(_val(target_panel, "s0", "2022-05-01", "예금총잔액"))
    # s2는 2023-05부터 고객 0
    r = f[(f.segment_id == "s2") & (f.month == M("2023-03-01"))].iloc[0]
    assert r.cc_now > 0 and r.cc_true == 0


def test_target_frame_uses_month_not_row_position(target_panel):
    gap = target_panel.drop(target_panel[(target_panel.segment_id == "s0") & (target_panel.month == M("2022-11-01"))].index)
    f = target_frame(gap, "log1p_예금총잔액", 1)
    s0 = f[f.segment_id == "s0"].set_index("month")
    assert M("2022-10-01") not in s0.index  # 다음 달 행이 없으므로 라벨 없음
    assert s0.loc[M("2022-12-01"), "y_true"] == pytest.approx(_val(target_panel, "s0", "2023-01-01"))


def test_seasonal_naive_uses_last_year_and_falls_back_to_persistence(target_panel):
    f = target_frame(target_panel, "log1p_예금총잔액", 1).set_index(["segment_id", "month"])
    # t+h-12 = 2022-02
    assert f.loc[("s0", M("2023-01-01")), "y_snaive"] == pytest.approx(_val(target_panel, "s0", "2022-02-01"))
    # 패널 시작 전이면 지속성
    assert f.loc[("s0", M("2022-10-01")), "y_snaive"] == f.loc[("s0", M("2022-10-01")), "y_now"]
    # 1년 전 달이 pre_birth(KPI 결측)이면 지속성
    assert np.isnan(_val(target_panel, "s1", "2022-02-01"))
    assert f.loc[("s1", M("2023-01-01")), "y_snaive"] == f.loc[("s1", M("2023-01-01")), "y_now"]
    task = Task("예금총잔액", "log1p_예금총잔액", 1)
    flat = f.reset_index()
    np.testing.assert_array_equal(SeasonalNaive().predict(flat, task), flat["y_snaive"].to_numpy())
    np.testing.assert_array_equal(Persistence().predict(flat, task), flat["y_now"].to_numpy())


def test_default_tasks_only_for_targets_in_panel(target_panel):
    tasks = default_tasks(target_panel, horizons=(1, 3))
    assert [(t.kpi, t.horizon) for t in tasks] == [("예금총잔액", 1), ("예금총잔액", 3), ("순유입", 1), ("순유입", 3)]
    assert tasks[2].inverse(np.array([-np.log1p(5.0)]))[0] == pytest.approx(-5.0)


def test_split_origin_embargoes_labels_after_origin(target_panel):
    f = target_frame(target_panel, "log1p_예금총잔액", 3)
    cut = M("2023-03-01")
    train, test = split_origin(f, cut, window=3)
    assert train.label_month.max() == M("2023-04-01")
    assert train.month.max() == M("2023-01-01")
    assert test.month.min() == M("2023-04-01") and test.month.max() == M("2023-06-01")
    train_no, _ = split_origin(f, cut, window=3, embargo=False)
    assert train_no.month.max() == cut


class _Recorder:
    """학습·예측 입력을 기록하고 지속성을 낸다."""

    name = "recorder"

    def __init__(self):
        self.calls = []

    def fit(self, train, task):
        self._train = train

    def predict(self, frame, task):
        self.calls.append((task, self._train.label_month.max(), frame.month.min(), frame.month.max(), set(frame.columns)))
        return frame["y_now"].to_numpy()


def test_forecast_table_windows_are_disjoint_and_training_precedes_evaluation(target_panel):
    rec = _Recorder()
    cuts = ["2023-03", "2023-06"]
    table = forecast_table(target_panel, [rec], horizons=(1, 2, 3), train_ends=cuts, window=3)
    # 원점월마다 따로 예측한다(KPI 2 × horizon 3 × 학습 종료 2 × 원점월 3)
    assert len(rec.calls) == 2 * 3 * 2 * 3
    first_origin = {}
    for task, label_max, test_min, test_max, cols in rec.calls:
        assert test_min == test_max  # 한 번에 원점월 하나: 뒤 원점월의 y_now(=앞 원점의 라벨)가 보이지 않는다
        first_origin.setdefault((task, label_max), test_min)
        cut = first_origin[(task, label_max)] - pd.offsets.MonthBegin(1)
        assert cut in (M("2023-03-01"), M("2023-06-01"))
        assert label_max <= cut + pd.offsets.MonthBegin(1)  # 라벨 <= 학습 종료 + 1개월
        assert test_max <= cut + pd.offsets.MonthBegin(3)
        assert not (set(LABEL_COLS) & cols)  # 예측 입력에 라벨 열이 없다
    key = ["model", "kpi", "horizon", "segment_id", "month"]
    assert not table.duplicated(key).any()
    by_cut = table.groupby("train_end")["month"].agg(["min", "max"])
    assert by_cut.loc[M("2023-03-01"), "max"] < by_cut.loc[M("2023-06-01"), "min"]
    expected = {"segment_id", "month", "target_month", "horizon", "kpi", "y_now", "y_true", "y_pred"}
    assert expected <= set(table.columns)
    row = table[(table.kpi == "예금총잔액") & (table.horizon == 2)].iloc[0]
    assert row.target_month == row.month + pd.offsets.MonthBegin(2)
    assert row.y_true == pytest.approx(_val(target_panel, row.segment_id, row.target_month, "예금총잔액"))


def test_candidate_cannot_read_later_origin_rows(target_panel):
    """같은 세그먼트의 t+h 원점 행을 찾아 그 y_now를 내는 후보는 미래 값을 볼 수 없어 지속성과 같아야 한다."""

    def peek(train, frame, task):
        nxt = frame[["segment_id", "month", "y_now"]].copy()
        nxt["month"] = nxt["month"] - pd.DateOffset(months=task.horizon)
        got = frame[["segment_id", "month"]].merge(nxt, on=["segment_id", "month"], how="left")["y_now"]
        return got.fillna(frame["y_now"].reset_index(drop=True)).to_numpy()

    table = forecast_table(target_panel, [Persistence(), FunctionForecaster("peek", peek)],
                           horizons=(1,), train_ends=["2023-06"], window=3)
    got = table[table.model == "peek"].reset_index(drop=True)
    want = table[table.model == "persistence"].reset_index(drop=True)
    np.testing.assert_array_equal(got["y_pred_t"], want["y_pred_t"])
    short = FunctionForecaster("short", lambda train, frame, task: frame["y_now"].to_numpy()[:-1])
    with pytest.raises(ValueError, match="short: 예측"):
        forecast_table(target_panel, [short], horizons=(1,), train_ends=["2023-06"], window=3)


def test_backtest_scores_baselines_and_raw_scale_candidates(target_panel):
    raw_persistence = FunctionForecaster(
        "raw_persistence", lambda train, frame, task: frame["y_now_raw"].to_numpy(), output_scale="raw"
    )
    res = run_backtest(
        target_panel, [Persistence(), SeasonalNaive(), raw_persistence],
        horizons=(1, 2), train_ends=["2023-03", "2023-06", "2023-09"], window=3,
    )
    pooled = res.pooled.set_index(["subset", "model", "kpi", "horizon"])
    p = pooled.loc[("all", "persistence", "예금총잔액", 1)]
    assert p["skill"] == 0 and p["win_rate"] == 0
    assert p["wape"] == pytest.approx(p["wape_naive"])
    # 원 척도로 낸 지속성은 변환 척도 지속성과 같은 값으로 재구성된다
    rp = pooled.loc[("all", "raw_persistence", "예금총잔액", 1)]
    assert rp["wape"] == pytest.approx(p["wape"]) and rp["r2"] == pytest.approx(p["r2"])
    sn = pooled.loc[("all", "seasonal_naive", "예금총잔액", 1)]
    assert sn["wape"] != pytest.approx(p["wape"])
    # 부분집합: s3(예금 0)과 s2 공백 달은 pos에서 빠진다
    assert pooled.loc[("pos", "persistence", "예금총잔액", 1), "n"] < p["n"]
    assert pooled.loc[("obs", "persistence", "예금총잔액", 1), "n"] < p["n"]
    assert set(res.windows["train_end"]) == {M("2023-03-01"), M("2023-06-01"), M("2023-09-01")}
    assert (res.fits["train_label_max"] <= res.fits["eval_month_min"]).all()


def test_backtest_selection_adopts_learned_model_only_when_it_beats_baselines(target_panel):
    truth = target_frame(target_panel, "log1p_예금총잔액", 1).set_index(["segment_id", "month"])["y_true"]
    truth_net = target_frame(target_panel, "slog1p_순유입", 1).set_index(["segment_id", "month"])["y_true"]

    def oracle(train, frame, task):
        src = truth if task.kpi == "예금총잔액" else truth_net
        return src.reindex(pd.MultiIndex.from_frame(frame[["segment_id", "month"]])).to_numpy()

    def bad(train, frame, task):
        return frame["y_now"].to_numpy() - 1.0

    res = run_backtest(
        target_panel, [Persistence(), SeasonalNaive(), FunctionForecaster("oracle", oracle), FunctionForecaster("bad", bad)],
        horizons=(1,), train_ends=["2023-03", "2023-06", "2023-09"], window=3,
    )
    sel = res.selection.set_index(["kpi", "horizon", "model"])
    assert sel.loc[("예금총잔액", 1, "oracle"), "chosen"]
    assert sel.loc[("예금총잔액", 1, "oracle"), "windows_won"] == 3
    assert not sel.loc[("예금총잔액", 1, "bad"), "eligible"]
    chosen = res.chosen().set_index(["kpi", "horizon"])["model"]
    assert chosen.loc[("순유입", 1)] == "oracle"
    # 완벽 예측: skill 1, WAPE 0, 합계비 1, SMAPE 0(0/0 행 포함)
    o = res.pooled.set_index(["subset", "model", "kpi", "horizon"]).loc[("all", "oracle", "예금총잔액", 1)]
    assert o["skill"] == 1.0 and o["wape"] == 0.0 and o["smape_pct"] == 0.0
    assert o["sum_ratio"] == pytest.approx(1.0) and o["zero_frac"] > 0


def test_feature_columns_exclude_harness_target_and_ids(target_panel, cfg):
    f = target_frame(target_panel, "log1p_예금총잔액", 1)
    cols = feature_columns(f, "log1p_예금총잔액", cfg.segment_keys)
    assert not set(HARNESS_COLS) & set(cols)
    assert not {"log1p_예금총잔액", "month", "segment_id"} & set(cols)
    assert set(cfg.segment_keys) <= set(cols) and "log1p_예금총잔액__lag1" in cols


def test_feature_columns_match_training_feature_rule(target_panel):
    """하네스 피처 규칙은 train_lgbm_forecast와 같다: 기준년월·발표 시차 외부지표의 같은 달 값은 빼고
    그 lag와 is_observed는 남긴다."""
    from imradar.config import RadarConfig
    from imradar.models.forecast_lgbm import train_lgbm_forecast

    cfg = RadarConfig(lgbm_n_estimators=5)
    late = cfg.macro_late_cols[0]
    months = target_panel["month"]
    panel = target_panel.assign(**{
        cfg.month_col: (months.dt.year * 100 + months.dt.month).astype("float64"),
        "is_observed": (target_panel["customer_count"] > 0).astype("int8"),
        late: months.dt.month.astype("float64"),
        f"{late}__lag1": months.dt.month.astype("float64") - 1,
    })
    fm = train_lgbm_forecast(panel, "log1p_예금총잔액", horizon=1, categorical_cols=cfg.segment_keys, cfg=cfg,
                             select_trees=False)
    cols = feature_columns(target_frame(panel, "log1p_예금총잔액", 1), "log1p_예금총잔액", cfg.segment_keys)
    assert set(cols) == set(fm.feature_cols)
    assert not {cfg.month_col, late} & set(cols)
    assert {f"{late}__lag1", "is_observed"} <= set(cols)


def test_learned_model_plugs_into_harness(target_panel, cfg):
    """학습 모델 후보 예: 로그 변화량(y_true - y_now)을 LightGBM으로 학습하고 y_now에 더해 되돌린다."""

    def log_change(train, frame, task):
        cols = feature_columns(train, task.target_col, cfg.segment_keys)
        X = train[cols].copy()
        Xt = frame[cols].copy()
        for c in cfg.segment_keys:
            X[c] = X[c].astype("category")
            Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)
        m = lgb.LGBMRegressor(n_estimators=10, num_leaves=4, min_child_samples=3, n_jobs=1, verbose=-1)
        m.fit(X, train["y_true"] - train["y_now"])
        return frame["y_now"].to_numpy() + m.predict(Xt)

    res = run_backtest(target_panel, [Persistence(), SeasonalNaive(), FunctionForecaster("lgbm_log_change", log_change)],
                       horizons=(1,), train_ends=["2023-06", "2023-09"], window=3)
    assert set(res.pooled["model"]) == {"persistence", "seasonal_naive", "lgbm_log_change"}
    row = res.pooled.set_index(["subset", "model", "kpi", "horizon"]).loc[("all", "lgbm_log_change", "예금총잔액", 1)]
    assert np.isfinite(row["wape"]) and row["n"] == 6 * 6
    assert sorted(res.chosen()["kpi"]) == sorted(["예금총잔액", "순유입"])


class _ColumnModel:
    """첫 피처 열 값을 그대로 예측으로 내는 스텁."""

    def predict(self, X):
        return X.iloc[:, 0].to_numpy(dtype="float64")


def test_registry_forecaster_uses_trained_models_and_blocks_in_sample_windows(target_panel):
    from imradar.models.forecast_lgbm import ForecastModel

    def fm(col, h):
        return ForecastModel(kpi=col, horizon=h, feature_cols=[col], categorical_cols=[], model=_ColumnModel(),
                             feature_version=FEATURE_VERSION)

    registry = {
        ("예금총잔액", 1): {"type": "lgbm", "model": fm("log1p_예금총잔액", 1)},
        ("예금총잔액", 2): fm("log1p_예금총잔액", 2),
    }
    tasks = [Task("예금총잔액", "log1p_예금총잔액", 1), Task("예금총잔액", "log1p_예금총잔액", 2)]
    reg = RegistryForecaster("committed", registry, trained_through="2023-03")
    table = forecast_table(target_panel, [Persistence(), reg], tasks=tasks[:1], train_ends=["2023-03", "2023-06"])
    got = table[table.model == "committed"].reset_index(drop=True)
    want = table[table.model == "persistence"].reset_index(drop=True)
    np.testing.assert_allclose(got["y_pred_t"], want["y_pred_t"])
    # h=2 모델은 2023-03까지 학습했으므로 라벨이 2023-05까지: 2023-04 원점 평가는 표본 내
    with pytest.raises(ValueError, match="표본 내"):
        forecast_table(target_panel, [reg], tasks=tasks[1:], train_ends=["2023-03"])
    assert len(forecast_table(target_panel, [reg], tasks=tasks[1:], train_ends=["2023-04"]))
    with pytest.raises(KeyError):
        forecast_table(target_panel, [reg], tasks=[Task("순유입", "slog1p_순유입", 1)], train_ends=["2023-06"])


def test_registry_forecaster_accepts_baseline_entries(target_panel):
    """선택표의 기준선 항목(pkl 없음)은 평가 행의 지속성·계절 나이브 값을 낸다."""
    from imradar.pipelines.forecasting import baseline_entry

    tasks = [Task("예금총잔액", "log1p_예금총잔액", 1), Task("순유입", "slog1p_순유입", 1)]
    reg = RegistryForecaster("base", {
        ("예금총잔액", 1): baseline_entry("naive", "예금총잔액", "log1p_예금총잔액", 1),
        ("순유입", 1): baseline_entry("seasonal_naive", "순유입", "slog1p_순유입", 1),
    }, trained_through="2023-06")
    table = forecast_table(target_panel, [Persistence(), SeasonalNaive(), reg], tasks=tasks, train_ends=["2023-06"])
    t = table.set_index(["model", "kpi", "segment_id", "month"]).sort_index()["y_pred_t"]
    np.testing.assert_allclose(t.loc["base", "예금총잔액"], t.loc["persistence", "예금총잔액"])
    np.testing.assert_allclose(t.loc["base", "순유입"], t.loc["seasonal_naive", "순유입"])


def test_registry_forecaster_checks_feature_version_and_columns(target_panel):
    """다른 피처 정의로 학습한 모델(예: v1 커밋 pkl을 v2 패널에)은 같은 열 이름이어도 값 정의가 달라 멈춘다."""
    from imradar.models.forecast_lgbm import ForecastModel

    task = [Task("예금총잔액", "log1p_예금총잔액", 1)]
    old = ForecastModel(kpi="log1p_예금총잔액", horizon=1, feature_cols=["log1p_예금총잔액"], categorical_cols=[],
                        model=_ColumnModel())
    assert old.feature_version == LEGACY_FEATURE_VERSION != FEATURE_VERSION
    with pytest.raises(FeatureVersionMismatch, match="피처 버전"):
        RegistryForecaster("old", {("예금총잔액", 1): old})
    # 패널이 같은 옛 버전이라고 밝히면 쓴다(커밋 패널·pkl 재현)
    reg = RegistryForecaster("old", {("예금총잔액", 1): {"type": "lgbm", "model": old}},
                             panel_version=LEGACY_FEATURE_VERSION)
    assert len(forecast_table(target_panel, [reg], tasks=task, train_ends=["2023-06"]))
    # 모델 피처 열이 평가 행에 없으면 KeyError 대신 열 이름을 알려 주고 멈춘다
    missing = ForecastModel(kpi="log1p_예금총잔액", horizon=1, feature_cols=["없는열"], categorical_cols=[],
                            model=_ColumnModel(), feature_version=FEATURE_VERSION)
    with pytest.raises(FeatureVersionMismatch, match="없는열"):
        forecast_table(target_panel, [RegistryForecaster("m", {("예금총잔액", 1): missing})], tasks=task,
                       train_ends=["2023-06"])


def _metric_rows(model_wapes, base_wapes):
    rows = []
    for i, (m, b) in enumerate(zip(model_wapes, base_wapes)):
        rows.append({"subset": "all", "model": "m", "kpi": "예금총잔액", "horizon": 1, "train_end": i, "wape": m})
        rows.append({"subset": "all", "model": "persistence", "kpi": "예금총잔액", "horizon": 1, "train_end": i, "wape": b})
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("model_wapes", "pooled_m", "adopted"),
    [
        ([0.5, 1.2, 1.1, 1.05], 0.9, False),  # 통합은 낮지만 4창 중 1창만 이김
        ([0.5, 0.9, 0.9, 1.05], 0.9, True),
        ([0.5, 0.9, 0.9, 1.05], 1.1, False),  # 창 과반은 이겼지만 통합이 높음
    ],
)
def test_select_models_needs_lower_pooled_and_majority_of_windows(model_wapes, pooled_m, adopted):
    windows = _metric_rows(model_wapes, [1.0, 1.0, 1.0, 1.0])
    pooled = pd.DataFrame([
        {"subset": "all", "model": "m", "kpi": "예금총잔액", "horizon": 1, "wape": pooled_m},
        {"subset": "all", "model": "persistence", "kpi": "예금총잔액", "horizon": 1, "wape": 1.0},
    ])
    sel = select_models(windows, pooled).set_index("model")
    assert sel.loc["m", "eligible"] == adopted
    assert sel.loc["m", "chosen"] == adopted
    assert sel.loc["persistence", "chosen"] != adopted


def test_select_models_only_considers_best_pooled_learned_model():
    """통합 WAPE가 가장 낮은 학습 모델이 창 과반을 못 이기면 둘째 학습 모델로 내려가지 않고 기준선을 쓴다."""
    rows = []
    wapes = {"a": [0.5, 1.1, 1.1, 1.1], "b": [0.9, 0.9, 0.9, 1.1], "persistence": [1.0] * 4}
    for model, ws in wapes.items():
        for i, v in enumerate(ws):
            rows.append({"subset": "all", "model": model, "kpi": "예금총잔액", "horizon": 1, "train_end": i, "wape": v})
    pooled = pd.DataFrame([
        {"subset": "all", "model": m, "kpi": "예금총잔액", "horizon": 1, "wape": v}
        for m, v in {"a": 0.85, "b": 0.95, "persistence": 1.0}.items()
    ])
    sel = select_models(pd.DataFrame(rows), pooled).set_index("model")
    assert sel.loc["a", "best_learned"] and not sel.loc["b", "best_learned"]
    assert not sel.loc["a", "eligible"] and not sel.loc["b", "eligible"]  # b는 3/4 창을 이겼지만 심사 대상이 아니다
    assert sel.loc["persistence", "chosen"] and sel["chosen"].sum() == 1


def _load_script():
    spec = importlib.util.spec_from_file_location("backtest_models_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_backtest_script_writes_tables(target_panel, tmp_path):
    panel_path = tmp_path / "panel.parquet"
    target_panel.to_parquet(panel_path, index=False)
    out = tmp_path / "bt"
    argv = ["--panel_path", str(panel_path), "--out_dir", str(out), "--train_ends", "202303,202306",
            "--horizons", "1,2", "--save_predictions", "--candidates", "persistence,seasonal_naive",
            "--registry_json", str(tmp_path / "models" / "model_registry.json")]
    _load_script().main(argv)
    for name in ("backtest_windows.csv", "backtest_pooled.csv", "backtest_selection.csv", "backtest_fits.csv",
                 "backtest_predictions.parquet", "backtest_config.json", "backtest_summary.json",
                 "model_selection.csv", "rolling_metrics.csv"):
        assert (out / name).exists(), name
    reg = json.loads((tmp_path / "models" / "model_registry.json").read_text(encoding="utf-8"))
    assert {(m["kpi"], m["horizon"]) for m in reg["models"]} == {(k, h) for k in ("예금총잔액", "순유입") for h in (1, 2)}
    assert {m["type"] for m in reg["models"]} <= {"naive", "seasonal_naive"}
    sel = pd.read_csv(out / "backtest_selection.csv")
    assert sel.groupby(["kpi", "horizon"])["chosen"].sum().eq(1).all()
    # CSV는 저장소에서 무시되므로 커밋할 요약은 JSON(NaN은 null)
    summary = json.loads((out / "backtest_summary.json").read_text(encoding="utf-8"))
    assert summary["config"]["train_ends"] == ["2023-03", "2023-06"]
    assert {r["subset"] for r in summary["pooled"]} == {"all", "obs", "pos"}
    assert {r["train_end"] for r in summary["windows"]} == {"2023-03", "2023-06"}
    chosen = [(r["kpi"], r["horizon"]) for r in summary["selection"] if r["chosen"]]
    assert sorted(chosen) == sorted(set(chosen)) and len(chosen) == 2 * 2
    assert {"wape", "wape_naive", "skill", "sum_ratio", "medae_log", "win_rate"} <= set(summary["pooled"][0])
    with pytest.raises(SystemExit, match="후보"):
        _load_script().main(argv + ["--candidates", "persistence,nope"])


def test_backtest_script_records_repo_relative_panel_path():
    """커밋할 요약 JSON에 로컬 절대 경로를 남기지 않는다."""
    mod = _load_script()
    assert mod._display_path(mod.REPO_ROOT / "outputs" / "segment_panel.parquet") == "outputs/segment_panel.parquet"
    outside = Path("/elsewhere/panel.parquet")
    assert mod._display_path(outside) == str(outside)


class _ProbeForecaster:
    """predict에 들어온 평가 행을 모아 두는 학습 후보 스텁(지속성 예측)."""

    name = "probe"
    frames: list = []

    def fit(self, train, task):
        return self

    def predict(self, frame, task):
        _ProbeForecaster.frames.append(frame)
        return frame["y_now"].to_numpy()


@pytest.mark.parametrize("current_meta", [False, True])
def test_backtest_script_gives_learned_candidates_current_feature_definitions(
    tmp_path, make_synth_raw, cfg, monkeypatch, current_meta
):
    """학습 후보는 현재 FEATURE_VERSION 피처를 받는다. 옛 버전(메타 없음 = v1) 패널은 기초 열에서 피처를 다시 만든다."""
    from imradar.data.panel_store import BasePanel, panel_meta_path, save_feature_panel
    from imradar.data.preprocess import aggregate_to_segment_month, build_full_panel
    from imradar.pipelines.build_panel import build_feature_panel

    res = build_full_panel(aggregate_to_segment_month(make_synth_raw(n_seg=4), cfg), cfg)
    fe = build_feature_panel(BasePanel(res.panel, res.segment_meta, None), cfg, source="raw").panel_fe
    col = "log1p_예금총잔액__mom"
    stale = fe.drop(columns=["is_observed"]).assign(**{col: 999.0})
    panel_path = save_feature_panel(stale if not current_meta else fe.assign(**{col: 999.0}),
                                    tmp_path / "segment_panel.parquet", meta={})
    if not current_meta:
        panel_meta_path(panel_path).unlink()

    mod = _load_script()
    monkeypatch.setitem(mod.CANDIDATES, "probe", _ProbeForecaster)
    _ProbeForecaster.frames = []
    mod.main(["--panel_path", str(panel_path), "--out_dir", str(tmp_path / "bt"), "--train_ends", "202403",
              "--horizons", "1", "--kpis", "예금총잔액", "--candidates", "persistence,probe"])
    seen = pd.concat(_ProbeForecaster.frames)
    assert len(seen) and "is_observed" in seen.columns
    if current_meta:
        # 메타가 현재 버전이면 저장된 피처를 그대로 쓴다
        assert (seen[col] == 999.0).all()
    else:
        want = fe.set_index(["segment_id", "month"]).loc[pd.MultiIndex.from_frame(seen[["segment_id", "month"]]), col]
        np.testing.assert_allclose(seen[col].to_numpy(), want.to_numpy())
