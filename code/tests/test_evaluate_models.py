"""evaluate_models.py: 패널 메타의 피처 버전과 모델의 피처 버전이 다르면 멈춘다."""

import importlib.util
import json
import pickle
from pathlib import Path

import pandas as pd
import pytest

from imradar.data.panel_store import BasePanel, panel_meta_path, save_feature_panel
from imradar.data.preprocess import aggregate_to_segment_month, build_full_panel
from imradar.features.version import FEATURE_VERSION, LEGACY_FEATURE_VERSION
from imradar.models.forecast_lgbm import train_lgbm_forecast
from imradar.pipelines.build_panel import build_feature_panel

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_models.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate_models_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def panel_and_model(tmp_path, make_synth_raw, cfg):
    res = build_full_panel(aggregate_to_segment_month(make_synth_raw(n_seg=4), cfg), cfg)
    fp = build_feature_panel(BasePanel(res.panel, res.segment_meta, None), cfg, source="raw")
    panel_path = save_feature_panel(fp.panel_fe, tmp_path / "segment_panel.parquet", meta={})
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    fm = train_lgbm_forecast(fp.panel_fe, kpi_col="log1p_예금총잔액", horizon=1, categorical_cols=cfg.segment_keys)
    (model_dir / "lgbm_예금총잔액_h1.pkl").write_bytes(pickle.dumps(fm))
    return panel_path, model_dir


def _argv(panel_path, model_dir, out_csv):
    return ["--panel_path", str(panel_path), "--model_dir", str(model_dir), "--out_csv", str(out_csv)]


def test_evaluate_models_runs_when_versions_match(panel_and_model, tmp_path):
    panel_path, model_dir = panel_and_model
    out_csv = tmp_path / "eval.csv"
    _load_script().main(_argv(panel_path, model_dir, out_csv))
    df = pd.read_csv(out_csv)
    assert df["kpi"].tolist() == ["예금총잔액"]
    assert df["feature_version"].tolist() == [FEATURE_VERSION]
    # 식별 열 다음에 대표 지표(로그 R²·원화 WAPE·합계비를 모델/지속성/계절 나이브로, 양수→양수 상대오차, 관측 행)
    cols = df.columns.tolist()
    assert cols[:8] == ["model_type", "kpi", "target_col", "horizon", "model_file", "feature_version", "n", "r2"]
    assert cols.index("wape") < cols.index("sum_ratio") < cols.index("sum_ratio_naive") < cols.index("pos_win_rate")
    assert cols.index("pos_medae_log_naive") < cols.index("pos_medae_log_snaive") < cols.index("pos_win_rate")
    # 0↔양수 전이 행이 좌우하는 로그 MSE skill은 대표 지표 뒤로
    assert cols.index("obs_wape_naive") < cols.index("skill") and cols.index("pos_win_rate") < cols.index("mae")
    assert {"r2_naive", "wape_naive", "wape_snaive", "skill", "obs_wape", "smape_pct"} <= set(cols)
    assert not {"mape", "smape", "wmape"} & set(cols)


@pytest.mark.parametrize("panel_version", ["v0-test", None])
def test_evaluate_models_stops_on_feature_version_mismatch(panel_and_model, tmp_path, panel_version):
    panel_path, model_dir = panel_and_model
    meta_path = panel_meta_path(panel_path)
    if panel_version is None:
        # 메타가 없는 패널은 v1로 보므로 현재 버전으로 학습한 모델과 맞지 않는다
        assert FEATURE_VERSION != LEGACY_FEATURE_VERSION
        meta_path.unlink()
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["feature_version"] = panel_version
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    out_csv = tmp_path / "eval.csv"
    with pytest.raises(SystemExit, match="피처 버전"):
        _load_script().main(_argv(panel_path, model_dir, out_csv))
    assert not out_csv.exists()


def test_evaluate_models_stops_when_model_features_are_missing(panel_and_model, tmp_path):
    panel_path, model_dir = panel_and_model
    fm = pickle.loads((model_dir / "lgbm_예금총잔액_h1.pkl").read_bytes())
    pd.read_parquet(panel_path).drop(columns=[fm.feature_cols[-1]]).to_parquet(panel_path, index=False)
    out_csv = tmp_path / "eval.csv"
    with pytest.raises(SystemExit, match="패널에 없습니다"):
        _load_script().main(_argv(panel_path, model_dir, out_csv))
    assert not out_csv.exists()


def test_evaluate_models_reads_eval_folder_of_three_model_sets(panel_and_model, tmp_path):
    """모델 세 벌 폴더(eval·asof·prod)가 있으면 평가용(eval)만 평가한다."""
    panel_path, model_dir = panel_and_model
    for role in ("eval", "prod"):
        (model_dir / role).mkdir()
        (model_dir / role / "lgbm_예금총잔액_h1.pkl").write_bytes((model_dir / "lgbm_예금총잔액_h1.pkl").read_bytes())
    (model_dir / "lgbm_예금총잔액_h1.pkl").unlink()
    out_csv = tmp_path / "eval.csv"
    _load_script().main(_argv(panel_path, model_dir, out_csv))
    df = pd.read_csv(out_csv)
    assert len(df) == 1 and df["model_type"].tolist() == ["lgbm_level_log"]


def test_evaluate_models_adds_baseline_rows_from_selection(panel_and_model, tmp_path):
    """선택표(model_registry.json)에서 기준선으로 고른 KPI × h는 pkl이 없어도 기준선 지표 행으로 넣는다."""
    from imradar.models.selection import fixed_selection

    panel_path, model_dir = panel_and_model
    (model_dir / "eval").mkdir()
    (model_dir / "lgbm_예금총잔액_h1.pkl").rename(model_dir / "eval" / "lgbm_예금총잔액_h1.pkl")
    sel = fixed_selection({("예금총잔액", 1): "lgbm_level_log", ("예금총잔액", 2): "persistence",
                           ("순유입", 1): "seasonal_naive"})
    (model_dir / "model_registry.json").write_text(json.dumps(sel, ensure_ascii=False), encoding="utf-8")
    out_csv = tmp_path / "eval.csv"
    _load_script().main(_argv(panel_path, model_dir, out_csv))
    df = pd.read_csv(out_csv).set_index(["kpi", "horizon"])
    assert sorted(df.index) == [("순유입", 1), ("예금총잔액", 1), ("예금총잔액", 2)]
    assert df.loc[("예금총잔액", 1), "model_type"] == "lgbm_level_log"
    assert not df.index.duplicated().any()
    naive, snaive = df.loc[("예금총잔액", 2)], df.loc[("순유입", 1)]
    assert naive["model_type"] == "naive" and pd.isna(naive["model_file"])
    assert naive["wape"] == pytest.approx(naive["wape_naive"]) and naive["r2"] == pytest.approx(naive["r2_naive"])
    assert snaive["model_type"] == "seasonal_naive" and snaive["target_col"] == "slog1p_순유입"
    assert snaive["wape"] == pytest.approx(snaive["wape_snaive"])


def test_evaluate_models_skips_eval_pickles_the_selection_does_not_use(panel_and_model, tmp_path):
    """선택표가 기준선으로 바꾼 KPI × h의 예전 eval pkl은 평가하지 않는다(같은 KPI × h 행이 둘 생기지 않게).
    선택표와 학습 대상 모드가 다른 pkl은 다른 선택으로 만든 모델이므로 멈춘다."""
    from imradar.models.selection import fixed_selection

    panel_path, model_dir = panel_and_model
    (model_dir / "eval").mkdir()
    pkl = (model_dir / "lgbm_예금총잔액_h1.pkl").read_bytes()
    (model_dir / "lgbm_예금총잔액_h1.pkl").unlink()
    (model_dir / "eval" / "lgbm_예금총잔액_h1.pkl").write_bytes(pkl)
    sel_path = model_dir / "model_registry.json"
    sel_path.write_text(json.dumps(fixed_selection({("예금총잔액", 1): "persistence"}), ensure_ascii=False),
                        encoding="utf-8")
    out_csv = tmp_path / "eval.csv"
    _load_script().main(_argv(panel_path, model_dir, out_csv))
    df = pd.read_csv(out_csv)
    assert df[["kpi", "horizon", "model_type"]].values.tolist() == [["예금총잔액", 1, "naive"]]

    sel_path.write_text(json.dumps(fixed_selection({("예금총잔액", 1): "lgbm_delta_log"}), ensure_ascii=False),
                        encoding="utf-8")
    with pytest.raises(SystemExit, match="학습 대상 모드"):
        _load_script().main(_argv(panel_path, model_dir, out_csv))
