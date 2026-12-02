"""모델 후보(LightGBM 학습 대상 모드)를 하네스에 넣어 KPI × horizon 선택표(model_registry.json)를 만든다."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from imradar.config import RadarConfig
from imradar.eval.backtest import run_backtest
from imradar.eval.baselines import Persistence, SeasonalNaive
from imradar.models.selection import (
    CANDIDATE_SPECS,
    DEFAULT_CANDIDATES,
    LgbmCandidate,
    build_model_registry,
    fixed_selection,
    load_model_registry,
    make_candidate,
    rolling_metrics_table,
    write_selection_outputs,
)

LIGHT = RadarConfig(lgbm_n_estimators=10, lgbm_num_leaves=4, lgbm_min_child_samples=3, lgbm_n_jobs=1,
                    lgbm_tree_checkpoints=(5, 10))
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backtest_models.py"


def test_candidate_specs_cover_five_candidates():
    assert DEFAULT_CANDIDATES == ("persistence", "seasonal_naive", "lgbm_level_log", "lgbm_delta_log",
                                  "lgbm_delta_raw_l1")
    assert CANDIDATE_SPECS["persistence"]["type"] == "naive"
    assert isinstance(make_candidate("persistence"), Persistence)
    assert isinstance(make_candidate("seasonal_naive"), SeasonalNaive)
    c = make_candidate("lgbm_delta_raw_l1", LIGHT)
    assert isinstance(c, LgbmCandidate) and c.target_mode == "delta_raw_l1" and c.name == "lgbm_delta_raw_l1"
    with pytest.raises(KeyError):
        make_candidate("ensemble")


def _run(target_panel):
    cands = [make_candidate(n, LIGHT) for n in DEFAULT_CANDIDATES]
    return run_backtest(target_panel, cands, horizons=(1, 2), train_ends=["2023-06", "2023-09", "2023-12"], window=3)


def test_learned_candidates_run_in_harness_and_registry_lists_one_choice(target_panel, tmp_path):
    res = _run(target_panel)
    assert set(res.pooled["model"]) == set(DEFAULT_CANDIDATES)
    fits = res.fits[res.fits.model.str.startswith("lgbm_")]
    assert fits["n_iter"].isin([5, 10]).all()
    # 학습 라벨은 평가 첫 원점월을 넘지 않는다(h>1 엠바고)
    assert (res.fits["train_label_max"] <= res.fits["eval_month_min"]).all()
    paths = write_selection_outputs(res.selection, res.windows, res.pooled, backtest_dir=tmp_path / "bt",
                                    registry_json=tmp_path / "models" / "model_registry.json", config=res.config)
    reg = json.loads(paths["model_registry"].read_text(encoding="utf-8"))
    assert len(reg["models"]) == 2 * 2 and reg["metric"] == "wape" and reg["train_ends"] == ["2023-06", "2023-09", "2023-12"]
    for m in reg["models"]:
        assert set(m["evidence"]) == set(DEFAULT_CANDIDATES)
        assert m["type"] == CANDIDATE_SPECS[m["candidate"]]["type"]
        if m["type"] == "lgbm":
            assert m["pooled_wape"] < m["ref_wape"] and m["best_learned_windows_won"] * 2 > m["n_windows"]
        else:
            assert m["candidate"] == m["ref_model"]
    loaded = load_model_registry(paths["model_registry"])
    assert set(loaded) == {(k, h) for k in ("예금총잔액", "순유입") for h in (1, 2)}
    sel = pd.read_csv(paths["model_selection"])
    assert sel.groupby(["kpi", "horizon"])["chosen"].sum().eq(1).all()
    assert {"registry_type", "target_mode", "pos_win_rate", "sum_ratio"} <= set(sel.columns)
    roll = pd.read_csv(paths["rolling_metrics"])
    assert set(roll["train_end"]) == {"2023-06", "2023-09", "2023-12", "pooled"}


def test_rolling_metrics_table_marks_pooled_rows():
    windows = pd.DataFrame({"subset": ["all"], "model": ["m"], "kpi": ["k"], "horizon": [1],
                            "train_end": [pd.Timestamp("2023-09-01")], "wape": [0.5]})
    pooled = pd.DataFrame({"subset": ["all"], "model": ["m"], "kpi": ["k"], "horizon": [1], "wape": [0.4]})
    t = rolling_metrics_table(windows, pooled)
    assert t["train_end"].tolist() == ["2023-09", "pooled"]


def test_build_model_registry_rejects_missing_choice():
    sel = pd.DataFrame({"kpi": ["k", "k"], "horizon": [1, 1], "model": ["persistence", "lgbm_level_log"],
                        "chosen": [False, False], "pooled_wape": [1.0, 0.9], "ref_model": ["persistence"] * 2,
                        "ref_wape": [1.0, 1.0], "windows_won": [0, 1], "n_windows": [2, 2],
                        "best_learned": [False, True]})
    with pytest.raises(ValueError, match="선택된 후보"):
        build_model_registry(sel, pd.DataFrame(columns=["subset", "model", "kpi", "horizon", "wape"]))


def test_load_model_registry_validates_types(tmp_path):
    path = tmp_path / "model_registry.json"
    with pytest.raises(FileNotFoundError, match="backtest_models.py"):
        load_model_registry(path)
    reg = fixed_selection({("예금총잔액", 1): "persistence", ("카드총사용", 1): "lgbm_delta_log"})
    path.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")
    got = load_model_registry(path)
    assert got[("예금총잔액", 1)]["type"] == "naive"
    assert got[("카드총사용", 1)]["target_mode"] == "delta_log"
    reg["models"][1]["target_mode"] = "level_raw"
    path.write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="target_mode"):
        load_model_registry(path)


def _load_script():
    spec = importlib.util.spec_from_file_location("backtest_models_script_sel", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_backtest_script_writes_model_registry_only_when_asked(target_panel, tmp_path, monkeypatch):
    """선택표는 --registry_json을 줄 때만 쓴다. 일부 KPI·후보만 돈 실행이 운영 선택표(outputs/models)를 덮지 않게."""
    mod = _load_script()
    repo = tmp_path / "repo"
    monkeypatch.setattr(mod, "REPO_ROOT", repo)
    panel_path = tmp_path / "panel.parquet"
    target_panel.to_parquet(panel_path, index=False)
    out = tmp_path / "bt"
    mod.main(["--panel_path", str(panel_path), "--out_dir", str(out), "--train_ends", "202306", "--horizons", "1",
              "--kpis", "예금총잔액", "--candidates", "persistence,seasonal_naive"])
    assert (out / "model_selection.csv").exists()
    assert not list(tmp_path.rglob("model_registry.json"))


def test_backtest_script_compares_learned_candidates(make_synth_raw, cfg, tmp_path):
    from imradar.data.panel_store import BasePanel, save_feature_panel
    from imradar.data.preprocess import aggregate_to_segment_month, build_full_panel
    from imradar.pipelines.build_panel import build_feature_panel

    res = build_full_panel(aggregate_to_segment_month(make_synth_raw(n_seg=4), cfg), cfg)
    fe = build_feature_panel(BasePanel(res.panel, res.segment_meta, None), cfg, source="raw").panel_fe
    panel_path = save_feature_panel(fe, tmp_path / "segment_panel.parquet", meta={})
    out = tmp_path / "bt"
    reg_path = tmp_path / "models" / "model_registry.json"
    _load_script().main([
        "--panel_path", str(panel_path), "--out_dir", str(out), "--train_ends", "202306,202309",
        "--horizons", "1", "--kpis", "예금총잔액", "--candidates", "persistence,seasonal_naive,lgbm_delta_log",
        "--registry_json", str(reg_path), "--n_jobs", "1", "--n_estimators", "10",
    ])
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assert [(m["kpi"], m["horizon"]) for m in reg["models"]] == [("예금총잔액", 1)]
    assert set(reg["models"][0]["evidence"]) == {"persistence", "seasonal_naive", "lgbm_delta_log"}
    fits = pd.read_csv(out / "backtest_fits.csv")
    assert (fits.loc[fits.model == "lgbm_delta_log", "n_iter"] <= 10).all()
    cfg = json.loads((out / "backtest_config.json").read_text(encoding="utf-8"))
    assert cfg["lgbm"] == {"lgbm_n_jobs": 1, "lgbm_n_estimators": 10}
