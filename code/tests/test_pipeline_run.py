"""run_mvp 전체 흐름(합성 원천): 원천 모드와 패널 모드의 동등성, 실행 기록, 모델 로드 규칙."""

import importlib.util
import json
import pickle
import shutil
from pathlib import Path

import pandas as pd
import pytest

import imradar.pipelines.render as render
from imradar.features.version import FEATURE_VERSION, FeatureVersionMismatch
from imradar.models.selection import fixed_selection
from imradar.pipelines.manifest import MANIFEST_NAME, StepFailed
from imradar.pipelines.mvp import MvpOptions, run_mvp

pytestmark = pytest.mark.slow

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_mvp.py"
COMPARED_CSVS = [
    "forecasts/segment_forecasts_next.csv",
    "watchlist_alerts.csv",
    "watchlist_drivers.csv",
    "actions_top.csv",
    "actions_enhanced.csv",
]


def _manifest(out_dir) -> dict:
    return json.loads((Path(out_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))


# 모든 타입이 섞인 선택표: 학습 모델 6항목(eval·prod 12개 + h=1 as-of 4개 = pkl 16개), 나머지는 기준선
SELECTION = {
    **{("예금총잔액", h): "persistence" for h in (1, 2)}, ("예금총잔액", 3): "seasonal_naive",
    **{("대출총잔액", h): "persistence" for h in (1, 2, 3)},
    ("카드총사용", 1): "lgbm_delta_log", ("카드총사용", 2): "lgbm_level_log", ("카드총사용", 3): "seasonal_naive",
    ("디지털거래금액", 1): "lgbm_delta_raw_l1", **{("디지털거래금액", h): "seasonal_naive" for h in (2, 3)},
    ("순유입", 1): "lgbm_delta_raw_l1", **{("순유입", h): "seasonal_naive" for h in (2, 3)},
    ("FX총액", 1): "lgbm_level_log", ("FX총액", 2): "persistence", ("FX총액", 3): "lgbm_delta_log",
}
N_TRAINED = 16


def _raw_run(tmp_path_factory, name, external: bool, make_raw, write_daily):
    base = tmp_path_factory.mktemp(name)
    raw_csv = base / "raw.csv"
    make_raw().to_csv(raw_csv, index=False, encoding="cp949")
    ext_dir = None
    if external:
        ext_dir = base / "ext"
        ext_dir.mkdir()
        write_daily(ext_dir)
    sel = base / "model_registry.json"
    sel.write_text(json.dumps(fixed_selection(SELECTION), ensure_ascii=False), encoding="utf-8")
    out_dir = base / "out"
    res = run_mvp(MvpOptions(raw_csv=str(raw_csv), external_dir=str(ext_dir) if ext_dir else None, out_dir=str(out_dir),
                             model_selection=str(sel)))
    return out_dir, res


@pytest.fixture(scope="module")
def raw_ext_run(tmp_path_factory, make_synth_raw, write_usd_krw_daily):
    return _raw_run(tmp_path_factory, "raw_ext", True, make_synth_raw, write_usd_krw_daily)


@pytest.fixture(scope="module")
def raw_plain_run(tmp_path_factory, make_synth_raw, write_usd_krw_daily):
    return _raw_run(tmp_path_factory, "raw_plain", False, make_synth_raw, write_usd_krw_daily)


def _panel_opts(raw_out, out_dir, **kw) -> MvpOptions:
    return MvpOptions(
        panel_path=str(Path(raw_out) / "segment_panel.parquet"),
        skip_train=True,
        model_dir=str(Path(raw_out) / "models"),
        out_dir=str(out_dir),
        **kw,
    )


def test_raw_run_writes_manifest_and_panel_meta(raw_ext_run):
    out_dir, res = raw_ext_run
    m = _manifest(out_dir)
    assert m["status"] == "ok"
    assert m["input"]["mode"] == "raw" and len(m["input"]["sha256"]) == 64
    assert m["panel"]["feature_version"] == FEATURE_VERSION and m["panel"]["saved"]
    outputs = set(m["outputs"])
    assert {"segment_panel.parquet", "watchlist_alerts.csv", "fx_segment_scores.csv",
            "dashboard/00_executive_summary.html", "dashboard/05_fx_radar.html"} <= outputs
    assert len(m["models"]["trained"]) == N_TRAINED and m["models"]["loaded"] == []
    assert {p.split("/")[1] for p in m["models"]["trained"]} == {"eval", "asof", "prod"}
    assert "models/model_registry.json" in outputs
    assert m["models"]["types"]["예금총잔액_h1"] == "naive" and m["models"]["types"]["카드총사용_h1"] == "lgbm_delta_log"
    assert m["models"]["alert_month"] == res.month.strftime("%Y-%m")
    # 다음 달 예측: 긴 형식, 당월 관측 세그먼트만, horizon은 열
    fc = pd.read_csv(Path(out_dir) / "forecasts" / "segment_forecasts_next.csv")
    assert fc.columns.tolist() == ["segment_id", "base_month", "target_month", "horizon", "kpi", "pred", "model_type"]
    panel = res.features.panel_fe
    observed = set(panel.loc[(panel.month == res.month) & (panel.is_observed == 1), "segment_id"])
    assert set(fc["segment_id"]) == observed
    assert not fc.duplicated(["segment_id", "kpi", "horizon"]).any()
    types = fc.drop_duplicates(["kpi", "horizon"]).set_index(["kpi", "horizon"])["model_type"]
    assert types[("예금총잔액", 1)] == "naive" and types[("디지털거래금액", 1)] == "lgbm_delta_raw_l1"
    assert m["stale_outputs"] == []
    assert res.fx is not None and res.fx.regime.source == "external"
    assert (Path(out_dir) / "segment_panel.meta.json").exists()
    # 워치리스트 행마다 (segment_id, kpi) 설명이 붙는다
    if not res.watchlist.empty:
        assert res.watchlist["driver_summary"].notna().all()
        keys = res.drivers[["segment_id", "kpi"]].apply(tuple, axis=1)
        assert list(keys) == list(res.watchlist[["segment_id", "kpi"]].apply(tuple, axis=1))


def test_panel_mode_reproduces_raw_mode_outputs(raw_ext_run, tmp_path):
    raw_out, raw_res = raw_ext_run
    res = run_mvp(_panel_opts(raw_out, tmp_path))

    pd.testing.assert_frame_equal(res.features.panel_fe, raw_res.features.panel_fe, check_exact=True)
    for rel in COMPARED_CSVS:
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / rel), pd.read_csv(raw_out / rel), check_exact=True)

    m = _manifest(tmp_path)
    assert m["status"] == "ok" and m["input"]["mode"] == "panel"
    assert len(m["models"]["loaded"]) == N_TRAINED and m["models"]["trained"] == []
    # 외부 일별 파일이 없으면 패널 월별 환율로 FX 레이더를 만든다
    assert res.fx is not None and res.fx.regime.source == "panel"
    assert res.fx.regime.fx_monthly["month"].max() == res.month
    assert "dashboard/05_fx_radar.html" in m["outputs"]


def test_panel_mode_does_not_overwrite_input_panel(raw_plain_run, tmp_path):
    raw_out, _ = raw_plain_run
    work = tmp_path / "work"
    shutil.copytree(raw_out, work)
    before = (work / "segment_panel.parquet").read_bytes()
    run_mvp(_panel_opts(work, work))
    assert (work / "segment_panel.parquet").read_bytes() == before
    m = _manifest(work)
    assert m["panel"]["saved"] is False
    assert any("덮어쓰지" in n for n in m["notes"])
    # 입력 패널과 그 메타는 이전 산출물이 아니라 이번 실행의 입력이다
    assert "segment_panel.parquet" not in m["stale_outputs"]
    assert "segment_panel.meta.json" not in m["stale_outputs"]


def test_stale_outputs_are_reported_and_not_read(raw_plain_run, tmp_path):
    raw_out, _ = raw_plain_run
    out_dir = tmp_path / "out"
    (out_dir / "dashboard").mkdir(parents=True)
    # 이번 실행에서는 FX를 만들 수 없는데(환율 열 없음) 이전 실행의 FX 산출물이 남아 있는 상황.
    # 경영 요약이 이 파일을 읽으면 FX TOP 3 표에 센티널이 나오도록 점수 열을 갖춘다.
    pd.DataFrame({
        "segment_id": ["STALE_SEGMENT_SENTINEL"], "FX총액": [1.0], "opportunity_score": [99.0], "risk_score": [99.0],
    }).to_csv(out_dir / "fx_segment_scores.csv", index=False)
    (out_dir / "dashboard" / "05_fx_radar.html").write_text("old", encoding="utf-8")
    res = run_mvp(_panel_opts(raw_out, out_dir))
    assert res.fx is None
    m = _manifest(out_dir)
    assert set(m["stale_outputs"]) == {"fx_segment_scores.csv", "dashboard/05_fx_radar.html"}
    html = (out_dir / "dashboard" / "00_executive_summary.html").read_text(encoding="utf-8")
    assert "STALE_SEGMENT_SENTINEL" not in html
    assert "FX 기회 TOP 3" not in html


def test_soft_step_failure_is_recorded_and_strict_aborts(raw_plain_run, tmp_path, monkeypatch):
    raw_out, _ = raw_plain_run

    def _broken_pdf(*a, **k):
        raise RuntimeError("pdf broken")

    monkeypatch.setattr(render, "generate_monthly_onepager", _broken_pdf)
    run_mvp(_panel_opts(raw_out, tmp_path / "soft"))
    m = _manifest(tmp_path / "soft")
    assert m["status"] == "ok_with_warnings"
    assert [w["step"] for w in m["warnings"]] == ["report.pdf"]

    with pytest.raises(StepFailed, match="report.pdf"):
        run_mvp(_panel_opts(raw_out, tmp_path / "strict", strict=True))
    m = _manifest(tmp_path / "strict")
    assert m["status"] == "failed" and "report.pdf" in m["error"]


def test_skip_train_requires_model_files(raw_plain_run, tmp_path):
    raw_out, _ = raw_plain_run
    opts = _panel_opts(raw_out, tmp_path / "out")
    opts.model_dir = str(tmp_path / "empty")
    with pytest.raises(FileNotFoundError, match="--model_dir"):
        run_mvp(opts)
    assert _manifest(tmp_path / "out")["status"] == "failed"


def test_skip_train_rejects_models_from_other_feature_version(raw_plain_run, tmp_path):
    raw_out, _ = raw_plain_run
    models = tmp_path / "models"
    shutil.copytree(raw_out / "models", models)
    victim = models / "prod" / "lgbm_카드총사용_h2.pkl"
    fm = pickle.loads(victim.read_bytes())
    fm.feature_version = "v0-test"
    victim.write_bytes(pickle.dumps(fm))
    opts = _panel_opts(raw_out, tmp_path / "out")
    opts.model_dir = str(models)
    with pytest.raises(FeatureVersionMismatch, match="lgbm_카드총사용_h2.pkl"):
        run_mvp(opts)


def _load_script():
    spec = importlib.util.spec_from_file_location("run_mvp_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_requires_exactly_one_input():
    parser = _load_script().build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
    with pytest.raises(SystemExit):
        parser.parse_args(["--raw_csv", "a.csv", "--panel_path", "p.parquet"])
    args = parser.parse_args(["--panel_path", "p.parquet", "--skip_train", "--model_dir", "m", "--strict"])
    assert args.panel_path == "p.parquet" and args.raw_csv is None and args.strict and args.model_dir == "m"
    # 앙상블·auto 전략과 딥러닝 대체 옵션은 없앴다
    for gone in (["--model_strategy", "ensemble"], ["--prefer_dl_when_close"], ["--ensemble_tune"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["--panel_path", "p.parquet", *gone])


def test_cli_panel_mode_runs_end_to_end(raw_plain_run, tmp_path):
    raw_out, _ = raw_plain_run
    out_dir = tmp_path / "cli"
    _load_script().main([
        "--panel_path", str(raw_out / "segment_panel.parquet"),
        "--skip_train", "--model_dir", str(raw_out / "models"),
        "--out_dir", str(out_dir), "--strict",
    ])
    m = _manifest(out_dir)
    assert m["status"] == "ok"
    assert m["args"]["panel_path"].endswith("segment_panel.parquet")


def test_skip_train_rejects_models_whose_features_are_missing_from_panel(raw_plain_run, raw_ext_run, tmp_path):
    # 외부지표로 학습한 모델을 외부지표 없는 패널에 쓰면 예측 중 KeyError 대신 열 이름을 알려 주고 멈춘다
    plain_out, _ = raw_plain_run
    ext_out, _ = raw_ext_run
    opts = _panel_opts(plain_out, tmp_path / "out")
    opts.model_dir = str(ext_out / "models")
    with pytest.raises(FeatureVersionMismatch, match="패널에 없습니다"):
        run_mvp(opts)
    assert _manifest(tmp_path / "out")["status"] == "failed"


def test_alerts_use_out_of_sample_asof_models_and_forecasts_use_prod(raw_plain_run, tmp_path, monkeypatch):
    """경보 예측 테이블과 설명은 대상 월 라벨을 보지 않은 as-of 레지스트리, 다음 달 예측은 운영 레지스트리를
    쓴다(객체 동일성)."""
    import imradar.pipelines.mvp as mvp

    raw_out, _ = raw_plain_run
    seen = {}
    real_table, real_drivers, real_next = mvp.registry_forecast_table, mvp.build_drivers, mvp.predict_next

    def spy_table(panel_fe, registry, *a, **k):
        seen["alerts"] = registry
        return real_table(panel_fe, registry, *a, **k)

    def spy_drivers(watchlist, panel_fe, registry, *a, **k):
        seen["drivers"] = registry
        return real_drivers(watchlist, panel_fe, registry, *a, **k)

    def spy_next(panel_fe, registry, *a, **k):
        seen["next"] = registry
        return real_next(panel_fe, registry, *a, **k)

    monkeypatch.setattr(mvp, "registry_forecast_table", spy_table)
    monkeypatch.setattr(mvp, "build_drivers", spy_drivers)
    monkeypatch.setattr(mvp, "predict_next", spy_next)
    res = run_mvp(_panel_opts(raw_out, tmp_path))
    assert seen["alerts"] is res.train.asof and seen["drivers"] is res.train.asof
    assert seen["next"] is res.train.prod
    # 경보 표 model 열은 선택표의 예측기 라벨(forecasting.model_label)
    from imradar.pipelines.forecasting import model_label

    for kpi, label in res.alerts.dropna(subset=["kpi"]).groupby("kpi")["model"].first().items():
        assert label == model_label(res.train.asof[(kpi, 1)])
    card = res.train.asof[("카드총사용", 1)]["model"]
    assert pd.Timestamp(card.label_end) < res.month
    assert res.train.prod[("카드총사용", 1)]["model"].label_end == res.month.strftime("%Y-%m")
