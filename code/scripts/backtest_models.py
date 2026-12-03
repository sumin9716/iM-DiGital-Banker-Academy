"""롤링 원점 백테스트와 KPI × horizon 모델 선택. 저장 패널만으로 돈다(원천 CSV·모델 파일 불필요).

python scripts/backtest_models.py --out_dir <폴더> --registry_json <model_registry.json> --n_jobs 2
  학습 종료 2023-09·2023-12·2024-03·2024-06, 각 직후 3개월 평가, KPI 6개 × h=1~3.
  후보(기본 다섯): 지속성, 계절 나이브, LightGBM 로그 수준·로그 변화량·원화 변화량 L1(models.selection).
출력: backtest_windows.csv(창별), backtest_pooled.csv(창 통합), backtest_selection.csv(KPI × h 선택),
backtest_fits.csv(학습·평가 행 범위, 학습 모델의 트리 수), backtest_config.json, backtest_summary.json(커밋용 요약),
model_selection.csv(선택표 + 근거 지표), rolling_metrics.csv(창별·통합 지표),
--registry_json을 주면 model_registry.json(학습 단계가 읽는 선택표. 운영 선택표는
--registry_json outputs/models/model_registry.json, 일부 KPI·후보만 돌 때는 주지 않음),
(--save_predictions) backtest_predictions.parquet
기준선은 학습 대상 열만 읽는다. 학습 후보가 있으면 패널 메타의 피처 버전이 현재 FEATURE_VERSION과 다를 때
(메타가 없으면 v1) 기초 열에서 피처를 다시 만든다(run_mvp --panel_path와 같은 경로).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from imradar.config import RadarConfig  # noqa: E402
from imradar.data.panel_store import load_base_panel, panel_feature_version  # noqa: E402
from imradar.eval.backtest import DEFAULT_TRAIN_ENDS, DEFAULT_WINDOW, run_backtest  # noqa: E402
from imradar.eval.baselines import BASELINES  # noqa: E402
from imradar.eval.frames import default_tasks  # noqa: E402
from imradar.features.kpi import TARGET_COLS  # noqa: E402
from imradar.features.version import FEATURE_VERSION  # noqa: E402
from imradar.models.selection import (  # noqa: E402
    DEFAULT_CANDIDATES,
    LEARNED_CANDIDATES,
    make_candidate,
    write_selection_outputs,
)
from imradar.pipelines.build_panel import build_feature_panel  # noqa: E402

# 이름 → 후보 생성자(학습 모델은 cfg를 받는다). 새 후보는 여기에 더한다.
CANDIDATES = {**BASELINES, **{n: (lambda cfg, n=n: make_candidate(n, cfg, log=True)) for n in LEARNED_CANDIDATES}}
# 기준선만 돌릴 때 읽는 열(패널 383열 전체를 읽지 않는다)
BASE_COLS = ["segment_id", "month", "pre_birth", "customer_count"]


def _csv_list(s: str) -> list:
    return [x.strip() for x in s.split(",") if x.strip()]


def _display_path(path: Path) -> str:
    """요약 JSON에 남길 경로: 저장소 안이면 code/ 기준 상대 경로(로컬 절대 경로를 커밋하지 않음)."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="롤링 원점 백테스트(후보 비교와 KPI × horizon 선택)")
    ap.add_argument("--panel_path", default=str(REPO_ROOT / "outputs" / "segment_panel.parquet"))
    ap.add_argument("--out_dir", default=str(REPO_ROOT / "outputs" / "backtest"))
    ap.add_argument("--train_ends", default=",".join(m.replace("-", "") for m in DEFAULT_TRAIN_ENDS),
                    help="학습 종료월 목록(YYYYMM, 쉼표 구분)")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="학습 종료 직후 평가할 원점월 수")
    ap.add_argument("--horizons", default="1,2,3")
    ap.add_argument("--kpis", default=",".join(TARGET_COLS), help="KPI 이름(쉼표 구분)")
    ap.add_argument("--candidates", default=",".join(DEFAULT_CANDIDATES), help=f"후보: {', '.join(CANDIDATES)}")
    ap.add_argument("--metric", default="wape", help="선택 지표(낮을수록 좋음)")
    ap.add_argument("--save_predictions", action="store_true", help="원점월별 예측 테이블을 parquet로 저장")
    ap.add_argument("--registry_json", default=None,
                    help="모델 선택표(model_registry.json)를 쓸 경로(운영: outputs/models/model_registry.json). 주지 않으면 쓰지 않음")
    ap.add_argument("--n_jobs", type=int, default=None, help="LightGBM 스레드 수(기본 설정값)")
    ap.add_argument("--n_estimators", type=int, default=None, help="LightGBM 최대 트리 수(기본 설정값)")
    args = ap.parse_args(argv)

    names = _csv_list(args.candidates)
    unknown = [n for n in names if n not in CANDIDATES]
    if unknown:
        raise SystemExit(f"[오류] 알 수 없는 후보: {', '.join(unknown)} (가능: {', '.join(CANDIDATES)})")
    kpis = _csv_list(args.kpis)
    bad_kpis = [k for k in kpis if k not in TARGET_COLS]
    if bad_kpis:
        raise SystemExit(f"[오류] 알 수 없는 KPI: {', '.join(bad_kpis)}")

    panel_path = Path(args.panel_path)
    if not panel_path.exists():
        raise SystemExit(f"[오류] 패널이 없습니다: {panel_path}")
    targets = {k: TARGET_COLS[k] for k in kpis}
    only_baselines = all(n in BASELINES for n in names)
    panel_version = panel_feature_version(panel_path)
    if not only_baselines and panel_version != FEATURE_VERSION:
        # 학습 후보는 현재 피처 정의를 써야 한다. 옛 버전 패널은 run_mvp --panel_path와 같은 경로로 피처를 다시 만든다
        print(f"패널 피처 버전 {panel_version} → 기초 열에서 {FEATURE_VERSION} 피처를 다시 만듭니다")
        cfg = RadarConfig()
        panel = build_feature_panel(load_base_panel(panel_path, cfg), cfg, source="panel").panel_fe
    elif panel_path.suffix == ".parquet":
        if only_baselines:
            import pyarrow.parquet as pq

            have = set(pq.ParquetFile(panel_path).schema_arrow.names)
            cols = [c for c in BASE_COLS + list(targets.values()) if c in have]
            panel = pd.read_parquet(panel_path, columns=cols)
        else:
            panel = pd.read_parquet(panel_path)
    else:
        panel = pd.read_csv(panel_path)
    panel["month"] = pd.to_datetime(panel["month"])

    tasks = default_tasks(panel, [int(h) for h in _csv_list(args.horizons)], targets=targets)
    over = {k: v for k, v in (("lgbm_n_jobs", args.n_jobs), ("lgbm_n_estimators", args.n_estimators)) if v is not None}
    cfg = RadarConfig(**over)
    res = run_backtest(
        panel,
        [CANDIDATES[n](cfg) if n in LEARNED_CANDIDATES else CANDIDATES[n]() for n in names],
        tasks=tasks,
        train_ends=_csv_list(args.train_ends),
        window=args.window,
        metric=args.metric,
    )
    res.config["panel_path"] = _display_path(panel_path)
    if over:
        res.config["lgbm"] = over
    paths = res.save(args.out_dir, predictions=args.save_predictions)
    paths.update(write_selection_outputs(
        res.selection, res.windows, res.pooled, backtest_dir=args.out_dir,
        registry_json=args.registry_json or None, config=res.config, metric=args.metric,
    ))

    pooled = res.pooled[res.pooled["subset"] == "all"]
    view = pooled.pivot_table(index=["kpi", "horizon"], columns="model", values=args.metric).round(3)
    chosen = res.chosen().set_index(["kpi", "horizon"])["model"]
    view["chosen"] = chosen
    print(f"통합 {args.metric}(전체 행) — 학습 종료 {', '.join(res.config['train_ends'])}, 각 {args.window}개월")
    print(view.to_string())
    print(f"Saved: {paths['pooled'].parent}")
    if "model_registry" in paths:
        print(f"Saved model registry: {paths['model_registry']}")


if __name__ == "__main__":
    main()
