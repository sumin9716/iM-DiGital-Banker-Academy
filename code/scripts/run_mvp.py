"""세그먼트 레이더 전체 파이프라인 실행. 단계 함수는 imradar.pipelines.mvp에 있다."""

from __future__ import annotations

import argparse
import os
import sys

# "python scripts/run_mvp.py"로 실행해도 src/와 scripts/를 찾도록 한다
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_ROOT = os.path.join(REPO_ROOT, "src")
sys.path.insert(0, SRC_ROOT)
sys.path.insert(0, REPO_ROOT)

from imradar.features.version import FeatureVersionMismatch  # noqa: E402
from imradar.pipelines.manifest import StepFailed  # noqa: E402
from imradar.pipelines.mvp import MvpOptions, run_mvp  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Segment Radar MVP pipeline")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw_csv", help="Path to internal raw CSV")
    source.add_argument(
        "--panel_path",
        help="Saved segment panel (parquet). KPI/feature columns are recomputed from its base columns.",
    )
    parser.add_argument("--encoding", default="cp949", help="CSV encoding (default: cp949)")
    parser.add_argument("--out_dir", default=os.path.join(REPO_ROOT, "outputs"), help="Output directory")
    parser.add_argument(
        "--model_dir",
        default=None,
        help="Directory to load models from with --skip_train (default: <out_dir>/models)",
    )
    parser.add_argument("--external_dir", default=None, help="Path to external data directory (optional)")
    parser.add_argument("--train_end", default=None, help="Train end month (YYYYMM), e.g., 202411. If not set, use all.")
    parser.add_argument("--test_start", default="202401", help="Backtest start month (YYYYMM)")
    parser.add_argument("--test_end", default="202412", help="Backtest end month (YYYYMM)")
    parser.add_argument("--topn_watchlist", type=int, default=50, help="Top-N watchlist size")
    parser.add_argument("--use_external", action="store_true", help="Use external macro data")
    parser.add_argument("--skip_train", action="store_true", help="Skip training and load saved models")
    parser.add_argument(
        "--model_strategy",
        choices=["lgbm", "ensemble", "auto"],
        default="lgbm",
        help="Forecast model strategy (default: lgbm)",
    )
    parser.add_argument(
        "--model_selection_csv",
        default=os.path.join(REPO_ROOT, "outputs", "model_evaluation.csv"),
        help="CSV with per-KPI best model selection (used when --model_strategy=auto)",
    )
    parser.add_argument("--ensemble_tune", action="store_true", help="Enable Optuna tuning for ensemble")
    parser.add_argument("--ensemble_trials", type=int, default=30, help="Optuna trials for ensemble")
    parser.add_argument("--ensemble_timeout", type=int, default=300, help="Optuna timeout (sec) for ensemble")
    parser.add_argument("--ensemble_fs", action="store_true", help="Enable feature selection for ensemble")
    parser.add_argument("--ml_diff_threshold", type=float, default=0.01, help="R2 diff threshold for ML tie")
    parser.add_argument("--prefer_dl_when_close", action="store_true", help="Use DL when ML models are close")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with an error when a step that is normally skipped on failure (dashboards, PDF, FX) fails",
    )
    parser.add_argument(
        "--overwrite_panel",
        action="store_true",
        help="With --panel_path, allow writing the regenerated panel over the input panel file",
    )
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run_mvp(MvpOptions(**vars(args), repo_root=REPO_ROOT))
    except (FeatureVersionMismatch, FileNotFoundError, StepFailed) as e:
        # 실행 기록(run_manifest.json)에는 status=failed로 남는다
        raise SystemExit(f"[오류] {e}") from e


if __name__ == "__main__":
    main()
