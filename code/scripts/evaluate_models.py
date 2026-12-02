from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"

import sys
sys.path.insert(0, str(SRC_ROOT))

from imradar.data.panel_store import panel_feature_version
from imradar.eval.metrics import REPRESENTATIVE_COLS
from imradar.features.kpi import TARGET_COLS
from imradar.features.version import (
    FeatureVersionMismatch,
    check_model_feature_cols,
    check_model_feature_version,
    model_feature_version,
)
from imradar.models.forecast_lgbm import ForecastModel, evaluate_forecast
from imradar.models.forecast_ensemble import EnsembleModel, evaluate_ensemble
from imradar.utils import to_month_start


TARGET_TO_KPI = {v: k for k, v in TARGET_COLS.items()}
ID_COLS = ["model_type", "kpi", "target_col", "horizon", "model_file", "feature_version"]


def _order_columns(df: pd.DataFrame) -> pd.DataFrame:
    """식별 열, 대표 지표, 나머지 지표 순."""
    head = [c for c in ID_COLS + list(REPRESENTATIVE_COLS) if c in df.columns]
    return df[head + [c for c in df.columns if c not in head]]


def _parse_horizon(name: str) -> int:
    if "_h" in name:
        return int(name.split("_h")[-1].split(".")[0])
    return 1


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate all saved models")
    parser.add_argument("--panel_path", default=str(REPO_ROOT / "outputs" / "segment_panel.parquet"))
    parser.add_argument("--model_dir", default=str(REPO_ROOT / "outputs" / "models"))
    parser.add_argument("--out_csv", default=str(REPO_ROOT / "outputs" / "model_evaluation.csv"))
    parser.add_argument("--test_start", default="202401")
    parser.add_argument("--test_end", default="202412")
    args = parser.parse_args(argv)

    panel_path = Path(args.panel_path)
    if not panel_path.exists():
        raise FileNotFoundError(f"panel_path not found: {panel_path}")
    df = pd.read_parquet(panel_path) if panel_path.suffix == ".parquet" else pd.read_csv(panel_path)
    # 패널은 저장된 피처를 그대로 쓰므로 모델의 피처 버전을 패널 메타(없으면 v1)와 비교한다
    panel_version = panel_feature_version(panel_path)

    test_start = to_month_start(args.test_start) if args.test_start else None
    test_end = to_month_start(args.test_end) if args.test_end else None

    rows = []
    for path in sorted(Path(args.model_dir).glob("*.pkl")):
        name = path.name
        horizon = _parse_horizon(name)
        model_type = "ensemble" if name.startswith("ensemble_") else "lgbm"

        with open(path, "rb") as f:
            model = pickle.load(f)
        try:
            check_model_feature_version(model, panel_version, label=name)
            check_model_feature_cols(model, df.columns, label=name)
        except FeatureVersionMismatch as e:
            raise SystemExit(f"[오류] {e} (패널: {panel_path})") from e

        if isinstance(model, EnsembleModel) or model_type == "ensemble":
            kpi_col = model.kpi
            metrics = evaluate_ensemble(
                model,
                df,
                kpi_col=kpi_col,
                horizon=horizon,
                test_start_month=test_start,
                test_end_month=test_end,
            )
            if not metrics:
                continue
            target_col = kpi_col
            kpi = TARGET_TO_KPI.get(target_col, target_col)
        elif isinstance(model, ForecastModel):
            fm: ForecastModel = model
            metrics = evaluate_forecast(
                df,
                fm,
                test_start_month=test_start,
                test_end_month=test_end,
            )
            target_col = fm.kpi
            kpi = TARGET_TO_KPI.get(target_col, target_col)
        else:
            # Skip unsupported model formats
            continue

        metrics.update({
            "model_type": model_type,
            "kpi": kpi,
            "target_col": target_col,
            "horizon": horizon,
            "model_file": name,
            "feature_version": model_feature_version(model),
        })
        rows.append(metrics)

    out_df = _order_columns(pd.DataFrame(rows))
    out_df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved evaluation: {args.out_csv}")


if __name__ == "__main__":
    main()
