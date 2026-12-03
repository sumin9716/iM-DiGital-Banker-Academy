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
from imradar.eval.backtest import BASELINE_COLUMNS
from imradar.eval.frames import evaluate_predictions
from imradar.eval.metrics import REPRESENTATIVE_COLS
from imradar.features.kpi import TARGET_COLS
from imradar.features.version import (
    FeatureVersionMismatch,
    check_model_feature_cols,
    check_model_feature_version,
    model_feature_version,
)
from imradar.models.forecast_lgbm import ForecastModel, evaluate_forecast
from imradar.models.selection import MODEL_REGISTRY_NAME, load_model_registry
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
    parser = argparse.ArgumentParser(
        description="Evaluate saved evaluation models (<model_dir>/eval/*.pkl) and baseline entries of "
        "<model_dir>/model_registry.json"
    )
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

    # 모델 세 벌을 폴더로 나눈 뒤로는 평가용(<model_dir>/eval)만 평가한다. eval 폴더가 없으면 예전처럼 model_dir 바로 아래
    selection_path = Path(args.model_dir) / MODEL_REGISTRY_NAME
    model_dir = Path(args.model_dir)
    if (model_dir / "eval").is_dir():
        model_dir = model_dir / "eval"
    selection = load_model_registry(selection_path) if selection_path.exists() else None
    rows = []
    for path in sorted(model_dir.glob("*.pkl")):
        name = path.name
        horizon = _parse_horizon(name)
        with open(path, "rb") as f:
            model = pickle.load(f)
        if not isinstance(model, ForecastModel):
            # LightGBM 예측 모델이 아닌 pkl은 건너뛴다
            continue
        fm: ForecastModel = model
        target_col = fm.kpi
        kpi = TARGET_TO_KPI.get(target_col, target_col)
        mode = getattr(fm, "target_mode", "level_log") or "level_log"
        if selection is not None:
            # 선택표가 기준선으로 고른 KPI × h의 pkl은 예전 실행이 남긴 것이다(기준선 행은 아래에서 낸다)
            entry = selection.get((kpi, horizon))
            if entry is None or entry["type"] != "lgbm":
                print(f"선택표에서 학습 모델이 아니라 건너뜀: {name}")
                continue
            if entry["target_mode"] != mode:
                raise SystemExit(
                    f"[오류] {name}: 학습 대상 모드 {mode}이 선택표({entry['target_mode']}, {selection_path})와 다릅니다"
                )
        try:
            check_model_feature_version(model, panel_version, label=name)
            check_model_feature_cols(model, df.columns, label=name)
        except FeatureVersionMismatch as e:
            raise SystemExit(f"[오류] {e} (패널: {panel_path})") from e

        metrics = evaluate_forecast(
            df,
            fm,
            test_start_month=test_start,
            test_end_month=test_end,
        )

        metrics.update({
            "model_type": f"lgbm_{mode}",
            "kpi": kpi,
            "target_col": target_col,
            "horizon": horizon,
            "model_file": name,
            "feature_version": model_feature_version(model),
        })
        rows.append(metrics)

    # 선택표에서 기준선으로 고른 KPI × h는 pkl이 없으므로 같은 평가 행에서 기준선 지표를 낸다
    if selection is not None:
        for (kpi, horizon), entry in selection.items():
            col = BASELINE_COLUMNS.get(entry["type"])
            target_col = entry.get("target_col") or TARGET_COLS.get(kpi)
            if col is None or target_col not in df.columns:
                continue
            metrics = evaluate_predictions(
                df, target_col, int(horizon), lambda d, c=col: d[c].to_numpy(dtype="float64"),
                test_start_month=test_start, test_end_month=test_end,
            )
            metrics.update({"model_type": entry["type"], "kpi": kpi, "target_col": target_col,
                            "horizon": int(horizon), "model_file": None, "feature_version": None})
            rows.append(metrics)

    out_df = _order_columns(pd.DataFrame(rows))
    if not out_df.empty:
        out_df = out_df.sort_values(["kpi", "horizon"], kind="stable").reset_index(drop=True)
    out_df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved evaluation: {args.out_csv}")


if __name__ == "__main__":
    main()
