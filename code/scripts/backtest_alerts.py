"""경보 백테스트. 저장 패널과 롤링 원점 예측 테이블로 월별 경보를 재현하고 사후 라벨로 평가한다.

python scripts/backtest_alerts.py --out_dir <폴더>
  예측기: --candidates(기준선, 이 스크립트에서 계산)와 --predictions(scripts/backtest_models.py --save_predictions의
  backtest_predictions.parquet, 쉼표로 여러 개)의 h=1 행. 경보 월 2024-02~2024-09(커밋 pkl은 2024-01이 표본 안이라
  기본 시작을 2024-02로 둠, 라벨에 이후 3개월이 필요해 마지막은 2024-09).
  비교 기준으로 같은 규칙을 전월 실적 기준(mom)으로도 적용한다.
출력: alert_backtest_summary.json(커밋용: 설정·노트·요약·등급별·EMPTY·기준 비교), alert_backtest.md(표),
alert_backtest_monthly.csv(월별)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from imradar.config import RadarConfig  # noqa: E402
from imradar.eval.alert_backtest import LABELS, NOTES, run_alert_backtest, shift_labels  # noqa: E402
from imradar.eval.backtest import forecast_table  # noqa: E402
from imradar.eval.baselines import BASELINES  # noqa: E402
from imradar.eval.frames import Task  # noqa: E402
from imradar.features.kpi import TARGET_COLS  # noqa: E402
from imradar.pipelines.alerting import ALERT_KPIS, harness_forecast_table  # noqa: E402

PANEL_COLS = ["segment_id", "month", "pre_birth", "customer_count"]


def _csv_list(s: str) -> list:
    return [x.strip() for x in s.split(",") if x.strip()]


def _month(s: str) -> pd.Timestamp:
    s = s.replace("-", "")
    return pd.Timestamp(f"{s[:4]}-{s[4:6]}-01")


def _display_path(path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _train_ends(start: pd.Timestamp, end: pd.Timestamp, window: int):
    """경보 월(원점 + 1)이 start~end를 덮도록 window개월 간격의 학습 종료월."""
    cut = start - pd.DateOffset(months=2)  # 첫 원점월 = start - 1 = cut + 1
    ends = []
    while cut + pd.DateOffset(months=1) < end:
        ends.append(cut)
        cut = cut + pd.DateOffset(months=window)
    return ends


def _latest_per_target(table: pd.DataFrame) -> pd.DataFrame:
    """같은 (예측기, KPI, 세그먼트, 경보 월)이 여러 학습 종료월에 있으면 가장 늦은 것."""
    t = table.sort_values("train_end", kind="mergesort")
    return t.drop_duplicates(["model", "kpi", "segment_id", "target_month"], keep="last")


def _records(df: pd.DataFrame):
    out = []
    for rec in df.to_dict("records"):
        row = {}
        for k, v in rec.items():
            if isinstance(v, pd.Timestamp):
                v = v.strftime("%Y-%m")
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (float, np.floating)):
                v = None if not np.isfinite(v) else round(float(v), 4)
            row[k] = v
        out.append(row)
    return out


def _markdown(res, top_n: int) -> str:
    lines = ["# 경보 백테스트(이동 지속성 탐지·전향 라벨)", ""]
    s = res["summary"]
    cols = ["model", "label", "alerts_per_month", "alert_rate", "precision", "recall", "precision_drop",
            "precision_spike", f"top{top_n}_precision", "event_rate"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for _, r in s[cols].iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    lines += ["", "## 기준 비교(모델 기준 경보 대 전월 대비 기준 경보)", ""]
    b = res["basis"]
    lines.append("| model | label | basis | per_month | precision |")
    lines.append("|---|---|---|---|---|")
    for _, r in b.iterrows():
        lines.append(f"| {r['model']} | {r['label']} | {r['basis']} | {r['per_month']:.1f} | {r['precision']:.3f} |")
    lines += ["", "## DROP 심각도별 정밀도", ""]
    sv = res["severity"][res["severity"]["alert_type"] == "DROP"]
    lines.append("| model | label | severity | per_month | precision |")
    lines.append("|---|---|---|---|---|")
    for _, r in sv.iterrows():
        lines.append(f"| {r['model']} | {r['label']} | {r['severity']} | {r['per_month']:.1f} | {r['precision']:.3f} |")
    lines += ["", "## 노트", ""] + [f"- {n}" for n in NOTES]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="경보 백테스트(사후 라벨 정밀도·재현율, 전월 대비 기준 비교)")
    ap.add_argument("--panel_path", default=str(REPO_ROOT / "outputs" / "segment_panel.parquet"))
    ap.add_argument("--out_dir", default=str(REPO_ROOT / "outputs" / "alert_backtest"))
    ap.add_argument("--start", default="2024-02", help="첫 경보 월(YYYY-MM)")
    ap.add_argument("--end", default="2024-09", help="마지막 경보 월(라벨에 이후 3개월 필요)")
    ap.add_argument("--candidates", default="persistence", help=f"이 스크립트에서 계산할 기준선: {', '.join(BASELINES)}")
    ap.add_argument("--predictions", default="", help="backtest_predictions.parquet 경로(쉼표 구분, h=1 행 사용)")
    ap.add_argument("--window", type=int, default=3, help="기준선 계산 시 학습 종료월 간격")
    ap.add_argument("--top_n", type=int, default=50)
    ap.add_argument("--move", type=float, default=0.2, help="라벨 이동 폭")
    ap.add_argument("--label_horizon", type=int, default=3, help="라벨 관찰 개월")
    args = ap.parse_args(argv)

    cfg = RadarConfig()
    start, end = _month(args.start), _month(args.end)
    panel_path = Path(args.panel_path)
    if not panel_path.exists():
        raise SystemExit(f"[오류] 패널이 없습니다: {panel_path}")
    names = _csv_list(args.candidates)
    unknown = [n for n in names if n not in BASELINES]
    if unknown:
        raise SystemExit(f"[오류] 기준선이 아닙니다: {', '.join(unknown)}(학습 모델은 --predictions로 넣습니다)")
    cols = PANEL_COLS + list(ALERT_KPIS) + [TARGET_COLS[k] for k in ALERT_KPIS]
    panel = pd.read_parquet(panel_path, columns=cols) if panel_path.suffix == ".parquet" else pd.read_csv(panel_path)
    panel["month"] = pd.to_datetime(panel["month"])
    last = panel["month"].max()
    if end + pd.DateOffset(months=args.label_horizon) > last:
        raise SystemExit(f"[오류] 라벨에 {end:%Y-%m} 이후 {args.label_horizon}개월이 필요합니다(패널 끝 {last:%Y-%m})")

    parts = []
    if names:
        tasks = [Task(k, TARGET_COLS[k], 1) for k in ALERT_KPIS]
        ends = _train_ends(start, end, args.window)
        parts.append(forecast_table(panel, [BASELINES[n]() for n in names], tasks=tasks, train_ends=ends,
                                    window=args.window))
    for path in _csv_list(args.predictions):
        t = pd.read_parquet(path)
        parts.append(t[(t["horizon"] == 1) & t["kpi"].isin(ALERT_KPIS)])
    if not parts:
        raise SystemExit("[오류] 예측기가 없습니다(--candidates 또는 --predictions)")
    table = pd.concat(parts, ignore_index=True)
    table["target_month"] = pd.to_datetime(table["target_month"])
    table = _latest_per_target(table[(table["target_month"] >= start) & (table["target_month"] <= end)])

    tables = {m: harness_forecast_table(g) for m, g in table.groupby("model", sort=True)}
    months = pd.date_range(start, end, freq="MS")
    labels = shift_labels(panel, ALERT_KPIS, cfg, move=args.move, horizon=args.label_horizon, months=months)
    res = run_alert_backtest(tables, labels, cfg, top_n=args.top_n, label_names=LABELS)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fits = (table.groupby(["model", "train_end"])
            .agg(first_month=("target_month", "min"), last_month=("target_month", "max"), rows=("segment_id", "size"))
            .reset_index())
    config = {
        "panel_path": _display_path(panel_path),
        "alert_months": [start.strftime("%Y-%m"), end.strftime("%Y-%m")],
        "predictors": sorted(tables),
        "baseline_basis": "mom = 같은 규칙을 y_pred = 전월 실적으로 적용",
        "kpis": list(ALERT_KPIS),
        "label_move": args.move,
        "label_horizon": args.label_horizon,
        "top_n": args.top_n,
        "floors": {k: float(cfg.alert_min_scale.get(k, cfg.alert_default_min_scale)) for k in ALERT_KPIS},
        "thresholds": {k: list(cfg.alert_thresholds.get(k, cfg.alert_default_threshold)) for k in ALERT_KPIS},
        "severity_ratios": list(cfg.alert_severity_ratios),
        "fits": _records(fits),
        "predictions": [_display_path(p) for p in _csv_list(args.predictions)],
    }
    summary = {
        "config": config,
        "notes": list(NOTES),
        "summary": _records(res["summary"]),
        "severity": _records(res["severity"]),
        "empty": _records(res["empty"]),
        "basis": _records(res["basis"]),
    }
    (out / "alert_backtest_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "alert_backtest.md").write_text(_markdown(res, args.top_n), encoding="utf-8")
    res["monthly"].to_csv(out / "alert_backtest_monthly.csv", index=False, encoding="utf-8-sig")
    show = ["model", "label", "alerts_per_month", "alert_rate", "precision", "recall", f"top{args.top_n}_precision"]
    print(res["summary"][show].round(3).to_string(index=False))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
