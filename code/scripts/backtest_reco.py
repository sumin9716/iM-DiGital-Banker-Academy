"""추천 사후 검증. 저장 패널과 예측표만으로 돈다(원천 CSV·모델 파일 불필요).

python scripts/backtest_reco.py --out_dir <폴더> [--predictions backtest_predictions.parquet ...]
  기준월(기본 2024-01~2024-11)마다 추천 엔진을 돌려 다음 달 실측 방향 적중률을 유형별로 내고, 활성 세그먼트
  기저율, 예금 하락 트리거 경로(예측·전월 하락·경보) 분해, 방어 목록 상위 10·50의 적중률과 실현 유출액 포착률
  (오라클·무작위 비교), 전역 목록 상위 10의 구성·동점을 낸다.
예측기: --baselines(persistence = 다음 달 = 당월, momentum_lag = 당월 + 전월 대비 변화)와 --predictions
  (backtest_models.py --save_predictions 같은 forecast_table parquet, h=1 행. 학습 종료 뒤 원점월만 들어 있어 표본 외).
출력: reco_backtest_summary.json(설정·노트·통합 지표), reco_backtest_monthly.csv(모델 × 월 × 유형),
  reco_backtest_topk.csv, reco_backtest_paths.csv, reco_backtest.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from imradar.config import RadarConfig  # noqa: E402
from imradar.data.panel_store import load_base_panel  # noqa: E402
from imradar.eval.reco_backtest import (  # noqa: E402
    momentum_preds,
    month_range,
    persistence_preds,
    run_reco_backtest,
    summary_dict,
    table_to_preds,
)
from imradar.features.kpi import compute_kpis  # noqa: E402

BASELINE_PREDS = {"persistence": persistence_preds, "momentum_lag": momentum_preds}
NOTES = {
    "hit": "적중 = 유형이 기대하는 방향으로 다음 달 |변화| ≥ max(비율 × |당월|, 최소 금액)(config.hit_rules). "
           "정적 유형(교차판매·디지털·한도 점검·정기 점검)은 방향이 없어 건수만 센다.",
    "base_rate": "기저율 = 같은 달 활성 세그먼트(엔진 대상) 전체의 적중 비율 = 무작위 추천의 기대 정밀도(lift 1). "
                 "조건부 기저율(cond_base_rate)은 유형의 발동 전제(카드 > 0, 대출 보유, 순유입 > 0, 이탈 방지는 순유출 등 "
                 "예측과 무관한 당월 값 조건)를 만족하는 활성 세그먼트의 적중 비율이고, cond_lift가 예측의 몫이다.",
    "alerts": "엔진에는 경보를 넘기지 않는다. 경보는 트리거·점수에 쓰지 않으므로 유형·점수가 같다.",
    "paths": "경로 분해는 활성 세그먼트의 예금 하락 신호별 방어 적중률이다. 경보 하락은 M-1 기준 M 예측 대비 실적의 "
             "대칭 log 비율(예금 하한 100백만원, -15%)이고, 그 모델의 전월 예측이 있을 때만 계산한다. "
             "조건부 기저율은 예금 하락 트리거가 가능한 세그먼트(방어 ∪ 이탈 방지 발동 전제)의 적중 비율이다.",
    "capture": "포착률 = 선택한 세그먼트의 다음 달 예금 감소액 합 / 활성 세그먼트 전체 감소액 합.",
}


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(없음)\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="추천 사후 검증(기준월별 엔진 → 다음 달 실측)")
    ap.add_argument("--panel_path", default=str(REPO_ROOT / "outputs" / "segment_panel.parquet"))
    ap.add_argument("--out_dir", default=str(REPO_ROOT / "outputs" / "reco_backtest"))
    ap.add_argument("--start", default="2024-01")
    ap.add_argument("--end", default="2024-11")
    ap.add_argument("--baselines", default="persistence,momentum_lag", help=f"패널에서 만드는 예측기: {', '.join(BASELINE_PREDS)}")
    ap.add_argument("--predictions", nargs="*", default=[], help="forecast_table parquet(h=1 행 사용)")
    ap.add_argument("--models", default="", help="--predictions에서 쓸 model 이름(쉼표 구분, 비우면 전부)")
    ap.add_argument("--n_random", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = RadarConfig()
    months = month_range(args.start, args.end)
    panel = compute_kpis(load_base_panel(args.panel_path, cfg).panel, cfg)
    parts = [BASELINE_PREDS[b](panel, months) for b in [x.strip() for x in args.baselines.split(",") if x.strip()]]
    keep = {x.strip() for x in args.models.split(",") if x.strip()}
    for path in args.predictions:
        p = table_to_preds(pd.read_parquet(path))
        parts.append(p[p["model"].isin(keep)] if keep else p)
    preds = pd.concat(parts, ignore_index=True)
    res = run_reco_backtest(panel, preds, months, cfg, n_random=args.n_random, seed=args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.by_type.to_csv(out / "reco_backtest_monthly.csv", index=False, encoding="utf-8-sig")
    res.topk.to_csv(out / "reco_backtest_topk.csv", index=False, encoding="utf-8-sig")
    res.paths.to_csv(out / "reco_backtest_paths.csv", index=False, encoding="utf-8-sig")
    summ = summary_dict(res, NOTES)
    summ["config"]["predictions"] = [Path(p).name for p in args.predictions]
    summ["config"]["models"] = sorted(preds["model"].unique().tolist())
    (out / "reco_backtest_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    by_type = res.pooled_by_type()
    md = ["# 추천 사후 검증", "", f"기준월 {args.start} ~ {args.end}, 모델 {', '.join(summ['config']['models'])}", ""]
    md += [f"- {v}" for v in NOTES.values()] + [""]
    md += ["## 유형별 다음 달 적중률(통합)", "", _md_table(by_type[["model", "action_type", "n_per_month", "precision", "base_rate", "lift", "cond_base_rate", "cond_lift"]].round(3))]
    md += ["## 방어 목록 상위 k", "", _md_table(res.pooled_topk().round(3))]
    md += ["## 예금 하락 트리거 경로", "", _md_table(res.pooled_paths()[["model", "path", "n", "precision", "base_rate", "lift", "cond_base_rate", "cond_lift"]].round(3))]
    md += ["## 전역 목록 상위 10", "", _md_table(pd.DataFrame(summ["exec_top10"]))]
    (out / "reco_backtest.md").write_text("\n".join(md), encoding="utf-8")
    print((out / "reco_backtest.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
