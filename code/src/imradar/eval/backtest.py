"""롤링 원점 백테스트 하네스.

학습 종료월(train_end)마다 후보 예측기를 학습하고, 그 직후 window개월을 원점월 t로 평가한다.
- 엠바고: 학습 행은 원점월 <= train_end 이고 라벨 월(t+h) <= train_end + 1개월. h=1이면 원점월 <= train_end와 같다.
- 예측기: name, fit(train, task), predict(frame, task) -> 학습 대상 척도 예측(output_scale="raw"면 원 척도).
  train/frame은 target_frame 행(패널 열 + HARNESS_COLS)이고, frame은 LABEL_COLS를 뺀 원점월 하나의 행이다.
  함수 fn(train, frame, task)는 FunctionForecaster로, 이미 학습된 모델 레지스트리는 RegistryForecaster로 감싼다.
- 기준선(지속성·계절 나이브)도 같은 후보로 넣어 KPI × horizon별 선택에서 뽑힐 수 있다.

forecast_table은 원점월별 예측 테이블(경보·추천 백테스트도 이 표를 쓴다), score_table은 창별·통합 지표,
select_models는 '통합 지표가 가장 낮은 학습 모델이 최선 기준선보다 통합 지표가 낮고 창 과반에서 이길 때만 채택' 규칙을 적용한다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence

import numpy as np
import pandas as pd

from imradar.eval.baselines import BASELINES
from imradar.eval.frames import (
    HARNESS_COLS,
    LABEL_COLS,
    Task,
    default_tasks,
    predict_by_origin,
    shift_months,
    target_frame,
    to_month,
)
from imradar.eval.metrics import BLOCK_KEYS, SUBSETS, forecast_metric_block, subset_masks
from imradar.features.kpi import inverse_target_col
from imradar.features.version import FEATURE_VERSION, check_model_feature_cols, check_model_feature_version

__all__ = [
    "DEFAULT_TRAIN_ENDS", "DEFAULT_WINDOW", "DEFAULT_BASELINES", "HARNESS_COLS", "LABEL_COLS", "TABLE_COLS",
    "BacktestResult", "Forecaster", "FunctionForecaster", "RegistryForecaster", "as_forecaster", "forecast_table",
    "run_backtest", "score_table", "select_models", "split_origin",
]

DEFAULT_TRAIN_ENDS = ("2023-09", "2023-12", "2024-03", "2024-06")
DEFAULT_WINDOW = 3
DEFAULT_BASELINES = tuple(BASELINES)
WINDOW_KEYS = ("model", "kpi", "horizon", "train_end")
POOLED_KEYS = ("model", "kpi", "horizon")
# 레지스트리 기준선 타입 → 평가 행에서 그 예측을 담은 열
BASELINE_COLUMNS = {"naive": "y_now", "seasonal_naive": "y_snaive"}
# 요약 JSON에 남기는 지표
SUMMARY_KEYS = ("n", "r2", "skill", "wape", "wape_naive", "sum_ratio", "medae_log", "medae_log_naive", "win_rate")

# 예측 테이블 열. y_now/y_true/y_pred는 원 척도(백만원), *_t는 학습 대상 척도. month는 원점월 t, target_month는 t+h.
TABLE_COLS = (
    "model", "kpi", "target_col", "horizon", "train_end", "segment_id", "month", "target_month",
    "y_now", "y_true", "y_pred", "y_now_t", "y_true_t", "y_pred_t", "cc_now", "cc_true",
)


class Forecaster(Protocol):
    name: str

    def fit(self, train: pd.DataFrame, task: Task) -> Any: ...

    def predict(self, frame: pd.DataFrame, task: Task) -> np.ndarray: ...


class FunctionForecaster:
    """fn(train, frame, task) -> 예측 을 예측기로 감싼다."""

    def __init__(self, name: str, fn: Callable[[pd.DataFrame, pd.DataFrame, Task], np.ndarray],
                 output_scale: str = "target"):
        if output_scale not in ("target", "raw"):
            raise ValueError(f"output_scale은 'target' 또는 'raw'입니다: {output_scale}")
        self.name = name
        self.fn = fn
        self.output_scale = output_scale
        self._train: Optional[pd.DataFrame] = None

    def fit(self, train: pd.DataFrame, task: Task) -> "FunctionForecaster":
        self._train = train
        return self

    def predict(self, frame: pd.DataFrame, task: Task) -> np.ndarray:
        return self.fn(self._train, frame, task)


class RegistryForecaster:
    """학습이 끝난 모델((kpi, h) → {'type', 'model'} 또는 ForecastModel)을 후보로 쓴다. fit은 하지 않는다.
    기준선 항목(type naive·seasonal_naive)은 평가 행의 y_now·y_snaive를 낸다.

    trained_through: 모델 학습 행의 마지막 원점월. 주면 학습 라벨(trained_through + h)이 평가 첫 원점월보다
    뒤인 창에서 멈춘다(표본 내 평가 방지). 모르면 None이고, 그때는 호출자가 학습 구간을 확인한다.
    panel_version: 평가 패널 피처의 버전(기본 현재 FEATURE_VERSION). 모델 버전이 다르면 FeatureVersionMismatch.
    v1 커밋 pkl을 v1 커밋 패널(메타 없음)로 재현할 때는 panel_feature_version(패널 경로)을 넘긴다.
    """

    output_scale = "target"

    def __init__(self, name: str, registry: Dict, trained_through=None, panel_version: str = FEATURE_VERSION):
        self.name = name
        self.registry = registry
        self.trained_through = to_month(trained_through) if trained_through is not None else None
        self.panel_version = panel_version
        for (kpi, h), entry in registry.items():
            model = entry["model"] if isinstance(entry, dict) else entry
            if model is None:  # 기준선 항목(naive, seasonal_naive)
                continue
            check_model_feature_version(model, panel_version, label=f"{name} {kpi} h={h}")

    def fit(self, train: pd.DataFrame, task: Task) -> "RegistryForecaster":
        return self

    def predict(self, frame: pd.DataFrame, task: Task) -> np.ndarray:
        from imradar.pipelines.forecasting import predict_model

        entry = self.registry.get((task.kpi, task.horizon))
        if entry is None:
            raise KeyError(f"{self.name}: ({task.kpi}, h={task.horizon}) 모델이 없습니다")
        if not isinstance(entry, dict):
            entry = {"type": "lgbm", "model": entry}
        if entry["type"] in BASELINE_COLUMNS:
            return frame[BASELINE_COLUMNS[entry["type"]]].to_numpy(dtype="float64")
        if self.trained_through is not None and len(frame):
            label_max = self.trained_through + pd.DateOffset(months=task.horizon)
            first = frame["month"].min()
            if label_max > first:
                raise ValueError(
                    f"{self.name}: {task.kpi} h={task.horizon} 모델의 학습 라벨({label_max:%Y-%m})이 "
                    f"평가 원점월({first:%Y-%m})보다 뒤입니다(표본 내 평가)"
                )
        check_model_feature_cols(entry["model"], frame.columns, label=f"{self.name} {task.kpi} h={task.horizon}")
        return predict_model(entry, frame)


def as_forecaster(obj) -> Forecaster:
    if hasattr(obj, "fit") and hasattr(obj, "predict") and hasattr(obj, "name"):
        return obj
    if callable(obj):
        return FunctionForecaster(getattr(obj, "__name__", "fn"), obj)
    raise TypeError(f"예측기가 아닙니다: {obj!r}")


def split_origin(
    frame: pd.DataFrame, train_end, window: int = DEFAULT_WINDOW, embargo: bool = True, time_col: str = "month"
):
    """target_frame 행을 (학습, 평가)로 나눈다. 평가 원점월은 train_end+1 ~ train_end+window."""
    cut = to_month(train_end)
    months = frame[time_col]
    train_mask = months <= cut
    if embargo:
        train_mask &= frame["label_month"] <= cut + pd.DateOffset(months=1)
    test_mask = (months > cut) & (months <= cut + pd.DateOffset(months=window))
    return frame.loc[train_mask], frame.loc[test_mask]


def _table_rows(test: pd.DataFrame, pred_t: np.ndarray, task: Task, name: str, cut: pd.Timestamp,
                time_col: str, group_col: str) -> pd.DataFrame:
    return pd.DataFrame({
        "model": name,
        "kpi": task.kpi,
        "target_col": task.target_col,
        "horizon": task.horizon,
        "train_end": cut,
        "segment_id": test[group_col].to_numpy(),
        "month": test[time_col].to_numpy(),
        "target_month": test["label_month"].to_numpy(),
        "y_now": test["y_now_raw"].to_numpy(),
        "y_true": test["y_true_raw"].to_numpy(),
        "y_pred": task.inverse(pred_t),
        "y_now_t": test["y_now"].to_numpy(),
        "y_true_t": test["y_true"].to_numpy(),
        "y_pred_t": pred_t,
        "cc_now": test["cc_now"].to_numpy(),
        "cc_true": test["cc_true"].to_numpy(),
    })


def forecast_table(
    panel: pd.DataFrame,
    candidates: Sequence[Any],
    *,
    tasks: Optional[Iterable[Task]] = None,
    horizons: Iterable[int] = (1, 2, 3),
    train_ends: Iterable = DEFAULT_TRAIN_ENDS,
    window: int = DEFAULT_WINDOW,
    embargo: bool = True,
    time_col: str = "month",
    group_col: str = "segment_id",
    fit_log: Optional[List[Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """후보 × Task × 학습 종료월마다 학습·예측해 원점월별 예측 테이블(TABLE_COLS)을 만든다."""
    cands = [as_forecaster(c) for c in candidates]
    names = [c.name for c in cands]
    if len(set(names)) != len(names):
        raise ValueError(f"후보 이름이 겹칩니다: {names}")
    tasks = list(tasks) if tasks is not None else default_tasks(panel, horizons)
    cuts = [to_month(c) for c in train_ends]
    parts = []
    for task in tasks:
        frame = target_frame(panel, task.target_col, task.horizon, time_col, group_col)
        for cut in cuts:
            train, test = split_origin(frame, cut, window, embargo, time_col)
            if test.empty:
                continue
            test_in = test.drop(columns=list(LABEL_COLS))
            for c in cands:
                c.fit(train, task)
                pred = predict_by_origin(lambda d, c=c, t=task: c.predict(d, t), test_in, time_col, name=c.name)
                if getattr(c, "output_scale", "target") == "raw":
                    pred = task.transform(pred)
                parts.append(_table_rows(test, pred, task, c.name, cut, time_col, group_col))
                if fit_log is not None:
                    fit_log.append({
                        "model": c.name, "kpi": task.kpi, "horizon": task.horizon, "train_end": cut,
                        "n_train": len(train),
                        "train_month_max": train[time_col].max() if len(train) else pd.NaT,
                        "train_label_max": train["label_month"].max() if len(train) else pd.NaT,
                        "n_eval": len(test),
                        "eval_month_min": test[time_col].min(), "eval_month_max": test[time_col].max(),
                        # 후보가 남기는 학습 정보(예: 고른 트리 수)
                        **dict(getattr(c, "fit_info", None) or {}),
                    })
    if not parts:
        return pd.DataFrame(columns=list(TABLE_COLS))
    return pd.concat(parts, ignore_index=True)


def score_table(table: pd.DataFrame, by: Sequence[str] = WINDOW_KEYS, subsets: Sequence[str] = SUBSETS) -> pd.DataFrame:
    """예측 테이블을 by로 묶어 부분집합별 지표 블록(긴 형식: subset, by..., BLOCK_KEYS)을 만든다.

    skill·win_rate·*_naive는 같은 행의 지속성(y_now) 대비 값이다.
    """
    by = list(by)
    rows = []
    for key, g in table.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        target_cols = g["target_col"].unique()
        if len(target_cols) != 1:
            raise ValueError(f"한 묶음에 학습 대상 열이 여러 개입니다: {list(target_cols)}")
        target_col = target_cols[0]
        has_cc = bool(g["cc_now"].notna().any())
        masks = subset_masks(
            g["y_now"], g["y_true"], g["cc_now"] if has_cc else None, g["cc_true"] if has_cc else None
        )
        for s in subsets:
            m = masks[s]
            if m is None:
                block = {k: float("nan") for k in BLOCK_KEYS}
            else:
                block = forecast_metric_block(
                    g["y_true_t"], g["y_pred_t"], g["y_now_t"],
                    lambda a, c=target_col: inverse_target_col(c, a), mask=m,
                )
            rows.append({"subset": s, **dict(zip(by, key)), **block})
    return pd.DataFrame(rows, columns=["subset", *by, *BLOCK_KEYS])


def select_models(
    windows: pd.DataFrame,
    pooled: pd.DataFrame,
    baselines: Sequence[str] = DEFAULT_BASELINES,
    metric: str = "wape",
    subset: str = "all",
) -> pd.DataFrame:
    """KPI × horizon별 후보 비교와 선택(지표는 낮을수록 좋음).

    기준(ref_model)은 통합 지표가 가장 낮은 기준선이다. 학습 모델 중 통합 지표가 가장 낮은 하나(best_learned)만
    심사하며, 그 통합 지표가 기준보다 낮고 공통 창의 과반에서 기준보다 낮으면 eligible·chosen이다.
    아니면 기준을 고른다(둘째 학습 모델로 내려가지 않는다).
    """
    w = windows[windows["subset"] == subset]
    p = pooled[pooled["subset"] == subset]
    out = []
    for (kpi, h), g in p.groupby(["kpi", "horizon"], sort=False):
        base = g[g["model"].isin(baselines)].dropna(subset=[metric])
        if base.empty:
            raise ValueError(f"{kpi} h={h}: 기준선({', '.join(baselines)}) 결과가 없습니다")
        ref = base.loc[base[metric].idxmin()]
        ww = w[(w["kpi"] == kpi) & (w["horizon"] == h)]
        ref_w = ww[ww["model"] == ref["model"]].set_index("train_end")[metric]
        learned = g[~g["model"].isin(baselines)].dropna(subset=[metric])
        best_learned = learned.loc[learned[metric].idxmin(), "model"] if len(learned) else None
        rows = []
        for _, r in g.iterrows():
            mw = ww[ww["model"] == r["model"]].set_index("train_end")[metric]
            common = mw.index.intersection(ref_w.index)
            won = int((mw.loc[common] < ref_w.loc[common]).sum())
            is_base = r["model"] in baselines
            is_best = r["model"] == best_learned
            eligible = is_best and bool(r[metric] < ref[metric]) and won > len(common) / 2
            rows.append({
                "kpi": kpi, "horizon": h, "model": r["model"], "is_baseline": is_base,
                f"pooled_{metric}": r[metric], "ref_model": ref["model"], f"ref_{metric}": ref[metric],
                "windows_won": won, "n_windows": len(common), "best_learned": is_best, "eligible": eligible,
                "chosen": False,
            })
        elig = [x for x in rows if x["eligible"]]
        pick = min(elig, key=lambda x: x[f"pooled_{metric}"])["model"] if elig else ref["model"]
        for x in rows:
            x["chosen"] = x["model"] == pick
        out.extend(rows)
    return pd.DataFrame(out)


@dataclass
class BacktestResult:
    predictions: pd.DataFrame
    fits: pd.DataFrame
    windows: pd.DataFrame
    pooled: pd.DataFrame
    selection: pd.DataFrame
    config: Dict[str, Any] = field(default_factory=dict)

    def chosen(self) -> pd.DataFrame:
        """KPI × horizon별 선택된 후보 한 행."""
        return self.selection[self.selection["chosen"]].reset_index(drop=True)

    def summary(self) -> Dict[str, Any]:
        """커밋용 요약: 설정, 통합 지표(부분집합별 SUMMARY_KEYS), 창별 지표(전체 행), 선택표."""
        pooled = self.pooled[["subset", *POOLED_KEYS, *SUMMARY_KEYS]]
        windows = self.windows[self.windows["subset"] == "all"][["subset", *WINDOW_KEYS, *SUMMARY_KEYS]]
        return {
            "config": self.config,
            "pooled": _records(pooled),
            "windows": _records(windows),
            "selection": _records(self.selection),
        }

    def save(self, out_dir, predictions: bool = False) -> Dict[str, Path]:
        """backtest_{windows,pooled,selection,fits}.csv, backtest_config.json, backtest_summary.json
        (선택: 예측 테이블 parquet). 루트 .gitignore가 CSV를 무시하므로 커밋할 결과는 요약 JSON이다."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: Dict[str, Path] = {}
        for name in ("windows", "pooled", "selection", "fits"):
            paths[name] = out / f"backtest_{name}.csv"
            getattr(self, name).to_csv(paths[name], index=False, encoding="utf-8-sig")
        if predictions:
            paths["predictions"] = out / "backtest_predictions.parquet"
            self.predictions.to_parquet(paths["predictions"], index=False)
        paths["config"] = out / "backtest_config.json"
        paths["config"].write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")
        paths["summary"] = out / "backtest_summary.json"
        paths["summary"].write_text(json.dumps(self.summary(), ensure_ascii=False, indent=1), encoding="utf-8")
        return paths


def _records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """JSON용 행 목록: 월은 'YYYY-MM', NaN은 None, 실수는 소수 6자리."""
    out = []
    for rec in df.to_dict("records"):
        row = {}
        for k, v in rec.items():
            if isinstance(v, pd.Timestamp):
                v = v.strftime("%Y-%m")
            elif isinstance(v, (bool, np.bool_)):
                v = bool(v)
            elif isinstance(v, (int, np.integer)):
                v = int(v)
            elif isinstance(v, (float, np.floating)):
                v = None if not np.isfinite(v) else round(float(v), 6)
            row[k] = v
        out.append(row)
    return out


def run_backtest(
    panel: pd.DataFrame,
    candidates: Sequence[Any],
    *,
    tasks: Optional[Iterable[Task]] = None,
    horizons: Iterable[int] = (1, 2, 3),
    train_ends: Iterable = DEFAULT_TRAIN_ENDS,
    window: int = DEFAULT_WINDOW,
    embargo: bool = True,
    subsets: Sequence[str] = SUBSETS,
    baselines: Sequence[str] = DEFAULT_BASELINES,
    metric: str = "wape",
    time_col: str = "month",
    group_col: str = "segment_id",
) -> BacktestResult:
    """예측 테이블 → 창별·통합 지표 → 선택까지 한 번에."""
    cands = [as_forecaster(c) for c in candidates]
    tasks = list(tasks) if tasks is not None else default_tasks(panel, horizons)
    cuts = [to_month(c) for c in train_ends]
    fit_log: List[Dict[str, Any]] = []
    table = forecast_table(
        panel, cands, tasks=tasks, train_ends=cuts, window=window, embargo=embargo,
        time_col=time_col, group_col=group_col, fit_log=fit_log,
    )
    windows = score_table(table, WINDOW_KEYS, subsets)
    pooled = score_table(table, POOLED_KEYS, subsets)
    selection = select_models(windows, pooled, baselines=baselines, metric=metric)
    config = {
        "candidates": [c.name for c in cands],
        "baselines": list(baselines),
        "metric": metric,
        "train_ends": [c.strftime("%Y-%m") for c in cuts],
        "eval_months": {
            c.strftime("%Y-%m"): [shift_months(pd.Series([c]), k).iloc[0].strftime("%Y-%m") for k in range(1, window + 1)]
            for c in cuts
        },
        "window": window,
        "embargo": "label_month <= train_end + 1" if embargo else None,
        "tasks": [{"kpi": t.kpi, "target_col": t.target_col, "horizon": t.horizon} for t in tasks],
        "rows": int(len(table)),
    }
    return BacktestResult(table, pd.DataFrame(fit_log), windows, pooled, selection, config)
