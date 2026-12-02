"""모델 후보와 KPI × horizon 모델 선택표(model_registry.json).

후보 다섯 가지를 롤링 원점 백테스트(imradar.eval.backtest)로 비교한다.
- persistence(지속성, 레지스트리 타입 naive), seasonal_naive(계절 나이브): 학습 없음
- lgbm_level_log, lgbm_delta_log, lgbm_delta_raw_l1: LightGBM 학습 대상 모드(models.forecast_lgbm)
선택 규칙은 eval.backtest.select_models(통합 원화 WAPE가 가장 낮은 학습 모델이 최선 기준선보다 낮고 창 과반에서
이기면 채택, 아니면 그 기준선). 선택 결과는 model_registry.json에 KPI × horizon마다 타입과 근거 지표로 남고,
학습 단계(pipelines.forecasting.train_models)가 이 파일을 읽어 채택된 학습 모델만 학습한다.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.eval.baselines import BASELINES
from imradar.eval.frames import Task
from imradar.features.kpi import TARGET_COLS
from imradar.features.version import FEATURE_VERSION
from imradar.models.forecast_lgbm import TARGET_MODES, ForecastModel, fit_lgbm_frame, predict_with_model

# 후보 이름 → 레지스트리 타입과 학습 대상 모드
CANDIDATE_SPECS: Dict[str, Dict[str, Optional[str]]] = {
    "persistence": {"type": "naive", "target_mode": None},
    "seasonal_naive": {"type": "seasonal_naive", "target_mode": None},
    **{f"lgbm_{m}": {"type": "lgbm", "target_mode": m} for m in TARGET_MODES},
}
DEFAULT_CANDIDATES = tuple(CANDIDATE_SPECS)
LEARNED_CANDIDATES = tuple(n for n, s in CANDIDATE_SPECS.items() if s["type"] == "lgbm")
REGISTRY_TYPES = ("naive", "seasonal_naive", "lgbm")
SELECTION_RULE = (
    "KPI × horizon마다 학습 모델 중 통합(창 합산) 원화 WAPE가 가장 낮은 모델이 최선 기준선(지속성·계절 나이브 중 "
    "통합 WAPE가 낮은 쪽)보다 통합 WAPE가 낮고 학습 종료월 창의 과반에서 기준선보다 WAPE가 낮으면 채택, 아니면 그 기준선"
)
# 근거로 남기는 통합 지표(부분집합, 지표)
EVIDENCE_KEYS = (
    ("all", "wape"), ("all", "sum_ratio"), ("all", "r2"),
    ("obs", "wape"), ("pos", "medae_log"), ("pos", "win_rate"),
)
MODEL_REGISTRY_NAME = "model_registry.json"


class LgbmCandidate:
    """LightGBM 학습 대상 모드 하나를 백테스트 후보로 쓴다(학습은 fit_lgbm_frame, 트리 수 선택 포함)."""

    output_scale = "target"

    def __init__(self, target_mode: str, cfg: Optional[RadarConfig] = None,
                 categorical_cols: Optional[Sequence[str]] = None, name: Optional[str] = None, log: bool = False):
        if target_mode not in TARGET_MODES:
            raise ValueError(f"target_mode는 {TARGET_MODES} 중 하나입니다: {target_mode}")
        self.target_mode = target_mode
        self.cfg = cfg or RadarConfig()
        self.categorical_cols = list(categorical_cols) if categorical_cols is not None else list(self.cfg.segment_keys)
        self.name = name or f"lgbm_{target_mode}"
        self.log = log
        self.model: Optional[ForecastModel] = None
        self.fit_info: Dict[str, Any] = {}

    def fit(self, train: pd.DataFrame, task: Task) -> "LgbmCandidate":
        t0 = time.time()
        self.model = fit_lgbm_frame(
            train, task.target_col, task.horizon, target_mode=self.target_mode,
            categorical_cols=self.categorical_cols, cfg=self.cfg,
        )
        self.fit_info = {"n_iter": self.model.n_iter, "val_months": ",".join(self.model.val_months or ())}
        if self.log:
            print(f"  {self.name} {task.kpi} h={task.horizon} 학습 {len(train)}행(~{self.model.train_end}) "
                  f"→ 트리 {self.model.n_iter} ({time.time() - t0:.0f}s)", flush=True)
        return self

    def predict(self, frame: pd.DataFrame, task: Task) -> np.ndarray:
        if self.model is None:
            raise RuntimeError(f"{self.name}: fit 전에 predict를 불렀습니다")
        return predict_with_model(self.model, frame)


def make_candidate(name: str, cfg: Optional[RadarConfig] = None, log: bool = False):
    """후보 이름으로 예측기를 만든다. log면 학습 모델이 학습마다 한 줄을 출력한다."""
    if name in BASELINES:
        return BASELINES[name]()
    spec = CANDIDATE_SPECS.get(name)
    if spec is None or spec["type"] != "lgbm":
        raise KeyError(f"알 수 없는 후보: {name} (가능: {', '.join(CANDIDATE_SPECS)})")
    return LgbmCandidate(spec["target_mode"], cfg=cfg, name=name, log=log)


def _f(v) -> Optional[float]:
    if v is None:
        return None
    v = float(v)
    return round(v, 6) if np.isfinite(v) else None


def selection_table(selection: pd.DataFrame, pooled: pd.DataFrame, metric: str = "wape") -> pd.DataFrame:
    """select_models 출력에 통합 근거 지표(EVIDENCE_KEYS) 열을 붙인 표(model_selection.csv)."""
    out = selection.copy()
    for subset, key in EVIDENCE_KEYS:
        p = pooled[pooled["subset"] == subset][["model", "kpi", "horizon", key]]
        col = key if subset == "all" else f"{subset}_{key}"
        if col == metric or col in out.columns:
            continue
        out = out.merge(p.rename(columns={key: col}), on=["model", "kpi", "horizon"], how="left")
    out["registry_type"] = out["model"].map(lambda m: CANDIDATE_SPECS.get(m, {}).get("type"))
    out["target_mode"] = out["model"].map(lambda m: CANDIDATE_SPECS.get(m, {}).get("target_mode"))
    return out


def rolling_metrics_table(windows: pd.DataFrame, pooled: pd.DataFrame) -> pd.DataFrame:
    """창별 지표와 통합 지표를 한 표로(rolling_metrics.csv). 통합 행의 train_end는 'pooled'."""
    w = windows.copy()
    w["train_end"] = pd.to_datetime(w["train_end"]).dt.strftime("%Y-%m")
    p = pooled.copy()
    p.insert(p.columns.get_loc("horizon") + 1, "train_end", "pooled")
    return pd.concat([w, p[w.columns]], ignore_index=True)


def build_model_registry(
    selection: pd.DataFrame,
    pooled: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    metric: str = "wape",
    targets: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """선택표 → model_registry.json 내용. models는 KPI × horizon마다 선택한 후보·타입·근거 지표."""
    targets = TARGET_COLS if targets is None else targets
    config = dict(config or {})
    models: List[Dict[str, Any]] = []
    for (kpi, h), g in selection.groupby(["kpi", "horizon"], sort=False):
        chosen = g[g["chosen"]]
        if len(chosen) != 1:
            raise ValueError(f"{kpi} h={h}: 선택된 후보가 {len(chosen)}개입니다")
        c = chosen.iloc[0]
        spec = CANDIDATE_SPECS.get(c["model"])
        if spec is None:
            raise ValueError(f"{kpi} h={h}: 레지스트리에 없는 후보 {c['model']}")
        best = g[g["best_learned"]] if "best_learned" in g.columns else g.iloc[0:0]
        evidence = {}
        for _, r in g.iterrows():
            row = {}
            for subset, key in EVIDENCE_KEYS:
                p = pooled[(pooled["subset"] == subset) & (pooled["model"] == r["model"])
                           & (pooled["kpi"] == kpi) & (pooled["horizon"] == h)]
                row[key if subset == "all" else f"{subset}_{key}"] = _f(p[key].iloc[0]) if len(p) else None
            row["windows_won"] = int(r["windows_won"])
            evidence[r["model"]] = row
        models.append({
            "kpi": kpi,
            "horizon": int(h),
            "target_col": targets.get(kpi),
            "candidate": c["model"],
            "type": spec["type"],
            "target_mode": spec["target_mode"],
            f"pooled_{metric}": _f(c[f"pooled_{metric}"]),
            "ref_model": c["ref_model"],
            f"ref_{metric}": _f(c[f"ref_{metric}"]),
            "best_learned": best.iloc[0]["model"] if len(best) else None,
            f"best_learned_{metric}": _f(best.iloc[0][f"pooled_{metric}"]) if len(best) else None,
            "best_learned_windows_won": int(best.iloc[0]["windows_won"]) if len(best) else None,
            "n_windows": int(c["n_windows"]),
            "evidence": evidence,
        })
    return {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feature_version": FEATURE_VERSION,
        "rule": SELECTION_RULE,
        "metric": metric,
        "subset": "all",
        "train_ends": config.get("train_ends"),
        "window": config.get("window"),
        "embargo": config.get("embargo"),
        "candidates": config.get("candidates"),
        "panel_path": config.get("panel_path"),
        "models": models,
    }


def write_selection_outputs(
    selection: pd.DataFrame,
    windows: pd.DataFrame,
    pooled: pd.DataFrame,
    *,
    backtest_dir,
    registry_json=None,
    config: Optional[Dict[str, Any]] = None,
    metric: str = "wape",
) -> Dict[str, Path]:
    """model_selection.csv, rolling_metrics.csv(backtest_dir)와 model_registry.json(registry_json, 주면)."""
    out = Path(backtest_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"model_selection": out / "model_selection.csv", "rolling_metrics": out / "rolling_metrics.csv"}
    selection_table(selection, pooled, metric).to_csv(paths["model_selection"], index=False, encoding="utf-8-sig")
    rolling_metrics_table(windows, pooled).to_csv(paths["rolling_metrics"], index=False, encoding="utf-8-sig")
    if registry_json:
        reg = build_model_registry(selection, pooled, config, metric)
        paths["model_registry"] = Path(registry_json)
        paths["model_registry"].parent.mkdir(parents=True, exist_ok=True)
        paths["model_registry"].write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    return paths


def registry_entry_spec(entry: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """선택표 항목의 (레지스트리 타입, 학습 대상 모드). 잘못된 값이면 ValueError."""
    kind = entry.get("type")
    mode = entry.get("target_mode")
    if kind not in REGISTRY_TYPES:
        raise ValueError(f"{entry.get('kpi')} h={entry.get('horizon')}: 알 수 없는 모델 타입 {kind}")
    if kind == "lgbm" and mode not in TARGET_MODES:
        raise ValueError(f"{entry.get('kpi')} h={entry.get('horizon')}: 알 수 없는 target_mode {mode}")
    return kind, (mode if kind == "lgbm" else None)


def load_model_registry(path) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """model_registry.json → {(KPI, horizon): 항목}. 파일이 없으면 FileNotFoundError."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"모델 선택표가 없습니다: {path}. scripts/backtest_models.py --registry_json {path} 로 "
            "롤링 원점 백테스트 선택표를 먼저 만드세요."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for entry in data.get("models", []):
        registry_entry_spec(entry)
        out[(entry["kpi"], int(entry["horizon"]))] = entry
    return out


def fixed_selection(choices: Dict[Tuple[str, int], str], targets: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """후보 이름을 직접 정한 선택표(테스트·수동 지정용). {(KPI, h): 후보 이름} → model_registry.json 내용."""
    targets = TARGET_COLS if targets is None else targets
    models = []
    for (kpi, h), name in choices.items():
        spec = CANDIDATE_SPECS[name]
        models.append({"kpi": kpi, "horizon": int(h), "target_col": targets.get(kpi), "candidate": name,
                       "type": spec["type"], "target_mode": spec["target_mode"]})
    return {"feature_version": FEATURE_VERSION, "rule": "fixed", "models": models}
