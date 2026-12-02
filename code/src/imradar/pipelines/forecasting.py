"""학습·예측 단계: 모델 선택표대로 모델을 학습 또는 로드하고, 다음 1~3개월을 예측한다.

모델 레지스트리는 {(KPI 이름, horizon): 항목}이고 항목은 {"type", "model", "kpi", "target_col", "horizon", "candidate"}다.
- type "lgbm": model은 ForecastModel(학습 대상 모드 level_log·delta_log·delta_raw_l1)
- type "naive"(지속성 y(t+h)=y(t)), "seasonal_naive"(y(t+h-12), 없으면 지속성): 학습 없음, model은 None
어떤 타입을 쓸지는 롤링 원점 백테스트로 만든 선택표(model_registry.json, models.selection)가 정한다.

모델은 세 벌이다(TrainResult).
- eval: 학습 <= train_end(기본 test_start 직전 달). 홀드아웃 지표(forecast_metrics.csv)와 evaluate_models용.
- asof: 경보 대상 월 M의 1개월 예측이 표본 외가 되도록 라벨 <= M-1(원점월 <= M-2)로 학습. h=1, 학습 모델 KPI만.
- prod: 라벨이 있는 모든 행으로 학습. 다음 1~3개월 예측(predict_next)용.
pkl은 <models>/eval/, <models>/asof/, <models>/prod/ 아래 lgbm_{KPI}_h{h}.pkl. 기준선 타입은 pkl 없이 선택표 항목만 쓴다.
predict_model은 학습 대상 척도(log1p/signed log1p) 예측을 돌려준다.
"""

from __future__ import annotations

import os
import pickle
import shutil
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.eval.frames import evaluate_predictions, shift_months
from imradar.features.eligibility import restrict_to_observed
from imradar.features.kpi import inverse_target_col
from imradar.features.version import FEATURE_VERSION, check_model_feature_cols, check_model_feature_version
from imradar.models.forecast_lgbm import ForecastModel, predict_with_model, train_lgbm_forecast
from imradar.models.selection import MODEL_REGISTRY_NAME, load_model_registry, registry_entry_spec
from imradar.utils import month_add

ModelEntry = Dict[str, Any]
ModelRegistry = Dict[Tuple[str, int], ModelEntry]

BASELINE_TYPES = ("naive", "seasonal_naive")
ROLES = ("eval", "asof", "prod")
# 다음 달 예측 출력(긴 형식). base_month는 예측 기준월(패널 마지막 달), target_month = base_month + horizon
FORECAST_COLS = ["segment_id", "base_month", "target_month", "horizon", "kpi", "pred", "model_type"]


@dataclass
class TrainResult:
    eval: ModelRegistry
    asof: ModelRegistry
    prod: ModelRegistry
    metrics: pd.DataFrame
    selection: Dict[Tuple[str, int], Dict[str, Any]] = field(default_factory=dict)
    selection_path: Optional[str] = None
    alert_month: Optional[pd.Timestamp] = None  # asof 모델이 표본 외인 경보 대상 월
    loaded: List[str] = field(default_factory=list)
    trained: List[str] = field(default_factory=list)


def model_file_name(kpi: str, horizon: int, model_type: str = "lgbm") -> str:
    return f"{model_type}_{kpi}_h{horizon}.pkl"


def model_path(models_dir: str, role: str, kpi: str, horizon: int) -> str:
    """<models_dir>/<role>/lgbm_{kpi}_h{h}.pkl"""
    if role not in ROLES:
        raise ValueError(f"role은 {ROLES} 중 하나입니다: {role}")
    return os.path.join(models_dir, role, model_file_name(kpi, horizon))


def baseline_entry(kind: str, kpi: str, target_col: str, horizon: int) -> ModelEntry:
    if kind not in BASELINE_TYPES:
        raise ValueError(f"기준선 타입은 {BASELINE_TYPES} 중 하나입니다: {kind}")
    candidate = "persistence" if kind == "naive" else kind
    return {"type": kind, "model": None, "kpi": kpi, "target_col": target_col, "horizon": int(horizon),
            "candidate": candidate}


def lgbm_entry(fm: ForecastModel, kpi: str) -> ModelEntry:
    mode = getattr(fm, "target_mode", "level_log") or "level_log"
    return {"type": "lgbm", "model": fm, "kpi": kpi, "target_col": fm.kpi, "horizon": int(fm.horizon),
            "candidate": f"lgbm_{mode}"}


def model_label(entry: ModelEntry) -> str:
    """출력 model_type: naive, seasonal_naive, lgbm_level_log, lgbm_delta_log, lgbm_delta_raw_l1."""
    if entry["type"] == "lgbm":
        return f"lgbm_{getattr(entry['model'], 'target_mode', 'level_log') or 'level_log'}"
    return entry["type"]


def _entry_target_col(entry: ModelEntry) -> str:
    if entry.get("target_col"):
        return entry["target_col"]
    if entry.get("model") is not None:
        return entry["model"].kpi
    raise KeyError("레지스트리 항목에 target_col이 없습니다")


def _seasonal_values(df: pd.DataFrame, target_col: str, horizon: int, panel: pd.DataFrame,
                     time_col: str = "month", group_col: str = "segment_id") -> np.ndarray:
    """df 각 행(원점월 t)의 같은 세그먼트 t+h-12월 값(panel에서 찾음). 없으면 t 값(지속성)."""
    src = pd.DataFrame({
        group_col: panel[group_col].to_numpy(),
        "__m": shift_months(panel[time_col], 12 - horizon).to_numpy(),
        "__v": panel[target_col].to_numpy(dtype="float64"),
    })
    left = pd.DataFrame({group_col: df[group_col].to_numpy(), "__m": shift_months(df[time_col], 0).to_numpy()})
    got = left.merge(src, on=[group_col, "__m"], how="left")["__v"].to_numpy()
    now = df[target_col].to_numpy(dtype="float64")
    return np.where(np.isnan(got), now, got)


def predict_model(model_entry: ModelEntry, df: pd.DataFrame, panel: Optional[pd.DataFrame] = None) -> np.ndarray:
    """레지스트리 항목으로 df 각 행(원점월 t)의 t+h 예측(학습 대상 척도)을 낸다.

    seasonal_naive는 t+h-12월 값을 panel에서 찾는다(panel이 없으면 ValueError).
    """
    kind = model_entry["type"]
    if kind == "lgbm":
        return predict_with_model(model_entry["model"], df)
    target_col = _entry_target_col(model_entry)
    if kind == "naive":
        return df[target_col].to_numpy(dtype="float64")
    if kind == "seasonal_naive":
        if panel is None:
            raise ValueError("seasonal_naive 예측에는 1년 전 값을 찾을 panel이 필요합니다")
        return _seasonal_values(df, target_col, int(model_entry["horizon"]), panel)
    raise ValueError(f"알 수 없는 모델 타입: {kind}")


def as_lgbm_forecast(model_entry: ModelEntry, kpi: str, horizon: int) -> Optional[ForecastModel]:
    """피처 기여도 설명용 LightGBM 모델. 기준선 타입이면 None."""
    if model_entry["type"] == "lgbm":
        return model_entry["model"]
    return None


def check_out_of_sample(entry: ModelEntry, month, label: str = "") -> None:
    """학습 모델이 대상 월 month의 라벨을 학습했으면 ValueError. 기준선과 학습 범위를 모르는 옛 모델은 통과."""
    if entry["type"] != "lgbm":
        return
    label_end = getattr(entry["model"], "label_end", None)
    if label_end is not None and pd.Timestamp(label_end) >= pd.Timestamp(month):
        raise ValueError(
            f"{label}: 학습 라벨이 {label_end}까지라 {_month_str(month)} 예측은 표본 외가 아닙니다. "
            "경보에는 TrainResult.asof를 쓰세요."
        )


def predict_for_month(
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    kpi: str,
    month: pd.Timestamp,
    horizon: int = 1,
) -> Optional[pd.DataFrame]:
    """대상 월 month의 표본 외 예측: month - horizon 행에 (kpi, horizon) 항목을 적용한 원 단위 값. 없으면 None.

    기준선이면 지속성 y(month-h), 계절 나이브 y(month-12). 학습 모델이 month의 라벨을 학습했으면
    ValueError(check_out_of_sample). 경보에는 TrainResult.asof를 넘긴다.
    반환 열: segment_id, month(=대상 월), pred_{kpi}
    """
    entry = registry.get((kpi, horizon))
    if entry is None:
        return None
    check_out_of_sample(entry, month, label=f"{kpi} h={horizon}")
    base_rows = panel_fe[panel_fe["month"] == month_add(month, -horizon)]
    y_hat = predict_model(entry, base_rows, panel=panel_fe)
    return pd.DataFrame({
        "segment_id": base_rows["segment_id"].values,
        "month": month,
        f"pred_{kpi}": inverse_target_col(_entry_target_col(entry), y_hat),
    })


def forecasts_for_month(
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    month: pd.Timestamp,
    kpis=None,
    horizon: int = 1,
) -> pd.DataFrame:
    """대상 월 month의 KPI별 표본 외 예측(경보 단계 입력). FORECAST_COLS 긴 형식, base_month = month - horizon.

    kpis 기본은 레지스트리의 KPI 전부. 항목이 없는 KPI는 빠진다. 세그먼트는 base_month의 패널 행 전부.
    """
    month = pd.Timestamp(month)
    kpis = list(dict.fromkeys(k for k, h in registry if h == horizon)) if kpis is None else list(kpis)
    parts = []
    for kpi in kpis:
        got = predict_for_month(panel_fe, registry, kpi, month, horizon)
        if got is None:
            continue
        parts.append(pd.DataFrame({
            "segment_id": got["segment_id"].to_numpy(),
            "base_month": month_add(month, -horizon),
            "target_month": month,
            "horizon": int(horizon),
            "kpi": kpi,
            "pred": got[f"pred_{kpi}"].to_numpy(),
            "model_type": model_label(registry[(kpi, horizon)]),
        }))
    if not parts:
        return pd.DataFrame(columns=FORECAST_COLS)
    return pd.concat(parts, ignore_index=True)[FORECAST_COLS]


def _load_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def _month_str(m) -> Optional[str]:
    return None if m is None else pd.Timestamp(m).strftime("%Y-%m")


def train_models(
    panel_fe: pd.DataFrame,
    model_targets: Dict[str, str],
    cfg: RadarConfig,
    *,
    selection,
    save_dir: str,
    load_dir: Optional[str] = None,
    skip_train: bool = False,
    train_end: Optional[pd.Timestamp] = None,
    test_start: Optional[pd.Timestamp] = None,
    test_end: Optional[pd.Timestamp] = None,
    alert_month: Optional[pd.Timestamp] = None,
    panel_feature_version: str = FEATURE_VERSION,
    on_saved: Optional[Callable[[str], None]] = None,
) -> TrainResult:
    """선택표(selection: model_registry.json 경로 또는 load_model_registry 결과)대로 KPI × horizon 모델 세 벌을 만든다.

    학습 모델로 선택된 항목만 학습해 save_dir/{eval,asof,prod}에 저장한다. skip_train이면 load_dir(기본 save_dir)
    에서 읽는다. eval은 train_end가 있을 때만 만들고 [test_start, test_end] 원점월 지표(metrics)를 낸다.
    asof는 alert_month(기본 패널 마지막 달) M에 대해 라벨 <= M-1로 학습한 h=1 모델이다.
    모델 파일이 없으면 FileNotFoundError, 피처 버전·열이 맞지 않으면 FeatureVersionMismatch,
    읽은 모델의 학습 대상 모드가 선택표와 다르거나 asof 모델이 M의 라벨을 학습했거나 train_end >= test_start면
    ValueError.
    """
    load_dir = load_dir or save_dir
    if train_end is not None and test_start is not None and pd.Timestamp(train_end) >= pd.Timestamp(test_start):
        # 원점월 test_start의 라벨까지 학습하면 홀드아웃 지표(forecast_metrics.csv)가 표본 내 값이 된다
        raise ValueError(
            f"평가용 모델 학습 종료({_month_str(train_end)})가 test_start({_month_str(test_start)}) 이후입니다. "
            "--train_end를 --test_start 이전 달로 주세요."
        )
    selection_path = None
    if not isinstance(selection, dict):
        selection_path = str(selection)
        if skip_train and not os.path.exists(selection_path):
            raise FileNotFoundError(
                f"--skip_train: 모델 선택표가 없습니다: {selection_path}. 다른 폴더의 모델을 쓰려면 --model_dir를 주세요."
            )
        selection = load_model_registry(selection)
    alert_month = pd.Timestamp(alert_month) if alert_month is not None else panel_fe["month"].max()
    asof_end = month_add(alert_month, -2)  # 원점월 <= M-2, 라벨 <= M-1

    loaded: List[str] = []
    trained: List[str] = []
    regs: Dict[str, ModelRegistry] = {r: {} for r in ROLES}
    metrics_rows = []
    categorical_cols = cfg.segment_keys

    def _load(path: str, mode: str) -> ForecastModel:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"--skip_train: 모델 파일이 없습니다: {path}. 다른 폴더의 모델을 쓰려면 --model_dir를 주세요."
            )
        fm = _load_pickle(path)
        label = os.path.relpath(path, load_dir)
        check_model_feature_version(fm, panel_feature_version, label=label)
        check_model_feature_cols(fm, panel_fe.columns, label=label)
        got = getattr(fm, "target_mode", "level_log") or "level_log"
        if got != mode:
            raise ValueError(f"{label}: 학습 대상 모드 {got}이 선택표({mode})와 다릅니다")
        loaded.append(path)
        return fm

    def _train(tgt_col: str, h: int, mode: str, end, path: str) -> ForecastModel:
        fm = train_lgbm_forecast(panel_fe, kpi_col=tgt_col, horizon=h, categorical_cols=categorical_cols,
                                 train_end_month=end, cfg=cfg, target_mode=mode)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fm.save(path)
        trained.append(path)
        if on_saved is not None:
            on_saved(path)
        return fm

    print("[6/8] Train or load forecasting models (model_registry.json)")
    for kpi, tgt_col in model_targets.items():
        if tgt_col not in panel_fe.columns:
            continue
        for h in cfg.horizons:
            spec = selection.get((kpi, h))
            if spec is None:
                raise KeyError(f"모델 선택표에 {kpi} h={h} 항목이 없습니다({selection_path or '선택표'})")
            kind, mode = registry_entry_spec(spec)
            if kind in BASELINE_TYPES:
                entry = baseline_entry(kind, kpi, tgt_col, h)
                for role in ROLES:
                    if role != "asof" or h == 1:
                        regs[role][(kpi, h)] = entry
                if train_end is not None and not skip_train:
                    met = evaluate_predictions(
                        panel_fe, tgt_col, h, lambda d, e=entry: predict_model(e, d, panel=panel_fe),
                        test_start_month=test_start, test_end_month=test_end,
                    )
                    metrics_rows.append({**met, "kpi": kpi, "target_col": tgt_col, "horizon": h,
                                         "model_type": model_label(entry)})
                continue

            roles = ["prod"] + (["eval"] if train_end is not None else []) + (["asof"] if h == 1 else [])
            for role in roles:
                if skip_train:
                    fm = _load(model_path(load_dir, role, kpi, h), mode)
                else:
                    end = {"prod": None, "eval": train_end, "asof": asof_end}[role]
                    fm = _train(tgt_col, h, mode, end, model_path(save_dir, role, kpi, h))
                if role == "asof":
                    label_end = getattr(fm, "label_end", None)
                    if label_end is None or pd.Timestamp(label_end) >= alert_month:
                        raise ValueError(
                            f"asof/{model_file_name(kpi, h)}: 학습 라벨({label_end})이 경보 대상 월 "
                            f"{_month_str(alert_month)} 이후라 표본 외 예측이 아닙니다. 다시 학습하세요."
                        )
                regs[role][(kpi, h)] = lgbm_entry(fm, kpi)
                if role == "eval" and not skip_train:
                    met = evaluate_predictions(
                        panel_fe, tgt_col, h, lambda d, f=fm: predict_with_model(f, d),
                        test_start_month=test_start, test_end_month=test_end,
                    )
                    metrics_rows.append({**met, "kpi": kpi, "target_col": tgt_col, "horizon": h,
                                         "model_type": model_label(regs[role][(kpi, h)]),
                                         "n_iter": fm.n_iter, "train_end": fm.train_end})

    if selection_path and not skip_train:
        dst = os.path.join(save_dir, MODEL_REGISTRY_NAME)
        if not (os.path.exists(dst) and os.path.samefile(selection_path, dst)):
            os.makedirs(save_dir, exist_ok=True)
            shutil.copyfile(selection_path, dst)
        if on_saved is not None:
            on_saved(dst)

    metrics = pd.DataFrame(metrics_rows)
    if not metrics.empty:
        metrics = metrics.sort_values(["kpi", "horizon"]).reset_index(drop=True)
    return TrainResult(
        eval=regs["eval"], asof=regs["asof"], prod=regs["prod"], metrics=metrics, selection=selection,
        selection_path=selection_path, alert_month=alert_month, loaded=loaded, trained=trained,
    )


def predict_next(
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    model_targets: Dict[str, str],
    cfg: RadarConfig,
    *,
    base_month: Optional[pd.Timestamp] = None,
    observed_only: bool = True,
) -> pd.DataFrame:
    """base_month(기본 패널 마지막 달) 행으로 다음 1~3개월을 예측한다(registry에는 TrainResult.prod).

    반환(FORECAST_COLS, 긴 형식): segment_id, base_month, target_month, horizon, kpi, pred(원 단위, 백만원),
    model_type. observed_only면 base_month에 관측된(고객 > 0) 세그먼트만. 예측은 모델 출력을 원 척도로
    되돌린 값 그대로다(사후 보정 없음).
    """
    base_month = pd.Timestamp(base_month) if base_month is not None else panel_fe["month"].max()
    rows = panel_fe[panel_fe["month"] == base_month]
    if observed_only:
        rows = restrict_to_observed(rows, panel_fe, base_month)
    parts = []
    for kpi in model_targets:
        for h in cfg.horizons:
            entry = registry.get((kpi, h))
            if entry is None:
                continue
            y_hat = predict_model(entry, rows, panel=panel_fe)
            parts.append(pd.DataFrame({
                "segment_id": rows["segment_id"].to_numpy(),
                "base_month": base_month,
                "target_month": month_add(base_month, h),
                "horizon": int(h),
                "kpi": kpi,
                "pred": inverse_target_col(_entry_target_col(entry), y_hat),
                "model_type": model_label(entry),
            }))
    if not parts:
        return pd.DataFrame(columns=FORECAST_COLS)
    return pd.concat(parts, ignore_index=True)[FORECAST_COLS]


def forecasts_wide(fc: pd.DataFrame) -> pd.DataFrame:
    """긴 형식 예측 → segment_id, pred_month, KPI별 열(추천·대시보드 입력 형식). 대상 월마다 세그먼트 한 행."""
    if fc.empty:
        return pd.DataFrame(columns=["segment_id", "pred_month"])
    wide = fc.pivot_table(index=["segment_id", "target_month"], columns="kpi", values="pred", aggfunc="first")
    wide = wide.reset_index().rename(columns={"target_month": "pred_month"})
    wide.columns.name = None
    kpis = [k for k in dict.fromkeys(fc["kpi"]) if k in wide.columns]
    return wide[["segment_id", "pred_month", *kpis]].sort_values(["pred_month", "segment_id"]).reset_index(drop=True)
