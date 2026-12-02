"""학습·예측 단계: 모델 학습 또는 로드, 다음 1~3개월 예측.

모델 레지스트리는 {(KPI 이름, horizon): {"type": "lgbm", "model": ForecastModel}}이다.
predict_model은 학습 대상 척도(log1p/signed log1p)의 예측을 돌려주며, 경보 백테스트도 이 함수를 쓴다.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.features.kpi import inverse_target_transform
from imradar.features.version import FEATURE_VERSION, check_model_feature_cols, check_model_feature_version
from imradar.models.forecast_lgbm import ForecastModel, evaluate_forecast, predict_with_model, train_lgbm_forecast
from imradar.utils import month_add

ModelEntry = Dict[str, Any]
ModelRegistry = Dict[Tuple[str, int], ModelEntry]


@dataclass
class TrainResult:
    registry: ModelRegistry
    metrics: pd.DataFrame
    loaded: List[str] = field(default_factory=list)
    trained: List[str] = field(default_factory=list)


def model_file_name(kpi: str, horizon: int, model_type: str) -> str:
    return f"{model_type}_{kpi}_h{horizon}.pkl"


def predict_model(model_entry: ModelEntry, df: pd.DataFrame) -> np.ndarray:
    """레지스트리 항목으로 df 각 행의 예측(학습 대상 척도)을 낸다."""
    return predict_with_model(model_entry["model"], df)


def as_lgbm_forecast(model_entry: ModelEntry, kpi: str, horizon: int) -> Optional[ForecastModel]:
    """피처 기여도 설명용 LightGBM 모델."""
    if model_entry["type"] == "lgbm":
        return model_entry["model"]
    return None


def _load_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def train_models(
    panel_fe: pd.DataFrame,
    model_targets: Dict[str, str],
    cfg: RadarConfig,
    *,
    save_dir: str,
    load_dir: Optional[str] = None,
    skip_train: bool = False,
    train_end: Optional[pd.Timestamp] = None,
    test_start: Optional[pd.Timestamp] = None,
    test_end: Optional[pd.Timestamp] = None,
    panel_feature_version: str = FEATURE_VERSION,
    on_saved: Optional[Callable[[str], None]] = None,
) -> TrainResult:
    """KPI × horizon마다 모델을 학습해 save_dir에 저장하고 평가한다.

    skip_train이면 학습하지 않고 load_dir(기본 save_dir)에서 읽는다. 모델 파일이 없으면
    FileNotFoundError, 모델의 피처 버전이 panel_feature_version과 다르거나 모델 피처 열이 panel_fe에 없으면
    FeatureVersionMismatch를 낸다.
    """
    load_dir = load_dir or save_dir

    def _saved(path: str) -> None:
        if on_saved is not None:
            on_saved(path)

    def _load(path: str) -> Any:
        model = _load_pickle(path)
        check_model_feature_version(model, panel_feature_version, label=os.path.basename(path))
        check_model_feature_cols(model, panel_fe.columns, label=os.path.basename(path))
        loaded.append(path)
        return model

    registry: ModelRegistry = {}
    metrics_rows = []
    loaded: List[str] = []
    trained: List[str] = []
    categorical_cols = cfg.segment_keys

    print("[6/8] Train forecasting models")
    for kpi, tgt_col in model_targets.items():
        if tgt_col not in panel_fe.columns:
            continue
        for h in cfg.horizons:
            if skip_train:
                model_path = os.path.join(load_dir, model_file_name(kpi, h, "lgbm"))
                if not os.path.exists(model_path):
                    raise FileNotFoundError(
                        f"--skip_train: 모델 파일이 없습니다: {model_path}. "
                        "다른 폴더의 모델을 쓰려면 --model_dir를 주세요."
                    )
                fm = _load(model_path)
            else:
                fm = train_lgbm_forecast(
                    panel_fe,
                    kpi_col=tgt_col,
                    horizon=h,
                    categorical_cols=categorical_cols,
                    train_end_month=train_end,
                )
                model_path = os.path.join(save_dir, model_file_name(kpi, h, "lgbm"))
                with open(model_path, "wb") as f:
                    pickle.dump(fm, f)
                trained.append(model_path)
                _saved(model_path)
                met = evaluate_forecast(panel_fe, fm, test_start_month=test_start, test_end_month=test_end)
                met.update({"kpi": kpi, "target_col": tgt_col, "horizon": h})
                metrics_rows.append(met)
            registry[(kpi, h)] = {"type": "lgbm", "model": fm}

    metrics = pd.DataFrame(metrics_rows)
    if not metrics.empty:
        metrics = metrics.sort_values(["kpi", "horizon"])
    return TrainResult(registry=registry, metrics=metrics, loaded=loaded, trained=trained)


def predict_next(
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    model_targets: Dict[str, str],
    cfg: RadarConfig,
    *,
    segment_meta: pd.DataFrame,
) -> pd.DataFrame:
    """패널 마지막 달 행으로 다음 1~3개월을 예측한다. 예측은 모델 출력을 원 척도로 되돌린 값 그대로다(사후 보정 없음).

    반환: segment_id, pred_month, KPI별 원 단위 예측 열(KPI 이름). pred_month마다 세그먼트 한 행.
    """
    last_month = panel_fe["month"].max()
    latest_rows = panel_fe[panel_fe["month"] == last_month]
    per_kpi = []
    for kpi in model_targets:
        frames = []
        for h in cfg.horizons:
            model_entry = registry.get((kpi, h))
            if model_entry is None:
                continue
            frames.append(pd.DataFrame({
                "segment_id": latest_rows["segment_id"].values,
                "pred_month": month_add(last_month, h),
                kpi: inverse_target_transform(kpi, predict_model(model_entry, latest_rows)),
            }))
        if frames:
            per_kpi.append(pd.concat(frames, ignore_index=True))
    if not per_kpi:
        return pd.DataFrame()
    fc = per_kpi[0]
    for t in per_kpi[1:]:
        fc = fc.merge(t, on=["segment_id", "pred_month"], how="outer")
    return fc
