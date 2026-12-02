"""학습·예측 단계: 모델 학습 또는 로드, 다음 1~3개월 예측.

모델 레지스트리는 {(KPI 이름, horizon): {"type": "lgbm" | "ensemble", "model": 모델 객체}}이다.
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
from imradar.features.lags import add_lag_features
from imradar.features.version import FEATURE_VERSION, check_model_feature_cols, check_model_feature_version
from imradar.models.forecast_ensemble import (
    ENSEMBLE_DEPS_AVAILABLE,
    evaluate_ensemble,
    predict_ensemble,
    train_ensemble_forecast,
)
from imradar.models.forecast_lgbm import ForecastModel, evaluate_forecast, predict_with_model, train_lgbm_forecast
from imradar.models.hierarchical import reconcile_forecasts
from imradar.utils import month_add

ModelEntry = Dict[str, Any]
ModelRegistry = Dict[Tuple[str, int], ModelEntry]


@dataclass
class TrainResult:
    registry: ModelRegistry
    metrics: pd.DataFrame
    strategy: str
    ml_r2_map: Dict[Tuple[str, int], Dict[str, float]] = field(default_factory=dict)
    loaded: List[str] = field(default_factory=list)
    trained: List[str] = field(default_factory=list)


def model_file_name(kpi: str, horizon: int, model_type: str) -> str:
    return f"{model_type}_{kpi}_h{horizon}.pkl"


def predict_model(model_entry: ModelEntry, df: pd.DataFrame) -> np.ndarray:
    """레지스트리 항목으로 df 각 행의 예측(학습 대상 척도)을 낸다."""
    if model_entry["type"] == "ensemble":
        return predict_ensemble(model_entry["model"], df)
    return predict_with_model(model_entry["model"], df)


def as_lgbm_forecast(model_entry: ModelEntry, kpi: str, horizon: int) -> Optional[ForecastModel]:
    """피처 기여도 설명용 LightGBM 모델. 앙상블이면 그 안의 LightGBM을 꺼낸다."""
    if model_entry["type"] == "lgbm":
        return model_entry["model"]
    if model_entry["type"] != "ensemble":
        return None
    em = model_entry["model"]
    return ForecastModel(
        kpi=kpi,
        horizon=horizon,
        feature_cols=em.feature_cols,
        categorical_cols=em.categorical_cols,
        model=em.models["lgbm"],
        feature_importance=em.feature_importance,
        cv_scores=None,
        train_residual_std=em.train_residual_std,
        feature_version=getattr(em, "feature_version", ForecastModel.feature_version),
    )


def load_best_model_map(path: Optional[str]) -> Dict[Tuple[str, int], str]:
    if not path or not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path)
    except Exception:
        return {}
    if not {"kpi", "horizon", "model_type", "r2"}.issubset(df.columns):
        return {}
    best = df.sort_values("r2", ascending=False).groupby(["kpi", "horizon"]).head(1)
    return {(row["kpi"], int(row["horizon"])): str(row["model_type"]) for _, row in best.iterrows()}


def load_ml_r2_map(path: Optional[str]) -> Dict[Tuple[str, int], Dict[str, float]]:
    if not path or not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path)
    except Exception:
        return {}
    if not {"kpi", "horizon", "model_type", "r2"}.issubset(df.columns):
        return {}
    df = df[df["model_type"].isin(["lgbm", "ensemble"])]
    out: Dict[Tuple[str, int], Dict[str, float]] = {}
    for _, row in df.iterrows():
        out.setdefault((row["kpi"], int(row["horizon"])), {})[str(row["model_type"])] = float(row["r2"])
    return out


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
    strategy: str = "lgbm",
    train_end: Optional[pd.Timestamp] = None,
    test_start: Optional[pd.Timestamp] = None,
    test_end: Optional[pd.Timestamp] = None,
    model_selection_csv: Optional[str] = None,
    ensemble_tune: bool = False,
    ensemble_trials: int = 30,
    ensemble_timeout: int = 300,
    ensemble_fs: bool = False,
    panel_feature_version: str = FEATURE_VERSION,
    on_saved: Optional[Callable[[str], None]] = None,
) -> TrainResult:
    """KPI × horizon마다 모델을 학습해 save_dir에 저장하고 평가한다.

    skip_train이면 학습하지 않고 load_dir(기본 save_dir)에서 읽는다. LightGBM 모델 파일이 없으면
    FileNotFoundError, 모델의 피처 버전이 panel_feature_version과 다르거나 모델 피처 열이 panel_fe에 없으면
    FeatureVersionMismatch를 낸다.
    """
    load_dir = load_dir or save_dir
    best_model_map: Dict[Tuple[str, int], str] = {}
    ml_r2_map: Dict[Tuple[str, int], Dict[str, float]] = {}
    if strategy == "auto":
        best_model_map = load_best_model_map(model_selection_csv)
        ml_r2_map = load_ml_r2_map(model_selection_csv)
        if not best_model_map:
            print("  [warn] model_selection_csv not found or invalid; falling back to LGBM.")
            strategy = "lgbm"
    if strategy in {"ensemble", "auto"} and not ENSEMBLE_DEPS_AVAILABLE:
        print("  [warn] Ensemble dependencies not available, falling back to LGBM.")
        strategy = "lgbm"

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

    print(f"[6/8] Train forecasting models ({strategy})")
    for kpi, tgt_col in model_targets.items():
        if tgt_col not in panel_fe.columns:
            continue
        for h in cfg.horizons:
            if strategy == "auto":
                use_ensemble = best_model_map.get((kpi, h), "lgbm") == "ensemble"
            else:
                use_ensemble = strategy == "ensemble"
            if use_ensemble:
                ensemble_load_path = os.path.join(load_dir, model_file_name(kpi, h, "ensemble"))
                if skip_train and not os.path.exists(ensemble_load_path):
                    # 저장된 앙상블이 없으면 LightGBM으로 넘어간다
                    use_ensemble = False
                elif skip_train:
                    em = _load(ensemble_load_path)
                else:
                    em = train_ensemble_forecast(
                        panel_fe,
                        kpi_col=tgt_col,
                        horizon=h,
                        categorical_cols=categorical_cols,
                        train_end_month=train_end,
                        tune_hyperparams=ensemble_tune,
                        n_trials=ensemble_trials,
                        tune_timeout=ensemble_timeout,
                        use_feature_selection=ensemble_fs,
                        verbose=False,
                    )
                    ensemble_path = os.path.join(save_dir, model_file_name(kpi, h, "ensemble"))
                    with open(ensemble_path, "wb") as f:
                        pickle.dump(em, f)
                    trained.append(ensemble_path)
                    _saved(ensemble_path)
                    met = evaluate_ensemble(
                        em, panel_fe, kpi_col=tgt_col, horizon=h, test_start_month=test_start, test_end_month=test_end
                    )
                    if met:
                        met.update({"kpi": kpi, "target_col": tgt_col, "horizon": h})
                        metrics_rows.append(met)
                if use_ensemble:
                    registry[(kpi, h)] = {"type": "ensemble", "model": em}
                    continue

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
    return TrainResult(
        registry=registry, metrics=metrics, strategy=strategy, ml_r2_map=ml_r2_map, loaded=loaded, trained=trained
    )


def _build_latest_sequences(
    panel: pd.DataFrame,
    feature_cols: List[str],
    seq_len: int,
    group_col: str = "segment_id",
    time_col: str = "month",
) -> Tuple[np.ndarray, List[str]]:
    panel_sorted = panel.sort_values([group_col, time_col])
    sequences = []
    seg_ids = []
    for seg_id, group in panel_sorted.groupby(group_col):
        group = group.sort_values(time_col)
        if len(group) < seq_len:
            continue
        x = group.tail(seq_len)[feature_cols].fillna(0.0).values
        sequences.append(x)
        seg_ids.append(seg_id)
    if not sequences:
        return np.zeros((0, seq_len, len(feature_cols))), []
    return np.stack(sequences, axis=0), seg_ids


def load_dl_predictions(
    panel_kpi: pd.DataFrame,
    model_targets: Dict[str, str],
    cfg: RadarConfig,
    dl_dir: str,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, str]]:
    """outputs/deep_learning의 아티팩트가 있으면 KPI별 1개월 딥러닝 예측(세그먼트 → 원 단위 값)을 만든다."""
    dl_pred_maps: Dict[str, Dict[str, float]] = {}
    dl_model_names: Dict[str, str] = {}
    for kpi in model_targets.keys():
        artifacts_path = os.path.join(dl_dir, f"deep_learning_artifacts_{kpi}.pkl")
        if not os.path.exists(artifacts_path) and kpi == "순유입":
            artifacts_path = os.path.join(dl_dir, "deep_learning_artifacts.pkl")
        if not os.path.exists(artifacts_path):
            continue
        try:
            dl_artifacts = _load_pickle(artifacts_path)
        except Exception:
            continue
        if dl_artifacts is None:
            continue
        try:
            import torch
            from scripts.deep_learning_models import LSTMModel, TemporalFusionTransformer, TransformerModel

            feature_cols = dl_artifacts["feature_cols"]
            seq_len = int(dl_artifacts["seq_len"])
            model_name = str(dl_artifacts.get("best_model", "TFT"))
            model_params = dl_artifacts.get("model_params", {}).get(model_name, {})

            panel_dl = panel_kpi.copy()
            kpi_cols = [k for k in cfg.kpi_defs.keys() if k in panel_dl.columns]
            panel_dl = add_lag_features(panel_dl, group_col="segment_id", time_col="month", value_cols=kpi_cols)
            for c in feature_cols:
                if c not in panel_dl.columns:
                    panel_dl[c] = 0.0

            X_scaled = dl_artifacts["scaler_X"].transform(panel_dl[feature_cols].fillna(0.0))
            panel_dl_scaled = panel_dl.copy()
            panel_dl_scaled[feature_cols] = X_scaled

            X_seq, seg_ids = _build_latest_sequences(panel_dl_scaled, feature_cols, seq_len)
            if len(seg_ids) > 0:
                model_path = os.path.join(dl_dir, f"{model_name.lower()}_model_{kpi}.pt")
                if not os.path.exists(model_path) and kpi == "순유입":
                    model_path = os.path.join(dl_dir, f"{model_name.lower()}_model.pt")
                if model_name == "LSTM":
                    model = LSTMModel(**model_params)
                elif model_name == "Transformer":
                    model = TransformerModel(**model_params)
                else:
                    model = TemporalFusionTransformer(**model_params)

                if os.path.exists(model_path):
                    model.load_state_dict(torch.load(model_path, map_location="cpu"))
                    model.eval()
                    with torch.no_grad():
                        preds_scaled = model(torch.FloatTensor(X_seq)).cpu().numpy().reshape(-1, 1)
                    preds = dl_artifacts["scaler_y"].inverse_transform(preds_scaled).flatten()
                    dl_pred_maps[kpi] = dict(zip(seg_ids, preds))
                    dl_model_names[kpi] = model_name
                    print(f"  └─ {kpi} DL 예측 준비: {model_name} ({len(seg_ids)} segments)")
        except Exception as e:
            print(f"  └─ {kpi} DL 예측 로드 실패 (ML 사용): {e}")
    return dl_pred_maps, dl_model_names


def predict_next(
    panel_fe: pd.DataFrame,
    registry: ModelRegistry,
    model_targets: Dict[str, str],
    cfg: RadarConfig,
    *,
    segment_meta: pd.DataFrame,
    dl_pred_maps: Optional[Dict[str, Dict[str, float]]] = None,
    strategy: str = "lgbm",
    ml_r2_map: Optional[Dict[Tuple[str, int], Dict[str, float]]] = None,
    prefer_dl_when_close: bool = False,
    ml_diff_threshold: float = 0.01,
) -> pd.DataFrame:
    """패널 마지막 달 행으로 다음 1~3개월을 예측한다.

    반환: segment_id, pred_month, KPI별 원 단위 예측 열(KPI 이름). pred_month마다 세그먼트 한 행.
    """
    dl_pred_maps = dl_pred_maps or {}
    ml_r2_map = ml_r2_map or {}

    # 세그먼트별 최근 6개월 평균(원 단위). 예측 보정에 쓴다.
    scale_factors = {}
    for kpi in model_targets.keys():
        if kpi not in panel_fe.columns:
            continue
        recent_months = sorted(panel_fe["month"].unique())[-6:]
        recent_data = panel_fe[panel_fe["month"].isin(recent_months)]
        scale_factors[kpi] = recent_data.groupby("segment_id")[kpi].mean().to_dict()

    last_month = panel_fe["month"].max()
    latest_rows = panel_fe[panel_fe["month"] == last_month].copy()
    forecasts = []
    for kpi in model_targets:
        for h in cfg.horizons:
            model_entry = registry.get((kpi, h))
            if model_entry is None:
                continue
            y_hat = predict_model(model_entry, latest_rows)
            y_raw = inverse_target_transform(kpi, y_hat)

            # 순유입 등: 딥러닝 1개월 예측이 있으면 그 값을 쓴다
            if h == 1 and kpi in dl_pred_maps:
                use_dl = False
                if prefer_dl_when_close and strategy == "auto":
                    scores = ml_r2_map.get((kpi, h), {})
                    if "lgbm" in scores and "ensemble" in scores:
                        if abs(scores["lgbm"] - scores["ensemble"]) <= ml_diff_threshold:
                            use_dl = True
                if use_dl or kpi == "순유입":
                    seg_ids = latest_rows["segment_id"].values
                    dl_map = dl_pred_maps.get(kpi, {})
                    y_raw = np.array([dl_map.get(seg_id, y_raw[i]) for i, seg_id in enumerate(seg_ids)])

            # 스케일 보정: 예측값이 최근 평균 대비 너무 작거나 크면 보정
            if kpi in scale_factors:
                seg_means = scale_factors[kpi]
                for i, seg_id in enumerate(latest_rows["segment_id"].values):
                    if seg_id in seg_means:
                        hist_mean = seg_means[seg_id]
                        if hist_mean > 1 and y_raw[i] > 0:
                            if y_raw[i] < hist_mean * 0.3:
                                y_raw[i] = hist_mean * 0.8
                            elif y_raw[i] > hist_mean * 3.0:
                                y_raw[i] = hist_mean * 1.3

            forecasts.append(pd.DataFrame({
                "segment_id": latest_rows["segment_id"].values,
                "pred_month": month_add(last_month, h),
                kpi: y_raw,
            }))

    if not forecasts:
        return pd.DataFrame()

    fc = forecasts[0]
    for t in forecasts[1:]:
        fc = fc.merge(t, on=["segment_id", "pred_month"], how="outer")

    # 전체 합계 스케일 보정: 예측 합계가 마지막 달 실적 합계와 크게 다르면 비례 조정
    last_month_data = panel_fe[panel_fe["month"] == last_month]
    for kpi in model_targets.keys():
        kpi_cols_in_fc = [c for c in fc.columns if c.startswith(kpi)]
        if not kpi_cols_in_fc:
            continue
        actual_sum = last_month_data[kpi].sum()
        for kpi_col in kpi_cols_in_fc:
            pred_sum = fc[kpi_col].sum()
            if pred_sum > 0 and actual_sum > 0:
                ratio = actual_sum / pred_sum
                if ratio > 1.3:
                    scale_factor = min(ratio, 2.5) * 0.95
                    fc[kpi_col] *= scale_factor
                    print(f"     {kpi_col}: 스케일 보정 적용 (x{scale_factor:.2f})")
                elif ratio < 0.7:
                    scale_factor = max(ratio, 0.5) * 1.05
                    fc[kpi_col] *= scale_factor
                    print(f"     {kpi_col}: 스케일 보정 적용 (x{scale_factor:.2f})")

    print("  └─ Applying Hierarchical Reconciliation (MinT)...")
    kpi_cols_to_reconcile = [c for c in ["예금총잔액", "대출총잔액", "카드총사용", "디지털거래금액", "FX총액"] if c in fc.columns]
    if kpi_cols_to_reconcile:
        try:
            fc = reconcile_forecasts(
                base_forecasts=fc,
                segment_meta=segment_meta,
                kpi_cols=kpi_cols_to_reconcile,
                historical_data=panel_fe,
                method="mint",
                month_col="pred_month",
                segment_col="segment_id",
            )
            print(f"     Reconciled KPIs: {kpi_cols_to_reconcile}")
        except Exception as e:
            print(f"     Reconciliation skipped: {e}")

    # horizon별 병합에서 생긴 KPI_x, KPI_y 열을 KPI 열 하나로 합친다(앞 열의 결측이 아닌 값 우선)
    for kpi in model_targets.keys():
        cols_x = [c for c in fc.columns if c == f"{kpi}_x"]
        cols_y = [c for c in fc.columns if c == f"{kpi}_y"]
        if cols_x or cols_y:
            all_cols = ([kpi] if kpi in fc.columns else []) + cols_x + cols_y
            if len(all_cols) > 1:
                fc[kpi] = fc[all_cols].bfill(axis=1).iloc[:, 0]
                fc = fc.drop(columns=[c for c in all_cols if c != kpi], errors="ignore")
                print(f"     Merged {all_cols} → {kpi}")
    return fc
