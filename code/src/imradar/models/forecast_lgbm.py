"""LightGBM 직접 다중 시점 예측.

학습 대상(target_mode)
- level_log: t+h의 학습 대상 척도 값(log1p, 순유입은 signed log1p)을 직접 학습(L2).
- delta_log: 학습 대상 척도 변화량 y(t+h) - y(t)를 학습(L2)하고 y(t)에 더해 되돌린다.
- delta_raw_l1: 원 척도(백만원) 변화량을 L1으로 학습하고 원 척도 y(t)에 더한다(순유입 외에는 0 미만을 0으로).
predict_with_model은 세 모드 모두 학습 대상 척도 예측을, predict_raw는 원 척도 예측을 돌려준다.

학습 행은 평가 하네스(imradar.eval.frames.target_frame)와 같다: pre_birth가 아니고 t와 t+h 값이 있는 행.
train_end_month = T이면 원점월 <= T이고 라벨 월(t+h) <= T + 1개월인 행만 쓴다(h>1 엠바고).
트리 수는 학습 구간 마지막 cfg.lgbm_val_months개 원점월을 검증으로 두고(그보다 앞 행 중 라벨이 첫 검증
원점월을 넘지 않는 행으로 적합) 원 척도 WAPE가 가장 낮은 체크포인트로 고른 뒤, 그 트리 수로 학습 행 전체를 다시 적합한다.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.eval.frames import evaluate_predictions, feature_columns, target_frame, to_month
from imradar.eval.metrics import wape
from imradar.features.kpi import inverse_target_col, transform_target_col
from imradar.features.version import FEATURE_VERSION, LEGACY_FEATURE_VERSION

TARGET_MODES = ("level_log", "delta_log", "delta_raw_l1")


@dataclass
class ForecastModel:
    """예측 모델 컨테이너. 필드가 생기기 전에 저장된 pkl은 기본값으로 읽힌다(옛 pkl = level_log)."""

    kpi: str  # 학습 대상 열(예: log1p_예금총잔액)
    horizon: int
    feature_cols: List[str]
    categorical_cols: List[str]
    model: lgb.LGBMRegressor
    feature_importance: Optional[pd.DataFrame] = None
    # 학습에 쓴 피처 정의 버전
    feature_version: str = LEGACY_FEATURE_VERSION
    target_mode: str = "level_log"
    n_iter: Optional[int] = None  # 최종 모델 트리 수
    train_end: Optional[str] = None  # 학습 행의 마지막 원점월(YYYY-MM)
    label_end: Optional[str] = None  # 학습 행의 마지막 라벨 월(YYYY-MM)
    n_train: Optional[int] = None
    val_months: Optional[Tuple[str, ...]] = None  # 트리 수 선택 검증 원점월
    val_wape: Optional[Dict[int, float]] = None  # 체크포인트별 검증 원 척도 WAPE

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "ForecastModel":
        with open(path, "rb") as f:
            return pickle.load(f)


def get_feature_importance(model: lgb.LGBMRegressor, feature_cols: List[str]) -> pd.DataFrame:
    """피처 중요도 추출 (gain, split 기준)"""
    imp_gain = model.booster_.feature_importance(importance_type='gain')
    imp_split = model.booster_.feature_importance(importance_type='split')

    df = pd.DataFrame({
        'feature': feature_cols,
        'importance_gain': imp_gain,
        'importance_split': imp_split,
    })
    df['importance_gain_pct'] = df['importance_gain'] / df['importance_gain'].sum() * 100
    df['importance_split_pct'] = df['importance_split'] / df['importance_split'].sum() * 100

    return df.sort_values('importance_gain', ascending=False).reset_index(drop=True)


def check_target_mode(mode: str) -> str:
    if mode not in TARGET_MODES:
        raise ValueError(f"target_mode는 {TARGET_MODES} 중 하나입니다: {mode}")
    return mode


def target_label(frame: pd.DataFrame, mode: str) -> np.ndarray:
    """target_frame 행(y_now, y_true, *_raw)에서 모드별 학습 라벨."""
    check_target_mode(mode)
    if mode == "level_log":
        y = frame["y_true"]
    elif mode == "delta_log":
        y = frame["y_true"] - frame["y_now"]
    else:
        y = frame["y_true_raw"] - frame["y_now_raw"]
    return y.to_numpy(dtype="float64")


def reconstruct_target(mode: str, target_col: str, out, y_now_t) -> np.ndarray:
    """모델 출력(out)을 학습 대상 척도 예측으로 되돌린다. y_now_t는 원점월의 학습 대상 척도 값."""
    out = np.asarray(out, dtype="float64")
    if mode == "level_log":
        return out
    y_now_t = np.asarray(y_now_t, dtype="float64")
    if mode == "delta_log":
        return y_now_t + out
    if mode == "delta_raw_l1":
        # transform_target_col이 log1p 열은 0 미만을 0으로 자르고 signed log1p(순유입)는 부호를 유지한다
        return transform_target_col(target_col, inverse_target_col(target_col, y_now_t) + out)
    raise ValueError(f"알 수 없는 target_mode: {mode}")


def lgbm_n_jobs(cfg: RadarConfig) -> int:
    """LightGBM 스레드 수. sklearn API의 n_jobs=None/-1은 OMP_NUM_THREADS를 무시하므로 환경변수를 직접 읽는다."""
    if cfg.lgbm_n_jobs is not None:
        return int(cfg.lgbm_n_jobs)
    env = os.environ.get("OMP_NUM_THREADS", "")
    return int(env) if env.isdigit() and int(env) > 0 else -1


def _lgbm_params(cfg: RadarConfig, mode: str, n_estimators: int, verbose: bool) -> dict:
    params = {
        "n_estimators": int(n_estimators),
        "learning_rate": cfg.lgbm_learning_rate,
        "num_leaves": cfg.lgbm_num_leaves,
        "max_depth": cfg.lgbm_max_depth,
        "colsample_bytree": cfg.lgbm_colsample_bytree,
        "min_child_samples": cfg.lgbm_min_child_samples,
        "reg_alpha": cfg.lgbm_reg_alpha,
        "reg_lambda": cfg.lgbm_reg_lambda,
        "random_state": cfg.lgbm_random_state,
        "n_jobs": lgbm_n_jobs(cfg),
        "verbosity": 1 if verbose else -1,
    }
    if mode == "delta_raw_l1":
        params["objective"] = "l1"
    return params


def _design(frame: pd.DataFrame, feature_cols: Sequence[str], cat_cols: Sequence[str]) -> pd.DataFrame:
    X = frame[list(feature_cols)].copy()
    for c in cat_cols:
        X[c] = X[c].astype("category")
    return X


def _month_str(m) -> Optional[str]:
    return None if m is None or pd.isna(m) else pd.Timestamp(m).strftime("%Y-%m")


def train_rows(frame: pd.DataFrame, train_end_month=None, time_col: str = "month") -> pd.DataFrame:
    """target_frame 행 중 학습에 쓰는 행: 원점월 <= T, 라벨 월 <= T + 1개월. T가 None이면 전부."""
    if train_end_month is None:
        return frame
    cut = to_month(train_end_month)
    mask = (frame[time_col] <= cut) & (frame["label_month"] <= cut + pd.DateOffset(months=1))
    return frame.loc[mask]


def _select_n_trees(
    train: pd.DataFrame,
    target_col: str,
    mode: str,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    cfg: RadarConfig,
    time_col: str,
    verbose: bool,
) -> Tuple[Optional[int], Optional[Tuple[str, ...]], Optional[Dict[int, float]]]:
    """학습 구간 마지막 검증 원점월로 트리 수를 고른다. 검증·적합 행이 없으면 (None, None, None)."""
    months = np.sort(train[time_col].unique())
    n_val = int(cfg.lgbm_val_months)
    if n_val <= 0 or len(months) <= n_val:
        return None, None, None
    val_m = months[-n_val:]
    first_val = pd.Timestamp(val_m[0])
    # 적합 행의 라벨은 첫 검증 원점월을 넘지 않는다(원점월 <= 첫 검증 원점월 - h)
    fit = train[train["label_month"] <= first_val]
    val = train[train[time_col].isin(val_m)]
    if fit.empty or val.empty:
        return None, None, None
    max_trees = int(cfg.lgbm_n_estimators)
    checkpoints = sorted({int(k) for k in cfg.lgbm_tree_checkpoints if 0 < int(k) <= max_trees} | {max_trees})
    m1 = lgb.LGBMRegressor(**_lgbm_params(cfg, mode, max_trees, verbose))
    m1.fit(_design(fit, feature_cols, cat_cols), target_label(fit, mode), categorical_feature=list(cat_cols))
    Xv = _design(val, feature_cols, cat_cols)
    y_raw = val["y_true_raw"].to_numpy(dtype="float64")
    n_built = m1.booster_.num_trees()
    scores: Dict[int, float] = {}
    for k in checkpoints:
        if k > n_built:
            continue
        pred_t = reconstruct_target(mode, target_col, m1.predict(Xv, num_iteration=k), val["y_now"].to_numpy())
        scores[k] = wape(y_raw, inverse_target_col(target_col, pred_t))
    finite = {k: v for k, v in scores.items() if np.isfinite(v)}
    if not finite:
        return None, None, None
    best = min(finite, key=lambda k: (finite[k], k))
    return best, tuple(_month_str(m) for m in val_m), scores


def fit_lgbm_frame(
    train: pd.DataFrame,
    target_col: str,
    horizon: int,
    *,
    target_mode: str = "level_log",
    categorical_cols: Optional[Sequence[str]] = None,
    cfg: Optional[RadarConfig] = None,
    select_trees: bool = True,
    n_estimators: Optional[int] = None,
    time_col: str = "month",
    group_col: str = "segment_id",
    verbose: bool = False,
) -> ForecastModel:
    """target_frame 학습 행(엠바고 적용 후)으로 모델을 학습한다. 백테스트 후보도 이 함수를 쓴다.

    select_trees면 검증으로 트리 수를 고르고 학습 행 전체로 다시 적합한다. 아니면 n_estimators
    (기본 cfg.lgbm_n_estimators)로 한 번 적합한다.
    """
    cfg = cfg or RadarConfig()
    check_target_mode(target_mode)
    if train.empty:
        raise ValueError(f"{target_col} h={horizon}: 학습 행이 없습니다")
    cats = [c for c in (categorical_cols or []) if c in train.columns]
    feature_cols = feature_columns(train, target_col, cats, time_col, group_col, cfg)

    n_iter, val_months, val_scores = None, None, None
    if select_trees:
        n_iter, val_months, val_scores = _select_n_trees(
            train, target_col, target_mode, feature_cols, cats, cfg, time_col, verbose
        )
    if n_iter is None:
        n_iter = int(n_estimators or cfg.lgbm_n_estimators)

    model = lgb.LGBMRegressor(**_lgbm_params(cfg, target_mode, n_iter, verbose))
    model.fit(_design(train, feature_cols, cats), target_label(train, target_mode), categorical_feature=cats)

    return ForecastModel(
        kpi=target_col,
        horizon=int(horizon),
        feature_cols=list(feature_cols),
        categorical_cols=cats,
        model=model,
        feature_importance=get_feature_importance(model, feature_cols),
        feature_version=FEATURE_VERSION,
        target_mode=target_mode,
        n_iter=int(n_iter),
        train_end=_month_str(train[time_col].max()),
        label_end=_month_str(train["label_month"].max()),
        n_train=int(len(train)),
        val_months=val_months,
        val_wape=val_scores,
    )


def train_lgbm_forecast(
    df: pd.DataFrame,
    kpi_col: str,
    horizon: int,
    time_col: str = "month",
    group_col: str = "segment_id",
    categorical_cols: Optional[List[str]] = None,
    train_end_month: Optional[pd.Timestamp] = None,
    cfg: Optional[RadarConfig] = None,
    target_mode: str = "level_log",
    select_trees: bool = True,
    n_estimators: Optional[int] = None,
    verbose: bool = False,
) -> ForecastModel:
    """패널에서 (kpi_col, horizon) 모델을 학습한다.

    train_end_month가 None이면 라벨이 있는 모든 행(운영 예측용), 아니면 원점월 <= T, 라벨 월 <= T+1 행.
    """
    frame = target_frame(df, kpi_col, horizon, time_col, group_col)
    train = train_rows(frame, train_end_month, time_col)
    return fit_lgbm_frame(
        train, kpi_col, horizon, target_mode=target_mode, categorical_cols=categorical_cols, cfg=cfg,
        select_trees=select_trees, n_estimators=n_estimators, time_col=time_col, group_col=group_col,
        verbose=verbose,
    )


def predict_with_model(fm: ForecastModel, df: pd.DataFrame) -> np.ndarray:
    """df 각 행(원점월 t)의 t+h 예측(학습 대상 척도). 변화량 모드는 df의 학습 대상 열(현재값)이 필요하다."""
    X = df[fm.feature_cols].copy()
    for c in fm.categorical_cols:
        if c in X.columns:
            X[c] = X[c].astype("category")
    out = fm.model.predict(X)
    mode = getattr(fm, "target_mode", "level_log") or "level_log"
    if mode == "level_log":
        return np.asarray(out, dtype="float64")
    if fm.kpi not in df.columns:
        raise KeyError(f"{mode} 모델은 현재값 열 {fm.kpi}가 필요합니다")
    return reconstruct_target(mode, fm.kpi, out, df[fm.kpi].to_numpy(dtype="float64"))


def predict_raw(fm: ForecastModel, df: pd.DataFrame) -> np.ndarray:
    """원 척도(백만원) 예측."""
    return inverse_target_col(fm.kpi, predict_with_model(fm, df))


def evaluate_forecast(
    df: pd.DataFrame,
    fm: ForecastModel,
    time_col: str = "month",
    group_col: str = "segment_id",
    test_start_month: Optional[pd.Timestamp] = None,
    test_end_month: Optional[pd.Timestamp] = None,
) -> Dict[str, float]:
    """
    원점월 t가 평가 구간인 행(pre_birth 제외, t+h 실적 있음)에서 예측을 지속성·계절 나이브와 비교한다.

    키(imradar.eval.metrics): 변환 척도 n, mae, rmse, r2, r2_naive, r2_snaive, skill(지속성 대비),
    원 척도 wape, wape_naive, wape_snaive, sum_ratio, smape_pct(보조), 세그먼트 상대오차 medae_log(_naive),
    win_rate. obs_* 는 관측→관측 행(고객 수 t, t+h > 0), pos_* 는 양수→양수 행.
    """
    return evaluate_predictions(
        df, fm.kpi, fm.horizon, lambda d: predict_with_model(fm, d),
        test_start_month=test_start_month, test_end_month=test_end_month,
        time_col=time_col, group_col=group_col,
    )


def get_top_features(fm: ForecastModel, top_n: int = 20) -> pd.DataFrame:
    """상위 N개 중요 피처 반환"""
    if fm.feature_importance is None:
        return pd.DataFrame()
    return fm.feature_importance.head(top_n)
