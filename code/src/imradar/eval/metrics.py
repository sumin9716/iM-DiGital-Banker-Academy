"""예측 평가 지표.

대표 지표: 변환 척도(log1p, 순유입은 signed log1p) R²와 지속성 대비 skill, 원 척도(백만원) WAPE와 합계비,
세그먼트 상대오차(양수→양수 행의 중앙 |Δlog|와 지속성보다 나은 행 비율).
SMAPE는 보조 지표이고 MAPE는 쓰지 않는다(0 실적에서 정의되지 않음).
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Optional

import numpy as np

ArrayFn = Callable[[np.ndarray], np.ndarray]

# 지표 블록의 키. 앞 접두어 없이 전체 행, obs_ 는 관측→관측 행, pos_ 는 양수→양수 행.
BLOCK_KEYS = (
    "n",
    # 변환 척도
    "mae", "rmse", "r2", "r2_naive", "skill",
    "medae_log", "medae_log_naive", "win_rate",
    # 원 척도
    "wape", "wape_naive", "sum_ratio", "sum_ratio_naive", "smape_pct", "zero_frac",
)
SEASONAL_KEYS = ("r2_snaive", "medae_log_snaive", "wape_snaive", "sum_ratio_snaive")
SUBSETS = ("all", "obs", "pos")

# 보고서 표의 대표 열(evaluate_models 출력의 앞쪽 열 순서). 로그 MSE skill은 0↔양수 전이 행이 좌우하므로 넣지 않는다.
REPRESENTATIVE_COLS = (
    "n", "r2", "r2_naive", "r2_snaive",
    "wape", "wape_naive", "wape_snaive", "sum_ratio", "sum_ratio_naive", "sum_ratio_snaive",
    "pos_n", "pos_medae_log", "pos_medae_log_naive", "pos_medae_log_snaive", "pos_win_rate",
    "obs_n", "obs_r2", "obs_r2_naive", "obs_wape", "obs_wape_naive",
)


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype="float64").ravel()


def mae(y_true, y_pred) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.mean(np.abs(y - p))) if len(y) else float("nan")


def rmse(y_true, y_pred) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else float("nan")


def r2(y_true, y_pred) -> float:
    """결정계수. 실측 분산이 0이면 NaN."""
    y, p = _arr(y_true), _arr(y_pred)
    if len(y) == 0:
        return float("nan")
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - p) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


def wape(y_true, y_pred) -> float:
    """Σ|실측-예측| / Σ|실측|. 분모가 0이면 NaN."""
    y, p = _arr(y_true), _arr(y_pred)
    den = float(np.sum(np.abs(y)))
    return float(np.sum(np.abs(y - p)) / den) if den > 0 else float("nan")


def sum_ratio(y_true, y_pred) -> float:
    """예측합 / 실측합. 1보다 작으면 합계를 과소 예측."""
    y, p = _arr(y_true), _arr(y_pred)
    tot = float(np.sum(y))
    return float(np.sum(p) / tot) if tot != 0 else float("nan")


def skill(y_true, y_pred, y_base) -> float:
    """1 - MSE(예측)/MSE(기준선). 0이면 기준선과 같고 음수면 기준선보다 나쁨."""
    y, p, b = _arr(y_true), _arr(y_pred), _arr(y_base)
    if len(y) == 0:
        return float("nan")
    mse_b = float(np.mean((y - b) ** 2))
    return float(1.0 - np.mean((y - p) ** 2) / mse_b) if mse_b > 0 else float("nan")


def smape_pct(y_true, y_pred) -> float:
    """SMAPE(%, 0~200). 실측·예측이 모두 0인 행은 오차 0으로 센다. 보조 지표."""
    y, p = _arr(y_true), _arr(y_pred)
    if len(y) == 0:
        return float("nan")
    den = (np.abs(y) + np.abs(p)) / 2.0
    err = np.zeros_like(den)
    nz = den > 0
    err[nz] = np.abs(y - p)[nz] / den[nz]
    return float(np.mean(err) * 100.0)


def median_abs_error(y_true, y_pred) -> float:
    y, p = _arr(y_true), _arr(y_pred)
    return float(np.median(np.abs(y - p))) if len(y) else float("nan")


def win_rate(y_true, y_pred, y_base) -> float:
    """예측 오차가 기준선 오차보다 작은 행 비율(같으면 이긴 것으로 세지 않음)."""
    y, p, b = _arr(y_true), _arr(y_pred), _arr(y_base)
    return float(np.mean(np.abs(y - p) < np.abs(y - b))) if len(y) else float("nan")


def forecast_metric_block(
    y_true,
    y_pred,
    y_now,
    inverse: Optional[ArrayFn] = None,
    mask=None,
    y_seasonal=None,
) -> Dict[str, float]:
    """변환 척도의 실측(t+h)·예측·현재값(t, 지속성 예측)으로 지표 묶음을 만든다.

    inverse: 변환 척도 → 원 척도 함수(None이면 항등). mask: 계산할 행. y_seasonal: 계절 나이브 예측(변환 척도).
    """
    inv = inverse if inverse is not None else (lambda a: a)
    y, p, c = _arr(y_true), _arr(y_pred), _arr(y_now)
    s = _arr(y_seasonal) if y_seasonal is not None else None
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        y, p, c = y[m], p[m], c[m]
        s = s[m] if s is not None else None
    y_r, p_r, c_r = inv(y), inv(p), inv(c)
    out = {
        "n": float(len(y)),
        "mae": mae(y, p),
        "rmse": rmse(y, p),
        "r2": r2(y, p),
        "r2_naive": r2(y, c),
        "skill": skill(y, p, c),
        "medae_log": median_abs_error(y, p),
        "medae_log_naive": median_abs_error(y, c),
        "win_rate": win_rate(y, p, c),
        "wape": wape(y_r, p_r),
        "wape_naive": wape(y_r, c_r),
        "sum_ratio": sum_ratio(y_r, p_r),
        "sum_ratio_naive": sum_ratio(y_r, c_r),
        "smape_pct": smape_pct(y_r, p_r),
        "zero_frac": float(np.mean(y_r == 0)) if len(y) else float("nan"),
    }
    if s is not None:
        s_r = inv(s)
        out["r2_snaive"] = r2(y, s)
        out["medae_log_snaive"] = median_abs_error(y, s)
        out["wape_snaive"] = wape(y_r, s_r)
        out["sum_ratio_snaive"] = sum_ratio(y_r, s_r)
    return out


def subset_masks(y_now_raw, y_true_raw, cc_now=None, cc_true=None) -> Dict[str, Optional[np.ndarray]]:
    """평가 부분집합 마스크(원 척도 값 기준).

    all: 전체 행. obs: t와 t+h 모두 고객 수 > 0(고객 수가 없으면 None).
    pos: t와 t+h 값이 모두 양수. 순유입의 부호 전환 행은 지속성 오차가 커서 승률을 왜곡하므로 넣지 않는다.
    """
    now, true = _arr(y_now_raw), _arr(y_true_raw)
    out: Dict[str, Optional[np.ndarray]] = {
        "all": np.ones(len(now), dtype=bool),
        "obs": None,
        "pos": (now > 0) & (true > 0) & np.isfinite(now) & np.isfinite(true),
    }
    if cc_now is not None and cc_true is not None:
        a, b = np.nan_to_num(_arr(cc_now)), np.nan_to_num(_arr(cc_true))
        out["obs"] = (a > 0) & (b > 0)
    return out


def metric_blocks(
    y_true,
    y_pred,
    y_now,
    inverse: Optional[ArrayFn],
    masks: Mapping[str, Optional[np.ndarray]],
    y_seasonal=None,
) -> Dict[str, float]:
    """부분집합마다 지표 블록을 만들어 한 dict로 합친다(all은 접두어 없음, 나머지는 '{이름}_')."""
    keys = BLOCK_KEYS + (SEASONAL_KEYS if y_seasonal is not None else ())
    out: Dict[str, float] = {}
    for name, mask in masks.items():
        prefix = "" if name == "all" else f"{name}_"
        if mask is None:
            block = {k: float("nan") for k in keys}
        else:
            block = forecast_metric_block(y_true, y_pred, y_now, inverse, mask=mask, y_seasonal=y_seasonal)
        out.update({prefix + k: v for k, v in block.items()})
    return out
