"""피처 정의 버전. 같은 열 이름으로 값이 바뀌는 피처 수정을 하면 FEATURE_VERSION을 올린다.

v1: 발표 당시 커밋 패널·모델. rolling 피처가 세그먼트 경계를 넘고 입력 행 순서에 따라 값이 달라진다.
v2: rolling 피처를 세그먼트 안에서 계산한다(입력 행 순서와 무관).
    변화 피처(__mom·__yoy·__3m_change)는 비율(pct_change) 대신 차분이다(로그 KPI는 로그 차분).
    기초 열 is_observed 추가. 모델 피처에서 기준년월과 발표 시차가 있는 외부지표의 같은 달 값을 뺀다.
"""

from __future__ import annotations

from typing import Iterable

FEATURE_VERSION = "v2"

# 메타 파일이 없는 패널, feature_version 필드가 없는 옛 모델은 v1로 본다.
LEGACY_FEATURE_VERSION = "v1"


class FeatureVersionMismatch(RuntimeError):
    """모델과 입력 패널의 피처가 맞지 않는다(피처 버전이 다르거나 모델 피처 열이 패널에 없음)."""


def model_feature_version(model: object) -> str:
    return str(getattr(model, "feature_version", None) or LEGACY_FEATURE_VERSION)


def check_model_feature_version(model: object, panel_version: str, label: str = "") -> None:
    """버전이 다르면 FeatureVersionMismatch를 낸다."""
    model_version = model_feature_version(model)
    if model_version != panel_version:
        prefix = f"{label}: " if label else ""
        raise FeatureVersionMismatch(
            f"{prefix}모델 피처 버전 {model_version}과 패널 피처 버전 {panel_version}이 다릅니다. "
            "같은 피처 정의로 만든 패널과 모델을 쓰거나 모델을 다시 학습하세요."
        )


def check_model_feature_cols(model: object, columns: Iterable[str], label: str = "") -> None:
    """모델이 학습한 피처 열이 패널에 없으면 FeatureVersionMismatch를 낸다(예측 중 KeyError 대신)."""
    available = set(columns)
    missing = [c for c in (getattr(model, "feature_cols", None) or []) if c not in available]
    if missing:
        prefix = f"{label}: " if label else ""
        raise FeatureVersionMismatch(
            f"{prefix}모델 피처 열 {len(missing)}개가 패널에 없습니다(예: {missing[:5]}). "
            "모델을 학습할 때와 같은 입력(외부지표 포함)으로 만든 패널을 쓰거나 모델을 다시 학습하세요."
        )
