from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.features.kpi import UTIL_RATE_CAVEAT, format_util_rate
from imradar.utils import safe_float


@dataclass
class Action:
    segment_id: str
    month: pd.Timestamp
    action_type: str
    title: str
    rationale: str
    score: float


def _w_grade(grade: str, cfg: RadarConfig) -> float:
    return float(cfg.grade_weights.get(str(grade), 1.0))


def _w_dedicated(flag: str, cfg: RadarConfig) -> float:
    return float(cfg.dedicated_weights.get(str(flag), 1.0))


def _safe_pct_change(cur: float, future: float, min_base: float = 1.0, cap: float = 5.0) -> float:
    denom = max(abs(cur), min_base)
    pct = (future - cur) / denom
    return float(np.clip(pct, -cap, cap))


def generate_actions_for_row(
    row: pd.Series,
    preds: Dict[str, float],
    alerts: Optional[pd.DataFrame] = None,
    top_k: int = 3,
    cfg: Optional[RadarConfig] = None,
) -> List[Action]:
    """
    Rule-based candidate generation + score ranking (label-free NBA).
    - row: current month segment metrics (KPIs + derived)
    - preds: dict of predicted next KPI values (e.g., {"예금총잔액":..., "대출총잔액":...})
    - alerts: residual alerts for the same month (optional)
    - cfg: RadarConfig for thresholds
    """
    if cfg is None:
        cfg = RadarConfig()

    segment_id = row["segment_id"]
    month = row["month"]
    grade = row.get("법인_고객등급", "")
    dedicated = row.get("전담고객여부", "")
    industry = row.get("업종_중분류", "미분류")
    region = row.get("사업장_시도", "미정")

    w = _w_grade(grade, cfg) * _w_dedicated(dedicated, cfg)

    cand: List[Action] = []

    # Helper: risk severity weight from alerts
    sev_w = 0.0
    alert_reason = ""
    if alerts is not None and not alerts.empty:
        a = alerts[alerts["segment_id"] == segment_id]
        if not a.empty:
            # Take worst residual_pct
            worst = a.sort_values("residual_pct").iloc[0]
            rp = float(worst["residual_pct"])
            # severity: negative drop is higher risk
            sev_w = min(2.0, max(0.0, -rp))  # 0~2
            alert_reason = f"(예측대비 {rp:.1%} 이탈)"

    # Growth deltas (pred - current)
    def delta(k: str) -> float:
        if k in preds and k in row.index and pd.notnull(row[k]) and pd.notnull(preds[k]):
            return float(preds[k] - float(row[k]))
        return 0.0

    def pct_delta(k: str) -> float:
        """변화율 계산"""
        if k in preds and k in row.index and pd.notnull(row[k]) and pd.notnull(preds[k]):
            cur = float(row[k])
            return _safe_pct_change(cur, float(preds[k]))
        return 0.0

    d_dep = delta("예금총잔액")
    d_loan = delta("대출총잔액")
    d_card = delta("카드총사용")
    d_fx = delta("FX총액")

    pct_dep = pct_delta("예금총잔액")
    pct_loan = pct_delta("대출총잔액")
    pct_card = pct_delta("카드총사용")

    # Basic derived metrics
    util = min(max(safe_float(row.get("한도소진율")), 0.0), 5.0)
    net = safe_float(row.get("순유입"))
    # 비중 결측은 '낮음'이 아니라 알 수 없음(비교가 거짓이라 비중 규칙이 발동하지 않음)
    dig_share = safe_float(row.get("디지털비중"), default=np.nan)
    auto_share = safe_float(row.get("자동이체비중"), default=np.nan)

    # 자산 규모 정보
    cur_dep = safe_float(row.get("예금총잔액"))
    tier = "VIP" if cur_dep >= 1e9 else ("우수" if cur_dep >= 1e8 else "일반")

    # Thresholds from config
    liquidity_threshold = cfg.liquidity_stress_util_threshold
    digital_threshold = cfg.digital_onboard_threshold
    auto_threshold = cfg.auto_transfer_threshold

    # --- Deposit actions (더 상세한 핵심사유) ---
    if d_dep >= 0 and pct_dep > 0.02:
        score = pct_dep * 50.0 * w
        delta_eok = d_dep / 1e8
        rationale = f"예금잔액 {pct_dep:.1%} 증가 예측 (▲{delta_eok:,.1f}억원) → {tier} 고객 대상 우대금리 {industry} 특화상품 제안"
        cand.append(Action(segment_id, month, "DEPOSIT_GROWTH", "💰 예금 유치 강화 (VIP 우대)", rationale, score))

    if d_dep < 0 or sev_w > 0.3:
        score = abs(pct_dep) * 50.0 * w + sev_w * 5.0
        delta_eok = abs(d_dep) / 1e8
        rationale = f"예금 유출 위험 감지 {alert_reason} (▼{delta_eok:,.1f}억원 예상) → {region} 지점 RM 긴급 접촉 필요"
        cand.append(Action(segment_id, month, "DEPOSIT_DEFENSE", "⚠️ 예금 유출 방어 (긴급)", rationale, score))

    # --- Loan / liquidity actions ---
    if util >= liquidity_threshold and net < 0:
        score = (util - liquidity_threshold) * 10.0 * w + sev_w * 3.0
        net_eok = abs(net) / 1e8
        rationale = f"한도소진율 {format_util_rate(util)}({UTIL_RATE_CAVEAT}) + 순유출 {net_eok:,.1f}억원 → 운영자금 압박 가능 → 긴급 한도 리프레시/자금 지원 검토"
        cand.append(Action(segment_id, month, "LIQUIDITY_STRESS", "🚨 운영자금/한도 긴급 점검", rationale, score))

    if d_loan > 0 and pct_loan > 0.05:
        score = pct_loan * 40.0 * w
        loan_eok = d_loan / 1e8
        rationale = f"여신 수요 {pct_loan:.1%} 증가 예측 (▲{loan_eok:,.1f}억원) → {industry} 업종 특화 대출상품 선제 안내"
        cand.append(Action(segment_id, month, "LOAN_OPP", "📈 여신 수요 선점", rationale, score))

    # --- Card usage actions ---
    if d_card < 0 and pct_card < -0.1:
        score = abs(pct_card) * 30.0 * w + sev_w * 2.0
        rationale = f"법인카드 사용 {pct_card:.1%} 감소 예측 → 결제처 확대/캐시백 혜택 제안으로 활성화 유도"
        cand.append(Action(segment_id, month, "CARD_DROP", "📉 법인카드 활성화 필요", rationale, score))

    # --- Digital/channel actions ---
    if dig_share < digital_threshold:
        score = (digital_threshold - dig_share) * 10.0 * w
        gap = digital_threshold - dig_share
        rationale = f"디지털비중 {dig_share:.0%} (목표 대비 {gap:.0%}p 부족) → 기업뱅킹 앱 온보딩/디지털 전환 교육 필요"
        cand.append(Action(segment_id, month, "DIGITAL_ONBOARD", "📱 디지털 전환 유도", rationale, score))

    if auto_share < auto_threshold:
        score = (auto_threshold - auto_share) * 10.0 * w
        gap = auto_threshold - auto_share
        rationale = f"자동이체비중 {auto_share:.0%} (목표 대비 {gap:.0%}p 부족) → CMS/정기결제 자동화 도입 권장"
        cand.append(Action(segment_id, month, "AUTO_TRANSFER", "🔄 자동이체/CMS 활성화", rationale, score))

    # --- FX (optional) ---
    if "FX총액" in row.index and row.get("FX총액", 0.0) > 0:
        fx_eok = float(row.get("FX총액", 0)) / 1e8
        pct_fx = pct_delta("FX총액")

        if d_fx >= 0 and pct_fx > 0.05:
            score = pct_fx * 40.0 * w
            rationale = f"외환거래 {pct_fx:.1%} 증가 예측 (현재 {fx_eok:,.1f}억원) → 환전우대/정산 편의 프로세스 개선 제안"
            cand.append(Action(segment_id, month, "FX_GROWTH", "💱 FX 거래 확대 기회", rationale, score))

        if d_fx < 0 and pct_fx < -0.1:
            score = abs(pct_fx) * 35.0 * w + sev_w * 2.0
            rationale = f"외환거래 {pct_fx:.1%} 감소 예측 (현재 {fx_eok:,.1f}억원) → 무역금융 니즈 점검/환헤지 상품 리텐션 필요"
            cand.append(Action(segment_id, month, "FX_RISK", "⚡ FX 거래 감소 경보", rationale, score))

    # Rank and return
    cand = sorted(cand, key=lambda a: a.score, reverse=True)
    return cand[:top_k]


def recommend_actions(
    current_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    month: pd.Timestamp,
    kpi_cols: List[str],
    alerts: Optional[pd.DataFrame] = None,
    top_k_per_segment: int = 3,
    top_n_global: int = 200,
) -> pd.DataFrame:
    """
    Build NBA list for all segments for a given month.
    - current_df: panel with KPIs (for month)
    - pred_df: predictions for month+1 keyed by segment_id and KPI columns
    """
    cur = current_df[current_df["month"] == month].copy()
    pr = pred_df.copy()

    merged = cur.merge(pr, on="segment_id", how="left", suffixes=("", "__pred"))
    actions: List[Dict] = []

    for _, row in merged.iterrows():
        preds = {}
        for k in kpi_cols:
            pred_col = f"{k}__pred"
            if pred_col in merged.columns:
                preds[k] = float(row.get(pred_col, np.nan))
        acts = generate_actions_for_row(row, preds, alerts=alerts, top_k=top_k_per_segment)
        for a in acts:
            actions.append({
                "month": a.month,
                "segment_id": a.segment_id,
                "action_type": a.action_type,
                "title": a.title,
                "rationale": a.rationale,
                "score": a.score,
                "업종_중분류": row.get("업종_중분류", ""),
                "사업장_시도": row.get("사업장_시도", ""),
                "법인_고객등급": row.get("법인_고객등급", ""),
                "전담고객여부": row.get("전담고객여부", ""),
            })

    out = pd.DataFrame(actions)
    if out.empty:
        return out

    # action_type별 균형 선택 (다양성 확보)
    out = out.sort_values("score", ascending=False)

    if "action_type" in out.columns and len(out["action_type"].unique()) > 1:
        action_types = out["action_type"].unique()
        n_types = len(action_types)
        per_type = max(1, top_n_global // n_types)  # 타입당 최소 할당

        balanced_actions = []
        for at in action_types:
            type_actions = out[out["action_type"] == at].head(per_type)
            balanced_actions.append(type_actions)

        out = pd.concat(balanced_actions, ignore_index=True)
        # 남은 슬롯 채우기 (전체 score 상위에서)
        remaining = top_n_global - len(out)
        if remaining > 0:
            original_sorted = pd.DataFrame(actions).sort_values("score", ascending=False)
            for _, row in original_sorted.iterrows():
                if len(out) >= top_n_global:
                    break
                # 중복 방지
                existing = out[(out["segment_id"] == row.get("segment_id")) &
                               (out["action_type"] == row.get("action_type"))]
                if existing.empty:
                    out = pd.concat([out, pd.DataFrame([row])], ignore_index=True)

        out = out.sort_values("score", ascending=False).head(top_n_global).reset_index(drop=True)
    else:
        out = out.head(top_n_global).reset_index(drop=True)

    return out
