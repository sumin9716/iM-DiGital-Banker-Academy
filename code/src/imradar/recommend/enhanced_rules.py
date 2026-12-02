"""세그먼트 NBA(Next Best Action) 규칙 엔진. 금액 단위는 백만원.

- 대상: 당월 관측 세그먼트(features.eligibility의 current 기준, 고객 수 ≥ cfg.nba_min_customers)
- 트리거: 다음 달 예측 변화율(방어·이탈 방지·성장·대출·신용·카드) 또는 세그먼트 상태(교차판매·디지털·자동이체·한도 점검)
- 점수: priority_score(방향 변화율, 변화 금액) 한 척도. 정적 유형은 관련 금액의 cfg.nba_static_pct 변화로 본다
- 잔차 경보는 트리거·점수에 쓰지 않고 같은 KPI 액션의 사유 문구와 alert_flag 열에만 남긴다
- 전월 실적(lag)은 사유 문구에만 쓴다(다음 달 예금은 평균으로 되돌아가는 경향이 있어 점수에 넣지 않음)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.features.eligibility import eligible_mask, value_at_offset
from imradar.features.kpi import UTIL_RATE_CAVEAT, format_amount, format_util_rate
from imradar.utils import safe_float

DEPOSIT, LOAN, CARD, DIGITAL, NET, FX = "예금총잔액", "대출총잔액", "카드총사용", "디지털거래금액", "순유입", "FX총액"
PRED_KPIS = (DEPOSIT, LOAN, CARD, DIGITAL, NET, FX)
KPI_SHORT = {DEPOSIT: "예금", LOAN: "대출", CARD: "카드", DIGITAL: "디지털", NET: "순유입", FX: "FX"}
LAG_KPIS = (DEPOSIT,)
CHANNEL_SUM_COLS = ("창구거래금액__sum", "ATM거래금액__sum", "자동이체금액__sum")

ROUTINE = "ROUTINE_REVIEW"
# 액션에 같은 KPI의 당월 경보만 붙인다
ALERT_KPIS_BY_TYPE: Dict[str, tuple] = {
    "DEPOSIT_DEFENSE": (DEPOSIT,),
    "CHURN_PREVENTION": (DEPOSIT,),
    "DEPOSIT_GROWTH": (DEPOSIT,),
    "LOAN_EXPANSION": (LOAN,),
    "CREDIT_RISK": (LOAN,),
    "CARD_DROP": (CARD,),
    "LIQUIDITY_STRESS": (DEPOSIT, LOAN),
    "DIGITAL_ONBOARD": (DIGITAL,),
    "DIGITAL_PREMIUM": (DIGITAL,),
}
IGNORED_ALERT_TYPES = ("NORMAL", "EMPTY")

ACTION_COLS = [
    "segment_id", "month", "action_type", "title", "rationale", "cause_summary",
    "score", "urgency", "category", "alert_flag",
]
TOP_BASE_COLS = ["month", "segment_id", "action_type", "title", "rationale", "score"]
PCT_CAP = 5.0  # 변화율 계산 상한(±500%)


@dataclass
class EnhancedAction:
    segment_id: str
    month: pd.Timestamp
    action_type: str
    title: str
    rationale: str
    cause_summary: str
    score: float
    urgency: str  # HIGH, MEDIUM, LOW
    category: str  # RETENTION, GROWTH, RISK_MGMT, CROSS_SELL, DIGITAL, MONITOR
    alert_flag: str = ""


def _num(val) -> Optional[float]:
    """숫자 또는 None(결측·변환 불가·무한)."""
    v = safe_float(val, default=np.nan)
    return None if not np.isfinite(v) else v


def pct_change(cur: Optional[float], future: Optional[float], min_base: float = 1.0, cap: float = PCT_CAP) -> Optional[float]:
    """(future - cur) / max(|cur|, min_base), ±cap에서 자름. 한쪽이 없으면 None."""
    if cur is None or future is None:
        return None
    return float(np.clip((future - cur) / max(abs(cur), min_base), -cap, cap))


def pct_text(p: float, signed: bool = False, cap: float = PCT_CAP) -> str:
    """사유 문구의 변화율. 계산 상한(cap)에 닿은 값은 그 값으로 쓰지 않고 '500% 초과'로 쓴다."""
    sign = ("+" if p > 0 else "-") if signed else ""
    if abs(p) >= cap:
        return f"{sign}{cap:.0%} 초과"
    return f"{p:+.1%}" if signed else f"{abs(p):.1%}"


def priority_score(directional_pct: float, amount: float, weight: float = 1.0, pct_cap: float = 1.0) -> float:
    """유형 공통 우선순위 = 20 × 가중치 × min(방향 변화율, pct_cap) × log10(1 + 변화 금액).

    directional_pct는 그 유형이 기대하는 방향의 크기다: 방어는 max(0, -변화율), 성장은 max(0, 변화율).
    음수는 0으로 본다. amount는 같은 방향의 변화 금액(백만원).
    """
    p = min(max(float(directional_pct), 0.0), pct_cap)
    a = max(float(amount), 0.0)
    return 20.0 * weight * p * math.log10(1.0 + a)


def classify_tier(deposit: float, customers: float, cfg: RadarConfig) -> str:
    """고객 1인당 예금으로 등급을 매긴다(VVIP/VIP/우수/일반)."""
    per_customer = float(deposit) / max(float(customers), 1.0)
    for tier in ("VVIP", "VIP", "우수"):
        if per_customer >= cfg.nba_tier_per_customer[tier]:
            return tier
    return "일반"


def segment_weight(grade, dedicated, cfg: RadarConfig) -> float:
    return float(cfg.grade_weights.get(str(grade), 1.0)) * float(cfg.dedicated_weights.get(str(dedicated), 1.0))


def _min_base(kpi: str, cfg: RadarConfig) -> float:
    return float(cfg.nba_pct_min_base.get(kpi, cfg.nba_pct_default_min_base))


def _share(row: Mapping, col: str) -> float:
    """채널 비중. 채널 거래가 모두 0이면(비중 0으로 채워짐) 알 수 없음(NaN)."""
    share = safe_float(row.get(col), default=np.nan)
    if not any(c in row for c in CHANNEL_SUM_COLS):
        return share
    total = sum(safe_float(row.get(c)) for c in CHANNEL_SUM_COLS) + safe_float(row.get(DIGITAL))
    return share if total > 0 else np.nan


def _alert_texts(alerts) -> Dict[str, str]:
    """세그먼트 경보 → {KPI: 문구}. alerts는 DataFrame 또는 (kpi, alert_type, residual_pct) 목록."""
    if alerts is None:
        return {}
    if isinstance(alerts, pd.DataFrame):
        if alerts.empty:
            return {}
        alerts = zip(alerts["kpi"], alerts["alert_type"], alerts["residual_pct"])
    out: Dict[str, str] = {}
    for kpi, alert_type, rp in alerts:
        if alert_type in IGNORED_ALERT_TYPES or not isinstance(kpi, str) or kpi in out:
            continue
        rp = _num(rp)
        dev = f" 실적 예측대비 {rp:+.0%}" if rp is not None else ""
        out[kpi] = f"{KPI_SHORT.get(kpi, kpi)} {alert_type}{dev}"
    return out


def generate_enhanced_actions(
    row: Mapping,
    preds: Mapping[str, float],
    alerts=None,
    fx_regime: str = "",
    top_k: Optional[int] = None,
    cfg: Optional[RadarConfig] = None,
) -> List[EnhancedAction]:
    """한 세그먼트-월의 액션 후보를 점수순으로(범주당 cfg.nba_max_per_category건, 최대 top_k건).

    row: 당월 KPI 값(백만원)과 세그먼트 키. '{KPI}_lag1'(전월 값)이 있으면 사유 문구에 쓴다.
    preds: 다음 달 KPI 예측(백만원). 없는 KPI의 예측 규칙은 발동하지 않는다.
    alerts: 이 세그먼트의 당월 경보(DataFrame: segment_id·kpi·alert_type·residual_pct, 또는 튜플 목록).
    """
    cfg = cfg or RadarConfig()
    top_k = cfg.nba_top_k_per_segment if top_k is None else top_k
    segment_id = str(row.get("segment_id", ""))
    month = pd.Timestamp(row.get("month")) if row.get("month") is not None else pd.NaT
    if isinstance(alerts, pd.DataFrame) and not alerts.empty and "segment_id" in alerts.columns:
        alerts = alerts[alerts["segment_id"] == segment_id]
    alert_texts = _alert_texts(alerts)

    industry = str(row.get("업종_중분류", "미분류"))
    region = str(row.get("사업장_시도", "미정"))
    dep, loan, card = (safe_float(row.get(k)) for k in (DEPOSIT, LOAN, CARD))
    net, fx = safe_float(row.get(NET)), safe_float(row.get(FX))
    customers = safe_float(row.get("customer_count"), default=1.0)
    per_customer = max(customers, 1.0)
    w = segment_weight(row.get("법인_고객등급", ""), row.get("전담고객여부", ""), cfg)
    tier = classify_tier(dep, customers, cfg)
    pred = {k: _num(preds.get(k)) for k in PRED_KPIS}

    def change(kpi: str, cur: float) -> Optional[float]:
        """트리거용 변화율(KPI 실질성 하한 적용)."""
        return pct_change(cur, pred[kpi], min_base=_min_base(kpi, cfg))

    def shown(kpi: str, cur: float) -> str:
        """문구용 실제 변화율 크기(하한 없음, 트리거용 이상)."""
        return pct_text(pct_change(cur, pred[kpi]))

    def static_score(base_amount: float) -> float:
        return priority_score(cfg.nba_static_pct, cfg.nba_static_pct * abs(base_amount), w)

    lag_dep = _num(row.get(f"{DEPOSIT}_lag1"))
    lag_dep_pct = pct_change(lag_dep, dep)
    lag_text = f", 전월 대비 {pct_text(lag_dep_pct, signed=True)}" if lag_dep_pct is not None else ""

    cands: List[EnhancedAction] = []

    def add(action_type, title, rationale, cause, score, urgency, category):
        flags = [alert_texts[k] for k in ALERT_KPIS_BY_TYPE.get(action_type, ()) if k in alert_texts]
        flag = "; ".join(flags)
        if flag:
            rationale = f"{rationale} [당월 경보: {flag}]"
        cands.append(EnhancedAction(
            segment_id, month, action_type, title, rationale, cause, float(score), urgency, category, flag,
        ))

    # 1. 예금: 예측 하락 → 이탈 방지(순유출) 또는 방어, 예측 상승 → 성장. 같은 예측이라 서로 배타적이다
    p_dep = change(DEPOSIT, dep)
    if p_dep is not None and p_dep < -cfg.nba_defense_drop_pct:
        drop = dep - pred[DEPOSIT]
        score = priority_score(-p_dep, drop, w)
        if net < 0:
            add("CHURN_PREVENTION", "⚠️ 이탈 방지 필요",
                f"예금 {shown(DEPOSIT, dep)} 감소 예측(▼{format_amount(drop)}) + 순유출 {format_amount(-net)}{lag_text}"
                f" → {region} 지점 RM 접촉 및 리텐션 프로그램 적용",
                f"예금 감소 예측 | 순유출 {format_amount(-net)}", score, "HIGH", "RETENTION")
        else:
            add("DEPOSIT_DEFENSE", "🛡️ 예금 유출 방어",
                f"예금 {shown(DEPOSIT, dep)} 감소 예측(▼{format_amount(drop)}){lag_text} → 금리 우대 및 특별 혜택 제안",
                f"예금 감소 예측 | 유출 규모 약 {format_amount(drop)}", score, "HIGH", "RETENTION")
    elif p_dep is not None and p_dep > cfg.nba_growth_pct:
        gain = pred[DEPOSIT] - dep
        add("DEPOSIT_GROWTH", f"💰 예금 유치 강화 ({tier} 우대)",
            f"예금 {shown(DEPOSIT, dep)} 증가 예측(▲{format_amount(gain)}){lag_text} → {industry} 특화 우대금리 상품 제안",
            f"예금 증가 예측 | +{format_amount(gain)}", priority_score(p_dep, gain, w),
            "HIGH" if p_dep >= 0.1 else "MEDIUM", "GROWTH")

    # 2. 대출: 급증 예측 + 순유출이면 신용 점검, 아니면 확대 기회
    p_loan = change(LOAN, loan)
    if loan >= cfg.nba_loan_min and p_loan is not None:
        gain = pred[LOAN] - loan
        if p_loan > cfg.nba_credit_loan_growth_pct and net < 0:
            add("CREDIT_RISK", "⚠️ 신용 리스크 점검",
                f"대출 {pct_text(p_loan)} 증가 예측(▲{format_amount(gain)}) + 순유출 {format_amount(-net)}"
                " → 상환 능력 점검 및 리스크 관리 강화",
                "대출 급증 예측 | 순유출 | 상환 부담 우려", priority_score(p_loan, gain, w), "HIGH", "RISK_MGMT")
        elif p_loan > cfg.nba_loan_growth_pct:
            add("LOAN_EXPANSION", "📈 여신 수요 선점",
                f"대출 {pct_text(p_loan)} 증가 예측(▲{format_amount(gain)}) → {industry} 업종 특화 대출상품 선제 안내",
                f"대출 수요 증가 예측 | +{format_amount(gain)}", priority_score(p_loan, gain, w), "MEDIUM", "GROWTH")

    # 3. 카드: 사용 감소 예측
    p_card = change(CARD, card)
    if card > 0 and p_card is not None and p_card < -cfg.nba_card_drop_pct:
        drop = card - pred[CARD]
        add("CARD_DROP", "📉 법인카드 활성화 필요",
            f"법인카드 사용 {pct_text(p_card)} 감소 예측(▼{format_amount(drop)}) → 결제처 확대/캐시백 혜택 제안",
            f"카드 사용 감소 예측 | -{format_amount(drop)}", priority_score(-p_card, drop, w), "MEDIUM", "RETENTION")

    # 4. 순유입 증가 예측 → 잉여자금 활용
    p_net = change(NET, net)
    if net > 0 and p_net is not None and p_net > cfg.nba_growth_pct:
        gain = pred[NET] - net
        add("GROWTH_OPPORTUNITY", "📈 성장 기회 포착",
            f"순유입 {format_amount(net)}, 다음 달 {shown(NET, net)} 증가 예측 → 잉여자금 활용 투자상품 제안",
            f"순유입 증가 예측 | +{format_amount(gain)}", priority_score(p_net, gain, w), "MEDIUM", "GROWTH")

    # 5. FX: FX총액 단위와 레짐 연결을 확인하기 전까지 끔
    if cfg.nba_enable_fx_rules and fx >= cfg.nba_fx_min:
        p_fx = change(FX, fx)
        if p_fx is not None and p_fx > cfg.nba_loan_growth_pct:
            gain = pred[FX] - fx
            add("FX_EXPANSION", "💱 FX 거래 확대",
                f"외환거래 {pct_text(p_fx)} 증가 예측(▲{format_amount(gain)}) → 환전우대 및 무역금융 확대 제안",
                f"FX 증가 예측 | +{format_amount(gain)}", priority_score(p_fx, gain, w), "MEDIUM", "GROWTH")
        if "HighVol" in str(fx_regime):
            add("FX_RISK", "⚡ 환리스크 관리",
                f"환율 고변동성 국면(FX거래 {format_amount(fx)}) → 환헤지 상품 및 환전 타이밍 분산 안내",
                f"환율 고변동성 | FX 노출 {format_amount(fx)}", static_score(fx), "MEDIUM", "RISK_MGMT")
        if p_dep is not None and p_dep < 0 and p_fx is not None and p_fx < 0:
            add("ENGAGEMENT_DROP", "📉 거래 활성화 필요",
                f"예금 {-p_dep:.1%}·외환 {-p_fx:.1%} 동반 감소 예측 → 맞춤형 상품/서비스 재설계 및 관계 강화",
                "예금/FX 동반 감소 예측", priority_score(-p_dep, dep - pred[DEPOSIT], w), "MEDIUM", "RETENTION")

    # 6. 한도 사용 점검(정보성): 한도소진율 정의(총대출/한도)를 확인하기 전까지 낮은 긴급도와 점수 상한.
    #    1을 넘는 값(한도가 있는 행의 약 80%)은 분자·분모가 다른 여신을 가리키는 정의 문제라 쓰지 않는다
    util = _num(row.get("한도소진율"))
    if util is not None and cfg.liquidity_stress_util_threshold <= util <= 1.0 and net < 0:
        add("LIQUIDITY_STRESS", "📋 한도 사용 점검(정보성)",
            f"한도소진율 {format_util_rate(util)}({UTIL_RATE_CAVEAT}) + 순유출 {format_amount(-net)}"
            " → 한도·운전자금 사용 현황 점검(정보성, 한도소진율 정의 확인 필요)",
            f"한도소진율 {format_util_rate(util)} | 순유출 {format_amount(-net)}",
            min(static_score(net), cfg.nba_info_score_cap), "LOW", "RISK_MGMT")

    # 7. 교차판매(고객 1인당 기준)
    dep_pc = dep / per_customer
    if dep_pc >= cfg.nba_xsell_loan_dep_pc and loan < cfg.nba_loan_min:
        add("CROSS_SELL_LOAN", "🔗 대출 교차판매",
            f"예금 거래 우수({tier}, 1인당 {format_amount(dep_pc)}) + 여신 미보유 → 신용/담보대출 사전승인 한도 안내",
            f"{tier} | 여신 미보유", static_score(dep), "LOW", "CROSS_SELL")
    if dep_pc >= cfg.nba_xsell_card_dep_pc and card / per_customer < cfg.nba_xsell_card_max_pc:
        add("CROSS_SELL_CARD", "🔗 카드 교차판매",
            f"예금 1인당 {format_amount(dep_pc)} + 카드 1인당 {format_amount(card / per_customer)} → 맞춤형 카드 발급 혜택 안내",
            "카드 활용 저조", static_score(dep), "LOW", "CROSS_SELL")
    if cfg.nba_enable_cross_sell_fx and dep_pc >= cfg.nba_xsell_fx_dep_pc and fx < cfg.nba_fx_min:
        add("CROSS_SELL_FX", "🔗 FX 서비스 제안",
            f"{tier} 고객 + FX 미이용 → 외환 거래 니즈 파악 및 환전 우대 서비스 안내",
            f"{tier} | FX 미이용", static_score(dep), "LOW", "CROSS_SELL")
    if tier in ("VIP", "VVIP") and net > 0 and dep > 0 and net / dep >= cfg.nba_invest_net_ratio:
        add("CROSS_SELL_INVEST", "🔗 투자상품 제안",
            f"{tier} 고객 + 순유입 {format_amount(net)}(예금의 {net / dep:.0%}) → PB 연결 및 자산관리 포트폴리오 제안",
            f"{tier} | 순유입 양호", static_score(net), "LOW", "CROSS_SELL")

    # 8. 디지털·자동이체(채널 거래가 없으면 비중을 알 수 없어 쓰지 않는다)
    digital_share = _share(row, "디지털비중")
    thr = cfg.digital_onboard_threshold
    if digital_share < thr and dep_pc >= cfg.nba_digital_dep_pc:
        add("DIGITAL_ONBOARD", "📱 디지털 전환 유도",
            f"디지털비중 {digital_share:.0%}(목표 {thr:.0%} 대비 {(thr - digital_share) * 100:.0f}%p 부족)"
            " → 모바일뱅킹 온보딩 및 전환 인센티브 제공",
            f"디지털비중 {digital_share:.0%}", static_score(dep), "LOW", "DIGITAL")
    if digital_share > cfg.nba_digital_premium_share and tier in ("VIP", "VVIP"):
        add("DIGITAL_PREMIUM", "🌟 디지털 VIP 혜택",
            f"디지털 활성 {tier} 고객(디지털비중 {digital_share:.0%}) → 디지털 VIP 프로그램 안내로 로열티 강화",
            f"디지털 활성 | {tier}", static_score(dep), "LOW", "DIGITAL")
    auto_share = _share(row, "자동이체비중")
    a_thr = cfg.auto_transfer_threshold
    if auto_share < a_thr and dep_pc >= cfg.nba_digital_dep_pc:
        add("AUTO_TRANSFER", "🔄 자동이체/CMS 활성화",
            f"자동이체비중 {auto_share:.0%}(목표 {a_thr:.0%} 대비 {(a_thr - auto_share) * 100:.0f}%p 부족)"
            " → CMS/정기결제 자동화 도입 권장",
            f"자동이체비중 {auto_share:.0%}", static_score(dep), "LOW", "DIGITAL")

    # 9. 해당 규칙이 없으면 정기 점검(점수 0, 전역 목록에 넣지 않음)
    if not cands:
        add(ROUTINE, "📊 정기 점검", f"{tier} 고객 정기 관리 → 상품 정보 제공 및 관계 유지 활동",
            "정상 범위 | 정기 모니터링 대상", 0.0, "LOW", "MONITOR")

    cands.sort(key=lambda a: a.score, reverse=True)
    result: List[EnhancedAction] = []
    per_category: Dict[str, int] = {}
    for action in cands:
        if per_category.get(action.category, 0) < cfg.nba_max_per_category:
            result.append(action)
            per_category[action.category] = per_category.get(action.category, 0) + 1
        if len(result) >= top_k:
            break
    return result


def _alerts_by_segment(alerts: Optional[pd.DataFrame], month: pd.Timestamp) -> Dict[str, list]:
    if alerts is None or alerts.empty:
        return {}
    a = alerts
    if "month" in a.columns:
        a = a[pd.to_datetime(a["month"]) == month]
    a = a[~a["alert_type"].isin(IGNORED_ALERT_TYPES) & a["kpi"].notna()]
    out: Dict[str, list] = {}
    for seg, kpi, t, rp in zip(a["segment_id"], a["kpi"], a["alert_type"], a["residual_pct"]):
        out.setdefault(str(seg), []).append((kpi, t, rp))
    return out


def _normalize_preds(preds_df: Optional[pd.DataFrame]) -> Dict[str, Dict[str, float]]:
    """segment_id + KPI 열(또는 '{KPI}__pred')의 예측표 → {segment_id: {KPI: 값}}."""
    if preds_df is None or preds_df.empty:
        return {}
    p = preds_df.rename(columns={c: c[: -len("__pred")] for c in preds_df.columns if c.endswith("__pred")})
    cols = [k for k in PRED_KPIS if k in p.columns]
    p = p.drop_duplicates("segment_id", keep="first").set_index("segment_id")[cols]
    return {str(seg): rec for seg, rec in zip(p.index, p.to_dict("records"))}


def eligible_rows(panel: pd.DataFrame, month: pd.Timestamp, cfg: RadarConfig) -> pd.DataFrame:
    """추천 대상 세그먼트의 당월 행 + 전월 값('{KPI}_lag1'). 대상은 당월 관측(고객 수 ≥ nba_min_customers)."""
    prev = month - pd.DateOffset(months=1)
    sub = panel[pd.to_datetime(panel["month"]).isin([prev, month])].reset_index(drop=True)
    mask = eligible_mask(sub, basis="current", min_customers=cfg.nba_min_customers, month=month).to_numpy()
    rows = sub[mask].copy()
    for kpi in LAG_KPIS:
        if kpi in sub.columns:
            rows[f"{kpi}_lag1"] = value_at_offset(sub, sub[kpi], -1).to_numpy()[mask]
    return rows


def recommend_enhanced_actions(
    panel: pd.DataFrame,
    preds_df: Optional[pd.DataFrame],
    alerts: Optional[pd.DataFrame] = None,
    month: Optional[pd.Timestamp] = None,
    fx_regime_col: str = "regime",
    top_k: Optional[int] = None,
    cfg: Optional[RadarConfig] = None,
) -> pd.DataFrame:
    """세그먼트별 액션(ACTION_COLS + 세그먼트 키). month 기본값은 패널 마지막 달.

    preds_df: segment_id + KPI(또는 '{KPI}__pred') 열의 다음 달 예측(백만원).
    alerts: 경보 표(segment_id, kpi, alert_type, residual_pct[, month]). NORMAL·EMPTY 행은 쓰지 않는다.
    """
    cfg = cfg or RadarConfig()
    month = pd.Timestamp(month) if month is not None else pd.Timestamp(panel["month"].max())
    key_cols = [c for c in cfg.segment_keys if c in panel.columns]
    rows = eligible_rows(panel, month, cfg)
    preds = _normalize_preds(preds_df)
    alerts_by_seg = _alerts_by_segment(alerts, month)
    records = []
    for row in rows.to_dict("records"):
        seg = str(row["segment_id"])
        actions = generate_enhanced_actions(
            row, preds.get(seg, {}), alerts_by_seg.get(seg), fx_regime=str(row.get(fx_regime_col, "") or ""),
            top_k=top_k, cfg=cfg,
        )
        keys = {c: row.get(c, "") for c in key_cols}
        records.extend({**asdict(a), **keys} for a in actions)
    out = pd.DataFrame(records, columns=ACTION_COLS + key_cols)
    out["score"] = out["score"].astype("float64")
    return out.sort_values(["segment_id", "score"], ascending=[True, False], kind="mergesort").reset_index(drop=True)


def select_top_actions(
    actions: pd.DataFrame,
    top_n: Optional[int] = None,
    max_type_share: Optional[float] = None,
    cfg: Optional[RadarConfig] = None,
) -> pd.DataFrame:
    """전역 목록: 정기 점검을 뺀 액션을 점수순으로, 유형당 최대 ceil(max_type_share × top_n)건.

    열은 actions_top.csv 계약(month, segment_id, action_type, title, rationale, score, 세그먼트 키 4열).
    """
    cfg = cfg or RadarConfig()
    top_n = cfg.nba_top_n_global if top_n is None else top_n
    share = cfg.nba_max_type_share if max_type_share is None else max_type_share
    cols = TOP_BASE_COLS + [c for c in cfg.segment_keys if c in actions.columns]
    a = actions[actions["action_type"] != ROUTINE]
    a = a.sort_values(["score", "segment_id", "action_type"], ascending=[False, True, True], kind="mergesort")
    if share:
        a = a.groupby("action_type", sort=False).head(int(math.ceil(share * top_n)))
    return a.head(top_n)[cols].reset_index(drop=True)


def action_coverage(actions: pd.DataFrame, panel: pd.DataFrame, month: pd.Timestamp, cfg: Optional[RadarConfig] = None) -> Dict:
    """활성 세그먼트(추천 대상) 대비 액션 커버리지. 정기 점검을 뺀 실행 액션 커버리지도 낸다."""
    cfg = cfg or RadarConfig()
    month = pd.Timestamp(month)
    n_active = int(eligible_mask(panel, basis="current", min_customers=cfg.nba_min_customers, month=month).sum())
    a = actions[pd.to_datetime(actions["month"]) == month] if len(actions) else actions
    acting = a[a["action_type"] != ROUTINE] if len(a) else a
    n_seg = int(a["segment_id"].nunique()) if len(a) else 0
    n_acting = int(acting["segment_id"].nunique()) if len(acting) else 0
    return {
        "month": month.strftime("%Y-%m"),
        "n_active": n_active,
        "n_actions": int(len(a)),
        "n_segments": n_seg,
        "n_segments_acting": n_acting,
        "coverage": n_seg / n_active if n_active else float("nan"),
        "coverage_acting": n_acting / n_active if n_active else float("nan"),
        "by_type": {str(k): int(v) for k, v in a["action_type"].value_counts().items()} if len(a) else {},
    }

