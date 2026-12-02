from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class RadarConfig:
    """Configuration for segment radar MVP."""

    # Column names (internal data)
    month_col: str = "기준년월"

    # Segment keys (recommended MVP)
    segment_keys: List[str] = field(default_factory=lambda: [
        "업종_중분류",
        "사업장_시도",
        "법인_고객등급",
        "전담고객여부",
    ])

    # Monetary amount columns (float)
    amount_cols: List[str] = field(default_factory=lambda: [
        "요구불예금잔액",
        "거치식예금잔액",
        "적립식예금잔액",
        "여신한도금액",
        "여신_운전자금대출잔액",
        "여신_시설자금대출잔액",
        "외환_수출실적금액",
        "외환_수입실적금액",
        "신용카드사용금액",
        "체크카드사용금액",
        "창구거래금액",
        "인터넷뱅킹거래금액",
        "스마트뱅킹거래금액",
        "폰뱅킹거래금액",
        "ATM거래금액",
        "자동이체금액",
        "요구불입금금액",
        "요구불출금금액",
        # Optional balances (can be used as additional features)
        "수익증권잔액",
        "신탁잔액",
        "퇴직연금잔액",
    ])

    # Bucketed count columns (categorical buckets such as "0건", "2건초과 5건이하", ...)
    bucket_count_cols: List[str] = field(default_factory=lambda: [
        "요구불예금좌수",
        "거치식예금좌수",
        "적립식예금좌수",
        "수익증권좌수",
        "신탁좌수",
        "퇴직연금좌수",
        "여신_운전자금대출좌수",
        "여신_시설자금대출좌수",
        "신용카드개수",
        "외환_수출실적거래건수",
        "외환_수입실적거래건수",
        "창구거래건수",
        "인터넷뱅킹거래건수",
        "스마트뱅킹거래건수",
        "폰뱅킹거래건수",
        "ATM거래건수",
        "자동이체거래건수",
    ])

    # KPI definitions
    kpi_defs: Dict[str, List[str]] = field(default_factory=lambda: {
        "예금총잔액": ["요구불예금잔액", "거치식예금잔액", "적립식예금잔액"],
        "대출총잔액": ["여신_운전자금대출잔액", "여신_시설자금대출잔액"],
        "카드총사용": ["신용카드사용금액", "체크카드사용금액"],
        "디지털거래금액": ["인터넷뱅킹거래금액", "스마트뱅킹거래금액", "폰뱅킹거래금액"],
        "순유입": ["요구불입금금액", "-요구불출금금액"],  # allow signed contribution
        "FX총액": ["외환_수출실적금액", "외환_수입실적금액"],
    })

    # Derived KPIs (for explainability/recommendation)
    derived_kpis: List[str] = field(default_factory=lambda: [
        "한도소진율",
        "디지털비중",
        "자동이체비중",
    ])

    # Forecast horizons (months ahead)
    horizons: List[int] = field(default_factory=lambda: [1, 2, 3])

    # Model Hyperparameters
    lgbm_n_estimators: int = 800
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_colsample_bytree: float = 0.9
    lgbm_random_state: int = 42

    # Regularization parameters
    lgbm_min_child_samples: int = 20
    lgbm_reg_alpha: float = 0.1  # L1 regularization
    lgbm_reg_lambda: float = 0.1  # L2 regularization
    lgbm_max_depth: int = -1  # -1 means no limit
    lgbm_n_jobs: Optional[int] = None  # None이면 OMP_NUM_THREADS, 그것도 없으면 모든 코어
    # 트리 수 선택: 학습 구간 마지막 lgbm_val_months개 원점월을 검증으로 두고 원 척도 WAPE가 가장 낮은 체크포인트
    lgbm_val_months: int = 3
    lgbm_tree_checkpoints: Tuple[int, ...] = (50, 100, 200, 300, 400, 600, 800)

    # 경보(models.residual_alerts). 금액 단위 백만원
    # 실질성 하한: max(예측, 전월, 당월)이 이 값 이상인 행만 경보. log 비율의 오프셋 c로도 쓴다
    alert_min_scale: Dict[str, float] = field(default_factory=lambda: {
        "예금총잔액": 100.0, "대출총잔액": 100.0, "카드총사용": 10.0, "디지털거래금액": 100.0,
    })
    alert_default_min_scale: float = 100.0
    # 탐지 임계 (하락, 상승) = 실적/예측 - 1. log 비율로는 log1p(값)
    alert_thresholds: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "예금총잔액": (-0.15, 0.30), "대출총잔액": (-0.20, 0.40), "카드총사용": (-0.25, 0.50), "디지털거래금액": (-0.20, 0.40),
    })
    alert_default_threshold: Tuple[float, float] = (-0.20, 0.40)
    # 심각도: 탐지 임계를 넘으면 LOW, |log 비율|이 log(배수) 이상이면 MEDIUM/HIGH/CRITICAL(하락은 1/배수)
    alert_severity_ratios: Tuple[float, float, float] = (1.5, 2.0, 3.0)

    # Recommendation Thresholds
    # 한도소진율 임계(정의 확인 필요, features/kpi.py 참고)
    liquidity_stress_util_threshold: float = 0.70  # 한도 사용 점검(정보성): 이 값 이상 + 순유출
    digital_onboard_threshold: float = 0.40
    # FX 레이더(models.fx_regime): 점수 대상 최소 FX 금액(백만원)과 우선순위 등급 비율(A, B, C, D)
    fx_min_amount: float = 1.0
    fx_grade_shares: Tuple[float, float, float, float] = (0.2, 0.3, 0.3, 0.2)
    auto_transfer_threshold: float = 0.15

    # 추천(recommend.enhanced_rules). 금액 단위 백만원
    nba_min_customers: int = 1  # 당월 고객 수 하한(features.eligibility의 current 기준)
    nba_top_k_per_segment: int = 5
    nba_max_per_category: int = 2  # 세그먼트 목록에서 같은 범주 최대 건수
    nba_top_n_global: int = 200  # 전역 목록(actions_top.csv) 건수
    nba_max_type_share: float = 0.40  # 전역 목록에서 한 유형의 최대 비중
    # 변화율 분모 하한(실질성 하한). 예금과 그 흐름인 순유입만 100백만원, 나머지(대출·카드·FX)는 기본값
    nba_pct_min_base: Dict[str, float] = field(default_factory=lambda: {"예금총잔액": 100.0, "순유입": 100.0})
    nba_pct_default_min_base: float = 1.0
    nba_defense_drop_pct: float = 0.02  # 예금 예측 하락률 초과 → 방어(순유출이면 이탈 방지)
    nba_growth_pct: float = 0.02  # 예금·순유입 예측 증가율 초과 → 성장
    nba_loan_growth_pct: float = 0.03
    nba_credit_loan_growth_pct: float = 0.10  # 대출 급증 예측 + 순유출 → 신용 점검(대출 확대 대신)
    nba_card_drop_pct: float = 0.10
    nba_loan_min: float = 1.0  # 대출 보유로 보는 최소 잔액
    nba_static_pct: float = 0.02  # 정적 유형(교차판매·디지털·한도 점검)은 관련 금액의 이 비율 변화로 점수화
    nba_info_score_cap: float = 5.0  # 정보성 유형(한도 사용 점검) 점수 상한
    # 등급: 고객 1인당 예금 하한(백만원). 세그먼트 합계는 고객 수를 따라간다
    nba_tier_per_customer: Dict[str, float] = field(default_factory=lambda: {
        "VVIP": 1000.0, "VIP": 100.0, "우수": 50.0,
    })
    # 교차판매·디지털 조건(고객 1인당, 백만원)
    nba_xsell_loan_dep_pc: float = 50.0
    nba_xsell_card_dep_pc: float = 30.0
    nba_xsell_card_max_pc: float = 5.0
    nba_xsell_fx_dep_pc: float = 100.0
    nba_invest_net_ratio: float = 0.05  # 투자상품: 순유입 / 예금
    nba_digital_dep_pc: float = 10.0
    nba_digital_premium_share: float = 0.70
    nba_fx_min: float = 1.0  # FX 이용으로 보는 최소 금액
    # FX총액 단위와 FX 레짐 연결을 확인하기 전까지 끔
    nba_enable_cross_sell_fx: bool = False
    nba_enable_fx_rules: bool = False  # FX_EXPANSION·FX_RISK·ENGAGEMENT_DROP

    # Feature Engineering
    lag_periods: List[int] = field(default_factory=lambda: [1, 2, 3, 6, 12])
    rolling_windows: List[int] = field(default_factory=lambda: [3, 6])

    # Grade/Dedicated Weights for Scoring
    grade_weights: Dict[str, float] = field(default_factory=lambda: {
        "최우수": 1.25, "우수": 1.10, "일반": 1.00
    })
    dedicated_weights: Dict[str, float] = field(default_factory=lambda: {
        "Y": 1.20, "N": 1.00
    })

    # External Data Configuration
    # 외부 데이터 파일명 설정
    external_data_files: Dict[str, str] = field(default_factory=lambda: {
        "esi": "ESI.csv",
        "fed_rate": "fed_금리_파생변수_202106_202506.csv",
        "usd_krw": "usd_krw_raw_daily.csv",
        "oil": "원자재(유가)_파생변수.csv",
        "trade": "무역_P1_파생변수.csv",
        "kasi": "KASI.csv",
        "kr_rate": "P1_금리.csv",
    })

    # 모델에 사용할 거시경제 피처 컬럼
    macro_feature_cols: List[str] = field(default_factory=lambda: [
        # ESI (경기심리지수)
        "ESI",
        # Fed 금리 관련
        "fed_rate", "fed_rate_mom_diff", "policy_stance_num", "rate_level_num",
        # USD/KRW 환율 관련
        "usd_krw_mean", "usd_krw_mom_pct", "usd_krw_range_pct",
        # 유가 관련
        "wti_price", "wti_mom_pct", "brent_price",
        # 무역 관련
        "export_mom_pct", "import_mom_pct", "trade_balance",
        # 캘린더 관련
        "business_cnt", "holiday_ratio", "has_seol", "has_chuseok",
        # 국내 금리 관련
        "call_rate", "koribor_3m", "govt_bond", "corp_bond_aa",
        # 물가 관련 (신규)
        "cpi_total", "cpi_mom", "cpi_yoy",
        "ppi_total", "ppi_mom", "ppi_yoy",
        # 고용 관련 (신규)
        "unemployment_rate", "employment_rate",
        # 소매판매 (신규)
        "retail_total", "retail_mom",
        # 산업지수 (신규)
        "industry_index_total",
        # 부동산 관련 (신규)
        "housing_price_idx", "housing_price_mom", "housing_price_yoy",
        "jeonse_price_idx", "jeonse_price_mom", "jeonse_price_yoy",
        "apt_transaction_vol", "apt_vol_mom", "apt_vol_yoy",
        "jeonse_to_sale_ratio",
    ])

    # 발표 시차가 있어 그 달 말에 값을 알 수 없는 외부지표. 같은 달 값은 모델 피처에서 빼고
    # __lag1~3만 쓴다(features.selection). 분류는 공개 일정에 대한 일반 지식에 기반한 추정이다.
    # 무역(관세청 수출입): 익월 1일·15일 발표. 주택가격·전세·아파트 거래량: 익월 중순 이후 발표.
    macro_late_cols: List[str] = field(default_factory=lambda: [
        "export_amt", "import_amt", "trade_balance",
        "export_mom_pct", "export_yoy_pct", "export_ma3",
        "import_mom_pct", "import_yoy_pct", "import_ma3",
        "housing_price_idx", "housing_price_mom", "housing_price_yoy",
        "jeonse_price_idx", "jeonse_price_mom", "jeonse_price_yoy",
        "apt_transaction_vol", "apt_vol_mom", "apt_vol_yoy", "apt_vol_ma3",
        "jeonse_to_sale_ratio",
    ])

    # 거시경제 변수 Lag 기간
    macro_lag_periods: List[int] = field(default_factory=lambda: [1, 2, 3])

    # P1 외부 데이터 파일 설정 (확장)
    external_data_files_extended: Dict[str, str] = field(default_factory=lambda: {
        # 기존 파일
        "esi": "ESI.csv",
        "fed_rate": "fed_금리_파생변수_202106_202506.csv",
        "usd_krw": "usd_krw_raw_daily.csv",
        "oil": "원자재(유가)_파생변수.csv",
        "trade": "무역_P1_원본.csv",
        "kasi": "KASI.csv",
        "kr_rate": "P1_금리.csv",
        # 신규 파일
        "cpi": "소비자물가(CPI).csv",
        "ppi": "생산자물가(PPI).csv",
        "unemployment": "실업률.csv",
        "employment": "고용률.csv",
        "retail": "소매판매지수.csv",
        "industry": "산업,규모별 기업지수.csv",
    })
