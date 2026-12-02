"""합성 데이터 fixture. 실제 은행 데이터는 저장소에 없으므로 원본 CSV와 같은 컬럼 구조만 흉내 낸다."""

import os

# LightGBM(n_jobs=-1)이 기계의 모든 코어를 쓰지 않도록 테스트에서는 스레드 수를 묶는다.
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from imradar.config import RadarConfig  # noqa: E402


@pytest.fixture
def cfg() -> RadarConfig:
    return RadarConfig()


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """세그먼트 A는 202401~202403에 고객 2명, 세그먼트 B는 202402에만 고객 1명이 있다."""
    rows = []
    seg_a = {"업종_중분류": "음료 제조업", "사업장_시도": "대구광역시", "법인_고객등급": "우수", "전담고객여부": "Y"}
    seg_b = {"업종_중분류": "부동산업", "사업장_시도": np.nan, "법인_고객등급": "일반", "전담고객여부": "N"}
    for ym in (202401, 202402, 202403):
        for amount, bucket in ((100.0, "1건"), (300.0, "2건초과 5건이하")):
            rows.append({"기준년월": ym, **seg_a, "요구불예금잔액": amount, "요구불예금좌수": bucket})
    rows.append({"기준년월": 202402, **seg_b, "요구불예금잔액": 50.0, "요구불예금좌수": "0건"})
    return pd.DataFrame(rows)


@pytest.fixture
def kpi_panel() -> pd.DataFrame:
    """compute_kpis 입력 형태(집계 후 __sum 컬럼)의 2개 행."""
    return pd.DataFrame({
        "요구불예금잔액__sum": [100.0, 0.0],
        "거치식예금잔액__sum": [50.0, 0.0],
        "적립식예금잔액__sum": [25.0, 0.0],
        "여신_운전자금대출잔액__sum": [60.0, 10.0],
        "여신_시설자금대출잔액__sum": [40.0, 0.0],
        "여신한도금액__sum": [200.0, 0.0],
        "요구불입금금액__sum": [30.0, 5.0],
        "요구불출금금액__sum": [80.0, 1.0],
    })


_SYNTH_SEGMENTS = [
    ("도매업", "경기도", "우수", "N"),
    ("음료 제조업", "대구광역시", "일반", "Y"),
    ("부동산업", np.nan, "일반", "N"),
    ("1차 금속 제조업", "대구광역시", "최우수", "Y"),
    ("도매업", "대구광역시", "일반", "N"),
    ("음료 제조업", "경기도", "우수", "N"),
    ("부동산업", "경기도", "최우수", "Y"),
    ("1차 금속 제조업", "경기도", "일반", "N"),
]
_BUCKETS = ["0건", "1건", "2건초과 5건이하", "5건초과 10건이하"]


def _make_synth_raw(n_seg: int = 8, seed: int = 0, start: str = "2022-01", end: str = "2024-12") -> pd.DataFrame:
    """고객 단위 월별 원천 행. 늦게 생긴 세그먼트와 공백 월을 섞는다."""
    cfg = RadarConfig()
    rng = np.random.default_rng(seed)
    months = pd.period_range(start, end, freq="M")
    rows = []
    for i, seg in enumerate(_SYNTH_SEGMENTS[:n_seg]):
        birth = 5 if i == 0 else (2 if i == 3 else 0)
        scale = float(rng.lognormal(3, 1))
        fx_active = i % 3 == 0
        for mi, p in enumerate(months):
            if mi < birth or (i == 1 and mi in (10, 11)) or (i == 4 and mi == 20):
                continue
            for _ in range(int(rng.integers(1, 3))):
                r = {"기준년월": int(p.strftime("%Y%m")), "업종_중분류": seg[0], "사업장_시도": seg[1],
                     "법인_고객등급": seg[2], "전담고객여부": seg[3]}
                for c in cfg.amount_cols:
                    v = scale * float(rng.lognormal(0, 0.4)) * (1 + 0.01 * mi)
                    if (c.startswith("외환") and not fx_active) or rng.random() < 0.1:
                        v = 0.0
                    r[c] = round(v, 3)
                for c in cfg.bucket_count_cols:
                    r[c] = _BUCKETS[int(rng.integers(0, len(_BUCKETS)))]
                rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def make_synth_raw():
    """합성 원천 DataFrame을 만드는 함수."""
    return _make_synth_raw


@pytest.fixture
def synth_external() -> pd.DataFrame:
    """월별 외부지표(환율·경기·문자열 지표). 첫 달은 일부 결측."""
    months = pd.date_range("2022-01-01", "2024-12-01", freq="MS")
    rng = np.random.default_rng(1)
    level = 1200 + np.cumsum(rng.normal(0, 15, len(months)))
    ext = pd.DataFrame({
        "month": months,
        "ESI": 95 + rng.normal(0, 3, len(months)),
        "usd_krw_mean": level,
        "usd_krw_std": np.abs(rng.normal(8, 2, len(months))),
        "usd_krw_min": level - 20,
        "usd_krw_max": level + 20,
        "usd_krw_eom": level + rng.normal(0, 5, len(months)),
        "usd_krw_mom_pct": pd.Series(level).pct_change().to_numpy() * 100,
        "policy_stance": np.where(np.arange(len(months)) % 7 < 3, "hawkish", "neutral"),
    })
    ext.loc[0, "ESI"] = np.nan
    return ext


def _write_usd_krw_daily(directory, start: str = "2021-06-01", end: str = "2025-06-30", seed: int = 3) -> str:
    """fx_regime·external 로더가 읽는 일별 환율 파일(date, rate)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    rate = 1200 + np.cumsum(rng.normal(0, 4, len(days)))
    path = os.path.join(str(directory), "usd_krw_raw_daily.csv")
    pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "rate": rate.round(2)}).to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def write_usd_krw_daily():
    """일별 환율 CSV를 주어진 폴더에 쓰는 함수."""
    return _write_usd_krw_daily


def _make_target_panel(n_months: int = 30, start: str = "2022-01-01") -> pd.DataFrame:
    """평가·백테스트용 세그먼트-월 패널(외부지표 없음).

    s1은 앞 6개월이 pre_birth(KPI·고객 수 결측), s2는 2023-05~07 고객 0(KPI 0), s3은 예금이 늘 0이다.
    """
    keys = RadarConfig().segment_keys
    months = pd.date_range(start, periods=n_months, freq="MS")
    rows = []
    for i, seg in enumerate(_SYNTH_SEGMENTS[:6]):
        for t, m in enumerate(months):
            pre = i == 1 and t < 6
            empty = i == 2 and 16 <= t <= 18
            dep = 100.0 * (i + 1) * (1 + 0.02 * t) * (1 + 0.1 * np.sin(2 * np.pi * t / 12))
            net = 10.0 * (i + 1) * np.cos(2 * np.pi * t / 6 + i)
            if empty:
                dep, net = 0.0, 0.0
            if i == 3:
                dep = 0.0
            rows.append({
                "segment_id": f"s{i}", "month": m, "pre_birth": int(pre),
                "customer_count": np.nan if pre else (0.0 if empty else float(3 + i)),
                "예금총잔액": np.nan if pre else dep, "순유입": np.nan if pre else net,
                **dict(zip(keys, seg)),
            })
    df = pd.DataFrame(rows)
    df["log1p_예금총잔액"] = np.log1p(df["예금총잔액"])
    df["slog1p_순유입"] = np.sign(df["순유입"]) * np.log1p(np.abs(df["순유입"]))
    df["log1p_예금총잔액__lag1"] = df.groupby("segment_id")["log1p_예금총잔액"].shift(1)
    return df


@pytest.fixture
def target_panel() -> pd.DataFrame:
    """세그먼트 6개 × 30개월(2022-01~2024-06) 패널."""
    return _make_target_panel()
