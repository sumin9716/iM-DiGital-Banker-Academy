"""추천 사후 검증: 기준월 M마다 추천 엔진을 돌려 다음 달(M+1) 실측 방향과 맞는지 본다.

예측 입력(preds_long): model, segment_id, month(기준월 M), kpi, y_pred(M+1 예측, 원 척도 백만원).
`backtest.forecast_table`의 h=1 행은 `table_to_preds`로 바꿔 넣는다. 지속성(`persistence_preds`)과
lag만 쓰는 추세 외삽(`momentum_preds`, y_M + (y_M − y_{M−1}))은 패널에서 바로 만든다.

- 적중(HIT_RULES): 유형이 기대하는 방향으로 다음 달 |변화| ≥ max(비율 × |당월|, 최소 금액). 방향이 없는 정적
  유형(교차판매·디지털·한도 점검·정기 점검)은 건수만 센다.
- 기저율: 같은 달 활성 세그먼트(엔진 대상) 전체의 적중 비율. 무작위 추천의 기대 정밀도와 같다.
  조건부 기저율은 유형의 발동 전제(예측과 무관한 당월 값 조건: 카드 > 0, 대출 보유, 순유입 > 0 등)를
  만족하는 활성 세그먼트의 적중 비율이다. 전제만으로 생기는 차이를 빼고 예측의 몫을 보려면 cond_lift를 본다.
- 방어 목록(DEPOSIT_DEFENSE ∪ CHURN_PREVENTION) 상위 k: 적중률, 실현 유출액 포착률(선택 세그먼트의 다음 달
  예금 감소액 합 / 활성 세그먼트 전체 감소액 합), 오라클(실제 감소액 상위 k)과 무작위 k개 비교.
- 트리거 경로 분해(예금 하락): 예측 하락 > 임계, 전월 대비 하락 > 임계(lag), 당월 예금 하락 경보(M−1 기준 M 예측
  대비 실적, 경보 단계와 같은 대칭 log 비율)를 조합별로 나눠 방어 적중률을 본다.
엔진에는 경보를 넘기지 않는다(경보는 트리거·점수에 쓰이지 않으므로 결과가 같다).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from imradar.config import RadarConfig
from imradar.features.eligibility import eligible_mask, value_at_offset
from imradar.recommend.enhanced_rules import (
    CARD,
    DEPOSIT,
    FX,
    LOAN,
    NET,
    PRED_KPIS,
    pct_change,
    recommend_enhanced_actions,
    select_top_actions,
)

# action_type → (KPI, 방향, 비율, 최소 금액(백만원))
HIT_RULES: Dict[str, tuple] = {
    "DEPOSIT_DEFENSE": (DEPOSIT, -1, 0.05, 1.0),
    "CHURN_PREVENTION": (DEPOSIT, -1, 0.05, 1.0),
    "ENGAGEMENT_DROP": (DEPOSIT, -1, 0.05, 1.0),
    "DEPOSIT_GROWTH": (DEPOSIT, 1, 0.05, 1.0),
    "GROWTH_OPPORTUNITY": (NET, 1, 0.05, 1.0),  # 트리거 KPI(순유입) 증가
    "LOAN_EXPANSION": (LOAN, 1, 0.05, 1.0),
    "CREDIT_RISK": (LOAN, 1, 0.05, 1.0),
    "CARD_DROP": (CARD, -1, 0.10, 0.0),
    "FX_EXPANSION": (FX, 1, 0.05, 0.0),
}
RETENTION_TYPES = ("DEPOSIT_DEFENSE", "CHURN_PREVENTION")
PRED_COLS = ("model", "segment_id", "month", "kpi", "y_pred")
# 경로 분해의 예금 하락 경보: 경보 단계 기본값(예금 하한 100백만원, 하락 임계 -15%)
ALERT_SCALE = 100.0
ALERT_DROP = -0.15


def _month(m) -> pd.Timestamp:
    return pd.Timestamp(m).to_period("M").to_timestamp()


def month_range(start, end) -> List[pd.Timestamp]:
    return list(pd.date_range(_month(start), _month(end), freq="MS"))


def table_to_preds(table: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """forecast_table 행 → preds_long. 같은 (model, segment, month, kpi)가 여러 창에 있으면 늦은 학습 종료를 쓴다."""
    t = table[table["horizon"] == horizon]
    if "train_end" in t.columns:
        t = t.sort_values("train_end", kind="mergesort")
    t = t.drop_duplicates(["model", "segment_id", "month", "kpi"], keep="last")
    return t[list(PRED_COLS)].reset_index(drop=True)


def _panel_preds(panel: pd.DataFrame, months: Sequence[pd.Timestamp], kpis: Iterable[str], name: str, fn) -> pd.DataFrame:
    sub = panel[panel["month"].isin(list(months))]
    frames = []
    for kpi in kpis:
        if kpi not in panel.columns:
            continue
        cur = sub[kpi].to_numpy(dtype="float64")
        prev = value_at_offset(panel, panel[kpi], -1).to_numpy()[panel["month"].isin(list(months)).to_numpy()]
        y = fn(cur, prev)
        if kpi != "순유입":
            y = np.maximum(y, 0.0)
        frames.append(pd.DataFrame({"model": name, "segment_id": sub["segment_id"].to_numpy(),
                                    "month": sub["month"].to_numpy(), "kpi": kpi, "y_pred": y}))
    return pd.concat(frames, ignore_index=True)


def persistence_preds(panel: pd.DataFrame, months: Sequence[pd.Timestamp], kpis: Iterable[str] = PRED_KPIS) -> pd.DataFrame:
    """지속성: 다음 달 = 당월. 변화율 트리거가 하나도 발동하지 않는 기준."""
    return _panel_preds(panel, months, kpis, "persistence", lambda cur, prev: cur)


def momentum_preds(panel: pd.DataFrame, months: Sequence[pd.Timestamp], kpis: Iterable[str] = PRED_KPIS) -> pd.DataFrame:
    """lag만 쓰는 기준: 다음 달 = 당월 + (당월 − 전월). 전월이 없으면 지속성."""
    return _panel_preds(panel, months, kpis, "momentum_lag",
                        lambda cur, prev: np.where(np.isnan(prev), cur, 2.0 * cur - np.nan_to_num(prev)))


def _wide(preds_long: pd.DataFrame) -> pd.DataFrame:
    if preds_long.empty:
        return pd.DataFrame(columns=["segment_id"])
    w = preds_long.pivot_table(index="segment_id", columns="kpi", values="y_pred", aggfunc="first")
    w.columns = [str(c) for c in w.columns]
    return w.reset_index()


def outcomes(panel: pd.DataFrame, month: pd.Timestamp, cfg: RadarConfig) -> pd.DataFrame:
    """활성 세그먼트(엔진 대상)의 당월·다음 달 값과 유형별 적중 여부. index = segment_id."""
    nxt = month + pd.DateOffset(months=1)
    prev = month - pd.DateOffset(months=1)
    sub = panel[panel["month"].isin([prev, month, nxt])].reset_index(drop=True)
    mask = eligible_mask(sub, basis="current", min_customers=cfg.nba_min_customers, month=month).to_numpy()
    out = pd.DataFrame({"segment_id": sub.loc[mask, "segment_id"].to_numpy()})
    kpis = sorted({r[0] for r in HIT_RULES.values()} | {DEPOSIT})
    for kpi in kpis:
        if kpi not in sub.columns:
            continue
        out[kpi] = sub.loc[mask, kpi].to_numpy(dtype="float64")
        out[f"{kpi}_next"] = value_at_offset(sub, sub[kpi], 1).to_numpy()[mask]
        out[f"{kpi}_prev"] = value_at_offset(sub, sub[kpi], -1).to_numpy()[mask]
    out["cc_next"] = value_at_offset(sub, sub["customer_count"], 1).to_numpy()[mask]
    out = out.set_index("segment_id")
    out = out[out[f"{DEPOSIT}_next"].notna()]
    for t, (kpi, direction, rel, min_abs) in HIT_RULES.items():
        if kpi not in out.columns:
            continue
        cur, d = out[kpi], out[f"{kpi}_next"] - out[kpi]
        need = np.maximum(rel * cur.abs(), min_abs)
        out[f"hit_{t}"] = (direction * d >= need) & (direction * d > 0)
    for t, pre in _preconditions(out, cfg).items():
        out[f"pre_{t}"] = pre
    out["outflow"] = np.maximum(out[DEPOSIT] - out[f"{DEPOSIT}_next"], 0.0)
    out["vanished"] = out["cc_next"].fillna(0) <= 0
    return out


def _preconditions(out: pd.DataFrame, cfg: RadarConfig) -> Dict[str, pd.Series]:
    """유형별 발동 전제: 엔진 트리거 중 예측과 무관한 당월 값 조건(예측 ≥ 0 가정). 조건부 기저율의 분모."""
    def col(kpi):
        return out[kpi].fillna(0.0) if kpi in out.columns else pd.Series(0.0, index=out.index)

    def base(kpi):
        return float(cfg.nba_pct_min_base.get(kpi, cfg.nba_pct_default_min_base))

    dep, loan, card, net = col(DEPOSIT), col(LOAN), col(CARD), col(NET)
    can_drop = dep > cfg.nba_defense_drop_pct * np.maximum(dep.abs(), base(DEPOSIT))
    has_loan = loan >= cfg.nba_loan_min
    return {
        "DEPOSIT_DEFENSE": can_drop & (net >= 0),
        "CHURN_PREVENTION": can_drop & (net < 0),
        "GROWTH_OPPORTUNITY": net > 0,
        "LOAN_EXPANSION": has_loan,
        "CREDIT_RISK": has_loan & (net < 0),
        "CARD_DROP": (card > 0) & (card > cfg.nba_card_drop_pct * np.maximum(card.abs(), base(CARD))),
    }


def _deposit_paths(out: pd.DataFrame, preds_m: pd.DataFrame, preds_prev: Optional[pd.DataFrame], cfg: RadarConfig) -> Dict[str, pd.Series]:
    """예금 하락 신호별 세그먼트 마스크(out 인덱스)."""
    base = float(cfg.nba_pct_min_base.get(DEPOSIT, cfg.nba_pct_default_min_base))
    thr = cfg.nba_defense_drop_pct
    dep = out[DEPOSIT]

    def pct(cur, fut):
        return pd.Series([pct_change(c, f, base) if np.isfinite(f) else np.nan for c, f in zip(cur, fut)],
                         index=out.index, dtype="float64")

    pred = preds_m.set_index("segment_id")[DEPOSIT].reindex(out.index) if DEPOSIT in preds_m.columns else pd.Series(np.nan, index=out.index)
    sig = {"pred": pct(dep, pred) < -thr}
    lag = out[f"{DEPOSIT}_prev"]
    sig["lag"] = pd.Series([pct_change(p, c, base) if np.isfinite(p) else np.nan for p, c in zip(lag, dep)],
                           index=out.index, dtype="float64") < -thr
    if preds_prev is not None and DEPOSIT in preds_prev.columns:
        p_for_m = preds_prev.set_index("segment_id")[DEPOSIT].reindex(out.index)
        ratio = np.log((dep + ALERT_SCALE) / (p_for_m.clip(lower=0) + ALERT_SCALE))
        sig["alert"] = ratio <= math.log1p(ALERT_DROP)
    return sig


# (이름, 경보 신호가 필요한지, 마스크)
PATH_GROUPS = (
    ("예측 하락", False, lambda s: s["pred"]),
    ("예측+lag", False, lambda s: s["pred"] & s["lag"]),
    ("예측만(전월 하락 아님)", False, lambda s: s["pred"] & ~s["lag"]),
    ("lag 하락", False, lambda s: s["lag"]),
    ("lag만(예측 하락 아님)", False, lambda s: s["lag"] & ~s["pred"]),
    ("경보 하락", True, lambda s: s["alert"]),
    ("경보만(예측 하락 아님)", True, lambda s: s["alert"] & ~s["pred"]),
    ("예측+경보", True, lambda s: s["pred"] & s["alert"]),
)


@dataclass
class RecoBacktestResult:
    by_type: pd.DataFrame  # model, month, action_type, n, hits, base_n, base_hits, cond_n, cond_hits, vanished
    topk: pd.DataFrame  # model, month, k, list, hit, capture, oracle_capture, random_hit, random_capture
    paths: pd.DataFrame  # model, month, path, n, hits, base_n, base_hits, cond_n, cond_hits(예금 하락 가능 세그먼트)
    composition: pd.DataFrame  # model, month, global_top10 유형·동점, 전역 목록 유형 분포
    config: Dict = field(default_factory=dict)

    def pooled_by_type(self) -> pd.DataFrame:
        g = self.by_type.groupby(["model", "action_type"], sort=True)
        p = g[["n", "hits", "base_n", "base_hits", "cond_n", "cond_hits", "vanished"]].sum(min_count=1)
        p["months"] = g["month"].nunique()
        p["n_per_month"] = p["n"] / p["months"]
        p["precision"] = p["hits"] / p["n"].replace(0, np.nan)
        p["base_rate"] = p["base_hits"] / p["base_n"].replace(0, np.nan)
        p["lift"] = p["precision"] / p["base_rate"]
        p["cond_base_rate"] = p["cond_hits"] / p["cond_n"].replace(0, np.nan)
        p["cond_lift"] = p["precision"] / p["cond_base_rate"]
        p["vanish_rate"] = p["vanished"] / p["n"].replace(0, np.nan)
        return p.reset_index()

    def pooled_topk(self) -> pd.DataFrame:
        cols = ["hit", "capture", "oracle_capture", "random_hit", "random_capture", "n_listed"]
        return self.topk.groupby(["model", "list", "k"], sort=True)[cols].mean().reset_index()

    def pooled_paths(self) -> pd.DataFrame:
        g = self.paths.groupby(["model", "path"], sort=False)
        p = g[["n", "hits", "base_n", "base_hits", "cond_n", "cond_hits"]].sum()
        p["precision"] = p["hits"] / p["n"].replace(0, np.nan)
        p["base_rate"] = p["base_hits"] / p["base_n"].replace(0, np.nan)
        p["lift"] = p["precision"] / p["base_rate"]
        p["cond_base_rate"] = p["cond_hits"] / p["cond_n"].replace(0, np.nan)
        p["cond_lift"] = p["precision"] / p["cond_base_rate"]
        return p.reset_index()


def _topk_rows(model, month, name, ranked: pd.Series, out: pd.DataFrame, hit_col: str, ks, rng, n_random) -> List[dict]:
    """ranked: 점수순 segment_id. 무작위는 활성 세그먼트에서 k개를 n_random번 뽑은 평균."""
    total = float(out["outflow"].sum())
    oracle = out["outflow"].sort_values(ascending=False)
    rows = []
    for k in ks:
        sel = out.reindex(ranked.head(k))
        rh, rc = [], []
        for _ in range(n_random):
            pick = out.iloc[rng.choice(len(out), size=min(k, len(out)), replace=False)]
            rh.append(pick[hit_col].mean())
            rc.append(pick["outflow"].sum() / total if total > 0 else np.nan)
        rows.append({
            "model": model, "month": month, "list": name, "k": k, "n_listed": int(len(sel)),
            "hit": float(sel[hit_col].mean()) if len(sel) else np.nan,
            "capture": float(sel["outflow"].sum() / total) if total > 0 and len(sel) else np.nan,
            "oracle_capture": float(oracle.head(k).sum() / total) if total > 0 else np.nan,
            "random_hit": float(np.mean(rh)), "random_capture": float(np.nanmean(rc)) if total > 0 else np.nan,
        })
    return rows


def run_reco_backtest(
    panel: pd.DataFrame,
    preds_long: pd.DataFrame,
    months: Sequence[pd.Timestamp],
    cfg: Optional[RadarConfig] = None,
    top_ks: Sequence[int] = (10, 50),
    n_random: int = 20,
    seed: int = 0,
) -> RecoBacktestResult:
    """preds_long의 모델마다, 기준월마다 엔진을 돌려 다음 달 실측과 비교한다."""
    cfg = cfg or RadarConfig()
    months = [_month(m) for m in months]
    preds_long = preds_long.assign(month=pd.to_datetime(preds_long["month"]).dt.to_period("M").dt.to_timestamp())
    rng = np.random.default_rng(seed)
    by_type, topk, paths, comp = [], [], [], []
    outs = {m: outcomes(panel, m, cfg) for m in months}
    for model, pm in preds_long.groupby("model", sort=True):
        for month in months:
            preds_m = _wide(pm[pm["month"] == month])
            if preds_m.empty or len(preds_m.columns) <= 1:
                continue
            prev_rows = pm[pm["month"] == month - pd.DateOffset(months=1)]
            preds_prev = _wide(prev_rows) if len(prev_rows) else None
            out = outs[month]
            actions = recommend_enhanced_actions(panel, preds_m, month=month, cfg=cfg)
            actions = actions[actions["segment_id"].isin(out.index)]
            top = select_top_actions(actions, cfg=cfg)
            key = {"model": model, "month": month.strftime("%Y-%m")}
            for t, g in actions.groupby("action_type"):
                rec = {**key, "action_type": t, "n": int(len(g)), "base_n": int(len(out))}
                hit_col = f"hit_{t}"
                if hit_col in out.columns:
                    pre = out[f"pre_{t}"] if f"pre_{t}" in out.columns else pd.Series(True, index=out.index)
                    rec["hits"] = int(out.loc[g["segment_id"], hit_col].sum())
                    rec["base_hits"] = int(out[hit_col].sum())
                    rec["cond_n"], rec["cond_hits"] = int(pre.sum()), int(out.loc[pre, hit_col].sum())
                else:
                    rec["hits"], rec["base_hits"], rec["cond_n"], rec["cond_hits"] = np.nan, np.nan, np.nan, np.nan
                rec["vanished"] = int(out.loc[g["segment_id"], "vanished"].sum())
                by_type.append(rec)
            ret = actions[actions["action_type"].isin(RETENTION_TYPES)].sort_values(
                ["score", "segment_id"], ascending=[False, True], kind="mergesort")
            topk += _topk_rows(key["model"], key["month"], "retention", ret["segment_id"].drop_duplicates(),
                               out, "hit_DEPOSIT_DEFENSE", top_ks, rng, n_random)
            sig = _deposit_paths(out, preds_m, preds_prev, cfg)
            can_drop = out["pre_DEPOSIT_DEFENSE"] | out["pre_CHURN_PREVENTION"]
            for name, needs_alert, fn in PATH_GROUPS:
                if needs_alert and "alert" not in sig:
                    continue
                m = fn(sig).astype(bool)
                paths.append({**key, "path": name, "n": int(m.sum()), "hits": int(out.loc[m, "hit_DEPOSIT_DEFENSE"].sum()),
                              "base_n": int(len(out)), "base_hits": int(out["hit_DEPOSIT_DEFENSE"].sum()),
                              "cond_n": int(can_drop.sum()), "cond_hits": int(out.loc[can_drop, "hit_DEPOSIT_DEFENSE"].sum())})
            t10 = top.head(10)
            hits10 = [bool(out.at[s, f"hit_{t}"]) for s, t in zip(t10["segment_id"], t10["action_type"]) if f"hit_{t}" in out.columns]
            comp.append({
                **key, "n_active": int(len(out)), "n_actions": int(len(actions)),
                "top10_types": t10["action_type"].value_counts().to_dict(),
                "top10_ties": int(t10["score"].round(9).duplicated(keep=False).sum()),
                "top10_directional": len(hits10), "top10_hit": float(np.mean(hits10)) if hits10 else np.nan,
                "top_types": top["action_type"].value_counts().to_dict(),
            })
    return RecoBacktestResult(
        by_type=pd.DataFrame(by_type), topk=pd.DataFrame(topk), paths=pd.DataFrame(paths), composition=pd.DataFrame(comp),
        config={"months": [m.strftime("%Y-%m") for m in months], "top_ks": list(top_ks), "n_random": n_random, "seed": seed,
                "hit_rules": {k: {"kpi": v[0], "direction": v[1], "rel": v[2], "min_abs": v[3]} for k, v in HIT_RULES.items()},
                "alert_path": {"scale": ALERT_SCALE, "drop": ALERT_DROP}},
    )


def summary_dict(res: RecoBacktestResult, notes: Optional[Mapping] = None) -> Dict:
    def recs(df):
        return [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()}
                for r in df.to_dict("records")]
    comp = res.composition.copy()
    return {
        "config": res.config,
        "notes": dict(notes or {}),
        "by_type": recs(res.pooled_by_type().round(4)),
        "retention_topk": recs(res.pooled_topk().round(4)),
        "paths": recs(res.pooled_paths().round(4)),
        "exec_top10": recs(comp.groupby("model")[["top10_hit", "top10_ties", "top10_directional", "n_actions", "n_active"]]
                           .mean().round(4).reset_index()),
        "composition_last_month": recs(comp.sort_values("month").groupby("model").tail(1)),
    }
