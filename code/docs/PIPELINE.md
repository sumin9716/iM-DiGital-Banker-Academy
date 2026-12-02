# 파이프라인 단계와 데이터 계약

`scripts/run_mvp.py`는 인자를 읽어 `imradar.pipelines.mvp.run_mvp(MvpOptions)`를 부르는 CLI입니다. 단계마다 함수가 하나씩 있고, 단계 사이에는 아래 열을 가진 DataFrame만 오갑니다. 한 단계를 고칠 때는 그 단계의 함수만 바꾸고, 출력 열을 바꾸면 이 문서와 받는 단계를 함께 고칩니다.

## 입력 두 가지

| 모드 | 인자 | 1~3단계 |
|------|------|---------|
| 원천 | `--raw_csv` | `build_panel.build_base_panel_from_raw`: CSV 로드 → 세그먼트-월 집계 → 전체 격자 패널. `--external_dir`/`--use_external`이면 월별 외부지표도 읽음 |
| 패널 | `--panel_path` | `data.panel_store.load_base_panel`: 저장 패널에서 KPI 15열과 파생 피처를 지우고 기초 열만 남김. 거시지표는 패널의 값을 씀 |

두 모드는 `BasePanel(panel, segment_meta, external)`에서 만나고, 그 뒤는 같은 코드를 탑니다. 피처는 입력 행 순서와 무관합니다. 커밋 패널(v1)을 기초 열에서 다시 계산하면 v2에서 정의가 바뀐 rolling·변화 피처를 뺀 열은 커밋 값과 같고, 바뀐 열은 새 정의와 같으며, `is_observed`가 하나 더 생깁니다(`tests/test_golden_panel.py`, 아래 '실행 기록과 버전' 참고). 원천이 꼭 필요한 경우는 집계 규칙·세그먼트 키·기간을 바꿀 때뿐입니다.

패널 모드의 차이: 딥러닝 순유입 예측을 읽지 않고, 입력 패널과 같은 경로에는 패널을 다시 쓰지 않으며(`--overwrite_panel`로 허용), `--external_dir`는 FX 레짐의 일별 환율 파일에만 씁니다.

## 단계

| 단계 | 함수 (`imradar.pipelines.*`) | 입력 | 출력 |
|------|------------------------------|------|------|
| 4~5 KPI·피처 | `build_panel.build_feature_panel(base, cfg, source)` | `BasePanel` | `FeaturePanel` |
| 6 학습·로드 | `forecasting.train_models(panel_fe, model_targets, cfg, save_dir=, load_dir=, skip_train=, ...)` | `panel_fe` | `TrainResult(registry, metrics, ...)` |
| 7 예측 | `forecasting.predict_next(panel_fe, registry, model_targets, cfg, segment_meta=, ...)` | 패널 마지막 달 행 | `forecasts` |
| 경보 | `alerting.score_alerts_for_month(panel_fe, registry, model_targets, month)` | 월 m 실적, m-1 행의 1개월 예측 | `alerts` |
| 워치리스트 | `alerting.build_watchlist_for_month(alerts, segment_meta, top_n)` | `alerts` | `watchlist` |
| 설명 | `alerting.build_drivers(alerts, watchlist, panel_fe, registry, model_targets, month)` | m-1 행 | `drivers` |
| 추천 | `actions.next_month_preds` → `actions.recommend_actions(panel_fe, preds, alerts, month, cfg)` | `forecasts`, `alerts`(사유 문구용) | `ActionsResult(all, top, coverage)` |
| FX | `fx.build_fx(panel_fe, external_dir)` | 일별 환율 파일, 없으면 패널 `usd_krw_*` | `FxResult(regime, scores, summary)` |
| 8 출력 | `render.render_outputs(RenderInputs, out_dir, manifest)` | 위 결과(메모리) | 대시보드 00~03·05, PDF |

예측 한 번은 `forecasting.predict_model(entry, df)`(학습 대상 척도), 월별 원 단위 예측은 `alerting.predict_for_month(panel_fe, registry, kpi, month, horizon)`입니다. 예측 평가와 롤링 원점 백테스트는 아래 '평가와 백테스트'의 `imradar.eval`을 씁니다.

## 데이터 계약

**`FeaturePanel.panel_fe`** — 세그먼트 × 월 전체 격자, `(segment_id, month)` 정렬, RangeIndex.
- 기초 열: `segment_id`, `month`(월초 Timestamp), `year`, `month_num`, `t`, 세그먼트 키 4열, `기준년월`(관측 월만 값), `*__sum`, `*__mean`, `customer_count`, `first_month`, `pre_birth`, `is_observed`, `segment_age`. 첫 관측 뒤 고객이 없는 달은 집계 값과 `customer_count`를 0으로 채우고 `is_observed=0`으로 표시합니다(첫 관측 전 달도 0).
- KPI 15열: `예금총잔액`, `대출총잔액`, `카드총사용`, `디지털거래금액`, `순유입`, `FX총액`(백만원), `한도소진율`, `디지털비중`, `자동이체비중`, 학습 대상 `log1p_*`, `slog1p_순유입`
  - `한도소진율` = 대출총잔액 / 여신한도금액 합(한도 0이면 0). 정의 확인 필요: 한도가 있는 행의 약 80%가 1을 넘습니다. 화면에는 `features.kpi.format_util_rate`로 1을 넘으면 '100% 초과'로 쓰고, 추천의 한도 사용 점검은 1 이하일 때만 내며 근거에 `UTIL_RATE_CAVEAT`('정의 확인 중')를 붙입니다.
  - `디지털비중` = 디지털(인터넷+스마트+폰) / (창구+ATM+자동이체+디지털), `자동이체비중` = 자동이체 / (같은 네 채널 합). 채널 거래가 모두 0이면 0.
- 외부지표(있을 때): 월별 값이 모든 세그먼트에 같음
- 파생(모두 세그먼트 안에서 계산): `{열}__lag{1,2,3,6,12}`; `__roll{3,6}_{mean,std}`는 직전 3·6개월(lag1..lagw)의 평균·표본표준편차(결측 제외, 세그먼트 첫 달은 NaN); `__mom`, `__yoy`, `__3m_change`는 1·12·3개월 전 값과의 차분입니다. 로그 KPI는 로그 차분이라 실제 증감률은 `expm1(값)×100`%, `slog1p_순유입`의 차분은 부호가 바뀔 수 있어 % 해석 없이 부호·크기만 씁니다. 비율 열은 %p, `customer_count`는 고객 수 증감입니다. 거시 `{열}__lag{1,2,3}`
- `model_targets`: KPI 이름 → 학습 대상 열. `segment_meta`: `segment_id` + 세그먼트 키 4열.

**모델 피처** — 패널의 숫자 열에서 학습 대상과 `features.selection.non_feature_cols(cfg)`를 뺀 열입니다. 빼는 열은 식별·날짜 열(`segment_id`, `month`, `first_month`), `기준년월`(관측 달에만 값이 있어 관측 여부의 대용이 됨. 관측 여부는 `is_observed`로 씀), 발표 시차가 있는 외부지표의 같은 달 값(`cfg.macro_late_cols`: 무역 9개는 익월 1일·15일, 주택가격·전세·아파트 거래량 11개는 익월 중순 이후 발표)입니다. 같은 달 값만 빼고 `__lag1~3`은 남깁니다. 발표 일정 분류는 공개 일정에 대한 일반 지식에 기반한 추정입니다. 외부지표 피처는 월마다 모든 세그먼트에 같은 값이라 세그먼트별 기여도로 해석할 때 주의합니다.

**적격성** — `features.eligibility`가 0 채움 행을 구분하는 정의를 한곳에 둡니다. 모델 평가·경보·추천은 이 정의를 씁니다.
- `classify_activity`: `ACTIVE`(전월·당월 관측), `NEW`(전월 미관측 → 당월 관측), `EMPTY`(신규 공백: 전월 관측 → 당월 고객 0), `DORMANT`(연속 무거래: 첫 관측 뒤 전월·당월 고객 0), `PRE_BIRTH`(첫 관측 전). 패널 첫 달처럼 전월 행이 없으면 당월 관측은 `ACTIVE`.
- `eligible_mask(panel, basis, min_customers=None, month=None)`: `current`(당월 관측), `either`(전월 또는 당월 관측, 연속 무거래 제외), `both`(둘 다 관측). 고객 수 하한은 선택이며 `current`는 당월, `either`는 max(전월, 당월), `both`는 min(전월, 당월)에 적용.
- `observed_to_observed(panel, horizon)`: t와 t+h 모두 관측인 행(관측→관측 평가).
- `activity_frame(panel, month)`, `observed_segments(panel, month)`, `restrict_to_observed(df, panel, month)`: 한 달의 활동 상태 표, 관측 세그먼트, 예측 출력을 당월 관측 세그먼트로 줄이는 옵션.
- 모두 (세그먼트, 월)로 찾으므로 입력 행 순서와 무관합니다.

**모델 레지스트리** — `{(KPI 이름, horizon): {"type": "lgbm" | "ensemble", "model": ForecastModel | EnsembleModel}}`.

**`forecasts`** (`forecasts/segment_forecasts_next.csv`) — `segment_id`, `pred_month`, KPI 6열(원 단위, 백만원). `pred_month`마다 세그먼트 한 행.

**`alerts`** — `score_residual_alerts` 출력을 KPI별로 이어 붙인 표: `segment_id`, `month`, `actual`, `predicted`, `residual`, `residual_pct`, `severity`, `alert_type`, `trend_change`, `kpi`, `alert_group`. 대상 KPI는 `alerting.ALERT_KPIS`(예금·대출·카드·디지털).

**`watchlist`** (`watchlist_alerts.csv`) — `alerts` 중 선택한 행 + `alert_score` + 세그먼트 키 4열.

**`drivers`** (`watchlist_drivers.csv`) — `month`, `segment_id`, `kpi`, `alert_type`, `residual_pct`, `driver`.

**추천** (`recommend.enhanced_rules`, 엔진 하나) — 금액 단위 백만원, 설정은 `RadarConfig.nba_*`.
- 대상: 당월 관측 세그먼트(`eligible_mask(basis="current", min_customers=cfg.nba_min_customers)`). 고객 0명(신규 공백·연속 무거래)은 액션이 없습니다. 커버리지 분모도 이 활성 세그먼트입니다.
- 트리거: 다음 달 예측 변화율 = (예측 − 당월) / max(|당월|, KPI 하한)(`nba_pct_min_base`: 예금·순유입 100, 나머지 1). 예금 하락 > 2%면 `DEPOSIT_DEFENSE`(순유출이면 대신 `CHURN_PREVENTION`), 상승 > 2%면 `DEPOSIT_GROWTH`(같은 예측이라 서로 배타), 대출 상승 > 3%면 `LOAN_EXPANSION`(> 10% + 순유출이면 대신 `CREDIT_RISK`), 카드 하락 > 10%면 `CARD_DROP`, 순유입 상승 > 2%면 `GROWTH_OPPORTUNITY`. 정적 유형: 교차판매(`CROSS_SELL_LOAN`·`CARD`·`INVEST`, 고객 1인당 금액 기준), 디지털·자동이체(`DIGITAL_ONBOARD`·`PREMIUM`, `AUTO_TRANSFER`는 자동이체비중 < `auto_transfer_threshold`(0.15)이고 고객 1인당 예금 ≥ `nba_digital_dep_pc`. 채널 거래가 모두 0이면 비중을 쓰지 않음), `LIQUIDITY_STRESS`(0.70 ≤ 한도소진율 ≤ 1 + 순유출. 1을 넘는 값은 정의 문제 구간이라 쓰지 않음. 정보성 LOW, 한도소진율 정의 확인 필요 표기, 점수 상한 `nba_info_score_cap`). 해당이 없으면 `ROUTINE_REVIEW`(점수 0). FX 규칙(`FX_EXPANSION`·`FX_RISK`·`ENGAGEMENT_DROP`, `CROSS_SELL_FX`)은 FX총액 단위와 레짐 연결 확인 전까지 꺼져 있습니다(`nba_enable_fx_rules`, `nba_enable_cross_sell_fx`).
- 점수: `priority_score(방향 변화율, 변화 금액, 가중치)` = 20 × 등급·전담 가중치 × min(방향 변화율, 1) × log10(1 + 변화 금액). 방어·카드는 max(0, −변화율), 성장은 max(0, 변화율)을 넘깁니다. 정적 유형은 관련 금액의 `nba_static_pct`(2%) 변화로 봅니다. 등급(VVIP/VIP/우수)은 고객 1인당 예금(`nba_tier_per_customer`, 1,000/100/50백만원)입니다.
- 경보: 트리거·점수·긴급도에 쓰지 않습니다. 추천 단계는 그 달의 NORMAL·EMPTY가 아닌 행 중 당월 관측 세그먼트 행만 엔진에 넘기고(`actions.alerts_for_actions`), 엔진은 같은 KPI 액션(예금 액션에는 예금 경보)의 사유 문구 끝(`[당월 경보: 예금 DROP 실적 예측대비 -32%]`)과 `alert_flag` 열에만 씁니다. 쓰는 열은 `segment_id`, `kpi`, `alert_type`, `residual_pct`.
- 전월 실적은 (segment_id, month − 1개월)로 찾아 사유 문구(`전월 대비 -3.1%`)에만 씁니다. 사유의 변화율은 하한 없는 실제 변화율(트리거 변화율 이상)이고 계산 상한(±500%)에 닿으면 `500% 초과`로 쓰며(`enhanced_rules.pct_text`), 금액은 `features.kpi.format_amount`(조원·억원·백만원·만원)로 씁니다.

**`actions_enhanced.csv`** (`ActionsResult.all`) — 활성 세그먼트마다 점수순 최대 `nba_top_k_per_segment`(5)건, 같은 범주 최대 `nba_max_per_category`(2)건. 열: `segment_id`, `month`, `action_type`, `title`, `rationale`, `cause_summary`, `score`, `urgency`(HIGH/MEDIUM/LOW), `category`(RETENTION/GROWTH/RISK_MGMT/CROSS_SELL/DIGITAL/MONITOR), `alert_flag`, 세그먼트 키 4열. 활성 세그먼트마다 1건 이상이라 건수는 활성 세그먼트 수 이상입니다. 건수는 예측기에 따라 달라집니다. 커밋 패널 2024-12(활성 1,320개, 고객 0명 718개 제외)에서 지속성 예측(변화율 트리거 없음)은 1,678건(정기 점검 640건), 커밋 pkl(v1, 사후 보정 없음)은 3,101건, 원점 ≤ 2024-11로 학습한 v2 로그 수준 LightGBM은 3,247건이었고, `actions_top.csv`는 셋 다 200건입니다.

**`actions`** (`actions_top.csv`, `ActionsResult.top`) — 같은 출력에서 `ROUTINE_REVIEW`를 빼고 점수순(동점은 `segment_id`, `action_type`)으로 `nba_top_n_global`(200)건, 유형당 최대 ceil(`nba_max_type_share`(0.40) × 200) = 80건. 열(웹 앱 계약, 바꾸지 않음): `month`, `segment_id`, `action_type`, `title`, `rationale`, `score`, 세그먼트 키 4열. `ActionsResult.coverage`(`actions.action_coverage`)는 활성 세그먼트 수, 액션 세그먼트 수, 정기 점검을 뺀 실행 액션 커버리지, 유형별 건수이고 `run_manifest.json`의 `notes`에 한 줄로 남습니다.

**추천 사후 검증** (`eval.reco_backtest`, CLI `scripts/backtest_reco.py`) — 기준월 M(기본 2024-01~2024-11)마다 엔진을 돌려 다음 달 실측 방향과 비교합니다. 예측 입력은 `model, segment_id, month(M), kpi, y_pred(M+1, 백만원)`이고, `forecast_table`의 h=1 행(`--predictions`, `table_to_preds`)이나 패널에서 만든 기준선(`persistence` = 당월, `momentum_lag` = 당월 + 전월 대비 변화)을 씁니다. 엔진에는 경보를 넘기지 않습니다(트리거·점수에 쓰지 않으므로 결과가 같음).
- 적중(`HIT_RULES`): 유형이 기대하는 방향으로 다음 달 |변화| ≥ max(비율 × |당월|, 최소 금액). 방어·이탈 방지는 예금 −5%(최소 1백만원), 성장은 예금 +5%, 성장 기회는 트리거 KPI인 순유입 +5%(최소 1백만원), 대출 확대·신용 점검은 대출 +5%, 카드는 카드 −10%. 정적 유형은 건수만 셉니다. 기저율은 같은 달 활성 세그먼트 전체의 적중 비율(무작위 추천의 기대 정밀도)이고 lift = 정밀도 / 기저율. 조건부 기저율 `cond_base_rate`는 유형의 발동 전제(예측과 무관한 당월 값 조건: 방어는 예금 > 2% × max(예금, 100)이고 순유입 ≥ 0, 이탈 방지는 같은 예금 조건에 순유입 < 0, 성장 기회는 순유입 > 0, 대출 확대는 대출 ≥ `nba_loan_min`, 신용 점검은 여기에 순유입 < 0, 카드는 카드 > 10% × max(카드, 1))를 만족하는 활성 세그먼트의 적중 비율이고 `cond_lift` = 정밀도 / 조건부 기저율이 예측의 몫입니다. 전제만으로도 적중 가능성이 달라지므로(예: 카드 0인 세그먼트는 카드 감소 적중이 불가능) 유형 간 비교와 예측기 판단은 `cond_lift`로 합니다.
- 방어 목록(방어 ∪ 이탈 방지) 점수 상위 10·50의 적중률과 실현 유출액 포착률(선택 세그먼트의 다음 달 예금 감소액 / 활성 세그먼트 전체 감소액), 오라클(실제 감소액 상위)과 무작위(`n_random`번 평균) 비교. 전역 목록 상위 10의 유형·동점·적중률.
- 예금 하락 트리거 경로 분해: 예측 하락(> `nba_defense_drop_pct`), 전월 대비 하락(lag), 당월 하락 경보(그 모델의 M−1 기준 M 예측 대비 실적의 대칭 log 비율, 예금 하한 100백만원·−15%)의 조합별 방어 적중률. 조건부 기저율은 예금 하락 트리거가 가능한 세그먼트(방어 ∪ 이탈 방지 전제) 기준.
- 출력: `reco_backtest_summary.json`(설정·노트·통합 지표), `reco_backtest_monthly.csv`(모델 × 월 × 유형), `reco_backtest_topk.csv`, `reco_backtest_paths.csv`, `reco_backtest.md`.

**`FxResult`** — `regime: FXRegimeResult`(`source`가 `"external"` 또는 `"panel"`), `scores`(`fx_segment_scores.csv`: `segment_id`, `month`, `FX총액`, `opportunity_score`, `risk_score`, ..., `priority_grade`, `combined_priority`), `summary`(경영 요약 환율 카드: `fx_level`, `trend`, `volatility`, `mom_pct`).

## 평가와 백테스트 (`imradar.eval`)

**평가 행** (`frames.target_frame(panel, target_col, h)`) — `pre_birth`가 아니고 t와 t+h 값이 있는 (세그먼트, 원점월 t) 행. 라벨과 계절 나이브는 행 위치가 아니라 월로 찾습니다. 붙는 열(`HARNESS_COLS`): `label_month`(t+h), `y_now`·`y_true`·`y_snaive`(학습 대상 척도. `y_snaive`는 t+h-12월 값, 없으면 `y_now`), `y_now_raw`·`y_true_raw`(원 척도, 백만원), `cc_now`·`cc_true`(t, t+h 고객 수). 0으로 채운 무관측 월은 실제 0으로 평가합니다.

**지표 블록** (`metrics.forecast_metric_block`, 키 `BLOCK_KEYS`) — 학습 대상 척도: `n`, `mae`, `rmse`, `r2`, `r2_naive`, `skill`(1 − MSE/MSE_지속성), `medae_log`·`medae_log_naive`(중앙 |Δlog|), `win_rate`(지속성보다 오차가 작은 행 비율). 원 척도: `wape`, `wape_naive`, `sum_ratio`(예측합/실측합), `sum_ratio_naive`, `smape_pct`(보조, 0/0은 오차 0), `zero_frac`(실측 0 비율). 계절 나이브를 주면 `r2_snaive`, `medae_log_snaive`, `wape_snaive`, `sum_ratio_snaive`. 부분집합은 접두어로 구분합니다: 없음 = 전체 행, `obs_` = 관측→관측(t, t+h 고객 수 > 0. `features.eligibility.observed_to_observed`, 곧 t와 t+h의 `is_observed`가 모두 1인 행과 같음), `pos_` = 양수→양수(t, t+h 값 > 0. 순유입은 유입→유입 행만이고, 부호가 바뀌는 행은 지속성 오차가 커서 승률을 왜곡하므로 넣지 않습니다). 세그먼트 상대오차는 `pos_medae_log`/`pos_medae_log_naive`/`pos_medae_log_snaive`, `pos_win_rate`로 봅니다.

`models.forecast_lgbm.evaluate_forecast`, `forecast_ensemble.evaluate_ensemble`, `scripts/evaluate_models.py`(→ `model_evaluation.csv`, 식별 열 → `metrics.REPRESENTATIVE_COLS` → 나머지)가 이 블록을 씁니다. 대표 열은 로그 R²·원화 WAPE·합계비(모델/지속성/계절 나이브), 양수→양수 상대오차, 관측 행 R²·WAPE이고, 0↔양수 전이 행이 좌우하는 로그 MSE `skill`은 대표 열에 넣지 않습니다. `evaluate_predictions`는 `predict`에 `LABEL_COLS`를 뺀 행을 원점월 하나씩 넘깁니다. MAPE와 분수 SMAPE(`smape`), 로그 척도 `wmape`는 없앴습니다.

**롤링 원점 백테스트** (`backtest.run_backtest(panel, candidates, ...)`, CLI `scripts/backtest_models.py`)
- 학습 종료월 `train_ends`(기본 2023-09, 2023-12, 2024-03, 2024-06)마다 후보를 학습하고 직후 `window`(기본 3)개월을 원점월로 평가. 학습 행은 원점월 ≤ 학습 종료, 라벨 월 ≤ 학습 종료 + 1개월(h>1 엠바고).
- 후보: `name`, `fit(train, task)`, `predict(frame, task)` → 학습 대상 척도 예측(`output_scale = "raw"`면 원 척도). `train`·`frame`은 평가 행이고 `frame`은 `LABEL_COLS`(`y_true`, `y_true_raw`, `cc_true`)를 뺀 원점월 하나의 행입니다(뒤 원점월 행의 현재값이 앞 원점의 라벨이므로 원점월마다 따로 예측). 하네스 열은 피처로 쓰면 안 되며, `frames.feature_columns(frame, target_col, categorical_cols)`로 고르면 빠집니다. 이 함수는 학습(`train_lgbm_forecast`)과 같은 규칙이라 위 '모델 피처'의 `non_feature_cols`도 뺍니다. `task`는 `Task(kpi, target_col, horizon)`. 함수 `fn(train, frame, task)`는 `FunctionForecaster(name, fn)`로 감쌉니다. 기준선: `baselines.Persistence`, `baselines.SeasonalNaive`. 이미 학습된 모델(`ModelRegistry`, 예: 커밋 pkl)은 `RegistryForecaster(name, registry, trained_through)`로 넣습니다. 다시 학습하지 않으며, `trained_through`(모델 학습 행의 마지막 원점월)를 주면 학습 라벨(`trained_through + h`)이 평가 첫 원점월보다 뒤인 창에서 멈춥니다. 모델 피처 버전이 `panel_version`(기본 현재 `FEATURE_VERSION`)과 다르거나 모델 피처 열이 평가 행에 없으면 `FeatureVersionMismatch`로 멈춥니다. v1 커밋 pkl을 커밋 패널로 재현할 때는 `panel_version=panel_feature_version(패널 경로)`(메타가 없으면 `v1`)를 넘깁니다.
- `forecast_table` — 원점월별 예측 테이블(`TABLE_COLS`): `model`, `kpi`, `target_col`, `horizon`, `train_end`, `segment_id`, `month`(원점월 t), `target_month`(t+h), `y_now`·`y_true`·`y_pred`(원 척도), `*_t`(학습 대상 척도), `cc_now`, `cc_true`. 경보·추천 백테스트도 이 표에서 시작합니다.
- `score_table` — 창별(`model, kpi, horizon, train_end`)·통합(`model, kpi, horizon`) 지표 블록, 긴 형식(`subset` = `all`/`obs`/`pos`).
- `select_models` — KPI × horizon마다 통합 WAPE가 가장 낮은 기준선을 기준(`ref_model`)으로 두고, 학습 모델은 통합 WAPE가 기준보다 낮고 공통 창의 과반에서 기준보다 낮을 때만 `eligible`. `chosen`은 eligible 중 통합 WAPE가 가장 낮은 모델, 없으면 기준입니다.
- 출력: `backtest_windows.csv`, `backtest_pooled.csv`, `backtest_selection.csv`, `backtest_fits.csv`(학습·평가 행 수와 월 범위), `backtest_config.json`, `backtest_summary.json`(설정, 부분집합별 통합 지표, 전체 행 창별 지표, 선택표. 루트 `.gitignore`가 CSV를 무시하므로 커밋할 결과는 이 파일), `--save_predictions`면 `backtest_predictions.parquet`.

## 실행 기록과 버전

- `run_manifest.json`(out_dir): `run_id`, 시각, `status`(`ok` / `ok_with_warnings` / `failed`), 인자, 입력 파일 크기·sha256, 패널 버전·크기·기간, 읽거나 학습한 모델, 이번 실행이 만든 파일(`outputs`), 실패한 단계(`warnings`), `stale_outputs`(out_dir에 남은 이전 실행 산출물), 라이브러리 버전, git 커밋. 대시보드·PDF처럼 실패해도 넘어가는 단계는 `manifest.soft("단계")`로 감싸고, `--strict`면 멈춥니다. 출력 단계는 디스크에 남은 파일이 아니라 이번 실행의 결과만 씁니다.
- `segment_panel.meta.json`: 패널과 함께 저장. `feature_version`, 생성 시각, 행·열 수, 기간, 라이브러리 버전, 실행 id.
- 피처 버전: `imradar.features.version.FEATURE_VERSION`(현재 `v2`). v1은 발표 당시 커밋 패널·모델이고, v2에서 rolling을 세그먼트 안에서 계산하고, 변화 피처를 차분으로 바꾸고, `is_observed`를 추가하고, 위 '모델 피처'의 제외 목록을 넣었습니다. 커밋된 pkl은 v1이라 `--skip_train`으로는 멈추고 다시 학습해야 합니다. 같은 열 이름으로 값이 바뀌는 피처 수정을 하면 올립니다. 모델(`ForecastModel.feature_version`, 기본 `v1`)과 패널이 다르면 `run_mvp --skip_train`(이번 실행에서 만든 패널 기준)과 `evaluate_models.py`(패널 메타 기준, 메타가 없으면 `v1`)가 멈춥니다. 버전이 같아도 모델 피처 열(`feature_cols`)이 패널에 없으면(예: 외부지표로 학습한 모델을 외부지표 없는 패널에 씀) 같은 오류로 멈춥니다. 백테스트의 `RegistryForecaster`도 같은 검사를 합니다. `scripts/backtest_models.py`는 학습 후보가 있으면, 패널 메타의 피처 버전이 현재와 다를 때(메타가 없으면 `v1`) `run_mvp --panel_path`와 같은 경로(`load_base_panel` → `build_feature_panel`)로 피처를 다시 만들어 넘깁니다. 기준선만 돌릴 때는 학습 대상 열만 읽습니다.
- 골든 테스트(slow)는 커밋 패널의 기초 열로 패널을 다시 만들어 비교합니다. 패널과 코드의 피처 버전이 같으면 모든 열이 커밋 값과 같아야 합니다. 커밋 패널이 v1이면(현재) v2 패널을 만들어, 정의가 바뀌지 않은 열은 커밋 값과 같고 rolling·변화 피처는 기초 열에서 직접 계산한 새 정의와 같으며 `is_observed`는 `기준년월` 값이 있는 달과 같은지 확인합니다. 원천 경로 행 순서(`load_base_panel(..., legacy_order=True)`)와 운영 순서(`(segment_id, month)` 정렬)의 결과가 같은지도 봅니다. v1 패널은 `is_observed`가 없어 `load_base_panel`이 같은 정의로 되살립니다.
