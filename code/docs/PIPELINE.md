# 파이프라인 단계와 데이터 계약

`scripts/run_mvp.py`는 인자를 읽어 `imradar.pipelines.mvp.run_mvp(MvpOptions)`를 부르는 CLI입니다. 단계마다 함수가 하나씩 있고, 단계 사이에는 아래 열을 가진 DataFrame만 오갑니다. 한 단계를 고칠 때는 그 단계의 함수만 바꾸고, 출력 열을 바꾸면 이 문서와 받는 단계를 함께 고칩니다.

## 입력 두 가지

| 모드 | 인자 | 1~3단계 |
|------|------|---------|
| 원천 | `--raw_csv` | `build_panel.build_base_panel_from_raw`: CSV 로드 → 세그먼트-월 집계 → 전체 격자 패널. `--external_dir`/`--use_external`이면 월별 외부지표도 읽음 |
| 패널 | `--panel_path` | `data.panel_store.load_base_panel`: 저장 패널에서 KPI 15열과 파생 피처를 지우고 기초 열만 남김. 거시지표는 패널의 값을 씀 |

두 모드는 `BasePanel(panel, segment_meta, external)`에서 만나고, 그 뒤는 같은 코드를 탑니다. 피처는 입력 행 순서와 무관합니다. 커밋 패널(v1)을 기초 열에서 다시 계산하면 v2에서 정의가 바뀐 rolling·변화 피처를 뺀 열은 커밋 값과 같고, 바뀐 열은 새 정의와 같으며, `is_observed`가 하나 더 생깁니다(`tests/test_golden_panel.py`, 아래 '실행 기록과 버전' 참고). 원천이 꼭 필요한 경우는 집계 규칙·세그먼트 키·기간을 바꿀 때뿐입니다.

패널 모드의 차이: 입력 패널과 같은 경로에는 패널을 다시 쓰지 않으며(`--overwrite_panel`로 허용), `--external_dir`는 FX 레짐의 일별 환율 파일에만 씁니다.

## 단계

| 단계 | 함수 (`imradar.pipelines.*`) | 입력 | 출력 |
|------|------------------------------|------|------|
| 4~5 KPI·피처 | `build_panel.build_feature_panel(base, cfg, source)` | `BasePanel` | `FeaturePanel` |
| 6 학습·로드 | `forecasting.train_models(panel_fe, model_targets, cfg, selection=, save_dir=, load_dir=, skip_train=, alert_month=, ...)` | `panel_fe`, 모델 선택표 | `TrainResult(eval, asof, prod, metrics, ...)` |
| 7 예측 | `forecasting.predict_next(panel_fe, tr.prod, model_targets, cfg, base_month=)` | 패널 마지막 달 관측 세그먼트 행 | `forecasts`(긴 형식) → `forecasting.forecasts_wide` |
| 경보 | `alerting.registry_forecast_table(panel_fe, tr.asof, model_targets, month)`(= `forecasting.forecasts_for_month` → `alerting.forecast_alert_table`) → `alerting.score_alerts_for_month(alert_fc, panel_fe, month, cfg)` | 대상 월 예측 테이블(아래 '경보 입력'. m-1 행의 1개월 표본 외 예측) | `alerts` |
| 워치리스트 | `alerting.build_watchlist_for_month(alerts, segment_meta, top_n)` | `alerts` | `watchlist` |
| 설명 | `alerting.build_drivers(watchlist, panel_fe, tr.asof, model_targets, month)` → `alerting.attach_drivers(watchlist, drivers)` | 워치리스트 행, m-1 행 | `drivers`, `watchlist.driver_summary` |
| 추천 | `actions.next_month_preds(forecasts_wide, month)` → `actions.recommend_actions(panel_fe, preds, alerts, month, cfg)` | `forecasts_wide`, `alerts`(사유 문구용) | `ActionsResult(all, top, coverage)` |
| FX | `fx.build_fx(panel_fe, external_dir, as_of=month)` | 일별 환율 파일, 없으면 패널 `usd_krw_*`(기준월까지) | `FxResult(regime, scores, summary)` |
| 8 출력 | `render.render_outputs(RenderInputs, out_dir, manifest)` | 위 결과(메모리) | 대시보드 00~03·05, PDF |

예측 한 번은 `forecasting.predict_model(entry, df, panel=)`(학습 대상 척도. 계절 나이브는 1년 전 값을 `panel`에서 찾음)입니다. 경보 단계가 쓰는 대상 월 m의 표본 외 예측은 `forecasting.forecasts_for_month(panel_fe, tr.asof, m, kpis=, horizon=1)`(아래 `forecasts`와 같은 긴 형식 열, `base_month` = m − h, 세그먼트는 m − h 패널 행 전부)이고, KPI 하나는 `forecasting.predict_for_month(panel_fe, registry, kpi, m, horizon)`(열 `segment_id`, `month`, `pred_{kpi}`. `alerting.predict_for_month`는 이 함수를 부름)입니다. m − h 행에 항목을 적용하며 기준선이면 지속성 y(m−h), 계절 나이브 y(m−12)입니다. 학습 모델의 `label_end`가 m 이후면(예: `tr.prod`를 넘김) 표본 외가 아니므로 `ValueError`로 멈춥니다(`forecasting.check_out_of_sample`. `label_end`가 없는 옛 pkl은 검사하지 않음). 예측 평가와 롤링 원점 백테스트는 아래 '평가와 백테스트'의 `imradar.eval`을 씁니다.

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

**모델 선택표** (`models/model_registry.json`, `models.selection`) — KPI × horizon마다 운영에 쓸 후보 하나와 근거. `scripts/backtest_models.py --registry_json`이 롤링 원점 백테스트(아래)로 만들고 `run_mvp`가 읽습니다(`--model_selection`, 기본: 학습 시 `<out_dir>/models`, `--skip_train` 시 `--model_dir`. 학습하면 선택표를 `<out_dir>/models`에 복사). `models[]` 항목: `kpi`, `horizon`, `target_col`, `candidate`(`persistence` | `seasonal_naive` | `lgbm_level_log` | `lgbm_delta_log` | `lgbm_delta_raw_l1`), `type`(`naive` | `seasonal_naive` | `lgbm`), `target_mode`(lgbm만), `pooled_wape`, `ref_model`·`ref_wape`(최선 기준선), `best_learned`·`best_learned_wape`·`best_learned_windows_won`, `n_windows`, `evidence`(후보별 통합 `wape`, `sum_ratio`, `r2`, `obs_wape`, `pos_medae_log`, `pos_win_rate`, `windows_won`). 최상위: `rule`, `metric`, `train_ends`, `window`, `embargo`, `candidates`, `feature_version`, `created_at`.

**모델 레지스트리** — `{(KPI 이름, horizon): {"type", "model", "kpi", "target_col", "horizon", "candidate"}}`. `type`은 `lgbm`(`model`은 `ForecastModel`), `naive`(지속성 y(t+h)=y(t)), `seasonal_naive`(y(t+h−12), 없으면 지속성). 기준선은 학습이 없고 `model`이 `None`입니다. `TrainResult`는 세 벌을 가집니다.
- `eval`: 학습 원점월 ≤ `train_end`(기본 `test_start` 직전 달, `test_start` 이후면 멈춤), 라벨 ≤ `train_end`+1. `forecast_metrics.csv`(원점월 `test_start`~`test_end`, 기준선 항목 포함, `model_type` 열)와 `evaluate_models.py`가 씁니다.
- `asof`: 경보 대상 월 M(`alert_month`, 기본 패널 마지막 달)의 라벨을 학습하지 않은 h=1 모델(원점월 ≤ M−2, 라벨 ≤ M−1). 경보·설명용.
- `prod`: 라벨이 있는 모든 행으로 학습. 다음 1~3개월 예측용.
학습 모델로 선택된 항목만 학습해 `models/eval/`, `models/asof/`, `models/prod/` 아래 `lgbm_{KPI}_h{h}.pkl`로 저장합니다(기준선은 pkl 없음). `--skip_train`은 같은 폴더에서 읽고, 선택표와 학습 대상 모드가 다르거나 as-of 모델의 라벨이 M 이후면 멈춥니다.

**`ForecastModel`** (`models.forecast_lgbm`) — 학습 대상 모드 `target_mode`: `level_log`(t+h 학습 대상 척도 값, L2), `delta_log`(학습 대상 척도 변화량, L2, 현재값에 더함), `delta_raw_l1`(원 척도 변화량, L1 목적함수, 원 척도 현재값에 더하고 순유입 외에는 0 미만을 0으로). 학습 행은 평가 행(`target_frame`)과 같고, `train_end`=T면 원점월 ≤ T·라벨 ≤ T+1(h>1 엠바고), `None`이면 라벨이 있는 모든 행. 트리 수는 학습 행의 마지막 `cfg.lgbm_val_months`(3)개 원점월을 검증으로 두고(그보다 앞, 라벨이 첫 검증 원점월을 넘지 않는 행으로 적합) `cfg.lgbm_tree_checkpoints` 중 검증 원 척도 WAPE가 가장 낮은 값을 고른 뒤 학습 행 전체로 다시 적합합니다. 기록 필드: `n_iter`, `train_end`, `label_end`, `n_train`, `val_months`, `val_wape`(기본값이 있어 옛 pkl은 `level_log`로 읽힘). 스레드 수는 `cfg.lgbm_n_jobs`(없으면 `OMP_NUM_THREADS`).

**`forecasts`** (`forecasts/segment_forecasts_next.csv`, `MvpResult.forecasts`) — 긴 형식 `forecasting.FORECAST_COLS`: `segment_id`, `base_month`(예측 기준월 = 패널 마지막 달), `target_month`(= base_month + horizon), `horizon`(1~3), `kpi`, `pred`(원 단위, 백만원), `model_type`(`naive`, `seasonal_naive`, `lgbm_level_log`, `lgbm_delta_log`, `lgbm_delta_raw_l1`). 기준월에 관측된(고객 > 0) 세그먼트만 담습니다(`features.eligibility.restrict_to_observed`). 예측은 모델 출력을 원 척도로 되돌린 값 그대로이고 사후 보정은 없습니다. 추천·대시보드 입력은 `forecasting.forecasts_wide(forecasts)`(`segment_id`, `pred_month`, KPI 열. `MvpResult.forecasts_wide`)입니다.

**경보 입력(대상 월 예측 테이블)** — `segment_id`, `month`(경보 월 M), `kpi`, `y_prev`(M-1 실적), `y_true`(M 실적), `y_pred`(M-1 시점의 M 예측, 표본 외), 모두 원 척도(백만원). 선택 열: `customer_count`·`prev_customer_count`(없으면 `score_alerts_for_month`가 패널에서 붙임), `model`(그 KPI에 쓴 예측기 이름, 출력에 그대로 남음). `y_pred`는 예측 단계가 KPI별로 고른 예측기(지속성 또는 학습 모델)의 값이어야 하며, 테이블을 만드는 것은 예측 단계 몫입니다. 예측 단계의 표본 외 예측(`forecasting.forecasts_for_month`, 긴 형식 `FORECAST_COLS`)은 `alerting.forecast_alert_table(forecasts, panel_fe, M)`이 이 테이블로 바꿉니다(대상 월 M·h=1 행만, `y_prev`·`y_true`는 패널 실적, `model` = `model_type`, M-1이 첫 관측 전(`pre_birth`)이면 표본 외 예측이 없어 행을 내지 않음). `run_mvp`는 `alerting.registry_forecast_table(panel_fe, tr.asof, ...)` = `forecasts_for_month(panel_fe, tr.asof, M, horizon=1)` → `forecast_alert_table`을 쓰므로 선택표의 예측기(기준선이면 기준선)와 표본 외 검사를 그대로 따르고, 백테스트는 `alerting.harness_forecast_table`로 `forecast_table`의 h=1 행을 바꿔 씁니다(`target_month`가 M, `y_now`가 `y_prev`, `cc_now`/`cc_true`가 전월/당월 고객 수).

**`alerts`** — `models.residual_alerts.score_alerts` 출력(`ALERT_COLS`), (month, segment_id, kpi) 순. 대상 KPI는 `alerting.ALERT_KPIS`(예금·대출·카드·디지털).
- 대상: 당월 고객 > 0인 행(KPI마다 한 행). 연속 무거래(전월·당월 고객 0)와 첫 관측 전은 행이 없고, 세그먼트의 첫 관측 월도 예측 테이블에 행이 없어(전월이 `pre_birth`) 경보 대상이 아닙니다. 신규 공백(전월 고객 > 0 → 당월 0)은 `alert_type = "EMPTY"`인 세그먼트당 한 행이고(KPI 열은 비고 `empty_kpis`에 하한을 넘은 KPI를 쉼표로), 총 경보 수(`get_alert_summary`의 `total_alerts`)에 넣지 않습니다(`empty_count`). 첫 관측 월을 빼면 `features.eligibility`의 `either` 기준과 같은 구분입니다.
- `alert_type`: `DROP`, `SPIKE`, `EMPTY`, `NORMAL`. `material`(bool) = max(예측, 전월, 당월) ≥ KPI 하한(`cfg.alert_min_scale`: 예금·대출·디지털 100, 카드 10백만원). 하한 미만은 `NORMAL`. 고객 수 하한은 없고 `customer_count`·`prev_customer_count`를 냅니다.
- `log_ratio` = log((실적 + c) / (예측 + c)), c = KPI 하한. `log_ratio ≤ log1p(하락 임계)`면 `DROP`, `≥ log1p(상승 임계)`면 `SPIKE`(`cfg.alert_thresholds`, 예금 −15%/+30%, 대출·디지털 −20%/+40%, 카드 −25%/+50%).
- `severity`(DROP·SPIKE만, 그 밖은 비어 있음): |log_ratio| ≥ log 3 `CRITICAL`, ≥ log 2 `HIGH`, ≥ log 1.5 `MEDIUM`, 탐지 임계 이상 `LOW`(`cfg.alert_severity_ratios`). 하락도 같은 배율(1/3, 1/2, 1/1.5)에서 같은 등급입니다.
- `actual`(= `y_true`), `predicted`(= `y_pred`), `prev_actual`(= `y_prev`), `residual` = 실적 − 예측, `residual_pct` = 잔차 / max(예측, c)(표시용, 예측 0에서도 유한), `impact` = |잔차|(백만원).

**`watchlist`** (`watchlist_alerts.csv`) — `alerts`의 DROP·SPIKE 행을 심각도 → `impact` → `segment_id` → `kpi` 순으로 정렬한 상위 `top_n`건(쿼터 없음, 입력 행 순서와 무관) + `alert_score`(= |log_ratio|, 표시용) + 세그먼트 키 4열 + `driver_kind`·`driver_summary`(`drivers`를 (segment_id, kpi)로 붙인 것).

**`drivers`** (`watchlist_drivers.csv`) — 워치리스트 행마다 한 행, 키 (segment_id, kpi): `month`, `segment_id`, `kpi`, `alert_type`, `residual_pct`, `driver_kind`, `driver`. `driver_kind = "contrib"`는 그 KPI에 학습 모델을 썼을 때 그 모델의 1개월 예측 기여도(m-1 행)로 만든 '예측 근거' 문장이고(최대 |기여|의 10% 미만 항은 문장에서 뺌. 잔차의 원인 설명은 아님), `"mom_change"`는 기준선 예측기(경보 입력 `model`이 `alerting.BASELINE_MODELS`: 하네스 이름 `persistence`·`seasonal_naive`, 레지스트리 라벨 `naive`)거나 기여도를 낼 모델이 없을 때 전월 대비 실제 변화를 고객 수 변화와 고객당 금액 변화로 나눈 한 줄입니다.

**추천** (`recommend.enhanced_rules`, 엔진 하나) — 금액 단위 백만원, 설정은 `RadarConfig.nba_*`.
- 대상: 당월 관측 세그먼트(`eligible_mask(basis="current", min_customers=cfg.nba_min_customers)`). 고객 0명(신규 공백·연속 무거래)은 액션이 없습니다. 커버리지 분모도 이 활성 세그먼트입니다.
- 트리거: 다음 달 예측 변화율 = (예측 − 당월) / max(|당월|, KPI 하한)(`nba_pct_min_base`: 예금·순유입 100, 나머지 1). 예금 하락 > 2%면 `DEPOSIT_DEFENSE`(순유출이면 대신 `CHURN_PREVENTION`), 상승 > 2%면 `DEPOSIT_GROWTH`(같은 예측이라 서로 배타), 대출 상승 > 3%면 `LOAN_EXPANSION`(> 10% + 순유출이면 대신 `CREDIT_RISK`), 카드 하락 > 10%면 `CARD_DROP`, 순유입 상승 > 2%면 `GROWTH_OPPORTUNITY`. 정적 유형: 교차판매(`CROSS_SELL_LOAN`·`CARD`·`INVEST`, 고객 1인당 금액 기준), 디지털·자동이체(`DIGITAL_ONBOARD`·`PREMIUM`, `AUTO_TRANSFER`는 자동이체비중 < `auto_transfer_threshold`(0.15)이고 고객 1인당 예금 ≥ `nba_digital_dep_pc`. 채널 거래가 모두 0이면 비중을 쓰지 않음), `LIQUIDITY_STRESS`(0.70 ≤ 한도소진율 ≤ 1 + 순유출. 1을 넘는 값은 정의 문제 구간이라 쓰지 않음. 정보성 LOW, 한도소진율 정의 확인 필요 표기, 점수 상한 `nba_info_score_cap`). 해당이 없으면 `ROUTINE_REVIEW`(점수 0). FX 규칙(`FX_EXPANSION`·`FX_RISK`·`ENGAGEMENT_DROP`, `CROSS_SELL_FX`)은 FX총액 단위와 레짐 연결 확인 전까지 꺼져 있습니다(`nba_enable_fx_rules`, `nba_enable_cross_sell_fx`).
- 점수: `priority_score(방향 변화율, 변화 금액, 가중치)` = 20 × 등급·전담 가중치 × min(방향 변화율, 1) × log10(1 + 변화 금액). 방어·카드는 max(0, −변화율), 성장은 max(0, 변화율)을 넘깁니다. 정적 유형은 관련 금액의 `nba_static_pct`(2%) 변화로 봅니다. 등급(VVIP/VIP/우수)은 고객 1인당 예금(`nba_tier_per_customer`, 1,000/100/50백만원)입니다.
- 경보: 트리거·점수·긴급도에 쓰지 않습니다. 추천 단계는 그 달의 NORMAL·EMPTY가 아닌 행 중 당월 관측 세그먼트 행만 엔진에 넘기고(`actions.alerts_for_actions`), 엔진은 같은 KPI 액션(예금 액션에는 예금 경보)의 사유 문구 끝(`[당월 경보: 예금 DROP 실적 예측대비 -32%]`)과 `alert_flag` 열에만 씁니다. 쓰는 열은 `segment_id`, `kpi`, `alert_type`, `residual_pct`.
- 전월 실적은 (segment_id, month − 1개월)로 찾아 사유 문구(`전월 대비 -3.1%`)에만 씁니다. 사유의 변화율은 하한 없는 실제 변화율(트리거 변화율 이상)이고 계산 상한(±500%)에 닿으면 `500% 초과`로 쓰며(`enhanced_rules.pct_text`), 금액은 `features.kpi.format_amount`(조원·억원·백만원·만원)로 씁니다.

**`actions_enhanced.csv`** (`ActionsResult.all`) — 활성 세그먼트마다 점수순 최대 `nba_top_k_per_segment`(5)건, 같은 범주 최대 `nba_max_per_category`(2)건. 열: `segment_id`, `month`, `action_type`, `title`, `rationale`, `cause_summary`, `score`, `urgency`(HIGH/MEDIUM/LOW), `category`(RETENTION/GROWTH/RISK_MGMT/CROSS_SELL/DIGITAL/MONITOR), `alert_flag`, 세그먼트 키 4열. 활성 세그먼트마다 1건 이상이라 건수는 활성 세그먼트 수 이상입니다. 건수는 예측기에 따라 달라집니다. 커밋 패널 2024-12(활성 1,320개, 고객 0명 718개 제외)에서 지속성 예측(변화율 트리거 없음)은 1,861건(정기 점검 673건), 커밋 pkl(v1, 사후 보정 없음)은 3,248건, 원점 ≤ 2024-11로 학습한 v2 로그 수준 LightGBM은 3,386건이었고, `actions_top.csv`는 셋 다 200건입니다.

**`actions`** (`actions_top.csv`, `ActionsResult.top`) — 같은 출력에서 `ROUTINE_REVIEW`를 빼고 점수순(동점은 `segment_id`, `action_type`)으로 `nba_top_n_global`(200)건, 유형당 최대 ceil(`nba_max_type_share`(0.40) × 200) = 80건. 열(웹 앱 계약, 바꾸지 않음): `month`, `segment_id`, `action_type`, `title`, `rationale`, `score`, 세그먼트 키 4열. `ActionsResult.coverage`(`actions.action_coverage`)는 활성 세그먼트 수, 액션 세그먼트 수, 정기 점검을 뺀 실행 액션 커버리지, 유형별 건수이고 `run_manifest.json`의 `notes`에 한 줄로 남습니다.

**추천 사후 검증** (`eval.reco_backtest`, CLI `scripts/backtest_reco.py`) — 기준월 M(기본 2024-01~2024-11)마다 엔진을 돌려 다음 달 실측 방향과 비교합니다. 예측 입력은 `model, segment_id, month(M), kpi, y_pred(M+1, 백만원)`이고, `forecast_table`의 h=1 행(`--predictions`, `table_to_preds`)이나 패널에서 만든 기준선(`persistence` = 당월, `momentum_lag` = 당월 + 전월 대비 변화)을 씁니다. 엔진에는 경보를 넘기지 않습니다(트리거·점수에 쓰지 않으므로 결과가 같음).
- 적중(`HIT_RULES`): 유형이 기대하는 방향으로 다음 달 |변화| ≥ max(비율 × |당월|, 최소 금액). 방어·이탈 방지는 예금 −5%(최소 1백만원), 성장은 예금 +5%, 성장 기회는 트리거 KPI인 순유입 +5%(최소 1백만원), 대출 확대·신용 점검은 대출 +5%, 카드는 카드 −10%. 정적 유형은 건수만 셉니다. 기저율은 같은 달 활성 세그먼트 전체의 적중 비율(무작위 추천의 기대 정밀도)이고 lift = 정밀도 / 기저율. 조건부 기저율 `cond_base_rate`는 유형의 발동 전제(예측과 무관한 당월 값 조건: 방어는 예금 > 2% × max(예금, 100)이고 순유입 ≥ 0, 이탈 방지는 같은 예금 조건에 순유입 < 0, 성장 기회는 순유입 > 0, 대출 확대는 대출 ≥ `nba_loan_min`, 신용 점검은 여기에 순유입 < 0, 카드는 카드 > 10% × max(카드, 1))를 만족하는 활성 세그먼트의 적중 비율이고 `cond_lift` = 정밀도 / 조건부 기저율이 예측의 몫입니다. 전제만으로도 적중 가능성이 달라지므로(예: 카드 0인 세그먼트는 카드 감소 적중이 불가능) 유형 간 비교와 예측기 판단은 `cond_lift`로 합니다.
- 방어 목록(방어 ∪ 이탈 방지) 점수 상위 10·50의 적중률과 실현 유출액 포착률(선택 세그먼트의 다음 달 예금 감소액 / 활성 세그먼트 전체 감소액), 오라클(실제 감소액 상위)과 무작위(`n_random`번 평균) 비교. 전역 목록 상위 10의 유형·동점·적중률.
- 예금 하락 트리거 경로 분해: 예측 하락(> `nba_defense_drop_pct`), 전월 대비 하락(lag), 당월 하락 경보(그 모델의 M−1 기준 M 예측 대비 실적의 대칭 log 비율, 예금 하한 100백만원·−15%)의 조합별 방어 적중률. 조건부 기저율은 예금 하락 트리거가 가능한 세그먼트(방어 ∪ 이탈 방지 전제) 기준.
- 출력: `reco_backtest_summary.json`(설정·노트·통합 지표), `reco_backtest_monthly.csv`(모델 × 월 × 유형), `reco_backtest_topk.csv`, `reco_backtest_paths.csv`, `reco_backtest.md`.

**`FxResult`** — `regime: FXRegimeResult`(`source`가 `"external"` 또는 `"panel"`, `as_of` = 레짐 표의 마지막 달), `scores`(`fx_segment_scores.csv`: `segment_id`, `month`, `FX총액`, `opportunity_score`, `risk_score`, ..., `risk_factors`·`recommended_actions`(`fx_regime.FX_LIST_SEP` = `"; "`로 이음, `split_fx_list`로 나눔), `priority_grade`(`combined_priority` 순위 상위 20/30/30/20% = A/B/C/D, `cfg.fx_grade_shares`. 동점은 같은 등급), `combined_priority`; 대상은 기준월 `FX총액` ≥ `cfg.fx_min_amount`(1백만원)인 세그먼트), `summary`(환율 카드: `fx_level`, `trend`, `volatility`, `mom_pct`, `month`(기준월 'YYYY-MM')). 환율과 패널은 기준월(`build_fx(..., as_of)`, `run_mvp`는 패널 마지막 달)까지로 잘라 레짐·점수·05·00 카드가 같은 달을 씁니다. 외부 일별 파일이 패널보다 길어도 마지막 달 상태를 쓰지 않습니다. 변동성 레짐(LowVol/MedVol/HighVol)의 분위수 경계는 자른 시점까지의 가용 이력 전체로 정하므로, 이력 시작월(외부 파일 대 패널 36개월)에 따라 경계 근처 달의 라벨이 달라질 수 있습니다.

## 평가와 백테스트 (`imradar.eval`)

**평가 행** (`frames.target_frame(panel, target_col, h)`) — `pre_birth`가 아니고 t와 t+h 값이 있는 (세그먼트, 원점월 t) 행. 라벨과 계절 나이브는 행 위치가 아니라 월로 찾습니다. 붙는 열(`HARNESS_COLS`): `label_month`(t+h), `y_now`·`y_true`·`y_snaive`(학습 대상 척도. `y_snaive`는 t+h-12월 값, 없으면 `y_now`), `y_now_raw`·`y_true_raw`(원 척도, 백만원), `cc_now`·`cc_true`(t, t+h 고객 수). 0으로 채운 무관측 월은 실제 0으로 평가합니다.

**지표 블록** (`metrics.forecast_metric_block`, 키 `BLOCK_KEYS`) — 학습 대상 척도: `n`, `mae`, `rmse`, `r2`, `r2_naive`, `skill`(1 − MSE/MSE_지속성), `medae_log`·`medae_log_naive`(중앙 |Δlog|), `win_rate`(지속성보다 오차가 작은 행 비율). 원 척도: `wape`, `wape_naive`, `sum_ratio`(예측합/실측합), `sum_ratio_naive`, `smape_pct`(보조, 0/0은 오차 0), `zero_frac`(실측 0 비율). 계절 나이브를 주면 `r2_snaive`, `medae_log_snaive`, `wape_snaive`, `sum_ratio_snaive`. 부분집합은 접두어로 구분합니다: 없음 = 전체 행, `obs_` = 관측→관측(t, t+h 고객 수 > 0. `features.eligibility.observed_to_observed`, 곧 t와 t+h의 `is_observed`가 모두 1인 행과 같음), `pos_` = 양수→양수(t, t+h 값 > 0. 순유입은 유입→유입 행만이고, 부호가 바뀌는 행은 지속성 오차가 커서 승률을 왜곡하므로 넣지 않습니다). 세그먼트 상대오차는 `pos_medae_log`/`pos_medae_log_naive`/`pos_medae_log_snaive`, `pos_win_rate`로 봅니다.

`models.forecast_lgbm.evaluate_forecast`, `scripts/evaluate_models.py`(`<model_dir>/eval`이 있으면 그 폴더의 평가용 pkl만, `<model_dir>/model_registry.json`이 있으면 학습 모델로 고른 KPI × h의 pkl만 평가하고(기준선으로 고른 KPI × h에 예전 실행이 남긴 pkl은 건너뜀, 학습 대상 모드가 선택표와 다르면 멈춤) 기준선으로 고른 KPI × h는 `model_type` `naive`·`seasonal_naive` 행(`model_file` 없음)으로 → `model_evaluation.csv`, KPI·h 순, 식별 열 → `metrics.REPRESENTATIVE_COLS` → 나머지)가 이 블록을 씁니다. 대표 열은 로그 R²·원화 WAPE·합계비(모델/지속성/계절 나이브), 양수→양수 상대오차, 관측 행 R²·WAPE이고, 0↔양수 전이 행이 좌우하는 로그 MSE `skill`은 대표 열에 넣지 않습니다. `evaluate_predictions`는 `predict`에 `LABEL_COLS`를 뺀 행을 원점월 하나씩 넘깁니다. MAPE와 분수 SMAPE(`smape`), 로그 척도 `wmape`는 없앴습니다.

**롤링 원점 백테스트** (`backtest.run_backtest(panel, candidates, ...)`, CLI `scripts/backtest_models.py`)
- 학습 종료월 `train_ends`(기본 2023-09, 2023-12, 2024-03, 2024-06)마다 후보를 학습하고 직후 `window`(기본 3)개월을 원점월로 평가. 학습 행은 원점월 ≤ 학습 종료, 라벨 월 ≤ 학습 종료 + 1개월(h>1 엠바고).
- 후보: `name`, `fit(train, task)`, `predict(frame, task)` → 학습 대상 척도 예측(`output_scale = "raw"`면 원 척도). `train`·`frame`은 평가 행이고 `frame`은 `LABEL_COLS`(`y_true`, `y_true_raw`, `cc_true`)를 뺀 원점월 하나의 행입니다(뒤 원점월 행의 현재값이 앞 원점의 라벨이므로 원점월마다 따로 예측). 하네스 열은 피처로 쓰면 안 되며, `frames.feature_columns(frame, target_col, categorical_cols)`로 고르면 빠집니다. 이 함수는 학습(`train_lgbm_forecast`)과 같은 규칙이라 위 '모델 피처'의 `non_feature_cols`도 뺍니다. `task`는 `Task(kpi, target_col, horizon)`. 함수 `fn(train, frame, task)`는 `FunctionForecaster(name, fn)`로 감쌉니다. 기준선: `baselines.Persistence`, `baselines.SeasonalNaive`. 학습 모델 후보는 `models.selection.make_candidate(name, cfg)`(`LgbmCandidate`: `fit_lgbm_frame`으로 학습해 트리 수 선택까지 같은 절차, 고른 트리 수는 `backtest_fits.csv`의 `n_iter`). 이미 학습된 모델(`ModelRegistry`, 예: 커밋 pkl)은 `RegistryForecaster(name, registry, trained_through)`로 넣습니다(기준선 항목은 평가 행의 `y_now`·`y_snaive`). 다시 학습하지 않으며, `trained_through`(모델 학습 행의 마지막 원점월)를 주면 학습 라벨(`trained_through + h`)이 평가 첫 원점월보다 뒤인 창에서 멈춥니다. 모델 피처 버전이 `panel_version`(기본 현재 `FEATURE_VERSION`)과 다르거나 모델 피처 열이 평가 행에 없으면 `FeatureVersionMismatch`로 멈춥니다. v1 커밋 pkl을 커밋 패널로 재현할 때는 `panel_version=panel_feature_version(패널 경로)`(메타가 없으면 `v1`)를 넘깁니다.
- `forecast_table` — 원점월별 예측 테이블(`TABLE_COLS`): `model`, `kpi`, `target_col`, `horizon`, `train_end`, `segment_id`, `month`(원점월 t), `target_month`(t+h), `y_now`·`y_true`·`y_pred`(원 척도), `*_t`(학습 대상 척도), `cc_now`, `cc_true`. 경보·추천 백테스트도 이 표에서 시작합니다.
- `score_table` — 창별(`model, kpi, horizon, train_end`)·통합(`model, kpi, horizon`) 지표 블록, 긴 형식(`subset` = `all`/`obs`/`pos`).
- `select_models` — KPI × horizon마다 통합 WAPE가 가장 낮은 기준선을 기준(`ref_model`)으로 두고, 학습 모델 중 통합 WAPE가 가장 낮은 하나(`best_learned`)만 심사합니다. 그 모델의 통합 WAPE가 기준보다 낮고 공통 창의 과반(4개 창이면 3개 이상)에서 기준보다 낮으면 `eligible`·`chosen`, 아니면 기준이 `chosen`입니다(둘째 학습 모델로 내려가지 않음).
- 출력: `backtest_windows.csv`, `backtest_pooled.csv`, `backtest_selection.csv`, `backtest_fits.csv`(학습·평가 행 수와 월 범위), `backtest_config.json`, `backtest_summary.json`(설정, 부분집합별 통합 지표, 전체 행 창별 지표, 선택표. 커밋한 결과 요약은 `outputs/backtest/`에 있고, 루트 `.gitignore`는 이 폴더의 CSV만 예외로 둠), `--save_predictions`면 `backtest_predictions.parquet`. `scripts/backtest_models.py`는 여기에 `model_selection.csv`(선택표 + 통합 근거 지표, `registry_type`·`target_mode`), `rolling_metrics.csv`(창별 + 통합 행 `train_end=pooled`), `--registry_json`을 주면 그 경로에 `model_registry.json`(운영 선택표는 `--registry_json outputs/models/model_registry.json`. 주지 않으면 쓰지 않으므로 일부 KPI·후보만 도는 실행이 운영 선택표를 덮지 않음)을 더 씁니다. 기본 후보는 다섯 가지(`models.selection.DEFAULT_CANDIDATES`), `--n_jobs`·`--n_estimators`로 LightGBM 설정을 바꿉니다.

**경보 백테스트** (`eval.alert_backtest`, CLI `scripts/backtest_alerts.py`) — 롤링 원점 예측 테이블의 h=1 행을 `alerting.harness_forecast_table`로 경보 입력으로 바꿔 경보 월(기본 2024-02~2024-09. 커밋 pkl은 2024-01이 표본 안이고, 라벨에 이후 3개월이 필요)마다 `score_alerts`를 적용합니다. 예측기는 `--candidates`(기준선, 스크립트 안에서 계산)와 `--predictions`(`backtest_models.py --save_predictions`의 parquet)로 넣고, 같은 규칙을 전월 실적 기준(`mom`, y_pred = y_prev)으로도 적용합니다.
- 라벨(`shift_labels`, 하한은 경보 실질성 하한과 같음): `persistent`(이동 지속성: 당월 전월 대비 ±20% 이동이 이후 3개월 평균에서도 유지되고 |이동 금액| ≥ 하한. 당월 이동을 조건으로 쓰므로 '조기경보'가 아니라 '이동 지속성 탐지'이고 전월 대비 기준에 유리), `forward`(전향: 직전 3개월 평균 → 이후 3개월 평균 ±20%, 당월 이동 조건 없음). 라벨 하한과 경보 하한이 같아 하한으로 거른 만큼 정밀도가 기계적으로 오른다는 노트를 출력에 함께 남깁니다.
- 지표(`evaluate_alerts`, 대상은 당월 관측 KPI 행 중 라벨이 정의된 행): 경보율, 정밀도(경보 방향과 라벨 방향 일치), 재현율, DROP/SPIKE별·심각도별 정밀도, 월별 워치리스트(`build_watchlist`) 상위 N 정밀도, EMPTY 건수와 그중 하한을 넘은 KPI에 하락 라벨이 있는 비율. `compare_bases`: 모델 기준과 전월 대비 기준 경보를 both / model_only / mom_only / opposite로 나눈 건수·정밀도.
- 출력: `alert_backtest_summary.json`(설정·노트·요약·등급별·EMPTY·기준 비교, 커밋용), `alert_backtest.md`, `alert_backtest_monthly.csv`.

## 실행 기록과 버전

- `run_manifest.json`(out_dir): `run_id`, 시각, `status`(`ok` / `ok_with_warnings` / `failed`), 인자, 입력 파일 크기·sha256, 패널 버전·크기·기간, 모델(`models`: 선택표 경로 `selection`, KPI_h별 `types`, 경보 대상 월 `alert_month`, 읽거나 학습한 pkl), 이번 실행이 만든 파일(`outputs`), 실패한 단계(`warnings`), `stale_outputs`(out_dir에 남은 이전 실행 산출물), 라이브러리 버전, git 커밋. 대시보드·PDF처럼 실패해도 넘어가는 단계는 `manifest.soft("단계")`로 감싸고, `--strict`면 멈춥니다. 출력 단계는 디스크에 남은 파일이 아니라 이번 실행의 결과만 씁니다.
- `segment_panel.meta.json`: 패널과 함께 저장. `feature_version`, 생성 시각, 행·열 수, 기간, 라이브러리 버전, 실행 id.
- 피처 버전: `imradar.features.version.FEATURE_VERSION`(현재 `v2`). v1은 발표 당시 커밋 패널·모델이고, v2에서 rolling을 세그먼트 안에서 계산하고, 변화 피처를 차분으로 바꾸고, `is_observed`를 추가하고, 위 '모델 피처'의 제외 목록을 넣었습니다. 커밋된 pkl은 v1이라 `--skip_train`으로는 멈추고 다시 학습해야 합니다. 같은 열 이름으로 값이 바뀌는 피처 수정을 하면 올립니다. 모델(`ForecastModel.feature_version`, 기본 `v1`)과 패널이 다르면 `run_mvp --skip_train`(이번 실행에서 만든 패널 기준)과 `evaluate_models.py`(패널 메타 기준, 메타가 없으면 `v1`)가 멈춥니다. 버전이 같아도 모델 피처 열(`feature_cols`)이 패널에 없으면(예: 외부지표로 학습한 모델을 외부지표 없는 패널에 씀) 같은 오류로 멈춥니다. 백테스트의 `RegistryForecaster`도 같은 검사를 합니다. `scripts/backtest_models.py`는 학습 후보가 있으면, 패널 메타의 피처 버전이 현재와 다를 때(메타가 없으면 `v1`) `run_mvp --panel_path`와 같은 경로(`load_base_panel` → `build_feature_panel`)로 피처를 다시 만들어 넘깁니다. 기준선만 돌릴 때는 학습 대상 열만 읽습니다.
- 골든 테스트(slow)는 커밋 패널의 기초 열로 패널을 다시 만들어 비교합니다. 패널과 코드의 피처 버전이 같으면 모든 열이 커밋 값과 같아야 합니다. 커밋 패널이 v1이면(현재) v2 패널을 만들어, 정의가 바뀌지 않은 열은 커밋 값과 같고 rolling·변화 피처는 기초 열에서 직접 계산한 새 정의와 같으며 `is_observed`는 `기준년월` 값이 있는 달과 같은지 확인합니다. 원천 경로 행 순서(`load_base_panel(..., legacy_order=True)`)와 운영 순서(`(segment_id, month)` 정렬)의 결과가 같은지도 봅니다. v1 패널은 `is_observed`가 없어 `load_base_panel`이 같은 정의로 되살립니다.
