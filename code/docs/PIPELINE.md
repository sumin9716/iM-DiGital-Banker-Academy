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
| 추천 | `actions.next_month_preds` → `recommend_rule_actions`, `recommend_enhanced`, `enrich_with_similarity` | `forecasts`, `alerts` | `actions` 등 |
| FX | `fx.build_fx(panel_fe, external_dir)` | 일별 환율 파일, 없으면 패널 `usd_krw_*` | `FxResult(regime, scores, summary)` |
| 8 출력 | `render.render_outputs(RenderInputs, out_dir, manifest)` | 위 결과(메모리) | 대시보드 00~03·05, PDF |

예측 한 번은 `forecasting.predict_model(entry, df)`(학습 대상 척도), 월별 원 단위 예측은 `alerting.predict_for_month(panel_fe, registry, kpi, month, horizon)`입니다. 백테스트는 이 두 함수와 `score_alerts_for_month`를 월별로 불러 씁니다.

## 데이터 계약

**`FeaturePanel.panel_fe`** — 세그먼트 × 월 전체 격자, `(segment_id, month)` 정렬, RangeIndex.
- 기초 열: `segment_id`, `month`(월초 Timestamp), `year`, `month_num`, `t`, 세그먼트 키 4열, `기준년월`(관측 월만 값), `*__sum`, `*__mean`, `customer_count`, `first_month`, `pre_birth`, `is_observed`, `segment_age`. 첫 관측 뒤 고객이 없는 달은 집계 값과 `customer_count`를 0으로 채우고 `is_observed=0`으로 표시합니다(첫 관측 전 달도 0).
- KPI 15열: `예금총잔액`, `대출총잔액`, `카드총사용`, `디지털거래금액`, `순유입`, `FX총액`(백만원), `한도소진율`, `디지털비중`, `자동이체비중`, 학습 대상 `log1p_*`, `slog1p_순유입`
  - `한도소진율` = 대출총잔액 / 여신한도금액 합(한도 0이면 0). 정의 확인 필요: 한도가 있는 행의 약 80%가 1을 넘습니다. 화면에는 `features.kpi.format_util_rate`로 1을 넘으면 '100% 초과'로 쓰고, 유동성 액션 근거에는 `UTIL_RATE_CAVEAT`('정의 확인 중')를 붙입니다.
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

**`actions`** (`actions_top.csv`) — `month`, `segment_id`, `action_type`, `title`, `rationale`, `score`, 세그먼트 키 4열. `actions_enhanced.csv`는 `segment_id`, `month`, `action_type`, `title`, `rationale`, `cause_summary`, `score`, `urgency`, `category`.

**`FxResult`** — `regime: FXRegimeResult`(`source`가 `"external"` 또는 `"panel"`), `scores`(`fx_segment_scores.csv`: `segment_id`, `month`, `FX총액`, `opportunity_score`, `risk_score`, ..., `priority_grade`, `combined_priority`), `summary`(경영 요약 환율 카드: `fx_level`, `trend`, `volatility`, `mom_pct`).

## 실행 기록과 버전

- `run_manifest.json`(out_dir): `run_id`, 시각, `status`(`ok` / `ok_with_warnings` / `failed`), 인자, 입력 파일 크기·sha256, 패널 버전·크기·기간, 읽거나 학습한 모델, 이번 실행이 만든 파일(`outputs`), 실패한 단계(`warnings`), `stale_outputs`(out_dir에 남은 이전 실행 산출물), 라이브러리 버전, git 커밋. 대시보드·PDF처럼 실패해도 넘어가는 단계는 `manifest.soft("단계")`로 감싸고, `--strict`면 멈춥니다. 출력 단계는 디스크에 남은 파일이 아니라 이번 실행의 결과만 씁니다.
- `segment_panel.meta.json`: 패널과 함께 저장. `feature_version`, 생성 시각, 행·열 수, 기간, 라이브러리 버전, 실행 id.
- 피처 버전: `imradar.features.version.FEATURE_VERSION`(현재 `v2`). v1은 발표 당시 커밋 패널·모델이고, v2에서 rolling을 세그먼트 안에서 계산하고, 변화 피처를 차분으로 바꾸고, `is_observed`를 추가하고, 위 '모델 피처'의 제외 목록을 넣었습니다. 커밋된 pkl은 v1이라 `--skip_train`으로는 멈추고 다시 학습해야 합니다. 같은 열 이름으로 값이 바뀌는 피처 수정을 하면 올립니다. 모델(`ForecastModel.feature_version`, 기본 `v1`)과 패널이 다르면 `run_mvp --skip_train`(이번 실행에서 만든 패널 기준)과 `evaluate_models.py`(패널 메타 기준, 메타가 없으면 `v1`)가 멈춥니다. 버전이 같아도 모델 피처 열(`feature_cols`)이 패널에 없으면(예: 외부지표로 학습한 모델을 외부지표 없는 패널에 씀) 같은 오류로 멈춥니다.
- 골든 테스트(slow)는 커밋 패널의 기초 열로 패널을 다시 만들어 비교합니다. 패널과 코드의 피처 버전이 같으면 모든 열이 커밋 값과 같아야 합니다. 커밋 패널이 v1이면(현재) v2 패널을 만들어, 정의가 바뀌지 않은 열은 커밋 값과 같고 rolling·변화 피처는 기초 열에서 직접 계산한 새 정의와 같으며 `is_observed`는 `기준년월` 값이 있는 달과 같은지 확인합니다. 원천 경로 행 순서(`load_base_panel(..., legacy_order=True)`)와 운영 순서(`(segment_id, month)` 정렬)의 결과가 같은지도 봅니다. v1 패널은 `is_observed`가 없어 `load_base_panel`이 같은 정의로 되살립니다.
