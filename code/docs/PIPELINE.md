# 파이프라인 단계와 데이터 계약

`scripts/run_mvp.py`는 인자를 읽어 `imradar.pipelines.mvp.run_mvp(MvpOptions)`를 부르는 CLI입니다. 단계마다 함수가 하나씩 있고, 단계 사이에는 아래 열을 가진 DataFrame만 오갑니다. 한 단계를 고칠 때는 그 단계의 함수만 바꾸고, 출력 열을 바꾸면 이 문서와 받는 단계를 함께 고칩니다.

## 입력 두 가지

| 모드 | 인자 | 1~3단계 |
|------|------|---------|
| 원천 | `--raw_csv` | `build_panel.build_base_panel_from_raw`: CSV 로드 → 세그먼트-월 집계 → 전체 격자 패널. `--external_dir`/`--use_external`이면 월별 외부지표도 읽음 |
| 패널 | `--panel_path` | `data.panel_store.load_base_panel`: 저장 패널에서 KPI 15열과 파생 피처를 지우고 기초 열만 남김. 거시지표는 패널의 값을 씀 |

두 모드는 `BasePanel(panel, segment_meta, external)`에서 만나고, 그 뒤는 같은 코드를 탑니다. 커밋 패널을 기초 열에서 원천 경로 행 순서로 다시 계산하면 383열이 모두 재현됩니다(`tests/test_golden_panel.py`). 운영 경로의 (segment_id, month) 정렬에서는 v1 rolling 피처만 값이 다릅니다(아래 '실행 기록과 버전' 참고). 원천이 꼭 필요한 경우는 집계 규칙·세그먼트 키·기간을 바꿀 때뿐입니다.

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
- 기초 열: `segment_id`, `month`(월초 Timestamp), `year`, `month_num`, `t`, 세그먼트 키 4열, `기준년월`(관측 월만 값), `*__sum`, `*__mean`, `customer_count`, `first_month`, `pre_birth`, `segment_age`
- KPI 15열: `예금총잔액`, `대출총잔액`, `카드총사용`, `디지털거래금액`, `순유입`, `FX총액`(백만원), `한도소진율`, `디지털비중`, `자동이체비중`, 학습 대상 `log1p_*`, `slog1p_순유입`
- 외부지표(있을 때): 월별 값이 모든 세그먼트에 같음
- 파생: `{열}__lag{1,2,3,6,12}`, `__roll{3,6}_{mean,std}`, `__mom`, `__yoy`, `__3m_change`, 거시 `{열}__lag{1,2,3}`
- `model_targets`: KPI 이름 → 학습 대상 열. `segment_meta`: `segment_id` + 세그먼트 키 4열.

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
- 피처 버전: `imradar.features.version.FEATURE_VERSION`(현재 `v1`). 같은 열 이름으로 값이 바뀌는 피처 수정을 하면 올립니다. 모델(`ForecastModel.feature_version`, 기본 `v1`)과 패널이 다르면 `run_mvp --skip_train`(이번 실행에서 만든 패널 기준)과 `evaluate_models.py`(패널 메타 기준, 메타가 없으면 `v1`)가 멈춥니다. 버전이 같아도 모델 피처 열(`feature_cols`)이 패널에 없으면(예: 외부지표로 학습한 모델을 외부지표 없는 패널에 씀) 같은 오류로 멈춥니다.
- 골든 테스트는 패널 메타의 버전과 `FEATURE_VERSION`이 같을 때만 돕니다. v1 rolling 피처는 원천 경로의 행 순서에 의존해서 `load_base_panel(..., legacy_order=True)`로 그 순서를 되살려 비교합니다. 운영 경로는 `(segment_id, month)` 정렬을 씁니다.
