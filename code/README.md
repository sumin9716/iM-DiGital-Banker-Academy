# 세그먼트 레이더 파이프라인 (code/)

프로젝트 소개, 결과, 한계, 팀 구성은 [루트 README](../README.md)에 있습니다. 이 문서는 `code/` 아래 코드를 설치하고 실행하는 방법, 산출물, 모듈 구성을 설명합니다. 아래 명령은 모두 `code/` 폴더에서 실행합니다.

## 설치

테스트와 전체 실행을 확인한 환경은 Python 3.13입니다. `requirements-lock.txt`의 고정 버전(SciPy 1.18.1, NumPy 2.3.5 등)은 Python 3.12 이상에서만 설치됩니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt        # 기본 패키지 + pytest, ruff
pip install -r requirements-lock.txt       # 결과를 재현할 때: 검증한 정확한 버전
pip install -r requirements-optional.txt   # 선택: experiments/의 미검증 실험(XGBoost, CatBoost, Optuna, PyTorch)
```

| 파일 | 용도 |
|------|------|
| `requirements.txt` | 기본 파이프라인과 스크립트(`run_mvp.py`, 백테스트 3종, `evaluate_models.py`, `monitoring_report.py`) |
| `requirements-dev.txt` | 기본 + 테스트(pytest)와 정적 검사(ruff) |
| `requirements-lock.txt` | 테스트와 패널 모드 전체 실행을 확인한 환경(Python 3.13, Linux x86_64)의 정확한 버전 |
| `requirements-optional.txt` | `experiments/`의 실험 스크립트만 씁니다. 운영 파이프라인에는 필요 없습니다 |

커밋된 모델(`outputs/models/*.pkl`)은 numpy 2.x, LightGBM 4.x로 직렬화되어 있습니다. pickle 형식이므로 신뢰하는 출처의 파일만 불러옵니다.

## 데이터

- 커밋된 패널: `outputs/segment_panel.parquet`. 세그먼트 2,038개 × 36개월(2022-01~2024-12), 73,368행 × 383열입니다. 제출 당시 피처 정의(v1)로 저장됐고, 패널 모드는 기초 열만 읽어 현재 정의(v2)로 KPI·피처를 다시 계산합니다.
- 은행 원본: 과정에서 받은 `iMbank_data.csv.csv`(cp949)입니다. 이 브랜치에는 없습니다. 고객 단위 월별 행이며 `기준년월`(YYYYMM), 세그먼트 키 4개(`업종_중분류`, `사업장_시도`, `법인_고객등급`, `전담고객여부`), 잔액·거래 금액 열, `"2건초과 5건이하"` 같은 구간형 건수 열이 있어야 합니다. 열 목록은 `src/imradar/config.py`의 `RadarConfig`에 있습니다.
- 외부 지표(선택): `RadarConfig.external_data_files`에 적힌 CSV(`ESI.csv`, `fed_금리_파생변수_202106_202506.csv`, `usd_krw_raw_daily.csv`, `원자재(유가)_파생변수.csv`, `무역_P1_파생변수.csv`, `KASI.csv`, `P1_금리.csv`)를 한 폴더에 둡니다. `--external_dir` 없이 `--use_external`만 주면 저장소 루트의 `외부 데이터/`, `code/data/external/` 순으로 찾습니다. 패널 모드에서는 패널에 들어 있는 거시 지표를 쓰고, `--external_dir`는 FX 레짐의 일별 환율 파일에만 씁니다.

## 전체 파이프라인 (`scripts/run_mvp.py`)

```bash
# 커밋된 패널에서 시작(원본 불필요). 학습 모드는 모델 선택표가 필요합니다
python scripts/run_mvp.py --panel_path outputs/segment_panel.parquet \
  --model_selection outputs/backtest/model_registry.json --out_dir <출력 폴더>
# 같은 모델로 다시 실행(학습 없음)
python scripts/run_mvp.py --panel_path outputs/segment_panel.parquet \
  --skip_train --model_dir <출력 폴더>/models --out_dir <다른 출력 폴더>
# 원본에서 시작
python scripts/run_mvp.py --raw_csv <iMbank_data.csv.csv 경로> --external_dir <외부 데이터 폴더> \
  --model_selection outputs/backtest/model_registry.json --out_dir <출력 폴더>
```

패널에서 시작한 학습 실행은 CPU 4개 환경에서 약 38분 걸렸습니다. `--skip_train` 재실행은 1분 안에 끝나고 예측·경보·추천·FX 파일이 바이트 단위로 같았습니다(`outputs/backtest/run_202412_summary.json`).

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--raw_csv` / `--panel_path` | 둘 중 하나 필수 | 내부 원본 CSV, 또는 저장된 세그먼트 패널. 패널은 KPI·피처 열을 지우고 기초 열에서 다시 계산합니다 |
| `--encoding` | `cp949` | 원본 인코딩. 실패하면 euc-kr, utf-8-sig, utf-8 순으로 다시 시도합니다 |
| `--out_dir` | `outputs` | 산출물 폴더. 기본값이면 커밋된 v1 산출물을 덮어씁니다 |
| `--model_selection` | 학습 시 `<out_dir>/models/model_registry.json`, `--skip_train` 시 `<model_dir>/model_registry.json` | KPI × h 모델 선택표(`scripts/backtest_models.py --registry_json`의 출력). 없으면 멈춥니다. 커밋된 선택표는 `outputs/backtest/model_registry.json` |
| `--model_dir` | `<out_dir>/models` | `--skip_train`에서 모델을 읽을 폴더. 학습한 모델은 항상 `<out_dir>/models/{eval,asof,prod}`에 저장합니다 |
| `--skip_train` | 꺼짐 | 학습하지 않고 저장된 모델을 읽습니다. 모델 파일이 없거나, 선택표와 학습 대상 모드가 다르거나, 피처 버전이 다르거나, 모델 피처 열이 패널에 없으면 멈춥니다 |
| `--train_end` | `--test_start` 직전 달 | 평가용 모델(`models/eval`)의 마지막 학습 원점월(YYYYMM). `--test_start` 이후면 멈춥니다. 운영용 모델(`models/prod`)은 라벨이 있는 모든 행으로 학습합니다 |
| `--test_start`, `--test_end` | `202401`, `202412` | 홀드아웃 지표(`forecast_metrics.csv`)의 원점월 범위(YYYYMM) |
| `--topn_watchlist` | `50` | 워치리스트 건수 |
| `--external_dir` / `--use_external` | 없음 | 외부 지표 폴더. `--external_dir`를 주면 외부 지표를 씁니다. `--use_external`만 주면 기본 위치에서 폴더를 찾습니다 |
| `--strict` | 꺼짐 | 실패해도 넘어가는 단계(대시보드, PDF, FX)가 실패하면 오류로 멈춥니다 |
| `--overwrite_panel` | 꺼짐 | 패널 모드에서 입력 패널과 같은 경로에 다시 계산한 패널을 씁니다 |

단계는 패널(원본 집계 또는 저장 패널) → KPI·피처(v2) → 선택표에 따른 모델 세 벌 학습·로드(평가용·경보용·운영용) → 다음 1~3개월 예측 → 대상 월 표본 외 예측으로 경보·워치리스트 → 예측 근거 → 추천 → FX 레짐·점수 → 대시보드·PDF 순입니다. 단계 함수와 단계 사이 데이터 계약은 [docs/PIPELINE.md](docs/PIPELINE.md)에 있습니다.

실행마다 `<out_dir>/run_manifest.json`에 실행 id, 인자, 입력 파일 해시, 패널 버전, 모델 종류(KPI × h), 이번 실행이 만든 파일, 실패한 단계, 이번 실행이 만들지 않았는데 남아 있는 이전 산출물(`stale_outputs`), 라이브러리 버전, git 커밋을 기록합니다.

## 평가와 백테스트

모두 커밋된 패널만으로 돕니다. 지표 정의와 평가 행은 [docs/PIPELINE.md](docs/PIPELINE.md)의 '평가와 백테스트'에 있습니다. 커밋한 결과 요약과 실제로 쓴 명령은 [outputs/backtest/README.md](outputs/backtest/README.md)에 있습니다.

```bash
# 모델 선택: 학습 종료 2023-09·2023-12·2024-03·2024-06, 각 직후 원점 3개월. KPI 6 × h 3 × 후보 5
python scripts/backtest_models.py --out_dir <폴더> --registry_json <폴더>/model_registry.json --n_jobs 2 --save_predictions
# 경보: 경보 월 2024-02~2024-09, 지속·전향 라벨, 전월 대비 기준과 비교
python scripts/backtest_alerts.py --out_dir <폴더> --predictions <폴더>/backtest_predictions.parquet
# 추천: 기준월 2024-01~2024-11, 다음 달 실측 방향으로 채점
python scripts/backtest_reco.py --out_dir <폴더> --n_random 200 --predictions <예측 표 parquet ...>
# 저장된 평가용 모델과 기준선 재평가 → <out_csv>
python scripts/evaluate_models.py --panel_path <출력 폴더>/segment_panel.parquet --model_dir <출력 폴더>/models \
  --out_csv <폴더>/model_evaluation.csv
# 드리프트(PSI): 마지막 달과 직전 6개월 비교 → <폴더>(기본 outputs/monitoring/)
python scripts/monitoring_report.py --out_dir <폴더>
```

| 스크립트 | 주요 옵션(기본값) | 출력 |
|----------|-------------------|------|
| `backtest_models.py` | `--train_ends`(202309,202312,202403,202406), `--window`(3), `--horizons`(1,2,3), `--kpis`, `--candidates`(5개), `--metric`(wape), `--save_predictions`, `--registry_json`(주지 않으면 선택표를 쓰지 않음), `--n_jobs`, `--n_estimators` | `backtest_windows.csv`, `backtest_pooled.csv`, `backtest_selection.csv`, `backtest_fits.csv`, `backtest_config.json`, `backtest_summary.json`, `model_selection.csv`, `rolling_metrics.csv`, 선택 시 `backtest_predictions.parquet`·`model_registry.json` |
| `backtest_alerts.py` | `--start`(2024-02), `--end`(2024-09), `--candidates`(persistence), `--predictions`, `--move`(0.2), `--label_horizon`(3), `--top_n`(50) | `alert_backtest_summary.json`, `alert_backtest.md`, `alert_backtest_monthly.csv` |
| `backtest_reco.py` | `--start`(2024-01), `--end`(2024-11), `--baselines`(persistence,momentum_lag), `--predictions`, `--models`, `--n_random`(20), `--seed`(0) | `reco_backtest_summary.json`, `reco_backtest_monthly.csv`, `reco_backtest_topk.csv`, `reco_backtest_paths.csv`, `reco_backtest.md` |
| `evaluate_models.py` | `--panel_path`, `--model_dir`(`outputs/models`), `--out_csv`(`outputs/model_evaluation.csv`), `--test_start`·`--test_end`(202401·202412) | KPI × h 지표 표. `<model_dir>/eval`이 있으면 그 폴더의 모델과 선택표의 기준선 칸을, 없으면 `<model_dir>/*.pkl`을 평가합니다. 모델과 패널의 피처 버전이 다르면 멈춥니다 |
| `monitoring_report.py` | `--reference_months`(6), `--current_month`, `--bins`(10), `--exclude`(segment_age) | `monitoring_summary.json`, `psi_report.csv` |

- `backtest_models.py`, `backtest_alerts.py`, `backtest_reco.py`의 기본 출력 폴더는 각각 `outputs/backtest`, `outputs/alert_backtest`, `outputs/reco_backtest`입니다. `outputs/backtest`는 커밋된 요약 폴더라서 `--out_dir`를 꼭 줍니다.
- `evaluate_models.py`를 인자 없이 실행하면 커밋된 v1 모델(`outputs/models/*.pkl`)을 커밋 패널로 평가합니다. 결과는 `outputs/backtest/v1_model_evaluation.csv`와 같습니다.
- 지속성·계절 나이브 기준선의 커밋 패널 값은 `tests/test_eval_committed_panel.py`(느린 테스트)가 고정합니다.

## 그 밖의 스크립트와 실험

| 위치 | 내용 |
|------|------|
| `scripts/auto_retrain.py` | 원본으로 `run_mvp.py` → `evaluate_models.py` → `monitoring_report.py`를 차례로 실행합니다. 출력은 `outputs/`입니다. 사용법은 [docs/OPS_GUIDE.md](docs/OPS_GUIDE.md) |
| `experiments/` | 딥러닝(LSTM·Transformer·TFT)과 앙상블 실험입니다. 운영 파이프라인에서 쓰지 않고 수치를 보고하지 않습니다. 이유는 [experiments/README.md](experiments/README.md) |

## 산출물

`*.csv`는 루트 `.gitignore`에 걸려 커밋되지 않습니다(`outputs/backtest/*.csv`만 예외). 저장소에 들어 있는 산출물은 아래와 같습니다.

| 경로 | 만든 코드 | 내용 |
|------|-----------|------|
| `outputs/segment_panel.parquet` | 제출 당시 `run_mvp.py` | 세그먼트-월 패널(v1 피처) |
| `outputs/models/lgbm_{KPI}_h{1,2,3}.pkl` | 제출 당시 `run_mvp.py` | LightGBM 18개(v1 피처). 현재 코드의 `--skip_train`으로는 쓸 수 없습니다. 선택표와 `eval`·`asof`·`prod` 폴더 구조가 없어 먼저 멈추고, 구조를 맞춰도 피처 버전(v1)이 달라 멈춥니다. `evaluate_models.py`로는 평가할 수 있습니다 |
| `outputs/dashboard/00~03, 05` | 제출 당시 `run_mvp.py` | 경영 요약, 전체 현황, 성장 예측, 리스크 워치리스트, FX 레이더 |
| `outputs/dashboard/06_performance_summary.html` | 제출 당시 `imradar.pipelines.performance_dashboard` | 모델 성과 종합 |
| `outputs/dashboard/04_actions.html`, `index.html` | 생성 코드 없음 | 액션 목록, 대시보드 목차 |
| `outputs/monthly_onepager_202412.pdf` | 제출 당시 `run_mvp.py` | 월간 1페이지 리포트 |
| `outputs/monitoring/monitoring_summary.json` | 제출 당시 `monitoring_report.py` | PSI 요약 |
| `outputs/backtest/` | 2026-12 백테스트·전체 실행 | 모델 선택표, 선택·경보·추천 백테스트 요약, 홀드아웃 지표, 제출 당시 모델 재평가, 2024-12 실행 요약 |

대시보드·PDF·모델·패널은 결함을 고치기 전 산출물이라 화면의 수치와 표시가 루트 README와 다릅니다. 틀린 표시는 [docs/ERRATA.md](docs/ERRATA.md) 6절에 있습니다.

`run_mvp.py`가 `<out_dir>`에 쓰는 파일:

| 파일 | 내용 |
|------|------|
| `segment_panel.parquet`, `segment_panel.meta.json` | v2 피처 패널과 메타(피처 버전, 기간, 실행 id) |
| `models/{eval,asof,prod}/lgbm_{KPI}_h{h}.pkl`, `models/model_registry.json` | 학습 모델로 선택된 칸의 모델 세 벌과 선택표 사본. 기준선 칸은 pkl이 없습니다 |
| `forecast_metrics.csv` | 평가용 모델과 기준선의 홀드아웃 지표(학습 모드만) |
| `forecasts/segment_forecasts_next.csv` | 다음 1~3개월 예측. 긴 형식(`segment_id`, `base_month`, `target_month`, `horizon`, `kpi`, `pred`, `model_type`), 기준월 관측 세그먼트만 |
| `watchlist_alerts.csv`, `watchlist_drivers.csv` | 워치리스트와 예측 근거 |
| `actions_enhanced.csv`, `actions_top.csv` | 세그먼트별 액션 전체와 전역 상위 200건 |
| `fx_segment_scores.csv` | 세그먼트 FX 기회·리스크 점수와 등급 |
| `dashboard/00~03, 05`, `monthly_onepager_YYYYMM.pdf` | 대시보드와 월간 PDF |
| `run_manifest.json` | 실행 기록 |

## 모듈 구성

```
src/imradar/
├── config.py               # RadarConfig: 열, 세그먼트 키, KPI 정의, 하이퍼파라미터, 경보·추천·FX 설정
├── utils.py                # 날짜 변환, log1p 변환, 구간 문자열 파싱
├── data/
│   ├── io.py               # 인코딩을 바꿔 가며 CSV 읽기
│   ├── preprocess.py       # 세그먼트-월 집계, 전체 격자 패널
│   ├── panel_store.py      # 저장 패널에서 기초 열 읽기(load_base_panel), 패널·메타 저장
│   └── external.py         # 거시 지표 로더, 패널 병합, 거시 lag 피처
├── features/
│   ├── kpi.py              # KPI·파생 지표, 학습 대상 열(TARGET_COLS)과 역변환, 금액 표기
│   ├── lags.py             # 세그먼트 안 lag·rolling·차분 피처
│   ├── eligibility.py      # 관측 여부·활동 상태(고객 0명 행 구분)
│   ├── selection.py        # 모델 피처에서 빼는 열
│   └── version.py          # FEATURE_VERSION(v2)과 모델-패널 버전 검사
├── models/
│   ├── forecast_lgbm.py    # ForecastModel, 학습 대상 모드 3종, 시간 기준 트리 수 선택
│   ├── selection.py        # 후보 정의, 모델 선택표 읽기·쓰기
│   ├── residual_alerts.py  # 경보 점수(대칭 log 비율, 금액 하한, 심각도, EMPTY)
│   └── fx_regime.py        # 환율 국면, FX 기회·리스크 점수
├── eval/
│   ├── metrics.py          # 평가 지표(WAPE, 합계비, skill, 세그먼트 상대오차, 보조 SMAPE)
│   ├── frames.py           # KPI × h 평가 행(t+h 라벨, 지속성·계절 나이브 값)
│   ├── baselines.py        # 지속성, 계절 나이브 예측기
│   ├── backtest.py         # 롤링 원점 백테스트, 원점월별 예측 표, 후보 선택
│   ├── alert_backtest.py   # 경보 백테스트(사후 라벨, 전월 대비 기준 비교)
│   └── reco_backtest.py    # 추천 사후 검증(유형별 적중률, 방어 목록 포착률)
├── explain/lgbm_contrib.py # 피처 기여도와 예측 근거 문장
├── recommend/
│   └── enhanced_rules.py   # 추천 규칙 엔진(트리거, 점수, 사유 문구)
├── pipelines/              # run_mvp 단계 함수(mvp, build_panel, forecasting, alerting, actions, fx, render,
│                           # manifest)와 HTML 대시보드(dashboard, executive_summary, performance_dashboard), PDF
└── ops/monitoring.py       # PSI 드리프트
```

## 개발

- 커밋 전에 `pytest`와 `ruff check src scripts tests`를 실행합니다. `pytest`는 느린 테스트(커밋 패널, 전체 파이프라인)까지 284개를 돌립니다. 빼려면 `pytest -m "not slow"`.
- `tests/test_pipeline_run.py`(느린 테스트)는 합성 원천으로 원천 모드와 패널 모드를 끝까지 실행합니다. `run_mvp.py`를 고쳤다면 이 테스트와 커밋 패널 실행으로 전후 산출물을 비교합니다.
- 저장 모델은 `imradar.models.forecast_lgbm.ForecastModel`을 pickle로 저장한 것입니다. 클래스 이름이나 모듈 경로를 바꾸거나 필드를 지우면 저장된 모델을 불러올 수 없습니다. 기본값이 있는 필드를 더하는 것은 호환됩니다(옛 pkl은 기본값으로 읽힘).
- 같은 열 이름으로 값이 바뀌는 피처 수정을 하면 `src/imradar/features/version.py`의 `FEATURE_VERSION`을 올립니다. 그러면 이전 버전으로 학습한 모델은 `run_mvp.py --skip_train`과 `evaluate_models.py`에서 멈춥니다.
- 학습 대상 열과 역변환은 `src/imradar/features/kpi.py`의 `TARGET_COLS`, `inverse_target_transform`만 고칩니다.
- 원본 데이터와 파생 CSV는 커밋하지 않습니다. 커밋할 결과 요약은 `outputs/backtest/`에 둡니다.
- `code/.gitignore`는 `outputs/segment_panel.parquet`와 `outputs/models/`를 무시 대상으로 적고 있지만 두 경로의 기존 파일은 이미 커밋되어 계속 추적됩니다. 새로 학습한 모델이나 `outputs/models/model_registry.json`을 커밋하려면 `git add -f`가 필요합니다.

## 문서

| 문서 | 내용 |
|------|------|
| [docs/PIPELINE.md](docs/PIPELINE.md) | `run_mvp.py` 단계 함수와 데이터 계약, 평가·백테스트, 실행 기록, 피처 버전 |
| [docs/MODEL_SUMMARY.md](docs/MODEL_SUMMARY.md) | 예측 대상, 후보, 선택 규칙과 결과, 학습 절차, 피처 |
| [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) | 문제 정의, KPI, 엔진 구성, 2024-12 산출물 요약 |
| [docs/OPS_GUIDE.md](docs/OPS_GUIDE.md) | `auto_retrain.py`, `monitoring_report.py` 실행 |
| [docs/ERRATA.md](docs/ERRATA.md) | 발표 자료·이전 문서의 틀렸거나 근거 없는 주장과 바른 값, 커밋된 v1 화면의 틀린 표시 |
| [docs/archive/](docs/archive/) | 발표 당시 자료(`PRESENTATION_GUIDE.md`, `PRESENTATION_OUTLINE.md`, `DEMO_GUIDE.md`). 수치 일부가 틀렸습니다 |
| `docs/월간_1페이지_리포트_템플릿_v3(1page).docx`, `.pdf` | 월간 운영 리포트 양식 |
