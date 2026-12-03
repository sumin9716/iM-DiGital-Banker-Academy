# 운영 가이드(자동화)

명령은 `code/` 폴더에서 실행합니다.

## 1. 원본으로 전체 재학습·평가·드리프트 점검

`scripts/auto_retrain.py`는 아래 세 단계를 차례로 실행합니다. 출력 폴더는 `outputs/`입니다.

1. `run_mvp.py --raw_csv <원본> --external_dir <폴더> [--use_external]`: 패널, 모델 세 벌, 예측, 경보, 추천, FX, 대시보드, PDF
2. `evaluate_models.py --panel_path outputs/segment_panel.parquet --model_dir outputs/models --out_csv outputs/model_evaluation.csv`: 평가용 모델과 기준선의 홀드아웃 지표
3. `monitoring_report.py`: 마지막 달과 직전 6개월의 PSI 비교 → `outputs/monitoring/`

```bash
# 학습 모드는 모델 선택표가 필요합니다. auto_retrain.py는 --model_selection을 넘기지 않으므로
# 운영 위치(outputs/models/model_registry.json)에 먼저 둡니다
cp outputs/backtest/model_registry.json outputs/models/model_registry.json

python scripts/auto_retrain.py \
  --raw_csv <iMbank_data.csv.csv 경로> \
  --external_dir <외부 데이터 폴더> \
  --use_external \
  --omp_threads 2
```

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--raw_csv` | 필수 | 은행 원본 CSV |
| `--external_dir` | 필수 | 외부 지표 폴더 |
| `--use_external` | 꺼짐 | `run_mvp.py`에 그대로 넘깁니다. `--external_dir`(필수)를 주면 이 옵션 없이도 외부 지표를 병합하므로 실제 효과는 없습니다 |
| `--omp_threads` | 1 | 하위 스크립트의 `OMP_NUM_THREADS`(LightGBM 스레드 수) |

주의할 점:

- `outputs/`에 쓰므로 커밋된 패널·대시보드·PDF를 덮어씁니다.
- 커밋된 선택표는 커밋 패널(2022-01~2024-12)로 고른 것입니다. 기간이나 원본이 바뀌면 `scripts/backtest_models.py --panel_path outputs/segment_panel.parquet --out_dir <폴더> --registry_json outputs/models/model_registry.json`으로 선택표를 다시 만듭니다(`--out_dir`를 빼면 커밋된 `outputs/backtest/` 요약을 덮어씀).
- `outputs/models/`는 `code/.gitignore` 대상이라 새로 만든 모델과 선택표는 커밋되지 않습니다.

## 2. 드리프트 점검만

```bash
python scripts/monitoring_report.py --out_dir <폴더>
```

기준 기간 분위수로 정한 공통 구간 경계로 PSI(분포 안정성 지수)를 계산합니다. 월마다 모든 세그먼트에 같은 값인 열은 PSI를 계산하지 않고 `month_constant`로 표시하며, 달마다 구조적으로 늘어나는 `segment_age`는 뺍니다(`--exclude`). 결과는 `psi_report.csv`와 `monitoring_summary.json`입니다.
