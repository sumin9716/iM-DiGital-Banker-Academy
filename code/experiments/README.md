# 미검증 실험

이 폴더의 코드는 운영 파이프라인(`scripts/run_mvp.py`)에서 쓰지 않는다. 결과 수치를 보고서·화면에 쓰지 않는다.

- 테스트셋으로 조기종료와 모델 선택을 했다.
- '순유입 TFT R² 99%'는 원 단위 순유입을 표준화한 값의 R²다. 같은 테스트 정의에서 전월 값을 그대로 쓰는 예측의 R²가 0.9925다.
- 가중치(.pt)와 결과 CSV가 저장소에 없어 결과를 재현할 수 없다.

| 파일 | 내용 | 추가 의존성 |
|------|------|-------------|
| `deep_learning_models.py` | LSTM·Transformer·TFT 순유입 등 예측 | torch |
| `transformer_tuning.py` | 데이터 증강, Transformer 하이퍼파라미터 탐색 | torch, optuna |
| `advanced_model_improvements.py` | 순유입 2단계 모델, 스태킹 앙상블 | xgboost, catboost, optuna |
| `forecast_transformer.py` | pytorch-forecasting TFT 래퍼(이전 `imradar.models.forecast_transformer`) | torch, pytorch-forecasting, lightning |

스크립트는 `code/src`를 import 경로에 넣으므로 `python experiments/<파일>.py`로 실행한다. 출력은 `outputs/deep_learning/`, `outputs/transformer_tuning/`, `outputs/advanced_models/`에 쓰며 커밋하지 않는다.
