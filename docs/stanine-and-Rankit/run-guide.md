# FMA 스테나인 등급 모델 실행 가이드

저장소 루트에서 실행한다. GUI와 단일 음원 CLI는 저장소에 포함된 [대표 모델 `s42-audio`](../../models/fma/stanine-s42-audio/)를 기본으로 사용한다. 검증에서 선택한 CNN·FT 결합 모델의 가중치, 전처리 통계, 등급 경계와 SHAP 배경 표본이 함께 들어 있어 새로 복제한 환경에서도 아래 명령으로 음원을 분석할 수 있다.

## 음원 한 곡을 GUI로 분석

```powershell
uv sync --locked --python 3.11 --extra fma --extra gui
uv run streamlit run apps/fma_stanine_gui.py --server.address 127.0.0.1
```

터미널에 표시된 주소를 열고 화면 상단의 **예측 모델**을 선택한다. 기본 선택인 **인기 등급**(`s42-audio`)은 1~9등급과 등급별 확률을, **누적 재생 수**([fusion-s42](../../models/fma/fusion-s42/))는 예상 재생 횟수와 보정된 예측 범위를 보여준다. MP3·WAV·FLAC 한 곡을 올린 뒤에도 모델을 바꿀 수 있다. 같은 음원과 구간을 사용하며, 예측 결과와 설명은 선택한 모델을 따른다.

분석 설정에서 장르와 분석할 30초의 시작 위치를 지정할 수 있다. 장르를 모르는 경우 `모름`으로 둔다. 기본 추론 장치는 CPU다.

- **예상 등급과 재생 수 구간** — 9등급이 가장 높다. 예를 들어 8등급의 4,695~9,271회는 FMA에서 그 등급을 정의하는 누적 재생 수 구간이다. 등급별 확률은 결과 카드 아래에서 펼친다.
- **판단 근거** — Grad-CAM에서 모델이 주목한 구간을 들을 수 있다. Integrated Gradients는 무음 기준에서의 음원 기여를, 그룹 SHAP은 음향 통계·장르와 해당하는 경우 유사곡 통계의 기여를 보여준다. 설명 대상은 같은 결합 모델의 기대 등급이다. 화면에서 계산한 결과를 ZIP으로 내려받을 수 있다.
- **유사곡 모델** — 같은 장르의 학습곡에서 최대 50곡을 사용한다. 장르 미상은 전체 학습 장르를 사용한다. 참조 카탈로그의 기존 음원은 곡과 아티스트를 식별해 제외한다. 외부 음원의 아티스트를 알면 FMA 아티스트 ID를 입력해 그 아티스트의 참조곡도 제외할 수 있다.

다른 모델을 분석에 쓰려면 위 GUI 명령 뒤에 `-- --bundle "번들 폴더 경로"`를 붙인다. 대표 모델을 Git으로 공유할 때는 `models/fma/stanine-s42-audio/` 폴더 전체를 포함한다.

## 학습과 평가 재현

공식 FMA Medium의 `data/processed/fma-medium-v1`과 같은 분할로 학습한 seed 42·2026·3407의 이전 CNN·FT run, `runs/fma-full-v1/selected/fusion.json`을 준비한다. 기존 MAPE 기준선까지 포함한 최종 평가에는 `runs/fma-similar-tracks/s{seed}-audio/predictions-*.csv`도 필요하다. [FMA 데이터와 인코더 준비](../next-version/fma-full-model-protocol.md) · [MAPE 기준선 재현](../improve-performance/run-guide.md#유사곡-절사평균-기준-잔차-회귀)

전체 학습, 대표 조건 선택, 테스트, 결과표 생성과 번들 내보내기를 한 번에 실행할 수 있다. 중단 후 같은 명령을 사용한다. 이미 여섯 조건이 모두 완료됐으면 `--after-training`으로 후속 단계부터 시작할 수 있다.

```powershell
uv run python scripts/fma_stanine_study.py --device cuda
```

각 단계를 개별 실행하는 명령은 아래와 같다.

**1. 두 조건 학습.** 아래 명령은 같은 seed에서 음원 모델(A), 유사곡을 추가한 모델(B) 순으로 진행한다. CNN·FT는 첫 epoch부터 함께 학습한다. 기존 압축 Mel을 약 7.5GB의 연속 캐시로 한 번 변환한다. 학습 설정은 [training.toml](../../configs/stanine-rankit/training.toml)에 있다.

```powershell
uv run python scripts/fma_stanine_train.py --device cuda
```

`runs/fma-stanine-rankit/checkpoints/`에 epoch마다 마지막 상태, 최적 가중치, 옵티마이저와 난수 상태가 저장된다. 중단 후에는 같은 명령을 다시 실행한다. 완료된 조건은 건너뛰고 진행 중이던 조건은 마지막으로 저장된 epoch에서 이어 간다. 한 조건만 실행할 때는 `--seeds 42 --variants audio`를 추가한다. 결과 폴더 `s42-audio`와 `s42-neighbors` 등에는 최적 가중치, 학습 이력과 검증 예측이 저장된다.

**2. 검증 결과로 조건 선택 후 테스트 평가.** 아래 순서로 실행한다. 대표 조건은 세 seed 평균 검증 등급 MAE, 동률이면 macro-F1, 다시 동률이면 A로 결정한다. 대표 seed는 42다. 테스트 순위 상위 10%와 실제 9등급 적중은 별도로 집계한다.

```powershell
uv run python scripts/fma_stanine_evaluate.py select
uv run python scripts/fma_stanine_train.py --test-only --device cuda
uv run python scripts/fma_stanine_evaluate.py test --report runs/fma-stanine-rankit/results.md
```

`selection.json`은 선택한 조건과 가중치를, `evaluation.json`은 검증·테스트의 seed별 지표, 혼동행렬, 예측 등급 분포를 담는다. `--report`는 결과를 읽기 쉬운 Markdown 표로도 저장한다.

**3. 추론 번들 생성.** 첫 명령은 재학습 실험에서 선택된 모델을 `runs/fma-stanine-rankit/bundle/`에 내보낸다. 두 번째 명령은 방금 내보낸 번들로 FMA 음원 한 곡을 CPU에서 분석한다.

```powershell
uv run python scripts/fma_stanine_export.py
uv run python scripts/fma_stanine_predict.py data/raw/fma/fma_medium/000/000181.mp3 --bundle runs/fma-stanine-rankit/bundle --genre Rock --segment-start 0
```

특정 완료 조건을 별도로 써 보려면 내보내기 명령에 `--run runs/fma-stanine-rankit/s42-audio --output runs/fma-stanine-rankit/bundle-s42-audio`를 추가한다. 단일 음원 명령에는 `--bundle`로 그 경로를 전달한다. 설명까지 파일로 저장하려면 `--methods gradcam ig group-shap --output runs/fma-stanine-rankit/track-181`처럼 새 출력 폴더를 지정한다.
