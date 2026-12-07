# FMA 오디오·XAI 버전 실행 가이드

상태: **첫 구현·전체 원본 QA·1,000곡 pilot 완료, 실제 FMA 전체 학습 실험은 미완료**. 아래 명령은 구현되어 있다. 생성 음원으로 학습·추론·세 설명을 검증했고 실제 음원으로 QA·특성 추출·CPU/GPU 학습 비용을 측정했다. pilot을 최종 인기도 성능으로 해석하지 않는다. [구현 현황과 제한](implementation-status.md) · [QA·pilot 실측 결과](fma-qa-pilot-results.md) · [FMA 구현 계획](fma-audio-xai-implementation-plan.md) · [기존 PoC](../PoC/run-guide.md)

## 1. 환경과 원본 데이터

저장소 루트에서 Python 3.11과 `uv`를 사용한다. [pyproject.toml](../../pyproject.toml)에 `fma`, `gui` extras를 추가하고 검증한 의존성을 [uv.lock](../../uv.lock)에 기록했다. `fma`에는 PyTorch, librosa, scipy, LightGBM, SHAP, Captum, pyarrow, matplotlib 등을, `gui`에는 Streamlit·Plotly를 포함한다.

현재 lock은 **PyTorch 2.14.1**을 고정하며 Windows/Linux에서는 공식 **CUDA 13.0 (`cu130`) 배포본**, 나머지 플랫폼에서는 CPU 인덱스를 사용한다. Windows·Python 3.11.18·NVIDIA 드라이버 610.88·RTX 4060 Ti 16 GB에서 GPU 연산·역전파·결합 모델 추론과 설명을 확인했다. 환경별 인덱스 지정은 [uv의 PyTorch 통합 안내](https://docs.astral.sh/uv/guides/integration/pytorch/)를 따른다. CUDA 배포본에서도 `--device cpu`를 사용할 수 있다.

디코더는 soundfile/libsndfile이며 현재 MP3·WAV·FLAC 검증 환경에서 FFmpeg 설치는 필요하지 않았다. 원본은 [FMA 공식 배포 안내](https://github.com/mdeff/fma)에 따라 받아 checksum을 검사한다.

```text
data/raw/fma/
  fma_metadata/{tracks,genres,features}.csv
  fma_medium/000/000002.mp3
  ...
```

아래 명령은 PowerShell에서도 한 줄씩 실행할 수 있다.

```powershell
uv sync --locked --python 3.11 --extra fma --extra gui
uv run python -m music_popularity fma --help
```

Windows에서 `uv`가 없으면 작업 폴더에 도구용 환경을 만든다. 이번 구현 검증에도 아래 방식을 사용했다. `.tools/`와 `.venv/`는 Git에서 제외된다.

```powershell
python -m venv .tools
.\.tools\Scripts\python -m pip install uv
.\.tools\Scripts\uv python install 3.11
.\.tools\Scripts\uv sync --locked --python 3.11 --extra fma --extra gui
```

이 경우 예시의 `uv` 대신 `.\.tools\Scripts\uv`를 쓰거나 설치된 `.\.venv\Scripts\python`으로 모듈을 실행한다. Windows 콘솔에서 한글이 깨지면 `python -X utf8 -m ...`을 사용한다.

### GPU 확인과 사용

```powershell
.\.venv\Scripts\python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

현재 검증 환경의 출력은 `2.14.1+cu130`, `13.0`, `True`, `NVIDIA GeForce RTX 4060 Ti`다. CLI의 기본 장치는 CPU이므로 FT/CNN/결합 모델의 학습·평가·추론·설명 명령에 **`--device cuda`를 명시**한다. GUI에서는 왼쪽의 **계산 장치 → cuda**를 선택한다. RF·LightGBM은 현재 구현에서 CPU를 사용한다.

데이터 준비가 끝난 뒤 GPU 학습하는 예:

```powershell
.\.venv\Scripts\python -m music_popularity fma train --dataset fma-medium-v1 --config configs/fma/models/cnn.toml --seed 42 --device cuda --run fma-cnn-cuda-s42
```

`uv sync --locked --extra fma --extra gui`를 다시 실행해도 같은 CUDA 빌드가 유지되는 것을 확인했다. GPU 검증은 행렬 역전파, 기본 결합 모델의 `[1,1,128,1292]` 입력 학습 1 step, 합성 데이터 checkpoint의 CUDA 재로딩·그룹 Shapley·Grad-CAM·IG에 대해 수행했다. 실제 FMA 전체 학습 성능을 검증한 것은 아니다.

### 원본 없이 GUI 동작 확인하기

```powershell
uv run python -m music_popularity fma demo
uv run streamlit run apps/fma_gui.py --server.address 127.0.0.1 -- --config configs/fma/gui.toml
```

`demo`는 **생성한 30초 음원 12개와 임의 타깃**으로 준비·특성 추출·RF 학습·bundle export를 수행한다. 실제 음악 인기도를 검증한 데이터가 아니며 GUI에도 합성 데이터임을 표시한다. 기본 결과는 `data/processed/fma-demo-v1/`, `runs/fma-demo-rf/bundle/`이다. 기존 결과를 덮어쓰지 않으므로 반복 생성할 때는 새 `--dataset`·`--run`을 지정한다. GUI 기본 설정은 해당 demo 경로를 등록하며 없는 bundle은 표시하지 않는다.

### 공식 데이터 다운로드

```powershell
uv run python -m music_popularity fma download --destination data/raw/fma --archives metadata medium
uv run python -m music_popularity fma download-status --destination data/raw/fma
```

약 342 MiB 메타데이터와 약 22 GiB Medium 압축 파일을 받아 공식 SHA-1을 검증하고 SHA-256·URL·크기를 기록한 뒤 해제한다. 압축·해제·특성 캐시까지 보관하므로 계획상 디스크 여유 80–100 GB를 권장한다.

중단 후 같은 `download` 명령을 실행하면 검증 가능한 `.part`를 이어받는다. 이미 다운로드가 실행 중일 때는 중복 실행하지 않고 `download-status`로 파일 상태를 확인한다. 이 상태 명령은 네트워크 프로세스의 생존 여부까지 확인하지는 않는다. `.download.json`과 `.part`를 함께 유지한다. 완료 기록은 `data/raw/fma/fma_metadata.zip.complete.json`, `fma_medium.zip.complete.json`이다. 파일이 존재한다는 사실만으로 다운로드 완료를 의미하지 않는다. 기존 파일이 다른 내용이면 덮어쓰지 않고 중단한다.

## 2. 데이터 준비와 특성 추출

[데이터 설정](../../configs/fma/data.toml)에는 원본 경로와 공식 split·QA 기준을, [특성 설정](../../configs/fma/features.toml)에는 오디오·Mel·T148 규약을 둔다. 첫 단계에서 CSV 실제 3단 헤더의 518열을 확인한다. 현재 버전의 해상도는 22,050 Hz·30초·128 Mel로 고정이며 다른 해상도는 거부한다.

```powershell
uv run python -m music_popularity fma prepare --config configs/fma/data.toml --dataset fma-medium-v1
uv run python -m music_popularity fma extract --dataset fma-medium-v1 --config configs/fma/features.toml
```

`prepare`는 메타데이터·디코딩·중복·아티스트/앨범의 split 교차 QA를 거쳐 공통 manifest를 만든다. 새 데이터셋 ID를 요구하며 기존 manifest를 덮어쓰지 않는다. `extract`는 같은 PCM에서 T148·Mel을 추출하고 train 통계만 fit한다. 중단된 추출은 설정·코드·원본 hash가 같은 작업 캐시를 재사용하고, `features-complete.json`이 없는 결과를 학습하지 않는다. 추출 실패로 cohort를 바꾸어야 하면 새 dataset ID로 prepare부터 재확정한다.

```text
data/processed/fma-medium-v1/
  manifest.parquet, exclusions.csv, qa.json, provenance.json
  acoustic.parquet, feature_schema.json, genre_vocab.json
  preprocess.json, stats.npz, mel-cache/
  features-complete.json
```

공통 설정 hash·ID·split·finite·shape 검사를 통과해야 학습을 허용한다. 전체 추출 전 데이터 설정을 복사해 `max_tracks`를 제한한 pilot을 새 dataset ID로 실행할 수 있다. QA에서 validation/test가 비어 있지 않은지 확인한다. 기본 `max_tracks=0`은 전체 대상이다.

### 전체 QA와 1,000곡 pilot 재현

이번 실험에서는 ID 앞부분을 자르는 `max_tracks` 방식 대신 **전체 QA 후 공식 split·장르를 유지한 표본 추출**을 사용한다. [실측 결과](fma-qa-pilot-results.md)에 데이터 분포와 시간·메모리, 검증 범위를 기록한다. 아래는 최초 실행 명령이며, 이미 존재하는 dataset/run/계측 출력에는 새 ID나 경로를 지정한다.

```powershell
.\.venv\Scripts\python -X utf8 -u scripts/fma_qa_pilot.py qa --dataset fma-medium-v1 --output runs/fma-pilot-measurements/full-qa.json
.\.venv\Scripts\python -X utf8 -u scripts/fma_qa_pilot.py select --parent fma-medium-v1 --dataset fma-medium-pilot1000-v1 --output runs/fma-pilot-measurements/selection.json
.\.venv\Scripts\python -X utf8 -u scripts/fma_qa_pilot.py extract --dataset fma-medium-pilot1000-v1 --workers 4 --output runs/fma-pilot-measurements/extraction.json
.\.venv\Scripts\python -X utf8 -u scripts/fma_verify_pilot.py --dataset fma-medium-pilot1000-v1 --output runs/fma-pilot-measurements/verification.json
```

QA는 [4-worker 설정](../../configs/fma/data-qa.toml)을 사용한다. pilot은 seed 42로 training 800 / validation 100 / test 100곡을 고르고, 각 split에서 장르마다 최소 한 곡을 확보한 뒤 잔여 수를 비례 배분한다. 전체 QA의 제외 결과를 상속하며 타깃값으로 표본을 선택하지 않는다. parent manifest hash·선정 정책·장르별 배분을 보관한다. `extract --workers`는 일반 CLI에서도 사용할 수 있고, worker 수 변경만으로 캐시를 무효화하지 않는다.

CPU/GPU 연산 비교는 같은 실제 training 입력, 같은 seed, 기본 모델 구조로 실행한다. 각 조합을 새 프로세스로 실행하며 1회 워밍업 후 3회 forward/backward/AdamW를 측정한다. 아래 명령은 순서대로 실행해 계측끼리 자원을 경쟁하지 않게 한다.

```powershell
.\.venv\Scripts\python -X utf8 -u scripts/fma_pilot_benchmark.py steps --dataset fma-medium-pilot1000-v1 --output runs/fma-pilot-profile-gpu --devices cuda --batch-sizes 1 4 8 16 --threads 6
.\.venv\Scripts\python -X utf8 -u scripts/fma_pilot_benchmark.py steps --dataset fma-medium-pilot1000-v1 --output runs/fma-pilot-profile-cpu --devices cpu --batch-sizes 1 --threads 6
.\.venv\Scripts\python -X utf8 -u scripts/fma_pilot_benchmark.py train --dataset fma-medium-pilot1000-v1 --config configs/fma/models/ft.toml --run fma-pilot-ft-cuda-s42 --device cuda --epochs 1 --threads 6 --output runs/fma-pilot-measurements/train-ft-cuda.json
.\.venv\Scripts\python -X utf8 -u scripts/fma_pilot_benchmark.py train --dataset fma-medium-pilot1000-v1 --config configs/fma/models/cnn.toml --run fma-pilot-cnn-cuda-s42 --device cuda --epochs 1 --threads 6 --output runs/fma-pilot-measurements/train-cnn-cuda.json
.\.venv\Scripts\python -X utf8 -u scripts/fma_pilot_benchmark.py train --dataset fma-medium-pilot1000-v1 --config configs/fma/models/fusion.toml --run fma-pilot-fusion-cuda-s42 --device cuda --epochs 2 --freeze-epochs 1 --init-ft-run fma-pilot-ft-cuda-s42 --init-cnn-run fma-pilot-cnn-cuda-s42 --threads 6 --output runs/fma-pilot-measurements/train-fusion-cuda.json
.\.venv\Scripts\python -X utf8 -u scripts/fma_pilot_benchmark.py train --dataset fma-medium-pilot1000-v1 --config configs/fma/models/ft.toml --run fma-pilot-ft-cpu-s42 --device cpu --epochs 1 --threads 6 --output runs/fma-pilot-measurements/train-ft-cpu.json
.\.venv\Scripts\python -X utf8 -u scripts/fma_pilot_benchmark.py train --dataset fma-medium-pilot1000-v1 --config configs/fma/models/cnn.toml --run fma-pilot-cnn-cpu-s42 --device cpu --epochs 1 --threads 6 --output runs/fma-pilot-measurements/train-cnn-cpu.json
```

`train` 계측은 데이터 로딩·validation·모델 및 smoke/background 저장까지 포함한다. 학습 wrapper의 `--epochs`·`--freeze-epochs`는 해당 pilot 실행에만 적용되며 원래 모델 TOML의 최종 학습 설정을 바꾸지 않는다. microbenchmark 결과를 전체 학습 시간이나 최종 성능으로 표시하지 않는다.

## 3. 학습·비교·평가

전체 코호트 `fma-medium-v1`의 본 실험은 아래 명령으로 이어서 실행한다. 같은 실험의 프로세스가 이미 실행 중이면 `runs/fma-full-v1/workflow-status.json`과 해당 단계의 `logs/` 파일을 확인한다.

```powershell
.\.venv\Scripts\python -X utf8 -u scripts/fma_full_experiment.py
```

실행기는 특성 추출, 모델 설정 선택, 3개 seed 학습, validation 설명, 최종 test와 설명 집계 순서로 진행한다. 새로 실행할 때 이미 완성한 단계와 후보·모델 산출물을 재사용한다. 모델 비교표와 설명 보고서를 생성한 뒤 구현 현황의 완료 항목을 정리한다. 계열별 탐색 예산과 대표곡 선정 방식은 [모델 실험 규약](fma-full-model-protocol.md), [설명 표본 설정](../../configs/fma/full-xai-policy.json), [T518 실험 기록](fma-t518-results.md)에서 확인할 수 있다.

각 명령은 새 run ID를 요구하며 완료된 실행을 덮어쓰지 않는다. 아래는 seed 42의 주요 모델 예시다. 평균·장르 평균은 `configs/fma/models/mean.toml`, `genre-mean.toml`로 학습한다. FT/CNN의 `include_genre=false` 설정으로 장르 제외 ablation을 실행할 수 있다. 최종 주 비교는 3 seeds로 반복한다.

```powershell
uv run python -m music_popularity fma train --dataset fma-medium-v1 --config configs/fma/models/rf.toml --seed 42 --run fma-rf-s42
uv run python -m music_popularity fma train --dataset fma-medium-v1 --config configs/fma/models/lightgbm.toml --seed 42 --run fma-lgbm-s42
uv run python -m music_popularity fma train --dataset fma-medium-v1 --config configs/fma/models/ft.toml --seed 42 --run fma-ft-s42
uv run python -m music_popularity fma train --dataset fma-medium-v1 --config configs/fma/models/cnn.toml --seed 42 --run fma-cnn-s42
uv run python -m music_popularity fma train --dataset fma-medium-v1 --config configs/fma/models/fusion.toml --init-ft-run fma-ft-s42 --init-cnn-run fma-cnn-s42 --seed 42 --run fma-fusion-s42
uv run python -m music_popularity fma evaluate --run fma-fusion-s42 --split validation
uv run python -m music_popularity fma blend --ft-run fma-ft-s42 --cnn-run fma-cnn-s42 --run fma-blend-s42
uv run python -m music_popularity fma evaluate --runs fma-ft-s42 fma-cnn-s42 fma-blend-s42 fma-fusion-s42 --split validation --output runs/comparison-validation
```

`train`은 validation으로 early stopping을 수행한다. 결합 모델은 구조·전처리·cohort가 호환되는 encoder를 동결해 head를 학습한 후 미세조정한다. `blend`는 validation에서 0.1 간격으로 예측 결합 가중치를 선택한다. 최종 설정·설명 표본 규칙을 고정한 뒤 `evaluate --split test`를 실행한다. `--runs`는 여러 run을 받아 모델·seed별 지표와 아티스트 paired bootstrap을 출력한다. 최종 seed 42/2026/3407의 run을 함께 제공하면 반복 변동을 집계한다.

결과는 run별 `metrics-<split>.json`, `metrics-by-genre-<split>.csv`, `predictions-<split>.csv`와 비교 폴더의 `comparisons.json`에 있다. 현재 제공한 모델은 T148 기반이며 공식 T518 보조 학습은 후속 작업이다.

최종 모델 선택은 validation에서 한다. test 평가와 설명 생성 후 모델을 조정하면 탐색적인 추가 실험으로 구분한다.

## 4. 설명과 검증

```powershell
uv run python -m music_popularity fma explain --run fma-lgbm-s42 --split validation --config configs/fma/xai.toml --methods tree-shap
uv run python -m music_popularity fma explain --run fma-fusion-s42 --split validation --config configs/fma/xai.toml --methods group-shap gradcam ig --validate
```

`xai.toml`에는 IG baseline/steps, 순열 수, 설명 표본 수 등을 둔다. train background는 학습 run에 저장된다. 현재 CLI 표본 선택은 고정 seed의 장르별 순환이며 최종 train 청취 구간별 표본 정책은 후속 작업이다. `--validate`는 오디오 설명의 가림 대조·모델 재초기화를 추가한다. IG 수렴·SHAP 수치 합은 이 옵션 없이도 검사한다. 최종 test 표본은 validation에서 절차를 확인한 뒤 고정한다.

설명의 raw 배열·그림·기준값·delta·실패 정보는 `runs/<run-id>/explanations-<split>/`에 저장한다. 반복 실행은 새 `--output`을 지정한다. 없는 bundle은 자동 export한다. 트리 SHAP의 전체·장르·특성군 중요도는 CSV로 집계하고, 곡마다 오디오를 고정하는 결합 모델의 그룹 Shapley는 별도의 곡별 표에 기록한다.

## 5. 모델 묶음 내보내기와 새 음원 CLI 추론

```powershell
uv run python -m music_popularity fma export --run fma-fusion-s42 --output runs/fma-fusion-s42/bundle
uv run python -m music_popularity fma validate-bundle --bundle runs/fma-fusion-s42/bundle --device cpu
uv run python -m music_popularity fma predict --bundle runs/fma-fusion-s42/bundle --audio data/local/example.wav --genre unknown --device cpu --output runs/inference/example-01
uv run python -m music_popularity fma predict --bundle runs/fma-fusion-s42/bundle --audio data/local/example.wav --genre unknown --segment-start 45 --methods group-shap gradcam ig --xai-config configs/fma/xai.toml --device cpu --output runs/inference/example-02
```

`data/local/example.wav`는 사용자가 배치할 예시 경로다. 29초 이상·10분 이하·100 MiB 이하의 음원을 허용한다. `--segment-start`를 생략하면 중앙 30초를 사용하고, 지정하면 해당 시점부터 최대 30초를 분석한다. 29–30초는 padding한다. `unknown`은 장르 미제공을 나타내는 예약값으로 학습한 UNK에 연결하며 자동 장르 분류가 아니다. 이미 bundle이 있으면 export를 반복하지 않고 validate부터 실행한다. C2 blend는 평가 전용으로 bundle export를 지원하지 않는다.

`--methods`를 생략하면 예측만 수행한다. 설명을 요청하면 모델별 지원 여부를 먼저 검사하고, 예측과 설명의 진행·성공·부분 실패를 별도로 저장한다. `validate-bundle`은 schema·hash·지원 설명 자원과 모델 smoke fixture를 확인한다. 원본 파형의 전체 전처리 일치는 별도의 실음원 검증으로 확인한다.

```text
runs/inference/<request-id>/
  request.json, prediction.json
  explanations/{manifest.json,arrays.npz,feature-contributions.csv}
  figures/, report.html, report.zip
```

실제 listens가 없는 새 음원에는 정답·오차를 기록하지 않는다. `prediction.json`의 출력 단위는 log-listens와 그 역변환값이며, 모델·입력·전처리 hash와 분석 구간을 포함한다.

## 6. 로컬 GUI 실행과 확인

저장소에 [FMA 대표 모델](../../models/fma/fusion-s42/model_card.md)이 포함되어 있다. FMA Medium 학습곡 18,002곡으로 학습한 seed 42 결합 모델이며, 가중치와 전처리·설명 자원을 합쳐 약 3.51 MB다. 새로 복제한 환경에서는 프로젝트 루트에서 다음 두 명령을 실행하면 개인 음원을 업로드해 예측과 설명을 확인할 수 있다. 평가곡 목록과 인기 순위 비교에는 로컬 FMA 데이터가 필요하다.

```powershell
uv sync --locked --python 3.11 --extra fma --extra gui
uv run streamlit run apps/fma_gui.py --server.address 127.0.0.1 -- --config configs/fma/gui.toml
```

프로젝트 루트에서 위 명령을 실행하고 터미널에 표시된 로컬 URL을 연다. GUI는 등록된 모델 번들을 불러와 바로 음원 분석을 시작한다. 다른 학습 모델을 사용하려면 [GUI 설정](../../configs/fma/gui.toml)의 `bundles`에 번들 폴더를 추가하고 왼쪽 **분석 모델 묶음**에서 선택한다.

1. 왼쪽에서 **평가곡 선택**으로 곡을 고르거나 **내 음원 업로드**에 MP3·WAV·FLAC 파일을 넣는다. 업로드한 곡은 기본적으로 중앙 30초를 분석한다. 장르나 시작 위치를 바꾸면 다시 예측한다.
2. 첫 카드에서 **예상 재생 수**를 확인한다. 모델과 같은 FMA 학습곡 기록이 있으면 예측값이 **상위 몇 %**에 해당하는지와 비교곡 중앙값을 표시한다. 평가곡에는 실제 재생 수도 함께 표시한다.
3. CNN·결합 모델에서는 **모델이 주목한 구간**을 확인한다. 시간 그래프가 강조한 1초를 앞뒤 1초와 함께 들을 수 있다.
4. SHAP·Integrated Gradients가 필요하면 **추가 설명 계산**을 열어 실행한다. **예측 근거 자세히 보기**에서 지도, 특성 기여도, 검증 기록을 확인하고 보고서를 내려받는다.

모델별 학습 시간·메모리는 [pilot 결과](fma-qa-pilot-results.md)에 기록했다. 업로드 추론과 각 설명의 cold/warm 지연시간은 후속 실제 모델 시연에서 측정한다. 설명 계산은 단계별 상태·취소·부분 결과를 제공하며 모델·구간 변경 시 이전 결과를 초기화한다. **취소·timeout은 처리 단계와 설명 방법 경계에서 반영**된다. 단일 native 디코딩/기울기 연산의 강제 중단과 자동 GPU→CPU 재시도는 미구현이다. 메모리 부족 시 설정을 줄이거나 CPU로 재실행한다.

## 7. 테스트와 검증 범위

테스트는 임시 디렉터리·생성 음원·작은 모델을 사용한다. 변경한 단계부터 선택한다. 다운로드 테스트는 로컬 HTTP 서버로 수행하여 FMA 원본 전체를 받지 않는다. 선택 의존성이 없는 기존 PoC 환경에서는 FMA 테스트를 수집하지 않으므로, 이 버전을 검증할 때는 반드시 `--extra fma --extra gui`로 환경을 준비한다.

```powershell
uv run pytest tests/fma/test_preprocessing.py
uv run pytest tests/fma/test_inference.py tests/fma/test_xai.py
uv run pytest tests/fma/test_gui.py
uv run pytest tests/fma/test_cli.py tests/fma/test_download.py
uv run pytest tests/test_poc.py
uv run pytest -q
```

bundle+새 음원의 독립 추론과 실제 브라우저 업로드·재생·SHAP·다운로드를 합성 데이터로 확인했다. 실제 FMA 전체 실험과 최종 3-seed 비교는 별도 수행해야 한다. [구현 현황](implementation-status.md)과 [최종 인수 기준](fma-audio-xai-implementation-plan.md#10-검증-계획과-최종-인수-기준)에서 확인한 범위와 남은 작업을 구분한다.
