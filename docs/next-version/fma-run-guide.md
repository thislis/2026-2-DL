# FMA 오디오·XAI 버전 실행 가이드

상태: **첫 구현 완료, 실제 FMA 전체 실험은 미완료**. 아래 명령은 구현되어 있다. 생성한 음원으로 학습·추론·세 설명을 검증했으며 이 결과를 실제 인기도 성능으로 사용하지 않는다. [구현 현황과 제한](implementation-status.md) · [FMA 구현 계획](fma-audio-xai-implementation-plan.md) · [기존 PoC](../PoC/run-guide.md)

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

## 3. 학습·비교·평가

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

```powershell
uv run streamlit run apps/fma_gui.py --server.address 127.0.0.1 -- --config configs/fma/gui.toml
```

[GUI 설정](../../configs/fma/gui.toml)의 `bundles`에 등록할 bundle 경로와 device를 지정한다. `manifest`는 선택 사항이며 **평가곡 데이터가 없어도 업로드 모드는 실행**된다. Streamlit이 출력하는 로컬 URL을 브라우저로 연다. 실제 학습 후에는 기본 demo 경로를 해당 run·데이터셋으로 바꾼다. 사전 계산 설명·성능표 연결은 후속 작업이다.

1. 평가곡 또는 업로드 음원을 선택하고 장르·30초 구간을 확인한다.
2. 예측을 실행해 모델 이름·로그 출력·역변환값·QA를 확인한다.
3. SHAP·Grad-CAM·IG 중 지원 방법을 선택하고 설명 계산을 실행한다.
4. 지도·특성 기여·중요 구간의 재생·IG 수렴 상태를 확인한다.
5. 보고서를 다운로드하고 CLI 결과와 같은 입력 hash·예측인지 확인한다.

모델별 실제 소요 시간은 pilot 후 기록한다. 설명 계산은 단계별 상태·취소·부분 결과를 제공하며 모델·구간 변경 시 이전 결과를 초기화한다. **취소·timeout은 처리 단계와 설명 방법 경계에서 반영**된다. 단일 native 디코딩/기울기 연산의 강제 중단과 자동 GPU→CPU 재시도는 미구현이다. 메모리 부족 시 설정을 줄이거나 CPU로 재실행한다.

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
