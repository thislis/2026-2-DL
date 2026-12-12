# 선택 기능 · 로컬 ACE-Step 1.5로 장르 커버 생성

ACE-Step 커버는 별도로 준비한 1.5 Turbo 모델을 사용한다. 장르별로 원곡을 재편곡하는 생성 실험이다. 원곡의 장르 라벨은 필요 없다. 멜로디·코드·가사·박자가 바뀔 수 있으므로 실제 결과를 듣고 판단한다.

## 1. 별도 환경 준비

아래는 Windows x64, Python 3.11, CUDA 12.8 휠을 사용한 PowerShell 예시다. 프로젝트 루트에서 실행한다. Git과 uv가 필요하다. 저장소의 로컬 도구를 사용하는 경우 `uv`와 `uvx`를 각각 `.\.tools\Scripts\uv.exe`와 `.\.tools\Scripts\uvx.exe`로 바꾼다. 이미 준비한 폴더가 있으면 아래의 새 설치 단계를 건너뛰고 2절에서 경로를 지정한다.

[공식 저장소의 잠금 목록](https://github.com/ACE-Music/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/uv.lock)에서 [커버 추론용 휠 51개](../../configs/fma/ace-cover-requirements.txt)를 추렸다. 모델 학습 도구, 서버, 언어 모델, FlashAttention은 이 설치에서 제외했다. 별도 환경은 PyTorch·torchaudio 2.7.1+cu128, torchvision 0.22.1+cu128을 쓰며, WAV 디코딩에는 libsndfile DLL을 포함한 Windows용 SoundFile이 필요하다. 다른 플랫폼이나 전체 앱은 [공식 설치 가이드](https://github.com/ACE-Music/ACE-Step-1.5/blob/main/docs/en/INSTALL.md)를 참고한다.

```powershell
git init runs/ACE-Step-1.5
git -C runs/ACE-Step-1.5 fetch --depth 1 https://github.com/ACE-Music/ACE-Step-1.5.git ca1e85fe9430179831e6bc6be790c332190a3866
git -C runs/ACE-Step-1.5 checkout --detach FETCH_HEAD
uv venv runs/ACE-Step-1.5/.venv --no-project --python 3.11
uv pip install --cache-dir runs/ace-uv --no-deps --only-binary :all: --require-hashes --python runs/ACE-Step-1.5/.venv/Scripts/python.exe -r configs/fma/ace-cover-requirements.txt
uv pip check --python runs/ACE-Step-1.5/.venv/Scripts/python.exe
```

[공식 모델 저장소의 고정 버전](https://huggingface.co/ACE-Music/Ace-Step1.5/tree/19671f406d603126926c1b7e2adc169acbcade22)에서 사용 조건을 확인한다. [모델 로더](https://github.com/ACE-Music/ACE-Step-1.5/blob/main/acestep/core/generation/handler/init_service_loader.py)는 체크포인트의 Python 코드도 실행하므로 신뢰하는 출처와 호환되는 버전의 파일을 사용한다. 아래 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) 명령은 세 디렉터리의 16개 파일을 받는다. 모델만 6,336,680,772바이트이며 환경과 캐시 용량은 별도다. 이 프로젝트의 로컬 검증에서는 공식 API의 Git 파일 SHA-1과 LFS 파일 SHA-256을 각각 대조했다.

```powershell
$revision = '19671f406d603126926c1b7e2adc169acbcade22'
foreach ($component in 'vae', 'Qwen3-Embedding-0.6B', 'acestep-v15-turbo') {
    uvx --from huggingface_hub hf download ACE-Music/Ace-Step1.5 --revision $revision --include "$component/*" --local-dir runs/ACE-Step-1.5/checkpoints
    if ($LASTEXITCODE -ne 0) { throw "모델 다운로드 실패 · $component" }
}
```

```text
runs/ACE-Step-1.5/
  .venv/Scripts/python.exe
  acestep/
    handler.py
    inference.py
  checkpoints/
    acestep-v15-turbo/
    vae/
    Qwen3-Embedding-0.6B/
```

- `acestep-v15-turbo`에 모델 코드와 `silence_latent.pt`가 있어야 한다. `vae`는 오디오 디코더, `Qwen3-Embedding-0.6B`는 텍스트 조건 인코더를 담는다.
- [공식 Cover 추론](https://github.com/ACE-Music/ACE-Step-1.5/blob/main/acestep/inference.py)은 원곡을 직접 조건으로 받는다. 별도의 5 Hz 언어 모델을 초기화하지 않는다.
- [격리 워커](../../src/music_popularity/fma/editing/cover_worker.py)는 모델 다운로드와 체크포인트 코드 자동 교체를 생략한다. Hugging Face 오프라인 모드를 켜고 Python 소켓의 외부 연결을 차단한다. 이 설정은 외부 Python 모듈이나 네이티브 라이브러리를 위한 보안 샌드박스 역할까지 하지는 않는다.

## 2. GUI에서 모델 설치 확인

위의 기본 경로와 자동 장치 선택을 사용하면 별도 설정이 필요 없다. 이미 다른 폴더에 설치한 경우에는 GUI를 시작할 PowerShell에서 아래 경로를 실제 설치 위치로 바꾼다. 장치는 `auto`, `cpu`, `cuda` 중 선택한다. GPU를 지정한 상태에서 GPU를 사용할 수 없으면 생성에 실패한다.

```powershell
$env:FMA_ACE_STEP_ROOT = (Resolve-Path -LiteralPath 'runs/ACE-Step-1.5').Path
$env:FMA_ACE_STEP_PYTHON = Join-Path $env:FMA_ACE_STEP_ROOT '.venv/Scripts/python.exe'
$env:FMA_ACE_STEP_DEVICE = 'auto'
```

프로젝트 루트에서 다음 명령으로 [로컬 파일 검사](../../src/music_popularity/fma/editing/cover.py)를 실행한다. `True`는 인터프리터와 필수 파일이 있다는 뜻이다. 모델이 실제로 메모리에 올라가는지는 커버를 생성할 때 확인한다.

```powershell
.\.venv\Scripts\python.exe -c "from music_popularity.fma.editing.cover import available; print(available())"
```

## 3. 변환과 결과 확인

[공식 추론 API](https://github.com/ACE-Music/ACE-Step-1.5/blob/main/docs/en/INFERENCE.md)의 `cover` 모드를 사용한다. [원곡 조건과 참조 조건](https://github.com/ACE-Music/ACE-Step-1.5/blob/main/docs/en/Tutorial.md)은 서로 다른 음악적 정보를 전달한다.

| 항목 | 전달하는 정보 |
|---|---|
| 원곡 | 10~30초의 전체 믹스 또는 분리한 반주. 원래 음악의 구조를 전달한다. |
| 참조곡 | 선택한 경우 2~30초 구간의 음색과 믹싱 특성을 참조한다. |
| 텍스트 | 목표 장르, 악기, 연주법 등을 모델의 `caption`에 전달한다. |
| BPM과 조성 | 제공된 30~300 BPM은 정수로 반올림하고 조성은 `keyscale`로 전달한다. |
| 강도 | 0이면 원본을 반환한다. 나머지는 `audio_cover_strength = 1 − 0.8 × 전환 강도`로 변환한다. 강도를 0~1로 정규화한 이 식은 프로젝트에서 정한 설정이다. |

시드 한 개로 8단계 생성한다. 반주만 생성할 때에는 악기 연주 조건을 붙여도 보컬이 새로 섞일 수 있다. 원본 보컬을 고정하려면 분리된 반주만 생성한 뒤 원래 보컬을 합성하고 누출 여부를 확인한다.

작업별 임시 폴더에 음원과 설정을 넣고 성공·실패·취소 시 정리한다. 모델의 48 kHz 출력을 원곡 채널 수와 샘플레이트로 복원한다. 원곡과의 차이가 0.25초 이내면 끝을 자르거나 무음을 추가해 프레임 수를 맞춘다. 오차가 더 크거나 무음·비정상 값이 있으면 중단한다. 원곡과 RMS를 맞춘 뒤 최종 청취 비교에서는 별도로 통합 음량과 트루피크를 검사한다.

## 4. 검증 범위

[모의 모델 검사](../../tests/fma/test_genre_cover.py)에서 별도 프로세스의 원곡·참조 처리, 조건 전달, 채널과 길이 복원, 무음·시간 오차·잘못된 입력 거부, 취소와 임시 파일 정리를 확인했다.

2026-12-12에 Windows와 RTX 4060 Ti에서 위 버전의 가중치를 불러와 전체 믹스와 반주를 각각 생성했다. 참조곡과 텍스트 입력, WAV 저장, 등급 재예측도 확인했다. [실제 생성 결과](validation.md)에 소요 시간과 보존 경고를 기록했다. 목표 장르에 맞게 들리는지와 청취 품질은 별도로 평가해야 한다.
