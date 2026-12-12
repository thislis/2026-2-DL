# 드럼 교체와 선호 기반 편집 실험 실행 가이드

2026-12-12 · 오프라인 연구용 CLI · [편집 설계](implementation-plan.md) · [평가 계획](evaluation-protocol.md)

실제 드럼 트랙과 나머지 파트를 따로 내보낼 수 있을 때 사용한다. 하나의 실험은 **드럼 한두 마디 교체** 또는 **드럼 레벨과 EQ를 바꾼 두 버전의 청취 비교**다. 두 실험 모두 음량을 맞춘 후 같은 모델과 장르로 다시 예측한다. [실행 스크립트](../../scripts/fma_edit_research.py) · [교체·탐색 구현](../../src/music_popularity/fma/editing/research.py)

## 준비

[FMA 환경](../next-version/fma-run-guide.md)의 Python 3.11과 uv를 사용한다. 아래 PowerShell 명령은 저장소 루트에서 실행한다. 프로젝트의 로컬 uv를 쓰는 PC에서는 `uv` 자리에 `.\.tools\Scripts\uv.exe`를 넣는다.

1. `uv sync --locked --python 3.11 --extra fma --extra gui`로 환경을 준비한다.
2. 완성곡 `mix.wav`, 드럼 `drums.wav`, 드럼을 제외한 모든 파트 `rest.wav`를 같은 시작점·길이·채널·샘플레이트로 내보낸다. 전체 길이는 29초 이상 10분 이하, 파일당 100 MiB까지 허용한다. 아래 예시는 `data/local/`을 사용한다.
3. 비교할 30초의 원곡 기준 시작 초를 `--clip-start`로 지정한다. 기본값은 0이다. `--start`와 `--end`는 이 30초 안의 상대 시각이다. 믹스와 스템 합이 다르면 정렬을 확인한 후 스템 합을 비교 원본으로 사용한다.

```powershell
$trackArgs = @('--mix', 'data/local/mix.wav', '--drums', 'data/local/drums.wav', '--rest', 'data/local/rest.wav', '--clip-start', '0', '--start', '4')
```

## 4/4 한두 마디 교체

아래는 원곡 4초가 마디 첫 박이며 템포가 120 BPM일 때다. `--bars 1`에 맞춰 정확히 2초인 루프를 같은 채널 수와 샘플레이트로 준비한다. `--bars 2`는 4초다. 직접 연주하거나 별도의 모델에서 미리 렌더한 파일을 쓸 수 있다.

```powershell
uv run --no-sync python scripts/fma_edit_research.py drums @trackArgs --bpm 120 --bars 1 --loop data/local/loop.wav --output runs/drum-loop-01
```

MIDI 패턴을 쓰려면 원곡과 같은 템포의 형식 0·1 파일과 음표 번호별 원샷 WAV를 준비한다. `mido`는 해당 실행에만 추가한다. 예를 들어 킥은 36, 스네어는 38로 매핑한다. 샘플은 원본과 같은 샘플레이트에 모노 또는 원본과 같은 채널 수를 사용한다. 각 음표가 시작될 때 세기에 비례해 샘플을 재생하며 마디 끝에서 자른다.

```powershell
uv run --no-sync --with mido python scripts/fma_edit_research.py drums @trackArgs --bpm 120 --bars 1 --midi data/local/beat.mid --sample 36=data/local/kick.wav --sample 38=data/local/snare.wav --output runs/drum-midi-01
```

지정한 템포에 따라 원본과 후보에서 마디 첫 박과 전체 박의 절반 이상에 어택이 있는지 확인한다. 10 ms 창의 RMS 증가를 이용하며 허용 편차는 한 박의 15%와 60 ms 중 작은 값이다. 당김음 위주 연주나 첫 박에 쉼표가 있는 패턴은 검사를 통과하지 못할 수 있다. 드럼의 구간 RMS를 원래 레벨에 맞추고 변경분만 30 ms 램프로 합성한다. `original.wav`와 `replacement.wav`에서 다른 악기, 박자, 접합부를 들어 본다.

### 선택 실험 · Stable Audio 3 Small-Music으로 일부 마디 재생성

사용 권한을 확보한 로컬 Small-Music 체크포인트와 T5Gemma 인코더가 있을 때만 실행한다. 접근 조건은 [공식 모델 카드](https://huggingface.co/stabilityai/stable-audio-3-small-music)에서 확인한다. [별도 워커](../../scripts/fma_stable_audio_worker.py)는 로그인, 약관 동의, 가중치 다운로드를 수행하지 않는다. 로컬 파일이 빠지면 실험을 중단한다.

1. [공식 저장소](https://github.com/Stability-AI/stable-audio-3)의 Python 소스를 로컬에 준비한다. 아래의 `C:\local\stable-audio-3`를 실제 경로로 바꾼다. [공식 패키지](https://github.com/Stability-AI/stable-audio-3/blob/main/pyproject.toml)의 PyTorch 버전이 프로젝트와 달라 별도 환경에 설치한다. 설치 과정에서 공개 Python 의존성을 받을 수 있다.
2. `data/local/small-music/`에 `model_config.json`과 `model.safetensors`를 둔다. 그 아래 `t5gemma/`에 인코더와 토크나이저 파일 전체를 둔다. 이 어댑터는 `config.json`, `tokenizer.json`, 단일 `model.safetensors`가 있는 형태를 지원한다. 인코더 경로는 실행 중 [로컬 경로로 지정](https://github.com/Stability-AI/stable-audio-3/blob/main/stable_audio_3/models/conditioners.py)한다.
3. 아래는 120 BPM, 4초부터 한 마디 동안 어쿠스틱 포크 팝 드럼을 시도하는 예다. 프롬프트에 원하는 연주를 적는다. BPM과 4/4 박자, 드럼만 연주하라는 조건은 CLI가 덧붙인다.

```powershell
uv venv --python 3.11 .tools/sa3
uv pip install --python .tools/sa3/Scripts/python.exe C:\local\stable-audio-3
uv run --no-sync python scripts/fma_edit_research.py drums @trackArgs --bpm 120 --bars 1 --stable-audio data/local/small-music --stable-python .tools/sa3/Scripts/python.exe --prompt "Acoustic folk pop groove, brushed snare and soft kick" --seed 42 --output runs/drum-sa3-01
```

기본 장치는 CPU다. `--device cuda`를 쓰려면 두 환경 모두 CUDA를 지원해야 한다. 워커는 오프라인 모드에서 Python 소켓의 외부 연결을 차단한다. 임시 폴더를 통해 최대 30초의 드럼 스템만 44.1 kHz 스테레오로 전달한다. [공식 인페인팅 API](https://github.com/Stability-AI/stable-audio-3/blob/main/docs/workflows/inference.md#inpaintingcontinuation)에 해당 마디의 시작·끝 시각을 주고 8단계로 생성한다. 30분을 넘기면 중단한다.

결과를 원래 샘플레이트와 채널 수로 되돌린 뒤 지정한 마디만 자른다. 위와 동일한 어택 검사·레벨 조정·접합·재예측을 수행한다. 시드, 최종 프롬프트, 마스크 시각, 주요 파일 해시는 `research.json`에 기록한다. 생성 결과에 다른 악기가 섞였는지와 원곡에 어울리는지는 청취로 확인해야 한다.

**검증 범위**는 모의 모델을 연결한 실제 워커 프로세스, 입력·마스크 전달, 원래 시간축 복원 및 구간 밖 보존까지다. 제한된 체크포인트를 이용한 모델 로딩과 생성, 실행 시간, 음질은 검증하지 않았다.

## 여덟 번의 선택으로 드럼 톤 탐색

드럼 레벨과 2.5 kHz 벨 EQ(Q 1)를 각각 ±3 dB 안에서 조절한다. 회차마다 A와 B를 듣고 더 선호하는 쪽을 `A` 또는 `B`로, 판단이 어려우면 `=`로 기록한다. 아래는 첫 회차에 A, 둘째에 B를 고른 경우다. 세 번째 명령부터는 자신의 응답을 이어 쓴다.

```powershell
uv run --no-sync python scripts/fma_edit_research.py prefer @trackArgs --end 12 --method gp --output runs/pref-01
uv run --no-sync python scripts/fma_edit_research.py prefer @trackArgs --end 12 --method gp --answers A --output runs/pref-02
uv run --no-sync python scripts/fma_edit_research.py prefer @trackArgs --end 12 --method gp --answers AB --output runs/pref-03
```

- `gp`는 1.5 dB 간격의 25개 조합에 가우시안 과정 사전분포와 쌍별 로지스틱 선호 모형을 적용한다. 이전 승자 대비 예상 선호도 차이와 표준편차의 합이 가장 큰 미청취 조합을 다음 후보로 고른다.
- `grid`는 각 축을 −3, 0, +3 dB로 정하고 원본을 제외한 8개 조합을 고정된 순서로 비교한다. 두 방법의 예산은 원본과 편집 8개로 같다.
- 첫 비교의 기준은 원곡이다. 매 라운드에서 기준과 새 후보의 A/B 위치를 섞는다. 동률이면 기존 선택을 유지하고 선호 학습에서는 제외한다. 누적 응답 8개를 입력하면 최종 선택을 `selected.wav`로 저장한다.
- 누적 응답을 재생할 때는 원곡·스템·구간·방식·시드(기본 42)·실행 환경을 동일하게 유지한다. `grid` 실험을 시작하면 응답도 새로 수집한다. 결과 폴더는 매번 새 경로를 쓴다.

## 선택 실험 · 오디오와 장르 라벨의 2×2 비교

`drums`와 `prefer` 모두 원곡 장르 `--genre`를 고정한다. 생략하면 `unknown`이다. 다른 장르를 `--target-genre`로 추가 지정하면 음량 보정한 동일 파일의 장르 입력만 바꿔 다시 예측한다. 번들의 `genre_vocab.json`에 등록된 철자와 대소문자를 사용한다.

```powershell
uv run --no-sync python scripts/fma_edit_research.py drums @trackArgs --bpm 120 --bars 1 --loop data/local/loop.wav --genre Folk --target-genre Pop --output runs/drum-genre-01
```

기본 회귀 모델 대신 등급 A를 쓰려면 `--bundle models/fma/stanine-s42-audio`를 추가한다. `research.json`의 `predictions`에는 원곡 장르 g, `genre_comparison.target_predictions`에는 목표 장르 h의 결과가 `versions` 순서로 들어간다. 원곡 x와 각 편집본 y에 대해 회귀는 예측 로그 재생 수, 등급은 기대 등급을 f로 사용한다. 각 편집본의 `genre_comparison.effects`에 [평가 계획](evaluation-protocol.md)의 분해를 기록한다.

| 필드 | 계산 | 의미 |
| --- | --- | --- |
| `audio` | f(y,g) − f(x,g) | 원래 장르에서 본 오디오 변화, 주 비교 |
| `label` | f(x,h) − f(x,g) | 원곡을 그대로 두고 라벨만 변경한 효과 |
| `audio_at_target` | f(y,h) − f(x,h) | 목표 장르에서 본 오디오 변화 |
| `interaction` | audio_at_target − audio | 오디오 변화에 대한 반응이 장르에 따라 달라진 정도 |
| `total` | f(y,h) − f(x,g) | audio + label + interaction |

이 값은 입력 조합에 따른 모델 출력 변화다. 실제 인기 상승이나 목표 장르에 더 잘 어울린다는 판단은 별도 근거가 필요하다.

## 결과와 검증

각 결과 폴더의 `research.json`에 입력 해시, 비교 순서, 적용한 설정, 음량·트루피크, 예측과 비교 원본 대비 출력 차이가 남는다. 청취 선택 전에 이 파일을 열면 어느 버전이 어떻게 바뀌었는지 알 수 있으므로 선택 후 확인한다. 원곡과 재합성본의 저장 WAV에는 각각 비교를 위한 고정 게인이 적용된다.

합성 음원으로 WAV 교체, MIDI 교체와 선택 기반 비교를 실행해 `fusion-s42`의 재예측과 결과 저장을 확인했다. WAV 교체의 Folk·Pop 장르 분해는 회귀와 등급 A 두 번들에서 확인했다. 기술 검사는 아래 명령으로 재현한다. 실제 청취 평가와 생성 모델의 음질 검증은 [평가 계획](evaluation-protocol.md)에 따른다.

```powershell
uv run --no-sync --with mido python -m pytest -q tests/fma/test_editing_research.py tests/fma/test_editing_dsp.py
```
