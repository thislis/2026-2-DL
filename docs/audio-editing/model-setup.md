# 악기 분리와 StemFX 모델 준비

완성 음원에서 악기를 나누려면 **HTDemucs 또는 SCNet**을 설치한다. 분리한 파트의 참조곡 효과까지 추정하려면 **StemFX**를 추가한다. 전체 믹스의 대역 편집과 직접 내보낸 스템의 게인·EQ 조절은 기본 GUI 환경으로 실행할 수 있다. [편집 방식과 비교 기준](method-review.md)

## Windows PowerShell에서 준비하기

저장소 루트에서 실행한다. 아래는 Python 3.11과 CUDA 13.0 패키지로 확인한 구성이다. CPU 전용 설치는 `--torch-backend cu130`을 `--torch-backend cpu`로 바꾼다. 시스템에 `uv`가 있다면 `.\.tools\Scripts\uv.exe` 자리에 `uv`를 쓸 수 있다. 모델 전용 환경은 첫 설치 때 한 번 만든다.

```powershell
.\.tools\Scripts\uv.exe venv runs/editing-env --python 3.11
.\.tools\Scripts\uv.exe pip install --python runs/editing-env/Scripts/python.exe --torch-backend cu130 -r configs/fma/editing-requirements.txt
.\.tools\Scripts\uv.exe pip check --python runs/editing-env/Scripts/python.exe
```

사용할 모델의 줄만 실행한다. 체크포인트 세 개의 합은 약 413 MB다. PyTorch 등 전용 환경의 용량은 별도다.

```powershell
.\runs\editing-env\Scripts\python.exe -X utf8 src/music_popularity/fma/editing/model_worker.py htdemucs --download
.\runs\editing-env\Scripts\python.exe -X utf8 src/music_popularity/fma/editing/model_worker.py scnet --download
.\runs\editing-env\Scripts\python.exe -X utf8 src/music_popularity/fma/editing/model_worker.py stemfx --download
```

| 이름 | 다운로드 파일과 출처 | 적용 범위 |
|---|---|---|
| HTDemucs | `955717e8-8726e21a.th` · [공식 모델 목록](https://github.com/facebookresearch/demucs/blob/v4.0.1/demucs/remote/files.txt) | 4종 분리, 무작위 시간 이동 없이 계산 |
| SCNet | `model_scnet_masked_ep_111_sdr_9.8286.ckpt` · [StemFX에서 지정한 모델](https://raw.githubusercontent.com/barry-mir/stemfx/main/stemfx/weights.py) | 4종 분리, 추론 배치 크기 1 |
| StemFX | `best_checkpoint.pt` · [공식 저장소](https://github.com/barry-mir/stemfx) | 선택한 한 파트의 게인·벨 EQ·하이 셸프 후보 추정 |

다운로드는 `runs/editing-models/`의 임시 파일에 쓴 후 SHA-256이 일치하면 확정한다. 기존 파일은 해시를 확인해 재사용한다. 손상된 경우 오류가 표시된 파일만 다른 곳에 옮긴 뒤 해당 다운로드를 다시 실행한다. 실제 모델을 열 때도 같은 검사를 거친다. [고정된 출처와 해시](../../src/music_popularity/fma/editing/model_worker.py) · [전용 패키지 버전](../../configs/fma/editing-requirements.txt)

## 실행하고 확인하기

기본 GUI 환경을 준비한 뒤 아래와 같이 설치 인식 여부를 확인하고 GUI를 연다. `True`는 해당 모델 파일과 전용 Python 경로가 있다는 뜻이다.

```powershell
.\.venv\Scripts\python.exe -c "from music_popularity.fma.editing import workers; print(workers.available())"
.\.venv\Scripts\python.exe -m streamlit run apps/fma_gui.py --server.address 127.0.0.1 -- --config configs/fma/gui.toml
```

1. 곡을 선택한 뒤 **보컬 또렷하게** 또는 **악기 밸런스**에서 분리기를 정하고 **파트 분리하기**를 누른다. 분리에는 GUI의 계산 장치를 사용한다. 추정된 파트와 나머지를 각각 들어 보고 누출이 크면 직접 내보낸 스템을 쓴다.
2. **참조곡 느낌**에서 참조곡을 추가하고 **같은 악기의 톤 맞추기**를 선택한다. 원곡과 참조곡에서 같은 악기가 들리는 10초 이상을 고른다. **StemFX 설정도 비교**를 켜고 **편집본 만들고 비교하기**를 누른다.
3. 10초보다 긴 경우 양쪽에서 선택한 악기의 평균 전력이 가장 큰 연속 10초를 1초 간격으로 탐색한다. 각 곡의 네 파트에 동일한 시작점을 쓴다. StemFX가 돌려준 목록에서 처음 적용 가능한 효과 하나를 골라 게인은 ±3 dB 이내, 하이 셸프 기울기는 1 이하로 제한한다. 적용 가능한 효과가 없으면 측정 기반 대역 맞춤 결과를 확인한다. [효과 매핑](../../src/music_popularity/fma/editing/workers.py) · [MultiAFx의 효과별 단위](https://github.com/barry-mir/multiafx/blob/main/docs/effects.md)

모델은 로컬 프로세스에서 실행한다. 음원은 임시 폴더로 전달하고 완료·오류·취소 시 정리한다. 자동 분리는 44.1 kHz 스테레오로 수행한 뒤 원곡의 채널 수·샘플레이트·유효 길이로 복원하고, 실제 편집에서는 바뀐 부분만 원래 믹스에 더한다. 효과 목록을 읽고 직접 필터를 적용하므로 별도 SoX 실행 파일을 호출해 렌더할 필요가 없다.

## 로컬 동작 확인

2026-12-12에 RTX 4060 Ti에서 각각 30초, 48 kHz 스테레오 합성음 한 건을 분리해 원본과 합산 파형의 최대 상관 위치를 확인했다. 두 분리기 모두 1,440,000프레임·2채널을 반환했고 지연은 0샘플이었다. 프로세스 시작과 정렬 확인을 포함한 단일 실행 시간은 HTDemucs 4.72초, SCNet 15.58초였다. CPU로도 32 kHz 모노 합성음을 HTDemucs에 넣어 960,000프레임·1채널·지연 0샘플을 확인했다.

StemFX는 10초짜리 4종 합성 스템과 게인을 바꾼 참조를 입력해 드럼의 하이 셸프 후보를 얻었다. 지원하지 않는 효과만 나온 경우에는 후보를 보류했다. 이 확인은 입출력과 동작 점검용이며 실제 곡의 선호도·음질 평가는 [평가 계획](evaluation-protocol.md)을 따른다.

### 실제 음원의 분리부터 재예측까지

FMA Medium v1 공식 검증 분할의 CC0 표기 음원 142641을 원곡, 144600을 참조곡으로 사용했다. HTDemucs가 추정한 4개 파트 합과 원본 사이의 지연은 두 곡 모두 0샘플이었다. 원곡 클립의 5–20초에 드럼 편집을 적용하고 음량을 맞춘 뒤, CUDA에서 `fusion-s42`에 양쪽의 log-Mel·T148과 동일한 Instrumental 장르를 넣었다. 다음 수치는 각각의 비교 묶음에서 측정한 결과다.

| 드럼 편집 | 재측정값 | 비교 원본 대비 예측 로그 청취 수 차이 |
|---|---|---:|
| −1.5 dB | 나머지 파트 대비 −8.91 → −10.41 dB | −0.00639 |
| +1.5 dB | 나머지 파트 대비 −8.91 → −7.41 dB | +0.00618 |
| 대역 맞춤 하이 셸프 7,127 Hz, −3 dB | 참조와의 대역 차이 6.01 → 5.86 dB | −0.01127 |

세 편집 모두 비교용 음량 보정 전 지정 영역 밖의 샘플이 원본과 일치했다. 이 참조곡 조합에서는 StemFX의 출력에 허용 범위로 옮길 효과가 없어 대역 맞춤 후보만 남았다. 한 원곡에서 재예측 경로를 점검한 결과이며, 원본 스템에 대한 분리 정확도·선호도·실제 청취 수 변화는 측정하지 않았다.
