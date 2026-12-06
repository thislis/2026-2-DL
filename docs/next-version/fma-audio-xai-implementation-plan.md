# FMA 오디오·음향 통계 결합 및 XAI GUI 구현 계획

작성일: 2026-12-06 · 상태: **첫 구현 완료, 전체 실험 진행 전** · 버전 식별자: `fma-audio-xai-v1`

이 문서는 목표 설계 명세다. 현재 구현·검증 범위와 설계에서 달라진 부분은 [구현 현황](implementation-status.md), 실제 사용 명령은 [실행 가이드](fma-run-guide.md)를 따른다. 생성 음원 기반 통합 검증을 완료했으며 실제 FMA 전체 학습·평가 결과는 아직 없다.

## 1. 목표와 문서 적용 범위

30초 음악 클립에서 얻은 **CNN 오디오 표현과 FT-Transformer 음향 통계 표현을 결합**해 FMA의 관측 청취 횟수를 예측한다. SHAP, Grad-CAM, Integrated Gradients(IG)로 모델의 예측 근거를 분석하고, **로컬 GUI에서 평가곡 조회와 사용자 음원 추론·설명·결과 저장**까지 수행하는 버전을 만든다.

이 문서는 다음 두 계획을 현재 저장소에 적용할 작업 명세로 구체화한다.

- [FMA 연구 설계 원안](FMA_Music_Popularity_Implementation_Plan_KO.md): 데이터 정제, T148, 모델 비교, XAI 검증의 근거. 세부 연구 조건은 원안 3–13장을 따른다.
- [기존 실행 계획](execution-plan.md): 설정 기반 CLI, 데이터셋·실행 ID, 단계별 산출물 관리 방식을 계승한다. 해당 문서의 Spotify 타깃과 80/20·10-fold 분할은 이 버전에 적용하지 않는다.

설정·모듈 경로·추론·GUI는 **본 문서**, 실제 사용할 예정인 명령은 [FMA 실행 가이드 초안](fma-run-guide.md)을 기준으로 구현한다. 원안의 `src/data/`, YAML, `python -m src...` 예시는 저장소의 `src/music_popularity/`, TOML, `uv` 규약으로 구체화한다. 기존 [프로젝트 개요](../project-overview.md)는 Spotify 연구의 배경 문서로 유지한다.

계획 수립 당시 구현은 장르와 네 수치 속성을 사용하는 회귀 트리 PoC였다. 이후 `fma` 하위 명령과 FMA 처리·신경망·XAI·GUI의 첫 구현을 추가했다. 아래 경로, API, 설정값, 일정과 완료 기준은 목표 설계이며 실제 구현 범위는 구현 현황에서 구분한다.

## 2. 범위와 핵심 결정

| 구분 | 이번 버전의 결정 |
|---|---|
| 데이터·타깃 | FMA Medium, `z = log1p(track.listens)` 회귀 |
| 입력 | 같은 클립의 log-Mel + 재추출 음향 통계 T148 + 상위 장르 |
| 결합 모델 | CNN 128차원 + FT 64차원 → concatenate → MLP → 로그 출력 1개 |
| 비교 모델 | 평균·장르 평균, RF, LightGBM, FT, CNN, 예측 가중 평균, 결합 모델 |
| 설명 | 트리 TreeSHAP, FT/결합의 그룹 Shapley 근사, CNN/결합의 Grad-CAM·IG |
| GUI | Streamlit + Plotly 기반 로컬 브라우저 화면, 한국어 표시 |
| 추론 | 학습 자료 없이 모델 묶음만으로 새 MP3/WAV/FLAC의 예측·설명 실행 |
| 필수 산출물 | 학습·평가 파이프라인, 모델 묶음, 설명 검증, CLI·GUI, 결과 내보내기 |
| 선택 확장 | EQ/gain 가상 편집, AST/MERT, 공개 서버, 자동 장르 분류 |

GUI와 사용자 업로드는 이번 버전의 완료 조건으로 올린다. 연구 원안의 축소 일정과 달리 GUI를 notebook으로 대체하지 않는다. 자원이 부족하면 설명 표본 수와 튜닝 범위를 줄이되 축소 내역을 기록한다.

예측 단위는 Spotify 0–100점이 아니다. GUI의 주 출력은 `predicted_log_listens`, 보조 출력은 `max(0, expm1(z_hat))`인 **로그 예측의 역변환값**이다. 미래 재생수 보장이나 곡 수정의 인과 효과로 해석하지 않는다.

## 3. 데이터·전처리 계약

### 3.1 데이터 확정과 공통 표본

FMA 공식 배포의 Medium은 약 30초 음원 25,000개와 16개 상위 장르로 구성된다. 실제 유효 수는 QA 후 확정한다. `tracks.csv`는 2단 헤더, `features.csv`는 3단 헤더로 읽고, Medium 필터는 `subset in {small, medium}`으로 한다. 다운로드 checksum·메타데이터 헤더·배포 정보와 원본 SHA-256을 저장한다. [FMA 공식 저장소](https://github.com/mdeff/fma)

1. `track_id`로 음원·메타데이터를 결합하고 순서를 고정한다.
2. 디코딩 실패, 29초 미만, 타깃 결측·음수는 제외하고 사유를 남긴다. 정상 타깃 0은 유지한다. 29–30초는 pad하고, 더 긴 제공 파일은 시작부터 30초를 사용한다.
3. 파일·표준 PCM 해시로 중복을 검사한다. split 간 중복 그룹은 전체 제외, 같은 split의 중복은 최소 ID만 유지한다. 아티스트·앨범 겹침도 검사하고 실제 겹침은 원인과 처리 정책을 기록한 뒤 해결한다.
4. 공식 training/validation/test 분할을 유지한다. 전처리·장르 사전·설명 background는 train에서만 만든다. test는 모델 선택에 사용하지 않는다.
5. 모델 입력은 오디오·T148·장르의 허용 목록으로 제한한다. listens는 타깃이며 artist/album ID는 검사·집계용이다. favorites, interest, album.listens 등 반응 지표는 입력에서 제외한다.
6. 모든 주 비교 모델에 동일 ID를 사용한다. 모델별 실패로 표본을 조용히 삭제하지 않는다. 공식 T518 비교도 같은 유효 ID가 확보되어야 하며 결측으로 cohort가 달라지면 별도 실험으로 표시한다.

`manifest.parquet`에는 ID, audio_path, split, genre, artist_id, album_id, listens, log_listens, 실제 길이, valid_samples, audio_hash, license를 둔다. 제외 내역은 `exclusions.csv`, 분할·장르·타깃 분포는 `qa.json`에 둔다. 분할이나 제외 집합이 바뀌면 새 dataset ID를 사용한다.

### 3.2 공통 표현 생성

**한 번 디코딩한 동일 PCM 구간**에서 두 표현을 만든다. 학습·평가·CLI·GUI가 같은 `preprocessing` 함수를 호출한다.

| 항목 | 고정할 초기 규약 |
|---|---|
| PCM | mono, 22,050 Hz, 30초, 661,500 samples; 곡별 peak 정규화 없음 |
| STFT | FFT/window 2,048, hop 512, Hann, center=True, constant padding |
| Mel | 128 bins, 0–11,025 Hz, Slaney scale·area normalization, power=2 |
| 로그·표준화 | `ln(max(power, 1e-10))`, train Mel-bin별 평균·표준편차 |
| CNN 텐서 | `[B, 1, 128, 1292]`, 실제 변환 shape 검사 |
| T148 | 74개 기본 차원의 mean/std, 총 148열, 장르는 별도 |
| T148 전처리 | train 중앙값 결측 대체, train 평균·표준편차 표준화 |
| 공통 출력 | `mel, x_num, genre_id, valid_frame_mask`; 학습시에만 `target_log` 추가 |

T148의 11개 특성군은 chroma_stft/cqt/cens(각 12), MFCC(20), tonnetz(6), spectral_contrast(7), RMS/ZCR/centroid/bandwidth/rolloff(각 1)다. `36 + 20 + 6 + 7 + 5 = 74`, mean/std 적용 후 148을 assert한다. 공식 518열은 별도 `T518-official`이며 7개 통계를 사용한다. 실제 CSV 헤더로 공식 차원·이름을 대조한다. [FMA 특성 추출 코드](https://github.com/mdeff/fma/blob/master/features.py)

구현 첫 단계에서 `feature_schema.json`에 이름·순서·단위·그룹·모든 추출 옵션을 확정한다. MFCC의 dB 기준·floor/top_db, CQT의 fmin·tuning·octave, CENS smoothing, tonnetz의 입력·harmonic 처리, contrast 대역, rolloff 비율, 표준편차 ddof와 경계 프레임 처리까지 명시한다. 라이브러리의 암묵적 기본값으로 캐시 버전이 바뀌지 않게 한다.

프레임 중심이 실제 유효 sample 범위에 있는지를 기본 유효성 규칙으로 삼고 STFT/CQT별 시간 정렬을 검사한다. 경계 프레임의 일부 window가 pad와 겹칠 수 있다는 사실을 기록한다. 패딩 프레임은 통계와 설명 집계에서 제외하고 CNN의 masked pooling으로 전파한다. `valid_frame_mask`는 IG 경로에서도 고정한다.

Mel 캐시는 float16 저장·float32 계산, T148은 Parquet로 저장한다. **학습도 추론도 같은 float16 왕복 규약**을 거쳐 캐시와 온라인 입력의 미세 차이를 방지한다. 미분하는 입력은 그 이후의 float32 표준화 Mel이다. 캐시 키에는 오디오 해시, 구간, 전처리·특성 schema hash, 추출 코드·라이브러리 버전을 넣고 train 통계의 hash도 별도로 관리한다.

장르는 train vocabulary만 사용한다. 미등록 입력에는 UNK를 예약하되, 사용되지 않은 임베딩을 신뢰하지 않는다. 초기안은 모든 장르 포함 모델의 **train에서만 고정 5% genre dropout을 공통 적용**해 UNK 동작을 학습하는 것이다. 검증·test의 정상 장르는 바꾸지 않는다. 이 정책은 원안에 추가한 추론 대응 설계이며 설정·실험표에 기록하고, validation의 장르 미제공 조건도 따로 점검한다.

## 4. 모델 구현과 비교

### 4.1 구조

```text
같은 30초 PCM
  ├─ log-Mel ─ CNN 4 blocks ─ masked global pooling ─ 128차원 ─┐
  └─ T148 + genre ─ FT-Transformer ─ CLS 64차원 ─────────────┤
                                                           ↓
                                    concat 192 → LayerNorm
                                    → Linear 64 → ReLU → Dropout
                                    → Linear 1 → predicted_log_listens
```

CNN은 채널 32/64/128/128, 각 블록 3×3 convolution 두 개, pooling `(2,2)/(2,2)/(2,2)/(2,1)`로 시작한다. 마지막 블록의 마지막 convolution을 Grad-CAM 대상으로 등록하며 pooling 전 예상 해상도는 16×161이다. D2 단독 모델은 128차원에 별도 genre embedding 16차원을 붙인다.

FT는 수치 토큰 148개 + 장르 1개 + CLS 1개, d_token=64, 2 blocks, 4 heads로 시작한다. 토큰화·정규화 순서·FFN과 CLS 추출 구현은 [FT 저자 구현](https://github.com/yandex-research/rtdl-revisiting-models)의 확인한 commit·라이선스를 기록해 채택한다. attention weight 자체를 SHAP으로 표시하지 않는다.

결합 모델의 장르는 FT branch에 한 번만 입력한다. D1/D2의 encoder로 초기화하고 결합 head를 먼저 학습한 뒤 전체를 미세조정한다. 동결 중에는 gradient뿐 아니라 BatchNorm 통계와 dropout도 고정한다. D2의 장르 embedding·회귀 head는 결합 모델에 가져오지 않는다.

### 4.2 실험표

| ID | 입력·모델 | 용도 |
|---|---|---|
| C0 / C1 | train 로그 평균 / 축소된 장르별 로그 평균 | 최소·장르 기준선 |
| B1 / B2 | T148 + genre, RF / LightGBM | 정형 비선형 기준과 TreeSHAP |
| D1 | T148 + genre, FT | 정형 표현 단독 |
| D2 | Mel + genre, CNN | 오디오 표현 단독 |
| C2 | `w*D1 + (1-w)*D2` 로그 예측 | validation에서 w 선택, 단순 결합 대조 |
| D3 | Mel + T148 + genre, CNN–FT | 주 결합 모델 |
| A1 / A2 | D1 / D2를 genre 없이 재학습 | 장르 효과 |
| A3 | T518-official + genre, LightGBM | 공식 특성 보조 기준, 업로드 추론 대상 아님 |

주 손실은 MSE-log, 모델 선택은 validation RMSE-log다. AdamW, 최대 50 epochs·patience 8, CNN batch 16·FT batch 128에서 pilot을 시작한다. 초기 학습률은 CNN 1e-3, FT 3e-4, 결합 encoder/head 1e-4/1e-3이며 조정값을 저장한다. 탐색은 계열별 6개 설정부터, 최종 주 모델 B1/B2/D1/D2/D3는 seed 42/2026/3407로 반복한다. C2는 같은 seed의 D1·D2를 사용한다.

전체·장르별 RMSE-log, MAE-log, R²-log, Spearman, 보조 MAE-count를 기록한다. 모델 차이는 아티스트 단위 paired bootstrap 1,000회로 95% CI를 계산하고 seed 변동과 구분한다. 장르별 n_tracks/n_artists 및 정의되지 않는 지표를 함께 기록한다. 로그 예측은 평가 전에 0으로 자르지 않는다.

배포 시 `default_model_id`는 validation 기준으로 고른다. 결합 모델이 최선이 아니면 성능 결과에 그대로 반영하면서 **D3 분석 모드**를 별도로 제공한다. GUI는 현재 선택 모델의 지원 설명만 활성화한다. C2는 비교표에 포함하되 첫 GUI 버전의 설명 대상에서는 제외한다.

## 5. SHAP·Grad-CAM·IG 구현 계약

모든 설명의 출력 단위는 **역변환 전 로그 예측**이다. 설명 결과마다 model/checkpoint hash, 입력 hash, 장르, 고정 branch, background/baseline, 방법·설정, 소요 시간과 검증 상태를 저장한다.

| 방법 | 대상·구현 | GUI에서 답할 질문 |
|---|---|---|
| TreeSHAP | RF/LightGBM의 raw 출력, train background 200개, interventional 명시 | 이 트리 모델의 예측에 어떤 음향 속성이 기여했는가? |
| 그룹 Shapley 근사 | FT 및 D3, 11개 음향 특성군 + genre를 player로 하는 permutation 추정 | 정형 입력 그룹이 해당 모델의 예측에 얼마나 기여했는가? |
| Grad-CAM | D2/D3의 마지막 convolution, 출력 스칼라를 미분, 양의 지도 | 오디오의 어느 시간·주파수 영역이 높은 출력과 관련되는가? |
| IG | D2/D3의 float32 Mel 입력, genre 및 D3의 T148 고정 | 기준 오디오 표현 대비 각 영역의 양·음 기여는 무엇인가? |

### 5.1 SHAP

트리는 `expected_value + sum(SHAP) ≈ predicted_log_listens`를 검사하고 waterfall·전체 mean absolute SHAP·장르별 중요도를 만든다. one-hot 장르는 signed 합으로 원래 변수에 합친다. 음향 특성의 사후 그룹 합산과 그룹을 player로 계산한 Shapley는 구분한다. 상관된 특성의 기여도는 background·가정에 의존한다. [TreeExplainer API](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)

FT/D3는 12개 그룹을 직접 mask하는 adapter를 만든다. 고정 train background 32개와 32개 순열·역순 경로부터 시작한다. 각 masked sample의 누락 그룹은 **같은 background 행**에서 가져오고 장르는 유효 범주로만 교체한다. 반복 수를 늘려 추정 변동을 점검한다. library의 기본 masker가 그룹 단위 교체를 보장한다고 가정하지 않고 작은 해석 가능한 함수로 adapter를 검증한다. [PermutationExplainer API](https://shap.readthedocs.io/en/latest/generated/shap.PermutationExplainer.html)

D3는 `h_i(t,g) = f(S_i,t,g)`를 설명하며 CNN embedding은 한 번 계산해 고정한다. 기준값은 `mean_background f(S_i,t_bg,g_bg)`로 곡마다 다르다. 그룹 기여의 합은 이 기준값과 실제 출력의 차이여야 한다. 12그룹·32 background·32 순열·역순은 단순 상한으로 약 2.7만 masked rows이므로 batch 계산과 명시적 실행 버튼을 사용한다. 모든 test 곡에 즉시 계산한다고 약속하지 않는다.

TreeSHAP은 B1/B2의 설명이다. D3 화면에서 이를 D3의 설명으로 재사용하지 않는다. D3 그룹 Shapley와 오디오 IG는 서로 다른 조건부 함수·기준값을 사용하므로 **둘을 더한 전체 예측 분해 그래프를 만들지 않는다**.

### 5.2 Grad-CAM

`model.eval()` 상태에서 gradient를 켜고, Captum `LayerGradCam`에 `relu_attributions=True`를 명시한다. loss가 아닌 `[B]` 로그 출력이 대상이다. hook은 모듈 경로로 bundle에 기록한다. raw coarse map과 입력 해상도로 보간한 표시용 map을 모두 저장한다. 0 지도는 그대로 표시하며 색을 강제로 늘리지 않는다. [Captum LayerGradCam](https://captum.ai/api/layer.html#gradcam)

원래 map 해상도와 clip 내부 초·Mel의 실제 Hz 좌표를 표시한다. Grad-CAM의 색이 옅다는 이유로 음의 기여라고 설명하지 않는다. D3에서는 T148과 장르를 고정한 분석임을 표시한다.

### 5.3 Integrated Gradients

주 baseline은 무음 파형을 같은 전처리에 통과시킨 Mel, 민감도 baseline은 표준화 공간의 0인 train 평균 표현이다. **표준화된 0을 무음이라고 부르지 않는다.** 장르 ID를 실수값으로 보간하지 않는다.

Captum IG, float32, Gauss–Legendre, n_steps=64, internal_batch_size=4부터 시작한다. gradient 계산을 `no_grad`/`inference_mode`로 감싸지 않는다. 일반 예측에 사용한 inference tensor를 재사용하지 말고 설명 경로에서 입력·forward를 새로 만든다. [Captum IG API](https://captum.ai/api/integrated_gradients.html)

`sum(IG) ≈ f(S_i,t_i,g_i) - f(S_0,t_i,g_i)`를 확인한다. `abs(delta) <= max(0.01, 0.01*abs(output_difference))`를 초기 수치 허용치로 두고 128·256 steps까지 재시도한다. 실패하면 수치 검증 미통과 상태로 남긴다. 출력 차이가 작을 때 상대 오차만으로 판정하지 않는다.

signed IG, absolute IG, 시간별 signed/absolute 합, 주파수별 absolute 합을 저장한다. 색상은 0 중심 양·음 대칭 범위를 쓰고 표시용 clipping·정규화와 raw 배열을 구별한다. 주요 구간은 0.5초 단위 집계 후 인접 구간을 합쳐 2–3개를 제시한다. 구간 길이·집계 정책도 결과에 기록하며 악기나 후렴을 식별했다고 설명하지 않는다.

### 5.4 설명 검증

- validation으로 정책을 확정한 뒤 장르·train 청취 구간별 test 설명 표본 최대 240곡과 대표 12곡의 선택 규칙을 고정한다. 오차가 큰 사례도 사전 정의된 규칙으로 포함한다.
- 같은 면적의 상위·하위·무작위 영역을 5/10/20% 가린다. 교체값은 무음·train 평균, 무작위는 20회다. 양의 영역은 출력 감소, 음의 IG 영역은 출력 증가, absolute 영역은 변화량 절댓값으로 비교한다.
- 설명이 모델 가중치에 의존하는지 head 및 convolution 재초기화 전후 지도 상관·상위 영역 겹침을 검사한다.
- seed·baseline·IG steps에 따른 안정성을 대표곡에서 확인한다. 모든 0 지도, IG 미수렴, 무작위와 유사한 가림 효과를 실패/한계 사례로 집계한다.

Mel을 가리는 실험은 입력 공간의 진단이다. 실제 음원 편집 효과를 측정하려면 파형을 바꾸고 Mel과 T148을 둘 다 재추출해야 한다.

## 6. 코드 구조와 기존 PoC 통합

기존 파일·명령과 무거운 새 의존성을 분리하기 위해 **`music_popularity fma ...` 하위 명령**을 추가한다. 기존 Spotify CLI 동작과 산출물 schema는 유지한다. `artifacts.py`의 경로 검증·TOML·새 디렉터리 게시 방식은 재사용할 수 있지만 Spotify 전용 FEATURES/COLUMNS는 가져오지 않는다. 새 모듈은 lazy import한다.

```text
configs/fma/
  data.toml                  # 원본·타깃·QA·공식 split
  features.toml              # PCM·Mel·T148의 모든 설정
  models/{rf,lightgbm,ft,cnn,fusion}.toml
  xai.toml                   # background·baseline·검증 표본
  gui.toml                   # bundle 목록·업로드·계산 제한
src/music_popularity/fma/
  cli.py                     # prepare/extract/train/evaluate/explain/export/predict/validate-bundle
  contracts.py               # PreparedClip, PredictionResult, ExplanationResult
  data/{manifest,audit,dataset}.py
  preprocessing/{audio,mel,acoustic,schema}.py
  models/{baselines,trees,ft,audio_cnn,fusion}.py
  training.py
  evaluation.py
  xai/{tree_shap,group_shap,gradcam,ig,validation}.py
  inference/{bundle,service,export}.py
  gui/{app,views,jobs}.py
apps/fma_gui.py              # Streamlit 실행 진입점
tests/fma/                  # 데이터·모델·설명·추론·GUI 검증
```

`apps/fma_gui.py`는 패키지 GUI의 `main()`만 호출하는 얇은 진입점이다. GUI는 전처리·모델 함수를 직접 복제하지 않고 inference service를 호출한다. TOML schema는 알 수 없는 키·잘못된 범위도 검증한다. 의존성은 `fma`, `gui` 선택 extras로 추가하고 lock한다. PyTorch/CUDA 설치 조합과 FFmpeg 버전은 pilot에서 확인해 실행 가이드에 확정값을 쓴다.

### 6.1 공통 서비스 API

| API 초안 | 입력 → 출력·책임 |
|---|---|
| `load_bundle(path, device)` | schema·hash·지원 기능 검사 → 모델·전처리·설명 자원 |
| `prepare_clip(source, segment, genre, bundle)` | 파일/bytes·구간 → PreparedClip, QA·장르 상태 |
| `predict_clip(bundle, clip)` | 타깃 없는 PreparedClip → PredictionResult |
| `explain_clip(bundle, clip, methods, options)` | 같은 입력 → ExplanationResult, 검증·진행 상태 |
| `export_report(prediction, explanations)` | JSON/CSV·PNG·HTML 보고서 ZIP |

`PreparedClip`에는 source_hash, clip_hash, segment_start_sec, valid_samples, Mel, T148 원값·변환값, genre_id, mask, QA를 담는다. `PredictionResult`에는 model_id/hash, 로그 예측·역변환값·단위·데이터 분포 안내·처리 시간을 둔다. 정답과 오차는 dataset 조회 모드의 별도 평가 정보로 결합하며 업로드 추론 함수는 타깃을 요구하지 않는다.

## 7. 추론 모델 묶음과 실행 흐름

### 7.1 Bundle 계약

모델별 `runs/<run-id>/bundle/`을 export하고 `bundle.json`에 schema version·model kind·입력 shape·지원 설명 목록·모든 자원의 hash를 기록한다.

| 파일·자원 | 포함할 내용 |
|---|---|
| weights + model_config.json | 선택 checkpoint와 구조, model_id·seed·학습 run·git commit |
| preprocess.json + stats.npz | 오디오·Mel 규약, 결측 대체·수치 scaler·Mel 통계 |
| feature_schema.json + genre_vocab.json | T148 순서·단위·그룹, 장르/UNK·미제공 정책 |
| xai/background.npz + xai/config.json | train background 값·출처 ID, baseline 재현 설정, hook 경로 |
| environment.json + model_card.md | lock hash·핵심 패키지·디코더 버전, 데이터 버전·cohort hash, 범위·한계 |
| smoke_input.npz + smoke_expected.json | 원음 없이 전처리 이후 모델 출력 재로딩을 확인할 작은 fixture |

bundle에는 원본 학습 디렉터리의 절대 경로를 요구하지 않는다. train 데이터 없이 CPU에서 로딩·예측·설명 가능해야 한다. 공개 배포는 별도 범위이며, 로컬에서도 임의 업로드 checkpoint를 읽지 않고 등록된 bundle만 사용한다.

두 모델을 함께 보여줄 때는 GUI registry에 bundle 목록을 등록한다. bundle별 전처리가 다르면 해당 bundle 규약으로 각각 변환한다. 같은 feature hash일 때만 계산을 공유한다. benchmark 전용 T518 모델은 `upload_supported=false`로 표시한다.

### 7.2 새 음원 추론 정책

1. MP3/WAV/FLAC를 받는다. 초기 업로드 한도 100 MiB·길이 10분·디코딩 시간 제한을 설정값으로 두고 실제 디코더 지원·메모리 사용량을 검증한다.
2. 30초보다 긴 곡은 중앙 30초를 기본 선택하고 사용자가 시작점을 바꿀 수 있게 한다. **선택한 클립 한 개의 예측**임을 표시한다. 여러 클립의 평균을 곡 전체 점수로 자동 해석하지 않는다.
3. 29–30초는 학습과 같은 padding, 29초 미만은 첫 버전에서 추론을 중단하고 길이 조건을 안내한다. FMA 제공 클립은 재중앙화하지 않고 manifest의 구간을 따른다.
4. 장르는 목록에서 선택하거나 ‘모름’으로 둔다. 모름은 검증된 UNK 정책을 사용하고 자동 장르 추정 결과인 것처럼 표시하지 않는다.
5. QA·공통 전처리·shape/schema 검사를 거쳐 예측을 먼저 반환한다. clipping·무음·train 범위 밖 특성 비율은 참고 진단이며 검증된 OOD 확률이라고 부르지 않는다.
6. 선택한 설명을 별도 실행한다. 실패한 방법만 재시도할 수 있고 예측 결과는 유지한다. GPU 메모리 부족 시 내부 batch 축소 또는 명시적 CPU 재시도를 제공한다.
7. 결과를 저장할 때만 요청별 디렉터리를 만든다. 원본 업로드는 세션 임시 파일로 보관하고 세션 정리·만료 시 삭제한다. 파일 내용·모델·구간·장르가 바뀌면 이전 결과를 현재 결과로 표시하지 않는다.

### 7.3 성능·동시성

예측 경로는 `eval + inference_mode`, XAI 경로는 `eval + enable_grad + float32`로 분리한다. 공유 모델에서 hook·gradient 작업이 겹치지 않게 **모델별 lock과 단일 설명 worker**를 둔다. hook은 finally에서 해제하고 모든 모델 접근에 같은 lock 규칙을 적용한다. worker는 Streamlit UI 함수를 직접 호출하지 않고 상태 저장소만 갱신한다.

`idle → queued → preprocessing → predicting → explaining → completed/partial/failed/cancelled` 상태를 정의한다. 단계 경계의 취소와 timeout, 세션별 job ID, 중복 제출 방지를 구현한다. `st.cache_resource`는 모델 로딩에 사용하되 공유 자원은 thread-safe여야 한다. 결과는 세션별로 관리하고 임의 파일명만으로 캐시하지 않는다. [Streamlit cache_resource](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.cache_resource)

설명 캐시 키는 model/preprocess/input hash, 구간, 장르, 방법, baseline/background hash, steps·mask·seed 설정을 포함한다. 파일 캐시 쓰기는 임시 결과를 완성한 뒤 게시한다. 업로드 임시 캐시에는 크기·TTL 제한을 두고 기존 평가곡 설명은 읽기 전용으로 재사용한다.

처음에는 1곡·1모델·1설명 job으로 제한한다. pilot에서 decode/T148/Mel/predict/각 XAI의 cold·warm p50/p95, peak RAM/VRAM을 CPU·GPU별 측정한다. UI의 진행 상태는 제출 직후 보이게 하고, 응답 시간 수치는 장비 확인 전 보장하지 않는다. 12개 대표곡은 설명을 미리 계산해 시연 중 즉시 조회할 수 있게 한다.

## 8. GUI 화면과 사용자 동선

로컬 Streamlit 앱을 `127.0.0.1`에 띄우고 브라우저에서 사용한다. 파일 업로드와 오디오 재생은 공식 컴포넌트를 사용한다. [file_uploader](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader), [audio](https://docs.streamlit.io/develop/api-reference/media/st.audio)

```text
[FMA 음악 예측·설명]              [분석 모델 ▼] [CPU/GPU 상태]
[평가곡 선택 | 내 음원 업로드]     [장르 ▼] [분석 구간 시작점]
[오디오 재생 ────────────────]    [예측 실행] [설명 계산]

[로그 청취 예측] [역변환값] [실제값·오차: 평가곡만]
[개요] [음향 특성 SHAP] [Grad-CAM] [IG] [검증·비교]
  원본 Mel + 설명 지도, 초/Hz 축, hover 값·범례
  시간 중요도 곡선 + 상위 구간 재생 + 기준/설명 범위
[진행 상태 / 방법별 실패·재시도]   [보고서 다운로드]
```

| 화면 | 필수 동작·표시 |
|---|---|
| 입력·개요 | 모델·곡·장르·구간 선택, 음원 재생, QA, 학습 데이터 범위 안내 |
| 예측 | 선택 모델의 로그값·역변환값, 모델 카드, 실제값 없는 업로드의 오차 영역 숨김 |
| SHAP | 트리 waterfall/상위 20개 또는 D3 그룹 Shapley 12그룹, 기준값·부호·모델 이름 |
| Grad-CAM | 원본 Mel과 양의 지도, 불투명도 조절, hook 원해상도, 모두 0 상태 |
| IG | 무음/평균 baseline 선택, signed/absolute 전환, 시간·주파수 집계, delta·수렴 상태 |
| 구간 청취 | 중요 구간 선택 → 해당 PCM을 잘라 별도 플레이어로 재생, 클립 내부 시각과 원본 선택 offset 표시 |
| 검증·비교 | 저장된 전체·장르 성능, 가림 대조, 같은 곡의 모델별 결과; 미계산은 미계산으로 표시 |
| 내보내기 | 입력 구간·예측·XAI 설정·검증·hash 포함 JSON/CSV/PNG/HTML ZIP; 원본 음원은 기본 제외 |

Plotly로 hover·확대와 축 정보를 제공한다. 첫 버전은 지도 클릭과 플레이어의 정밀 실시간 동기화 대신, 시간 구간 목록·선택 버튼과 잘라낸 구간 재생을 구현한다. Mel 축을 등간격 Hz로 그리지 않고 변환 규약의 실제 중심 주파수를 사용한다.

화면에서 큰 예측 오차·IG 미수렴·지원하지 않는 설명을 숨기지 않는다. 트리 모델을 선택하면 Grad-CAM/IG를 비활성화하고 이유를 표시한다. 업로드 파일에는 실제 인기도를 임의 생성하지 않는다. 3-seed 표준편차나 XAI 추정 변동을 개별 예측의 확률적 신뢰구간처럼 표시하지 않는다.

## 9. 단계별 구현 순서와 완료 기준

2인·GPU 1대·4주를 계획 가정으로 사용한다. 아래는 역할 분담안이며 실제 담당자·마감·장비는 착수 시 확정한다. GPU 학습과 CPU 특성 추출의 자원 충돌을 pilot에서 조정한다.

| 단계·시점 | 작업과 산출물 | 선행 조건·완료 기준 |
|---|---|---|
| P0 · 1주 초 | CLI namespace, config/schema, 의존성, 소량 오디오 fixture, GUI 화면 골격 | 기존 PoC 테스트 통과, 새 명령 help와 타깃 없는 입력 계약 확정; 가짜 수치는 개발용으로 표시 |
| P1 · 1주 | manifest·QA·분할 감사, T148/Mel, train 통계·캐시 | 누출·차원·순서·마스크 검사 통과, 온라인/캐시 입력 일치, 1,000곡 pilot 비용 기록 |
| P2 · 1–2주 | C0/C1/RF/LightGBM, 첫 bundle·TreeSHAP, GUI 예측 연결 | **실제 bundle로 음원 업로드 → 예측 → SHAP → 내보내기** 1회 완주 |
| P3 · 2주 | FT/CNN, 작은 batch 과적합 검사, Grad-CAM·IG 연결 | shape·gradient·저장/로드 일치, validation 설명과 IG delta 기록 |
| P4 · 3주 전반 | CNN–FT warm-start·미세조정, C2·ablation, 조건부 그룹 Shapley | 동일 ID 비교표, 실제 D3 출력의 세 설명, branch 고정·additivity 검사 |
| P5 · 3주 후반 | 가림·randomization·안정성, GUI jobs/cache/오류 상태 | 설명 대조군·미수렴 기록, CPU 추론, 입력 변경 시 결과 갱신·캐시 무효화 확인 |
| P6 · 4주 | 최종 설정 동결·3 seeds·test·bootstrap, 대표곡, 재현 리허설 | 독립 환경에서 bundle+음원만으로 GUI 예측·설명 재생성, 평가표·모델 카드·보고서 완성 |

역할 A는 manifest·정형 모델·평가·bundle, 역할 B는 오디오 처리·CNN·XAI·GUI를 중심으로 맡되 P0 API, P4 결합, P6 검증은 함께 점검한다. GUI를 마지막 주에 처음 연결하지 않고 P2부터 실제 모델로 통합한다.

예산이 부족하면 AST/MERT·음원 편집·공개 배포를 먼저 제외하고, 탐색 수·설명 표본을 줄인다. 핵심 단독/결합 비교, 세 설명, 수렴·가림 대조, 업로드 GUI는 유지한다. seed 반복이 부족하면 보고서에 단일 seed임을 명시한다. 실제 GPU·기간을 확인한 뒤 범위를 다시 산정한다.

## 10. 검증 계획과 최종 인수 기준

| 검증 계층 | 잡아야 할 실제 오류 |
|---|---|
| 데이터·schema | small 누락, header 오해, ID·타깃 정렬, artist/중복 누출, forbidden feature, train-only fit 위반 |
| 오디오·특성 | 잘못된 sample rate·구간·148열 순서, 29/30초 경계, pad 집계, NaN/Inf, 캐시/온라인 불일치 |
| 모델 | `[B]` 출력과 label broadcasting, freeze 중 BN 변경, 재로딩 불일치, 잘못된 hook |
| XAI | 알려진 선형 함수의 SHAP/IG 합, 조건부 함수 끝점, 유효 genre masking, gradient 차단, stale hook·cache |
| 추론 | 타깃·train 디렉터리 없는 실행, 다른 schema bundle 차단, CPU fallback, 입력·구간 변경에 따른 hash 변화 |
| GUI | 잘못된 파일·짧은 음원·미등록 장르, 연속 실행, 방법 일부 실패, 실제값 없는 표시, 내보내기 결과 대응 |

테스트는 `tests/fma/`에 단계별 추가하고 관련 파일부터 실행한다. Streamlit AppTest로 화면 상태와 widget 동작을 검증하고, 실제 브라우저에서 업로드·오디오 재생·Plotly·다운로드를 확인한다. AppTest만으로 브라우저의 미디어 동작까지 검증했다고 주장하지 않는다. [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest)

같은 장비·bundle·클립의 CLI/GUI 로그 예측은 초기 `atol=1e-5, rtol=1e-5`로 비교한다. CPU/GPU 간 차이는 별도 측정·허용치를 기록한다. 저장/로드·온라인 전처리 검사는 실음원 소량 fixture로 수행하고, bundle smoke fixture는 모델 로딩 검증을 담당한다.

다음을 모두 만족하면 버전을 완료한다.

1. 데이터 버전·실제 입력 열·정제 ID·공식 split·전처리 hash를 추적할 수 있다.
2. 단독 모델·단순 예측 결합·표현 결합을 동일 표본·지표로 비교한 실측 표가 있다.
3. SHAP·Grad-CAM·IG가 각각의 대상 모델과 기준을 명시하고 수치·가림 검증 결과를 제공한다.
4. 학습 자료를 분리한 환경에서 bundle과 새 음원만으로 CLI와 GUI 추론이 된다.
5. GUI에서 음원을 듣고 예측·특성 기여·시간/주파수 지도·검증 상태를 확인하고 보고서를 저장할 수 있다.
6. 지원하지 않는 입력·미수렴·계산 실패·분포 차이가 사용자에게 정확히 표시된다.
7. 기존 PoC 동작이 유지되고 새 실행 가이드·모델 카드·작업 기록이 갱신되어 있다.

결합 모델의 우승이나 특정 R²는 완료 조건으로 두지 않는다. 비교 결과와 설명의 한계를 재현 가능하게 제시하는 것이 목표다.

## 11. 착수 시 확정할 항목

진행을 위한 기본값은 위에 정했으며 다음은 P0/P1에서 확인해 설정과 실행 가이드에 반영한다.

- 실제 GPU/VRAM·RAM·디스크·마감: 원안의 12–24 GB VRAM, RAM 32 GB, 여유 디스크 80–100 GB는 자원 가정이다.
- 데이터 다운로드·실제 CSV 헤더·checksum·라이선스와 디코더 설치 상태.
- Python 3.11에서 PyTorch/CUDA·librosa·SHAP·Captum·Streamlit의 호환 조합과 lock.
- T148 세부 파라미터, UNK 정책, CPU 지연시간, 그룹 Shapley 계산 예산.

공식 API는 2026-12-06에 확인했다. 문서에 있는 최신 API를 그대로 요구하지 않고, pilot에서 검증한 버전을 lock한 뒤 그 버전의 실제 지원 기능을 사용한다.
