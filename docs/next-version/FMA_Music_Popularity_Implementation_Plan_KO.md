# FMA 음악 인기도 예측 구현 계획서

**오디오 표현과 음향 통계의 결합 및 SHAP, Grad-CAM, Integrated Gradients 분석**

작성일: 2026년 12월 6일, 프로젝트: 조경원의2학기나기-딥러닝편

구현 전 설계안. 공식 자료를 확인했으며, 실측 성능은 아직 없다. 하이퍼파라미터, 일정과 자원은 초기 제안이다.

## 1. 목표와 최종 산출물

FMA Medium의 30초 음원과 메타데이터로 누적 청취 횟수를 예측한다. 음향 통계와 CNN 표현의 결합을 검증하고, SHAP과 Grad-CAM, Integrated Gradients(IG)로 특성 및 시간·주파수 영역의 기여를 분석한다.

추천 영문 제목은 **Explainable Music Popularity on FMA: Combining Audio Representations and Acoustic Features**이다. 기존 제안서의 Predict → Explain → Prescribe 구조 중 예측과 설명을 필수로 구현하고, 처방은 모델 반응을 확인하는 제한적인 가상 편집 실험으로 확장한다.

| 구분 | 완료해야 할 결과 |
|---|---|
| 데이터 | 음원 품질 검사, 누출 방지, 공식 분할을 반영한 공통 manifest |
| 예측 | Random Forest, LightGBM, FT-Transformer, CNN, 결합 모델의 비교 |
| 설명 | SHAP 특성 중요도, Grad-CAM 지도, 양·음 IG 지도 |
| 검증 | 가림 실험, IG 수치 수렴 검사, 설명의 모델 의존성 검사 |
| 재현 | 고정 설정, 실행 명령, 데이터/코드 버전, 체크포인트, 곡별 예측 |
| 시연 | 곡을 선택하면 오디오, 예측, 특성 설명, 시간·주파수 지도를 보여주는 화면 |

기본 작업 조건은 2인 팀, GPU 1대, 4주이다. 실제 마감일과 GPU 사양이 정해지지 않았으므로 일정은 시작일 기준으로 제시한다. 일정이 짧을 경우 18장의 축소안을 따른다.

## 2. 연구 문제와 해석 범위

### 2.1 예측 대상

관측 청취 횟수를 c, 학습 타깃을 z라고 할 때 다음과 같이 정의한다.

`c = tracks[("track", "listens")]`

`z = log(1 + c)`

제작자의 설명에 따르면 listens는 FMA에서 관측한 청취 지표이다. 고유 청취자 수나 특정 월의 스트리밍 수를 뜻한다는 근거는 충분하지 않다. 이 프로젝트에서는 이를 **수집 시점에 기록된 트랙별 청취 카운터**로 취급한다. [FMA 제작자 설명](https://github.com/mdeff/fma/issues/14)

이번 연구의 평가 대상은 FMA Medium 내부의 관측 인기도 차이이다. 미래 발매곡의 일정 기간 재생수나 음악을 수정했을 때 생길 인기도 변화를 직접 검증하는 연구는 아니다. 누적 청취 횟수에는 음악 특성 이외에도 공개 기간, 플랫폼 노출, 외부 인지도 등이 영향을 줄 수 있다.

예측값을 원단위로 표시할 때는 `max(0, expm1(z_hat))`를 사용하되, 이는 로그 공간 예측의 역변환값이다. 조건부 평균 청취 횟수의 불편 추정량이라고 설명하지 않는다. 주 지표와 XAI는 역변환 전 로그 출력에 맞춘다.

### 2.2 검증할 연구 질문

| 질문 | 비교 | 판단 근거 |
|---|---|---|
| RQ1: 학습된 오디오 표현은 얼마나 유용한가? | 음향 통계 모델과 CNN, 동일 장르 정보 제공 | RMSE-log, MAE-log, 순위 상관 |
| RQ2: 두 표현의 결합은 이점이 있는가? | 결합 모델과 각 단독 모델, 단순 예측 평균 | 오차 차이와 아티스트 단위 신뢰구간 |
| RQ3: 장르 정보는 무엇을 바꾸는가? | 장르 포함/제외, 장르만 사용한 기준 모델 | 전체 및 장르별 성능, 설명 변화 |
| RQ4: 설명은 모델 반응을 충실히 반영하는가? | 높은/낮은/무작위 중요 영역을 가린 결과 | 예측 변화, IG 수렴, 모델 재초기화 검사 |

음향 통계와 log-Mel은 같은 음원에서 얻는 두 표현이다. 따라서 결합 모델의 개선을 “새로운 독립 정보의 획득”이라고 단정하지 않고, **같은 음악 정보를 다른 방식으로 표현했을 때 생기는 상보성**으로 분석한다.

One-hot 벡터에 학습 가능한 선형 변환을 적용하는 연산은 임베딩 조회와 같아질 수 있다. 이번 계획에서는 불명확한 One-hot 대 임베딩 우열 대신 장르 정보의 유무를 우선 검증한다. 장르를 모든 주 비교 모델에 동일하게 제공하여 CNN만 장르 정보가 없는 불공정한 비교를 피한다.

## 3. FMA 데이터 구성과 확보

FMA 공식 배포 기준 Medium은 25,000개의 약 30초 MP3와 16개 불균형 상위 장르로 구성되며, 압축 파일은 약 22 GiB이다. 메타데이터 압축 파일은 약 342 MiB이다. 이 수치는 정제 전 배포 규모이며 최종 학습 곡 수는 품질 검사 후 확정한다. [FMA 공식 저장소](https://github.com/mdeff/fma)

| 파일 | 내용 | 사용 방법 |
|---|---|---|
| fma_medium.zip | 약 30초 MP3 | CNN 입력과 공통 음향 특성 추출 |
| tracks.csv | 타깃, 장르, 분할, 아티스트 등 | 허용 열만 선택하여 사용 |
| genres.csv | 장르 이름과 계층 | 장르 표시 및 그룹 분석 |
| features.csv | 공식 사전 계산 음향 특성 518개 | 초기 파이프라인 및 보조 기준 모델 |
| echonest.csv | 전체 FMA 중 일부 곡의 Echo Nest 특성 | 기본 실험에서는 사용하지 않음 |

다운로드 주소:

- [FMA Medium](https://os.unil.cloud.switch.ch/fma/fma_medium.zip)
- [FMA Metadata](https://os.unil.cloud.switch.ch/fma/fma_metadata.zip)

공식 README의 SHA-1과 다운로드 파일을 대조하고, 실제 다운로드 URL, 배포 버전, 로컬 SHA-256을 기록한다. 메타데이터는 전체 FMA 곡을 포함하므로 Medium에 속한 track_id와 실제 음원 파일의 교집합으로 정렬한다. 오디오 라이선스는 트랙별 값을 보존하고, 공개 시연에 음원을 포함할 때 해당 곡의 이용 조건을 확인한다.

### 3.1 반드시 반영할 데이터 특성

FMA 논문은 Medium을 단일 상위 장르를 가진 곡 중 메타데이터 완전성과 인기도를 고려해 선별했다고 설명한다. 무작위로 추출한 전체 음악 시장의 표본이 아니므로 결과의 적용 범위를 FMA Medium으로 제한한다. 또한 약 30초 음원은 일반적으로 원곡 중앙에서 추출한 구간이다. [FMA 논문, 2.5–2.7절](https://arxiv.org/html/1612.01840v3)

시간·주파수 지도에는 반드시 **“제공된 클립 내부 시간(초)”**를 표기한다. 원곡의 12초와 클립의 12초를 혼동하지 않는다. 원곡 위치를 계산하더라도 정렬을 확인하지 않은 값은 추정치로 표시한다. [FMA 클립 생성 코드](https://github.com/mdeff/fma/blob/master/creation.py)

Echo Nest의 Spotify 유사 특성은 전체 FMA 중 일부에만 존재한다. 25,000곡 전체에 energy, valence, danceability가 있다고 가정하거나, RMS 값을 Spotify energy와 같은 의미로 부르지 않는다.

### 3.2 메타데이터 로딩 규칙

다음은 구현 시 사용할 핵심 규약이며 완성된 학습 코드는 아니다.

```python
tracks = pd.read_csv("tracks.csv", index_col=0, header=[0, 1])
features = pd.read_csv("features.csv", index_col=0, header=[0, 1, 2])
is_medium = tracks[("set", "subset")].isin(["small", "medium"])
medium = tracks.loc[is_medium].copy()
target = medium[("track", "listens")]
split = medium[("set", "split")]
genre = medium[("track", "genre_top")]
```

Medium에는 Small이 포함된다. `subset == "medium"`만 사용하면 8,000곡을 빠뜨린다. 공식 예제의 `<= "medium"`는 ordered categorical 설정을 전제로 하므로 일반 문자열 비교로 옮기지 않는다. [FMA 로딩 코드](https://github.com/mdeff/fma/blob/master/utils.py)

음원 경로는 6자리 ID와 앞 3자리 폴더로 구성한다. 예를 들어 track_id 2의 경로는 `000/000002.mp3`이다. 데이터 결합은 행 순서가 아니라 track_id로 수행하고, 모든 모델에 적용할 순서를 manifest로 고정한다.

## 4. 품질 검사와 누출 방지

### 4.1 정제 기준

공식 errata에는 길이가 짧거나 비어 있는 음원, 길이 메타데이터의 오류가 보고되어 있다. 알려진 목록과 별개로 전체 음원의 디코딩과 길이를 검사한다. [FMA 공식 errata](https://github.com/mdeff/fma/wiki)

| 검사 | 기본 처리 | 남길 기록 |
|---|---|---|
| 파일 누락·디코딩 실패·0초 | 제외 | track_id와 사유 |
| 청취 횟수 결측·음수·파싱 실패 | 제외, 0으로 대체하지 않음 | 타깃 오류 유형 |
| 정상 청취 횟수 0 | 유지 | train의 비율과 장르별 분포 |
| 실제 클립 길이 29초 미만 | 주 실험에서 제외 | 장르·타깃 분포 변화 |
| 실제 길이 29–30초 | 30초로 pad, 유효 길이 저장 | sample/frame mask |
| 30초보다 긴 디코딩 결과 | 제공 파일 시작부터 30초 사용 | 실제 길이와 crop 범위 |
| 동일 음원 중복 | 아래 고정 규칙 적용 | duplicate_group |
| 수치 특성 NaN/Inf | train 중앙값 대체, 전체 실패곡은 제외 | 열별 결측률과 fit 범위 |

29초 기준은 고정 길이 학습과 XAI를 단순하게 만드는 프로젝트 선택이다. 실제로 짧은 음악까지 연구하려면 별도 실험에서 포함하며, 기본 결과의 표본 제한을 보고한다. 레이블이 크거나 예측하기 어렵다는 이유로 곡을 제외하지 않는다.

중복 검사는 파일 해시와 표준 디코딩 PCM 해시를 사용한다. split 간에 동일 음원이 발견되면 해당 중복 그룹 전체를 제외하고, 같은 split 안의 중복은 최소 track_id만 남기는 규칙을 사전에 고정한다. 근접 중복은 별도 fingerprint 검사로 확장할 수 있으며, exact hash가 모든 재인코딩·리마스터 중복을 탐지한다고 주장하지 않는다.

### 4.2 입력 특성 허용 정책

주 실험 입력은 오디오, 해당 오디오에서 계산한 음향 특성, 상위 장르로 제한한다. tracks.csv의 모든 열을 자동으로 입력하는 방식을 사용하지 않는다.

| 정보 | 처리 |
|---|---|
| track.listens | 정답 레이블로만 사용 |
| track.genre_top | 입력 및 장르별 평가 |
| track_id, artist.id, album.id | 결합·분할·검사용, 예측 입력에서는 제외 |
| track.interest, favorites, comments | 입력에서 제외 |
| album.listens 및 앨범·아티스트 반응 지표 | 입력에서 제외 |
| 제목, URL, 소개문, 자유 형식 태그 | 이번 기본 실험에서는 제외 |
| 업로드 날짜, 원곡 길이 | 주 실험에서는 제외, 통제 분석에만 추가 가능 |
| track.license | 기록 및 공개 시연곡 선정에 사용 |

공개 시점 정보를 추가하는 실험은 “음향 정보만의 효과”와 분리한다. 정확한 관측 기간을 확인하지 않은 채 listens를 경과 일수로 나누어 기본 타깃으로 만들지 않는다.

### 4.3 공통 manifest

최소 필드는 `track_id, audio_path, artist_id, album_id, genre_top, split, listens, log_listens, actual_duration, valid_samples, audio_hash, duplicate_group, license, status, exclusion_reason`이다. 메타데이터의 원곡 길이는 `source_track_duration`으로 별도 명명한다.

정제 후 ID 목록, 제외 목록, split별 장르 수, 타깃 분포를 저장한다. 모든 비교 모델은 동일한 유효 ID를 사용한다. 특정 모델에서만 오류가 발생했을 때 해당 곡을 조용히 버리지 않고 원인을 해결하거나 공통 cohort를 새 버전으로 만든다.

## 5. 학습·검증·테스트 분할

공식 `set.split`의 training/validation/test를 유지한다. FMA 논문은 약 80/10/10 비율과 아티스트 분리를 명시한다. 따라서 새 80/20 무작위 분할보다 공식 분할을 기본으로 삼는 편이 적절하다. 정제 전 규모로는 약 20,000/2,500/2,500곡이며 정확한 수는 manifest에서 계산한다.

1. 세 split의 track_id 교집합이 없는지 검사한다.
2. 유효한 artist_id가 split을 넘나들지 않는지 검사한다.
3. 앨범 ID와 중복 오디오 그룹의 교차를 추가로 검사한다. 결측·미정 ID를 실제 동일 아티스트로 묶지 않는다.
4. 겹침이 있으면 로딩·조인 오류를 먼저 확인한다. 실제 데이터 문제이면 레이블과 무관한 제외 규칙으로 처리하고 분할 변경 내역을 남긴다.
5. 중앙값, 표준화 통계, 선택 특성, 장르 vocabulary와 SHAP background는 train에서만 정한다.
6. 모델과 하이퍼파라미터 선택은 validation으로만 수행한다.
7. 최종 설정과 설명 사례 선택 규칙을 고정한 다음 test 결과를 산출한다. test 결과를 보고 튜닝하지 않는다.

주 실험에서 10-fold 교차검증을 요구하지 않는다. 공식 validation과 3개 학습 seed를 사용하고, 시간이 남으면 train 내부에서만 아티스트 그룹 교차검증을 추가한다. FMA 장르 분류 논문의 accuracy나 기존 Spotify 제안서의 RMSE·R²를 이번 회귀 문제의 직접적인 목표값으로 사용하지 않는다.

## 6. 두 입력 표현을 만드는 방법

### 6.1 공통 오디오 전처리

모든 주 비교 모델에 같은 30초 구간의 음향 정보를 제공한다. MP3를 한 번 디코딩한 뒤 mono로 변환하고 22,050 Hz로 resample한다. 이를 log-Mel과 정형 특성 추출의 공통 입력으로 사용한다. 오디오를 모델별로 다르게 crop하지 않는다.

| 설정 | 초기값 | 목적 |
|---|---|---|
| sample_rate | 22,050 Hz | 계산량과 음악 정보의 균형 |
| duration | 30초 | 곡 단위의 고정 입력 |
| channels | mono | 구현 및 자원 단순화 |
| n_fft / win_length | 2,048 / 2,048 | 시간·주파수 해상도 |
| hop_length | 512 | 프레임 간격 약 23.2 ms |
| window / center / pad_mode | Hann / True / constant | 명시적인 STFT 규약 |
| n_mels | 128 | CNN 주파수 차원 |
| fmin / fmax | 0 / 11,025 Hz | 변환 후 Nyquist 범위 |
| Mel 규약 / 필터 정규화 | Slaney / Slaney area normalization | 구현 간 차이 방지 |
| power | 2 | 전력 스펙트럼 |
| 로그 | ln(max(Mel power, 1e-10)) | 고정된 바닥값 적용 |
| 정규화 | train의 Mel-bin별 평균·표준편차 | validation/test 정보 사용 방지 |

위 값은 프로젝트 초기 설정이며 성능이 검증된 최적값이 아니다. 정확히 30초인 661,500 samples와 center=True 설정이면 시간 프레임 수는 1,292개이다. 입력 텐서는 `[B, 1, 128, 1292]`로 예상하고 실제 변환 결과를 assert한다.

기본 실험에서는 곡별 peak 정규화나 곡별 최대값을 기준으로 한 log 변환을 적용하지 않는다. 절대 크기 정보를 없애는 처리와 음량 변화를 분석하는 목적이 충돌할 수 있기 때문이다. 원본 RMS, clipping 비율, 무음 비율은 QA에 저장한다. 각 곡의 dB를 시각적으로 보기 좋게 조정하더라도 모델 입력과 표시용 변환을 구별한다.

패딩 구간은 프레임 유효성 마스크로 기록하고 정규화 통계, 시간 중요도 집계 및 가능한 범위의 pooling에서 제외한다. 모델 학습과 XAI의 전처리는 같은 코드를 호출한다. 기본 실험에서는 augmentation을 끄고, 추후 SpecAugment를 넣으면 모델 정규화 실험으로 따로 표시한다. 결합 모델의 파형을 바꾸는 augmentation은 두 입력 표현을 함께 다시 계산한다.

T148의 평균과 표준편차를 계산할 때도 패딩 프레임을 제외한다. 프레임 경계와 유효성 규칙을 모든 특성군에서 명시한다.

### 6.2 주 정형 입력: 동일 클립에서 재계산한 148개 특성

공식 `features.csv`에는 11개 특성군의 총 74개 기본 차원에 7개 통계를 적용한 518개 값이 있다. 공식 코드는 mean, std, skew, kurtosis, median, min, max를 계산한다. [공식 특성 추출 구현](https://github.com/mdeff/fma/blob/master/features.py)

주 실험에서는 이 11개 특성군을 공통 디코딩 클립에서 다시 계산하고, 각 차원의 **평균과 표준편차만** 사용하여 148개 입력을 만든다. 이를 `T148`로 명명한다. 이 명칭은 본 프로젝트에서 정의한 입력이며 FMA 공식 배포물 이름이 아니다. 공식 518개 값은 `T518-official`로 구분한다.

이 결정은 세 가지 목적이 있다. CNN과 정형 모델이 같은 구간·sample rate를 사용하고, FT-Transformer의 토큰 수를 줄이며, 향후 파형 편집 시 두 입력을 일관되게 다시 생성한다. 공식 518개 값과 완전히 동일한 수치를 재현하려는 작업은 아니다. 원래 라이브러리 버전과 전처리가 다를 수 있으므로 재추출 구현과 버전을 별도로 고정한다.

| 특성군 | 기본 차원 | mean/std 적용 후 | 해석 범위 |
|---|---:|---:|---|
| chroma_stft, chroma_cqt, chroma_cens | 36 | 72 | 음고 계열의 에너지 분포 |
| MFCC | 20 | 40 | 스펙트럼 모양과 음색 요약 |
| tonnetz | 6 | 12 | 화성 관계를 나타내는 좌표 |
| spectral_contrast | 7 | 14 | 주파수 대역 내 대비 |
| RMS | 1 | 2 | 신호 크기 |
| zero-crossing rate | 1 | 2 | 파형 부호 변화 빈도 |
| spectral_centroid | 1 | 2 | 스펙트럼 에너지 중심 |
| spectral_bandwidth | 1 | 2 | 스펙트럼 분산 범위 |
| spectral_rolloff | 1 | 2 | 누적 에너지 기준 주파수 |
| 합계 | 74 | 148 | 장르는 별도 입력 |

추출 옵션은 코드의 기본값에 맡기지 않는다. STFT는 위 설정을 공유하고, CQT는 7옥타브·옥타브당 12 bins·고정 tuning을 초기값으로 삼는다. MFCC는 20차원, rolloff는 85% 기준, contrast는 7개 값으로 고정한다. 각 항목의 파라미터와 feature 이름 순서를 `feature_schema.json`에 기록한다. 실제 계산 결과의 차원과 finite 여부를 검증한다.

Tempo, onset, spectral flatness를 추가하려면 `T148-plus`라는 별도 실험으로 둔다. 기본 148개와 공식 518개에 Spotify valence·energy·danceability가 있다고 설명하지 않는다. 주 SHAP 그림에서는 원래 변수명과 이해 가능한 한글 설명을 함께 표시한다.

1주차에는 `T518-official`로 빠르게 기준 모델을 돌릴 수 있다. 최종 주 비교는 RF, LightGBM, FT, 결합 모델 모두 `T148`로 통일한다. 최종 표에는 전체 518개를 사용한 강한 LightGBM 보조 결과도 넣어, 차원을 줄인 기준 모델과의 비교만으로 개선을 주장하지 않는다.

### 6.3 저장과 자원

원본 MP3는 보존하고, 재계산 특성은 Parquet, log-Mel은 float16 배열로 저장한다. 학습과 XAI에서는 float32로 읽는다. 캐시에는 전처리 설정의 hash를 포함하여 sample rate나 log 변환이 달라지면 기존 캐시를 재사용하지 않는다.

25,000 × 128 × 1,292 × 2 bytes로 계산하면 log-Mel float16 캐시는 약 7.7 GiB이다. 이는 배열 본문만의 계산치이며 포맷 overhead는 제외한다. 148개 특성은 float32 배열 기준 약 14.1 MiB이다. 압축 파일, 해제 파일, 캐시, 체크포인트와 중간 결과를 고려해 디스크 여유 80–100 GB를 권장한다. 25,000곡의 30초 합계는 약 208시간의 오디오지만, 이것을 학습 실행 시간으로 해석하지 않는다.

## 7. 비교 모델과 결합 구조

### 7.1 필수 실험군

| ID | 모델 | 입력 | 목적 |
|---|---|---|---|
| C0 | train 평균 예측 | 없음 | 절대 최소 기준 |
| C1 | 장르별 평균 예측 | genre | 장르 정보만의 설명력 |
| B1 | Random Forest | T148 + genre | 기존 제안서와 연결 |
| B2 | LightGBM | T148 + genre | 강한 정형 기준 모델 |
| D1 | FT-Transformer | T148 + genre | 정형 입력에서 모델 구조 비교 |
| D2 | 2D CNN + genre | log-Mel + genre | 학습된 오디오 표현의 효과 |
| D3 | CNN + FT-Transformer | log-Mel + T148 + genre | 두 표현의 결합 효과 |
| C2 | D1과 D2의 예측 결합 | 두 모델의 로그 예측 | 복잡한 결합 구조가 필요한지 확인 |

장르별 평균은 train만으로 계산한다. 소표본 장르는 전체 평균 쪽으로 축소하고, 미등록 장르는 전체 평균으로 처리한다. 예를 들어 `(n_g * mean_g + 20 * mean_all) / (n_g + 20)`을 초기 규칙으로 고정할 수 있다. 여기서 20은 설계상의 완화 계수이다.

C0와 C1의 모든 평균은 원래 청취 횟수가 아니라 `z=log1p(listens)`에 대해 계산한다.

C2는 `w * pred_D1 + (1 - w) * pred_D2`로 정의하고, w는 validation에서 0부터 1까지 0.1 간격으로 선택한다. 별도의 신경망 학습 없이 얻을 수 있는 중요한 대조군이다. 단순 예측 결합과 feature 결합이 같다고 가정하지 않는다.

### 7.2 FT-Transformer

FT-Transformer의 수치 특성 토큰화와 self-attention 구조는 원논문과 저자 구현을 따른다. 구현을 가져올 때 repository commit과 사용한 API를 고정한다. 원논문도 모든 데이터에서 딥러닝이 GBDT보다 우월하다고 주장하지 않으므로, 성능 향상 여부 자체를 실험으로 판단한다. [FT-Transformer 논문](https://arxiv.org/abs/2106.11959), [저자 구현](https://github.com/yandex-research/rtdl-revisiting-models)

| 항목 | 초기 구성 |
|---|---|
| 수치 입력 | T148, train 중앙값 대체 및 표준화 |
| 범주 입력 | 16개 상위 장르와 unknown index |
| 토큰 수 | 148개 수치 + 장르 1개 + CLS 1개 = 150개 |
| d_token | 64 |
| Transformer block / heads | 2 / 4 |
| attention·FFN dropout | 0.1 |
| 출력 표현 | CLS 64차원 |
| 회귀 출력 | 로그 청취 횟수 1개 |

정형 모델들은 동일 148개 특성과 장르를 사용한다. Tree 모델에는 one-hot 장르를 넣고, FT에는 categorical token을 넣는다. 이 비교는 모델 전체의 비교이며 One-hot과 lookup 연산만의 효과를 분리하는 실험이라고 해석하지 않는다.

### 7.3 CNN

입력은 `[B, 1, 128, 1292]`이다. 채널 32, 64, 128, 128의 네 블록을 구성한다. 각 블록은 3×3 convolution 두 번, normalization, ReLU로 구성하고 padding을 유지한다. pooling은 순서대로 `(2,2), (2,2), (2,2), (2,1)`로 적용해 마지막 단계에서 시간 해상도를 더 줄이지 않는다.

Global average pooling을 거쳐 128차원 오디오 표현을 얻는다. 장르를 통제한 D2는 장르 임베딩 16차원을 붙인 뒤 작은 회귀 헤드로 예측한다. 장르를 제외한 CNN은 별도 ablation으로 학습한다.

Grad-CAM hook은 네 번째 블록의 마지막 convolution 출력에 둔다. pooling 이전의 예상 크기는 `[B, 128, 16, 161]`이며 실제 구현에서 확인한다. 모델 이름이나 출력 해상도를 hard-code한 채 잘못된 레이어를 설명하지 않도록 모듈 경로를 저장한다.

### 7.4 결합 모델

| 처리 단계 | 출력 |
|---|---|
| log-Mel → CNN | 오디오 embedding 128차원 |
| T148 + genre → FT-Transformer | 정형 embedding 64차원 |
| concatenate | 192차원 |
| LayerNorm → Linear(192, 64) → ReLU → Dropout | 결합 표현 64차원 |
| Linear(64, 1) | 로그 청취 횟수 예측 |

초기에는 별도로 학습한 D1과 D2의 encoder를 가져와 결합 헤드만 짧게 학습하고, 이후 작은 learning rate로 전체를 미세조정한다. warm-start의 추가 학습 비용은 기록한다. D3가 무조건 최고일 것이라고 전제하지 않고, C2와 비교하여 결합 구조가 주는 실제 이점을 평가한다.

encoder 동결 단계에는 파라미터의 gradient뿐 아니라 BatchNorm의 running statistics와 dropout 동작도 고정한다. 전체 미세조정으로 전환할 때 train/eval 모드를 명시적으로 바꾼다.

결합 모델은 최종 후보이며 최종 배포 모델은 validation 기준으로 선택한다. 예를 들어 LightGBM이 가장 좋다면 그 사실을 성능표의 중심 결과로 보고한다. CNN과 결합 모델의 XAI는 해당 모델의 동작 분석으로 계속 제시할 수 있다.

## 8. 학습 설정과 실험 예산

주 손실은 로그 타깃에 대한 MSE로 고정한다. Huber loss는 극단값 영향에 대한 보조 실험으로만 비교한다. 주 손실이 바뀐 결과를 동일 실험처럼 섞지 않는다.

| 항목 | 초기값 또는 범위 |
|---|---|
| 최적화 | AdamW |
| CNN / FT learning rate | 1e-3 / 3e-4부터 시작 |
| 결합 encoder / head learning rate | 1e-4 / 1e-3부터 시작 |
| weight_decay | 1e-4, 1e-3 비교 |
| batch_size | CNN·결합 16, FT 128부터 측정 |
| 최대 epoch / early stopping | 50 / patience 8 |
| checkpoint 선택 | validation RMSE-log 최소 |
| gradient clipping | norm 1.0 |
| 학습 seed | 탐색 1개, 최종 42·2026·3407 |
| 학습 정밀도 | GPU가 지원하면 mixed precision |
| XAI 정밀도 | float32, eval mode, gradient 활성화 |

모델 계열별 탐색은 초기 6개 설정으로 제한하고, validation에서 개선 여지가 확인될 때 최대 12개까지 늘린다. 설정 수와 CPU/GPU 사용 시간을 함께 보고한다. CNN은 learning rate·dropout·채널 규모, FT는 learning rate·block 수·dropout, Tree는 깊이·leaf 크기·학습률을 우선 조정한다. 전체 가능한 조합을 모두 학습하지 않는다.

RF는 예를 들어 500 trees, min_samples_leaf 2 또는 5, max_features sqrt 또는 0.5로 시작한다. LightGBM은 learning_rate 0.03–0.1, num_leaves 15·31·63, min_child_samples 20·50을 후보로 두고 validation early stopping을 사용한다. 이 값은 시작점이며 최종값은 설정 파일에 기록한다.

파일 디코딩과 캐시를 먼저 완료한 뒤, train의 약 1,000곡으로 I/O·메모리·epoch 시간을 측정한다. 그 결과로 전체 예산을 산출한다. 다운로드 속도와 GPU가 확인되지 않은 상태에서 “몇 시간 안에 학습 완료”를 보장하지 않는다.

작은 32–64곡을 반복 학습하여 loss가 충분히 내려가는지 확인한다. 이 검사는 모델 연결·라벨 정렬·gradient 문제를 잡기 위한 개발 검사이며 최종 성능으로 보고하지 않는다.

## 9. 성능 평가와 ablation

| 지표 | 역할 |
|---|---|
| RMSE-log | 모델 선택 및 주 성능 비교 |
| MAE-log | 로그 공간 평균 절대오차 |
| R²-log | 로그 타깃의 설명력, 음수도 그대로 보고 |
| Spearman rho | 인기 순위 재현 정도 |
| MAE-count | 역변환 후 원래 횟수 단위의 보조 오차 |
| 장르별 MAE-log 및 macro 평균 | 장르 편향과 소수 장르 성능 |

로그 예측의 음수는 주 지표에서 임의로 자르지 않는다. 원단위 표시에서만 0 이상으로 제한하므로 RMSE-log를 무조건 RMSLE와 같다고 부르지 않는다. 장르별 표에는 n_tracks와 n_artists를 함께 넣고, R²가 정의되지 않거나 매우 불안정한 집단은 해당 사실을 표시한다.

추가 분석은 train 타깃의 분위수로 정한 저·중·고 청취 구간별 오차, residual plot, 예측과 실제의 산점도, 장르별 오차이다. test 분포에 맞춰 구간 경계를 재정의하지 않는다.

### 9.1 필수 ablation

1. CNN의 genre 유무: 장르 정보가 주는 개선을 확인한다.
2. FT의 genre 유무: 정형 모델이 장르에 얼마나 의존하는지 확인한다.
3. CNN, FT, C2, 결합 모델: 단독 표현과 두 결합 방식의 차이를 확인한다.
4. T148과 T518-official의 LightGBM: 공식 제공 특성과 재추출 특성의 성능 차이를 확인한다. 통계 수, sample rate, 라이브러리 버전 등이 함께 달라질 수 있어 차원 축소만의 효과로 해석하지 않는다.

추론 시 특정 branch를 0으로 만드는 실험은 branch 민감도 진단이다. 해당 branch 없이 다시 학습한 모델의 ablation과 같은 결과라고 해석하지 않는다. 모델 크기와 warm-start 학습량이 다르므로 개선을 순수 아키텍처 효과로 단정하지 않는다. 필요하면 폭을 늘린 CNN을 보조로 비교한다.

### 9.2 반복성과 신뢰구간

최종 주요 모델은 동일 split에서 3개 seed로 학습하고 평균·표준편차를 보고한다. 이 값은 학습 무작위성의 변동이다.

모델 간 차이는 test의 아티스트 단위 paired bootstrap으로 평가한다. 아티스트를 중복 허용하여 뽑고 해당 아티스트의 곡들을 함께 포함한다. 두 모델에 같은 재표본을 적용하여 RMSE-log 차이를 계산하며, 1,000회 반복한 95% percentile interval을 초기안으로 사용한다. seed별 차이를 평균한 값을 매 bootstrap에서 계산하면 3-seed 평균 차이를 평가할 수 있다. 예측값을 seed 간 평균내는 앙상블과 구분한다.

유효한 artist_id가 없는 곡은 `unknown_track_{track_id}`라는 개별 그룹을 사용하고 그 비율을 보고한다. 해당 곡들 사이의 실제 아티스트 중복은 확인할 수 없다는 한계도 남긴다.

이 신뢰구간은 현재 test 아티스트 구성의 표본 변동을 나타내며, 모든 미래 데이터셋의 불확실성을 나타내지 않는다. 최종 성공 조건은 특정 R² 달성이나 Transformer 우승이 아니라, 동일 조건의 비교와 재현 가능한 성능·설명 검증을 완료하는 것이다.

## 10. SHAP 구현 계획

### 10.1 Tree 모델의 전역·국소 설명

RF와 LightGBM에는 TreeExplainer를 사용한다. 로그 타깃으로 학습한 회귀 모델의 raw 출력이 설명 대상이다. feature_perturbation을 명시하고, 기본은 train에서 고정 seed로 선택한 200개 background와 interventional 설정을 사용한다. 특성 의존성을 다루는 가정에 따라 결과가 달라질 수 있다는 점은 공식 문서에 설명되어 있다. [TreeExplainer 문서](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)

개별 곡의 설명은 다음 관계를 확인한다.

`predicted_log_listens = expected_value + sum(feature_SHAP)`

처음에는 validation에서 최대 500곡으로 계산 경로를 검증하고, 최종적으로 미리 고정한 test 설명 표본에 적용한다. 전역 그림은 mean absolute SHAP과 beeswarm, 대표곡은 waterfall로 만든다. 각 그림에 모델 이름, 입력 특성 버전, 타깃 단위, background의 출처를 표시한다.

### 10.2 148개 특성의 해석

개별 변수 상위 20개와 11개 특성군 요약을 모두 제공한다. Chroma의 세 표현을 한데 묶은 화성 요약은 추가 그림으로 둘 수 있다.

- 국소 waterfall의 특성군 값은 해당 그룹 변수의 signed SHAP 합이다.
- 전역의 특성군 총 중요도는 해당 그룹의 mean absolute SHAP을 합산한 값이다.
- 그룹 크기가 큰 MFCC·chroma가 유리할 수 있으므로 변수 수와 변수당 평균 중요도도 함께 보고한다.
- 이러한 사후 합산을 그룹을 하나의 player로 다시 계산한 group SHAP과 같다고 부르지 않는다.

장르별 비교에는 같은 전체 train background로 계산한 SHAP을 장르별로 모은다. 장르별 background를 따로 사용하는 분석은 “그 장르의 기준에 대한 차이”라는 별도 질문으로 표시한다. 표본 50곡 미만 장르의 순위는 탐색적 결과로 표시하고 강한 결론을 내리지 않는다.

### 10.3 FT와 최종 결합 모델의 설명

LightGBM의 SHAP을 결합 모델의 설명처럼 보여주지 않는다. 최종 사례 카드에는 각 그래프가 설명하는 모델을 명시한다.

FT와 결합 모델의 정형 branch는 model-agnostic permutation 방식의 그룹 Shapley 근사로 소수 사례를 설명한다. 초기 그룹은 11개 음향 특성군과 genre로 구성한다. 한 그룹의 변수를 함께 교체하고, 범주 값은 유효한 장르 값으로만 교체한다. 12개 대표곡, train background 32–64개, permutation 32회부터 시작하여 반복 추정의 변동과 실행 시간을 기록한다. 라이브러리의 단순 feature masker가 이 그룹 규칙을 자동으로 만족한다고 가정하지 않는다.

결합 모델에서는 특정 곡의 오디오 embedding을 고정하고 정형 입력만 바꾸는 함수를 설명한다. 같은 곡의 오디오 embedding을 캐시하여 반복 계산 비용을 줄인다. 이 결과는 **오디오 입력을 고정한 조건에서 정형 branch가 예측에 미친 기여**이다. 실제 음악을 고친 결과를 뜻하지 않는다.

하나의 masked sample에서 누락된 모든 그룹은 동일한 background 행에서 가져온다. background와 permutation 경로의 끝점을 고정하고, 그룹 기여도의 합이 실제 출력과 background 평균 출력의 차이에 맞는지 검사한다. 결합 모델에서는 고정한 오디오가 곡마다 다르므로 이 expected value도 곡마다 달라질 수 있다.

Transformer에 DeepSHAP이 자동으로 완전히 지원된다고 전제하지 않는다. DeepSHAP을 사용하려면 사용 연산의 지원 여부와 additivity를 별도로 확인한다. 기본 구현은 검증 가능한 model-agnostic 방식으로 유지한다. [PermutationExplainer 문서](https://shap.readthedocs.io/en/stable/generated/shap.PermutationExplainer.html)

## 11. Grad-CAM 구현 계획

### 11.1 회귀 출력에 대한 적용

설명 대상은 CNN 단독 모델과 결합 모델의 오디오 branch이다. class index나 학습 loss 대신 **예측 로그 청취 횟수 스칼라**를 미분한다. 결합 모델에서는 해당 곡의 T148과 장르를 고정한다.

마지막 convolution의 채널별 feature map을 A_k라고 할 때, 출력에 대한 gradient를 공간 평균하여 채널 가중치 alpha_k를 얻고 다음 지도를 계산한다.

`CAM = ReLU(sum_k(alpha_k * A_k))`

Captum의 LayerGradCam은 기본값에서 부호를 보존할 수 있으므로, 원래 Grad-CAM 형태의 양의 지도에는 `relu_attributions=True`를 명시한다. 회귀 스칼라 출력에도 적용할 수 있으며 출력 shape에 맞추어 target을 설정한다. [Captum LayerGradCam](https://captum.ai/api/layer.html)

### 11.2 구현 세부

1. model.eval()로 dropout과 normalization의 평가 동작을 고정한다.
2. gradient 계산은 활성화한다. XAI 계산 전체를 no_grad나 inference_mode로 감싸지 않는다.
3. hook 레이어의 activation과 gradient가 finite인지 확인한다.
4. map을 원래 log-Mel 해상도로 보간하고 패딩 구간은 가린다.
5. 원본 log-Mel과 겹쳐 표시하되, raw map과 시각화용 0–1 정규화 map을 모두 저장한다.

기본 Grad-CAM은 예측을 높이는 데 관련된 영역을 강조한다. 파란 영역이 예측을 낮추었다는 식의 양·음 해석은 IG에 맡긴다. 양의 Grad-CAM이 모두 0일 수 있으며, 이를 색상을 강제로 늘려서 중요한 구간처럼 만들지 않는다.

마지막 feature map은 입력보다 거칠다. 보간된 1,292개 프레임이 1,292개의 독립적이고 정밀한 설명을 뜻하지 않는다. 표시할 때 hook 레이어의 원래 해상도를 함께 기록한다.

## 12. Integrated Gradients 구현 계획

IG는 기준 입력에서 실제 입력으로 이동하는 경로의 gradient를 적분한다. 구현은 Captum을 사용하고, completeness와 baseline의 의미를 함께 검증한다. [IG 원논문](https://proceedings.mlr.press/v70/sundararajan17a.html), [Captum IG API](https://captum.ai/api/integrated_gradients.html)

### 12.1 기준 입력

| 기준 | 만드는 방법 | 해석 |
|---|---|---|
| 주 기준: 무음 | zero waveform을 동일 log-Mel·정규화에 통과시킴 | 무음 대비 해당 입력의 기여 |
| 민감도 기준: train 평균 | 정규화된 log-Mel의 0 텐서 | train 평균 표현 대비 기여 |
| 선택 기준: 실제 train 음악 | 고정된 소수 reference clip | 다른 기준 음악 대비 기여 |

정규화된 입력에서 0은 일반적으로 무음이 아니다. 또한 무음도 train 분포와 다를 수 있으므로 두 기준에서 상위 구간이 얼마나 달라지는지 보고한다. IG의 양·음 기여는 선택한 기준과 경로에 대한 값이다.

### 12.2 수치 계산

초기값은 n_steps=64, Gauss-Legendre 적분, internal batch size 4–8이다. 정밀도는 float32로 고정한다. 결과에는 절대 convergence delta와 출력 차이로 나눈 상대 delta를 기록한다.

설명 입력 batch는 1곡으로 시작한다. 설명 batch를 늘릴 경우 internal batch size가 입력 batch 크기 이상인지 확인한다.

`sum(IG) ≈ f(input) - f(baseline)`

초기 수치 검증 기준은 `abs(delta) <= max(0.01, 0.01 * abs(f(input)-f(baseline)))`이다. 이 값은 로그 출력 단위의 프로젝트용 기준이며 설명의 진실성을 보장하는 이론적 임계치가 아니다. 기준을 넘는 사례는 128, 256 steps로 다시 계산하고, 계속 실패하면 사례를 삭제하지 말고 실패 여부와 값을 보고한다.

### 12.3 결합 모델의 설명 범위

오디오 입력을 S, 정형 입력을 t, 장르를 g라고 하자. 결합 모델의 오디오 IG는 다음 함수를 대상으로 한다.

`h_i(S) = f(S, t_i, g_i)`

따라서 IG 합은 `f(S_i,t_i,g_i) - f(S_0,t_i,g_i)`를 설명한다. 무음 오디오와 기존 정형 특성이 실제로 존재할 수 있는 곡의 조합이라고 주장하지 않는다. 같은 이유로 정형 branch SHAP과 오디오 IG를 더하여 전체 예측의 정확한 분해라고 표시하지 않는다.

장르 ID는 실수값으로 보간하지 않는다. 기본 오디오 IG에서는 장르를 고정한다. 장르 기여 자체를 gradient 방식으로 분석한다면 embedding layer를 대상으로 별도 Layer IG 실험을 설계한다.

### 12.4 그림과 집계

IG는 양의 기여를 붉은색, 음의 기여를 푸른색으로 표시하는 발산형 색상을 사용한다. 별도로 절댓값 지도를 저장한다. signed 값과 absolute 값을 같은 의미로 섞지 않는다.

- 시간 중요도: 각 시간에서 주파수 방향의 absolute IG 합.
- 시간의 방향성: 각 시간에서 signed IG 합.
- 주파수 중요도: 시간 방향의 absolute IG 합.
- 표시 단위: 제공된 클립 내부 초, 실제 Mel 필터에 대응하는 Hz.

Mel bin을 등간격 Hz로 간주하지 않는다. 사용한 Mel 규약과 일치하는 중심·경계 주파수로 표시한다. 특정 영역이 강조되었다는 이유만으로 보컬·기타·베이스를 식별했다고 말하지 않는다. 여러 소리가 같은 대역에 겹칠 수 있으며 별도의 악기 분류나 소스 분리 검증이 없기 때문이다.

## 13. 설명의 정량 검증

### 13.1 가림 실험

최종 평가용 설명 표본은 장르와 train 기준 청취 구간을 고려해 최대 240곡을 고정 seed로 선택한다. 작은 장르는 가능한 곡을 포함하고 부족한 수와 모집단 대비 비중을 표시한다. validation 표본으로 코드와 마스크 정책을 먼저 확정한 뒤 test 표본에 적용한다.

time-frequency 공간을 예를 들어 0.5초 × 8 Mel-bin patch로 나누고, 실제 마스크 셀 수가 같도록 비교한다. 중요도 상위 5%, 10%, 20% 면적을 가린 결과와 동일 모양·면적의 무작위 마스크 20회, 낮은 중요도 영역을 가린 결과를 비교한다. padding은 대상에서 제외한다.

| 선택한 영역 | 측정할 값 |
|---|---|
| 양의 기여 상위 | 원래 예측 - 가림 후 예측 |
| 음의 기여 크기 상위 | 가림 후 예측 - 원래 예측 |
| absolute 기여 상위 | 예측 변화의 절댓값 |

무음 표현과 train 평균 표현의 두 가지 교체값을 사용하여 민감도를 확인한다. 동일 위치의 masking을 모든 설명 방법에 적용하는 대조도 추가할 수 있다. 첫 번째 정량 검증은 CNN에서 수행하고, 결합 모델에서는 정형 branch를 고정한 조건부 실험이라고 표시한다.

음의 기여 영역 실험은 signed IG에만 적용한다. 기본 Grad-CAM은 양의 지도이다. 모두 0인 지도나 상수 지도는 순위·상관 분석을 정의 불가로 기록하고 그 사례 수를 보고한다. 임의의 patch를 중요 영역으로 지정하지 않는다.

마스킹은 데이터 분포 밖 입력을 만들 수 있다. 따라서 출력 변화가 곧 실제 음원 편집의 효과는 아니다. 중요 영역 제거가 항상 예측 감소를 일으킨다고 전제하지 않는다. 결과가 무작위와 비슷하면 설명의 한계로 보고한다. [Captum Occlusion](https://captum.ai/api/occlusion.html)

### 13.2 모델 재초기화 검사

학습된 모델, 회귀 head를 재초기화한 모델, convolution을 추가로 재초기화한 모델에서 같은 곡의 지도를 비교한다. 지도 상관과 상위 patch 겹침을 확인한다. 모델 가중치가 달라져도 지도가 거의 같다면 입력 자체의 패턴만 반영하는지 점검한다. 이는 설명을 그림의 인상만으로 평가하지 않기 위한 검사이다. [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292)

### 13.3 안정성과 장르 분석

대표 12곡은 동일 ID를 유지하고 3개 seed, 두 baseline, 64/128 steps에서 주요 구간의 순위와 상위 10% patch 겹침을 비교한다. 모델 성능이 크게 다른 두 checkpoint의 설명 차이를 수치 오차로만 해석하지 않는다.

장르별 그림은 주파수 대역 중요도 분포, 곡별 attribution의 집중도, 특성군 SHAP, 오차를 사용한다. 서로 다른 곡의 클립 12초가 같은 후렴이나 구조에 해당하지 않으므로 단순 시간 평균을 “장르의 후렴 위치”로 해석하지 않는다.

SHAP과 Grad-CAM은 입력 축이 다르므로 두 벡터의 순위 상관을 바로 계산하지 않는다. “스펙트럼 중심이 중요하며 고역대의 양의 기여가 자주 나타나는가”처럼 공통 해석 축을 정의하고 사례와 perturbation으로 살핀다. 해석 결과는 실제 청취 인기도의 원인 순위가 아니라 모델이 활용한 근거이다.

## 14. 시연 화면과 사례 카드

로컬 Streamlit 또는 간단한 notebook 화면으로 시작한다. 먼저 평가가 끝난 test 곡을 선택하는 방식으로 구현하고, 사용자 업로드 파일 추론은 재추출 경로를 검증한 뒤 추가한다. 네트워크 서비스로 배포하는 작업은 기본 일정에 포함하지 않는다.

| 화면 영역 | 표시할 항목 |
|---|---|
| 곡 정보 | track_id, 장르, 실제 클립 길이, 오디오 재생 |
| 예측 | 모델 이름, 실제/예측 log-listens, 역변환 예측, 오차 |
| 특성 설명 | 해당 모델의 SHAP 또는 조건부 그룹 Shapley |
| 오디오 설명 | log-Mel, Grad-CAM, signed IG, absolute IG |
| 요약 | 중요한 2–3개 시간 구간과 주파수 대역 |
| 검증 | IG delta, 마스킹 시 예측 변화, baseline 종류 |
| 설명 범위 | 클립 내부 시각, 조건부 분석 여부, 관측 인기도의 모델 설명 |

표시 문구의 예시는 “이 모델은 제공된 클립의 12–15초, 1–3 kHz 영역에서 예측을 높이는 기여를 보였다”이다. 해당 구간과 수치는 화면 형식의 예시이며 실제 분석 결과가 아니다. “이 구간을 강조하면 실제 재생수가 증가한다”로 바꾸지 않는다.

대표 사례는 12곡을 목표로 한다. 여러 장르와 train 기준 저·중·고 청취 구간을 포함하고, 잘 예측한 사례와 오차가 큰 사례를 함께 보여준다. 선택 규칙은 모델 결과를 보기 전에 정하고, 오차 사례는 사전에 정한 규칙에 따라 자동 선정한다. 잘 나온 그림만 임의로 골라 제출하지 않는다.

외부 음원 업로드 기능에서는 정답 listens가 없으므로 실제값과 오차를 표시하지 않는다. 장르는 사용자가 지정하거나 unknown으로 처리한다. 전처리와 입력 범위가 FMA와 다르면 분포 차이가 있다는 사실을 표시하고 Spotify 인기도 0–100으로 환산하지 않는다.

## 15. Prescribe 단계의 선택 확장

기본 결과가 완성된 다음, 음악 수정의 실제 성공을 주장하지 않는 **가상 편집 시나리오**를 추가한다. 필수는 예측·설명·검증이며, Bayesian optimization은 이번 최소 범위에 포함하지 않는다.

1. 원본 파형에 제한된 EQ나 gain을 적용한다. 초기 후보는 작은 범위의 이산 grid로 둔다.
2. 수정한 파형에서 log-Mel과 T148을 모두 다시 계산한다.
3. 동일한 모델과 train 전처리 통계로 예측한다.
4. 원본·변형 음원과 로그 예측 차이를 함께 표시한다.
5. clipping 여부, 변화량, 학습 입력 범위에서 벗어난 특성을 기록한다.

EQ/gain처럼 길이를 유지하는 변형부터 구현한다. Tempo 변형은 30초 길이와 구간 일치 문제가 있으므로 별도 확장으로 둔다. 최적화된 MFCC나 spectral centroid 값만 바꾸고 실제 파형은 그대로 두는 방식을 음악 편집이라고 부르지 않는다.

두 branch의 입력을 일관되게 바꿔도 실제 인기도 상승을 검증한 것은 아니다. 결과는 “모델이 이 변형에 어떤 반응을 보였는가”로 보고한다. 주파수 마스킹 검증과 음악 편집 시나리오도 별도 화면으로 구분한다.

## 16. 코드 구조와 데이터 계약

아래 파일과 명령은 앞으로 구현할 구조의 명세이다. 현재 이 문서와 함께 실행 가능한 학습 코드가 제공되는 것은 아니다.

| 경로 | 책임 |
|---|---|
| configs/base.yaml | 타깃, 전처리, 분할, 공통 학습 설정 |
| configs/models/*.yaml | 모델별 구성과 탐색 범위 |
| src/data/build_manifest.py | 메타데이터 읽기, 허용 열, 공통 ID |
| src/data/audit_audio.py | 디코딩, 길이, hash, 제외 사유 |
| src/data/extract_features.py | T148 추출, schema 저장 |
| src/data/cache_mel.py | log-Mel 생성과 train 통계 |
| src/data/dataset.py | 공통 곡 단위 batch와 유효 마스크 |
| src/models/tabular.py | RF, LightGBM, FT |
| src/models/audio_cnn.py | CNN encoder와 회귀 모델 |
| src/models/fusion.py | encoder 결합 및 head |
| src/train.py | 학습, early stopping, checkpoint |
| src/evaluate.py | 공통 예측, 지표, bootstrap |
| src/explain/shap_analysis.py | Tree SHAP와 그룹 설명 |
| src/explain/audio_attribution.py | Grad-CAM, IG, delta |
| src/explain/faithfulness.py | masking, randomization, stability |
| app.py | 로컬 시연 화면 |
| tests/ | 누출·인덱스·gradient·재현성 검증 |

노트북은 EDA와 그림 확인에 사용하고, 주요 처리와 학습은 재실행 가능한 모듈로 분리한다. 결과 파일은 run_id, model_id, seed, config hash, checkpoint hash를 함께 기록한다.

### 16.1 Dataset 출력 규약

한 batch는 `track_id`, `mel`, `x_num`, `genre_id`, `target_log`, `valid_frame_mask`를 제공한다. x_num은 `[B,148]`, genre_id는 `[B]`, target_log는 `[B]`로 고정한다. 모델 출력은 `[B]`로 통일하여 `[B,1]`과의 unintended broadcasting을 막는다. 모델별 데이터셋 클래스를 따로 만들어 순서나 제외 집합이 달라지게 하지 않는다.

### 16.2 결과 파일 규약

| 결과 파일 | 최소 내용 |
|---|---|
| manifest.parquet | 정제 후 공통 곡과 split |
| exclusions.csv | 제외된 ID와 사유 |
| feature_schema.json | 이름, 순서, 파라미터, 결측 정책 |
| preprocess.json | sample rate, Mel 규약, train 통계 hash |
| metrics.json | 모델·seed·split별 지표와 데이터 수 |
| predictions.csv | track_id, actual/predicted log, count, genre, artist |
| model_card.md | 입력, 학습 조건, 한계, checkpoint |
| explanation_manifest.csv | 설명 ID, 모델, baseline, 방법, 설정, delta |
| attribution_arrays/ | 정규화 전 attribution과 표시용 배열 |
| figures/ | 성능, 장르, SHAP, CAM, IG, 가림 실험 |

### 16.3 실행 순서

```bash
python -m src.data.build_manifest --config configs/base.yaml
python -m src.data.audit_audio --config configs/base.yaml
python -m src.data.extract_features --config configs/base.yaml
python -m src.data.cache_mel --config configs/base.yaml
python -m src.train --config configs/models/lightgbm.yaml
python -m src.train --config configs/models/ft_transformer.yaml
python -m src.train --config configs/models/cnn.yaml
python -m src.train --config configs/models/fusion.yaml
python -m src.evaluate --run-id SELECTED_RUN
python -m src.explain.shap_analysis --run-id SELECTED_RUN
python -m src.explain.audio_attribution --run-id AUDIO_RUN
python -m src.explain.faithfulness --run-id AUDIO_RUN
streamlit run app.py
```

저장소를 처음 받는 팀원도 README에 따라 공통 manifest와 결과를 재생성할 수 있어야 한다. 원본 음원을 git에 넣지 않고, 제공된 파일을 어디에 두어야 하는지와 checksum을 안내한다. API 키는 기본 실험에 필요하지 않다.

## 17. 자원과 소프트웨어 환경

| 항목 | 초기 계획 |
|---|---|
| GPU | VRAM 12–24 GB 1대 가정 |
| 메모리 | RAM 16 GB 이상, 32 GB 권장 |
| 디스크 | 80–100 GB 여유 권장 |
| CPU | 음원 디코딩·특성 추출을 병렬 처리할 수 있는 다중 코어 |
| 핵심 패키지 | PyTorch, NumPy, pandas, scipy, librosa, scikit-learn, LightGBM |
| 설명 | SHAP, Captum |
| 시각화·시연 | matplotlib, seaborn, Streamlit |
| 오디오 처리 | FFmpeg 및 선택한 디코더 |

GPU 종류와 사용 가능 시간이 확인되면 pilot에서 batch size를 결정한다. 메모리가 부족하면 먼저 batch를 줄이고 gradient accumulation을 사용한다. 이후 채널 폭을 줄인다. 마지막 대안은 10초 세 구간을 곡 단위로 처리하여 embedding이나 예측을 집계하는 방식이다. 이 경우 loss·평가·split 단위는 원래 곡을 유지하며, 세 구간을 세 개의 독립적인 곡으로 세지 않는다.

공식 FMA 저장소의 오래된 Python 환경 전체를 그대로 복제하지 않는다. 데이터와 수학적 특성 정의를 참조하되, 현재 작업 환경에서 검증한 의존성 버전을 lock 파일로 고정한다. 설치 버전, CUDA, GPU, git commit, 데이터 checksum을 기록한다. 라이브러리 버전을 바꾸면 특성 캐시를 재검증한다.

선택 확장은 AST 또는 MERT 중 하나로 제한한다. 사전학습 encoder를 동결한 embedding과 회귀 head부터 시험하며, scratch 모델과 외부 사전학습 모델을 성능표에서 구분한다. 각 checkpoint의 입력 sample rate·정규화·길이를 따른다. CNN용 Mel 캐시를 모든 사전학습 모델에 그대로 넣지 않는다. [AST 공식 구현](https://github.com/YuanGongND/ast), [MERT 공식 구현](https://github.com/yizhilll/MERT)

MERT의 파형 attribution을 CNN의 Mel attribution과 같은 시간·주파수 지도라고 간주하지 않는다. Transformer의 attention map도 입력 기여도를 검증한 설명과 같다고 전제하지 않는다. 기본 XAI 결과는 명확한 계산 경로를 가진 CNN에서 완성한다.

## 18. 일정과 역할 분담

### 18.1 2인, 4주 기본안

| 기간 | 담당 A | 담당 B | 완료 기준 |
|---|---|---|---|
| 1주 전반 | 메타데이터·타깃·분할 검사 | 오디오 검사·log-Mel pilot | 공통 manifest 및 제외 정책 확정 |
| 1주 후반 | C0/C1, RF, LightGBM | T148 추출·CNN 연결 | 공통 입력으로 기준 학습 실행 |
| 2주 | FT 및 공정 비교 | CNN 튜닝·Grad-CAM | validation 표와 설명 그림 |
| 3주 전반 | 결합 모델·SHAP | IG 및 convergence 검사 | 핵심 모델·세 가지 설명 구현 |
| 3주 후반 | 장르 분석·결합 검토 | masking·randomization | XAI 정량 검증 완료 |
| 4주 전반 | 최종 3 seeds·bootstrap | 사례 카드·로컬 시연 | test 결과와 설명 표본 고정 |
| 4주 후반 | 보고서·재현 검토 | 발표·실행 리허설 | 전체 산출물 완료 |

두 사람은 첫날에 Dataset 출력 규약과 config를 확정한다. 담당 A가 오디오 모델 한 번, 담당 B가 정형 모델 한 번을 실행하여 통합 문제를 일찍 확인한다. GPU 학습과 CPU 특성 추출을 병행하되 중복으로 캐시를 만들지 않는다. 결합 모델과 최종 평가는 함께 검토한다.

### 18.2 10일 축소안

- 1–2일: 다운로드, QA, 공식 split, T148·Mel 캐시와 C0/C1·LightGBM을 완성한다.
- 3–4일: 작은 FT와 CNN을 학습하고 검증 성능을 확인한다.
- 5–6일: 결합 모델과 Tree SHAP·Grad-CAM을 완성한다.
- 7일: 대표곡 IG, delta 검사와 가림 대조군을 구현한다.
- 8–9일: 주요 비교의 seed 반복, 최종 평가와 사례 카드를 작성한다.
- 10일: 재현 확인, 보고서와 발표를 마무리한다.

축소안에서는 AST/MERT, 사용자 음원 업로드, 가상 편집, 광범위한 탐색을 제외한다. Random Forest는 최소 설정으로만 학습할 수 있다. IG는 대표 12곡과 작은 정량 표본부터 완료하고, 최종 보고서에 실제 설명 표본 수를 명시한다. 3-seed를 완료하지 못했다면 단일 seed 결과로 표기하며 반복 측정한 것처럼 보고하지 않는다.

## 19. 단계별 검증과 대응

| 관찰된 문제 | 우선 확인 | 대응 |
|---|---|---|
| 기준 평균보다 성능이 낮음 | ID·label 정렬, 작은 batch 과적합 | 구현 오류를 해결한 후 타깃 노이즈 분석 |
| train만 개선됨 | 과적합, 아티스트 누출, 정규화 범위 | 작은 모델·early stopping, 누출 검사 |
| 모든 모델 성능이 비슷함 | 장르 효과와 누적치 노이즈 | 차이의 CI와 한계를 결과로 보고 |
| CNN이 느림 | 캐시 I/O, batch, convolution 폭 | 먼저 메모리·I/O 조정 |
| 결합 모델이 한 branch만 사용 | 단독 성능, freeze 모드, embedding scale | normalization과 학습률 점검 |
| SHAP이 인기도 반응 열을 지목 | 입력 허용 목록 | 누출 제거 후 모든 실험 재실행 |
| IG delta가 큼 | baseline, dtype, eval, 적분 steps | 재계산하고 실패 사례 기록 |
| Grad-CAM이 항상 비슷함 | hook·gradient·가중치 의존성 | randomization 검사 |
| 마스킹 효과가 무작위와 같음 | 설명 부호·면적·교체값 | 방법의 한계를 그대로 보고 |
| 소수 장르 결론이 불안정 | 곡·아티스트 수 | 표본 수 명시, 정성 사례로 제한 |

필수 자동 검사는 입력 ID 정합성, split 교집합, 금지 열 차단, train-only 전처리, finite·shape, 저장 후 재로딩 예측 일치, IG 수치 합이다. 출력이 구현을 그대로 복제하는 형식적인 테스트보다 실제 오류 가능성이 있는 이 조건을 우선한다.

## 20. 최종 제출물과 완료 기준

### 20.1 제출물

1. 코드 저장소와 실행 환경 lock 파일.
2. 공통 manifest, 제외 내역, split·장르·타깃 QA 보고서.
3. 모델별 설정, 체크포인트, 학습 로그, 곡별 예측.
4. 전체·장르별 성능표와 seed 변동·bootstrap CI.
5. SHAP 전역·장르·대표곡 그림.
6. 동일 곡의 log-Mel, Grad-CAM, signed/absolute IG 그림.
7. 가림 대조군, IG 수렴, randomization 결과.
8. 대표 사례 카드와 로컬 시연.
9. 최종 보고서, 발표 자료, 데이터·방법 인용 목록.

### 20.2 완료 판정

데이터 단계는 공통 ID와 누출 검사가 통과하고 최종 곡 수가 확정되면 완료한다. 모델 단계는 다섯 핵심 모델과 최소·장르·예측 결합 기준을 동일 split에서 비교하면 완료한다. 설명 단계는 그림뿐 아니라 수렴·대조 실험 결과를 제출해야 완료한다. 재현 단계는 다른 팀원이 저장된 설정과 checkpoint로 동일 ID에 대한 예측과 대표 설명을 재생성하면 완료한다.

성능이 예상보다 낮거나 결합 모델이 최선이 아니어도 실험을 실패로 숨기지 않는다. 어떤 입력과 모델이 관측 인기도를 얼마나 예측했고, 설명이 어떤 검사를 통과했으며, 어디에서 신뢰하기 어려운지 정리하는 것이 이 연구의 완성 기준이다.

## 부록 A. 공통 설정 초안

아래 YAML은 계획서상의 초기 명세이다. 실제 구현의 config loader와 모델 API에 맞추어 확정한다.

```yaml
dataset:
  name: fma_medium
  subset_values: [small, medium]
  split_source: official
  min_duration_sec: 29.0
  target: track.listens
  target_transform: log1p
audio:
  sample_rate: 22050
  duration_sec: 30.0
  mono: true
  n_fft: 2048
  win_length: 2048
  hop_length: 512
  center: true
  pad_mode: constant
  n_mels: 128
  mel_scale: slaney
  mel_norm: slaney
  fmin: 0
  fmax: 11025
  power: 2.0
  log_floor: 1.0e-10
  normalization: train_per_mel_bin
tabular:
  feature_set: T148_recomputed
  statistics: [mean, std]
  include_genre: true
training:
  loss: mse_log
  optimizer: adamw
  max_epochs: 50
  early_stopping_patience: 8
  seeds: [42, 2026, 3407]
evaluation:
  primary_metric: rmse_log
  bootstrap_group: artist_id
  bootstrap_repeats: 1000
xai:
  target_output: predicted_log_listens
  tree_shap_background: 200
  ig_steps: 64
  ig_max_steps: 256
  ig_baselines: [preprocessed_silence, train_mean]
  gradcam_positive_only: true
  quantitative_sample_size: 240
  case_study_sample_size: 12
```

## 부록 B. 핵심 참고 자료

아래는 이번 설계에 사용한 공식 논문·저장소·구현 문서이다. 날짜는 문서 작성 시점이며 특정 라이브러리의 최신 버전 번호를 확정한 목록은 아니다.

| 자료 | 확인한 내용 |
|---|---|
| FMA 공식 저장소와 논문 | 데이터 구성, Medium 선정 기준, 공식 split |
| FMA utils.py, features.py, creation.py | 헤더·subset, 음향 특성 정의, 클립 추출 |
| FMA errata 및 Issue #14 | 파일 오류, 청취 지표의 설명 범위 |
| FT-Transformer 원논문과 저자 구현 | 정형 입력의 토큰화와 비교 관점 |
| SHAP 공식 API | Tree·Permutation 설명, background, 특성 의존 가정 |
| Captum 공식 API | Grad-CAM, IG, Occlusion과 수치 검증 구현 |
| Axiomatic Attribution for Deep Networks | IG의 이론적 정의 |
| Sanity Checks for Saliency Maps | 시각적 설명의 모델 의존성 검사 |
| AST·MERT 공식 구현 | 선택 확장의 입력·사전학습 조건 |

모든 데이터 수의 실측값, 결측률, 최종 성능, 학습 시간, XAI 결과는 구현 후 채운다. 이 문서의 구성 예시나 초기 설정을 실험 결과로 인용하지 않는다.
